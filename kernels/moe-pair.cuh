// Host side of moe-pair-kernel.cuh for ggml-cuda (HIP build).  Included by mmb.cu after moe-pack.cuh.
//
// GGML_CUDA_MOE_PAIR=0    gate, up and SwiGLU of a routed layer run one by one

static int moe_pair_format(const ggml_type t) {
#if defined(GGML_USE_HIP)
    static const bool on = [] {
        const char * e = getenv("GGML_CUDA_MOE_PAIR");
        return e == nullptr || atoi(e) != 0;
    }();
    if (on) {
        switch (t) {
            case GGML_TYPE_IQ3_S:   return 0;
            case GGML_TYPE_IQ3_XXS: return 1;
            case GGML_TYPE_IQ2_S:   return 2;
            case GGML_TYPE_IQ2_XS:  return 3;
            case GGML_TYPE_IQ2_XXS: return 4;
            case GGML_TYPE_IQ1_M:   return 5;
            default: break;
        }
    }
#endif
    GGML_UNUSED(t);
    return -1;
}

static bool moe_pair_supported(const ggml_tensor * gw, const ggml_tensor * uw, const ggml_tensor * src1, const ggml_tensor * ids, const ggml_tensor * glu) {
    if (moe_pair_format(gw->type) < 0 || uw->type != gw->type) return false;
    const int dev = ggml_cuda_get_device();
    if (dev < 0 || dev >= ggml_cuda_info().device_count || !GGML_CUDA_CC_IS_RDNA3(ggml_cuda_info().devices[dev].cc)) return false;
    if (glu->op != GGML_OP_GLU || ggml_get_glu_op(glu) != GGML_GLU_OP_SWIGLU || ggml_get_op_params_i32(glu, 1) != 0) return false;
    const ggml_tensor * g = glu->src[0], * u = glu->src[1];
    if (!g || !u || g->op != GGML_OP_MUL_MAT_ID || u->op != GGML_OP_MUL_MAT_ID) return false;
    if (g->src[0] != gw || u->src[0] != uw || g->src[1] != src1 || u->src[1] != src1 || g->src[2] != ids || u->src[2] != ids) return false;
    if (src1->type != GGML_TYPE_F32 || glu->type != GGML_TYPE_F32 || ids->type != GGML_TYPE_I32) return false;
    if (!ggml_are_same_shape(gw, uw) || !ggml_is_contiguous(gw) || !ggml_is_contiguous(uw) || !ggml_is_contiguous(src1) || !ggml_is_contiguous(glu)) return false;
    const int64_t K = gw->ne[0], M = gw->ne[1], E = gw->ne[2], n_used = ids->ne[0], T = ids->ne[1];
    if (gw->ne[3] != 1 || K % 256 != 0 || E < 1 || E > 1023) return false;   // descriptor: 10 bits of expert, all ones = empty
    if (src1->ne[0] != K || src1->ne[2] != T || src1->ne[3] != 1 || (src1->ne[1] != 1 && src1->ne[1] != n_used)) return false;
    if (glu->ne[0] != M || glu->ne[1] != n_used || glu->ne[2] != T || glu->ne[3] != 1) return false;
    if (ids->nb[0] != sizeof(int32_t) || ids->ne[2] != 1 || ids->ne[3] != 1) return false;
    if (T < 33 || n_used > 64 || (T * n_used) >> 16 >= 64) return false;
    return !ggml_cuda_mmb_is_bf16_only(src1) && !ggml_cuda_mmb_is_bf16_only(glu);
}

#if defined(GGML_USE_HIP)
#include "moe-pair-kernel.cuh"

template <int F>
static void moe_pair_launch_t(cudaStream_t stream, const uint8_t * Wg, const uint8_t * Wu, const size_t eb, const uint8_t * X,
        const int32_t * ids_src, const int32_t * ids_dst, const int32_t * bounds, const uint32_t * desc, const int n_rows, const int E,
        float * D, const int M, const int K) {
    constexpr int nt = 32 * MOE_PAIR_W;
    const int gx = (M + 16 * MOE_PAIR_W - 1) / (16 * MOE_PAIR_W);
    moe_pair_gemm_kernel<F, 4><<<dim3(gx, moe_pair_cap(3, n_rows, E)), nt, 0, stream>>>(Wg, Wu, eb, X, ids_src, ids_dst, bounds, desc + 3 * E, D, M, K);
    moe_pair_gemm_kernel<F, 3><<<dim3(gx, moe_pair_cap(2, n_rows, E)), nt, 0, stream>>>(Wg, Wu, eb, X, ids_src, ids_dst, bounds, desc + 2 * E, D, M, K);
    moe_pair_gemm_kernel<F, 2><<<dim3(gx, moe_pair_cap(1, n_rows, E)), nt, 0, stream>>>(Wg, Wu, eb, X, ids_src, ids_dst, bounds, desc + E, D, M, K);
    moe_pair_gemm_kernel<F, 1><<<dim3(gx, moe_pair_cap(0, n_rows, E)), nt, 0, stream>>>(Wg, Wu, eb, X, ids_src, ids_dst, bounds, desc, D, M, K);
}

static void moe_pair_launch(ggml_backend_cuda_context & ctx, const ggml_tensor * gw, const ggml_tensor * uw, const ggml_tensor * src1,
        const ggml_tensor * ids, ggml_tensor * glu) {
    cudaStream_t stream = ctx.stream();
    const int K = (int)gw->ne[0], M = (int)gw->ne[1], E = (int)gw->ne[2];
    const int ne11 = (int)src1->ne[1], T = (int)src1->ne[2], n_used = (int)ids->ne[0];
    const int n_rows_x = ne11 * T, n_rows = n_used * T;
    constexpr int BN = 128;
    ggml_cuda_pool_alloc<int32_t> ids_src(ctx.pool(), n_rows);
    ggml_cuda_pool_alloc<int32_t> ids_dst(ctx.pool(), n_rows);
    ggml_cuda_pool_alloc<int32_t> bounds(ctx.pool(), E + 1);
    ggml_cuda_pool_alloc<ggml_cuda_mm_id_tile_spec> tile_spec(ctx.pool(), (n_rows + BN - 1) / BN + E);   // not used here
    // also writes zeros to the rows of skipped slots (id -1)
    ggml_cuda_launch_mm_ids_helper((const int32_t *)ids->data, ids_src.get(), ids_dst.get(), tile_spec.get(), bounds.get(), E, T, n_used, ne11,
            BN, (int)(ids->nb[1] / sizeof(int32_t)), (int)(src1->nb[2] / src1->nb[1]), /*write_inverse=*/false, (float *)glu->data,
            (int)glu->ne[0], (int64_t)(glu->nb[1] / sizeof(float)), (int64_t)(glu->nb[2] / sizeof(float)), stream);
    ggml_cuda_pool_alloc<uint8_t> x(ctx.pool(), (size_t)n_rows_x * moe_pair_pitch(K));
    ggml_cuda_pool_alloc<uint32_t> desc(ctx.pool(), (size_t)3 * E + moe_pair_cap(3, n_rows, E));
    moe_pair_act_kernel<<<n_rows_x, 256, 0, stream>>>((const float *)src1->data, x.get(), n_rows_x, K);
    moe_pair_desc_kernel<<<1, 1024, 0, stream>>>(bounds.get(), desc.get(), E, n_rows);
    const auto run = [&](auto launch) {
        launch(stream, (const uint8_t *)gw->data, (const uint8_t *)uw->data, (size_t)gw->nb[2], x.get(), ids_src.get(), ids_dst.get(),
                bounds.get(), desc.get(), n_rows, E, (float *)glu->data, M, K);
    };
    switch (moe_pair_format(gw->type)) {
        case 0: run(moe_pair_launch_t<0>); break;
        case 1: run(moe_pair_launch_t<1>); break;
        case 2: run(moe_pair_launch_t<2>); break;
        case 3: run(moe_pair_launch_t<3>); break;
        case 4: run(moe_pair_launch_t<4>); break;
        case 5: run(moe_pair_launch_t<5>); break;
        default: GGML_ABORT("moe-pair: weight type");
    }
    CUDA_CHECK(cudaGetLastError());
}
#endif
