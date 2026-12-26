// Host side of moe-pack-kernel.cuh for ggml-cuda (HIP build).  Included by mmb.cu after the routed launchers.
//
// GGML_CUDA_MOE_PACK=0          stock paths for both weight types
// GGML_CUDA_MOE_PACK_IQ4NL=0    stock path for IQ4_NL only
// GGML_CUDA_MOE_PACK_MIN_T=n    least number of tokens in the batch (default 33)

static bool moe_pack_enabled() {
    static const int v = [] {
        const char * e = getenv("GGML_CUDA_MOE_PACK");
        return e ? atoi(e) : 1;
    }();
    return v != 0;
}
static int moe_pack_min_t() {
    static const int v = [] {
        const char * e = getenv("GGML_CUDA_MOE_PACK_MIN_T");
        const int x = e ? atoi(e) : 33;
        return x > 0 ? x : 33;
    }();
    return v;
}
static bool moe_pack_type_ok(const ggml_type t) {
#if defined(GGML_USE_HIP)
    static const bool nl = [] {
        const char * e = getenv("GGML_CUDA_MOE_PACK_IQ4NL");
        return e == nullptr || atoi(e) != 0;
    }();
    return moe_pack_enabled() && (t == GGML_TYPE_IQ3_S || (t == GGML_TYPE_IQ4_NL && nl));
#else
    GGML_UNUSED(t);
    return false;
#endif
}

#if defined(GGML_USE_HIP)
#include "moe-pack-kernel.cuh"

template <bool IQ3>
static void moe_pack_launch_t(cudaStream_t stream, const uint8_t * W, const size_t eb, const uint8_t * X, const int32_t * ids_src,
        const int32_t * ids_dst, const int32_t * bounds, const uint32_t * desc, const int n_rows, const int E, float * D,
        const int M, const int K) {
    const int gx = (M + 31) / 32;
    moe_pack_gemm_kernel<IQ3, 3><<<dim3(gx, moe_pack_cap(2, n_rows, E)), 32, 0, stream>>>(
            W, eb, X, ids_src, ids_dst, bounds, desc + moe_pack_off(2, E), D, M, K);
    moe_pack_gemm_kernel<IQ3, 2><<<dim3(gx, moe_pack_cap(1, n_rows, E)), 32, 0, stream>>>(
            W, eb, X, ids_src, ids_dst, bounds, desc + moe_pack_off(1, E), D, M, K);
    moe_pack_gemm_kernel<IQ3, 1>
            <<<dim3(gx, moe_pack_cap(0, n_rows, E)), 32, 0, stream>>>(W, eb, X, ids_src, ids_dst, bounds, desc, D, M, K);
}

// ids_src / ids_dst / bounds: as built by ggml_cuda_launch_mm_ids_helper
static void moe_pack_launch(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, float * D,
        const int32_t * ids_src, const int32_t * ids_dst, const int32_t * bounds, const int n_rows, const int n_rows_x) {
    cudaStream_t stream = ctx.stream();
    const int K = (int)src0->ne[0], M = (int)src0->ne[1], E = (int)src0->ne[2];
    ggml_cuda_pool_alloc<uint8_t> x(ctx.pool(), (size_t)n_rows_x * (size_t)(K / 64 * 72));
    ggml_cuda_pool_alloc<uint32_t> desc(ctx.pool(), (size_t)3 * E + moe_pack_cap(2, n_rows, E));
    moe_pack_quant_kernel<<<dim3(K >> 6, (n_rows_x + 15) / 16), 256, 0, stream>>>((const float *)src1->data, x.get(), n_rows_x, K);
    moe_pack_desc_kernel<<<1, 1024, 0, stream>>>(bounds, desc.get(), E, n_rows);
    if (src0->type == GGML_TYPE_IQ3_S) {
        moe_pack_launch_t<true>(stream, (const uint8_t *)src0->data, src0->nb[2], x.get(), ids_src, ids_dst, bounds, desc.get(),
                n_rows, E, D, M, K);
    } else {
        moe_pack_launch_t<false>(stream, (const uint8_t *)src0->data, src0->nb[2], x.get(), ids_src, ids_dst, bounds, desc.get(),
                n_rows, E, D, M, K);
    }
    CUDA_CHECK(cudaGetLastError());
}
#endif
