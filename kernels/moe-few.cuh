// Host side of moe-few-kernel.cuh for ggml-cuda (HIP build).  Included at the end of mmvq-moe.cu.
//
// GGML_CUDA_MOE_FEW=0         the routed experts of a 2 to 8 token step run through the per-token kernels
// GGML_CUDA_MOE_FEW_DEBUG=1   says once per reason why a layer was or was not taken
#if defined(GGML_USE_HIP)
#include "moe-few-kernel.cuh"
#include "ggml-moe-weighted-reduction.h"
#include "graph.cuh"
#include "ggml-cuda-try-fuse.cuh"
#include "mmb.cuh"
#include "quantize.cuh"

#include <map>
#include <string>

static int moe_few_format(const ggml_type t) {
    return t == GGML_TYPE_IQ3_S ? 0 : t == GGML_TYPE_IQ3_XXS ? 1 : -1;
}

// [MUL_MAT_ID, MUL_MAT_ID, GLU, MUL_MAT_ID, weighted sum]: nullptr when it can be taken, else the reason
static const char * moe_few_match(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, const int i, ggml_moe_weighted_reduction_match & match) {
    const ggml_tensor * n0 = cgraph->nodes[i], * n1 = cgraph->nodes[i + 1], * glu = cgraph->nodes[i + 2], * down = cgraph->nodes[i + 3];
    if (n1->op != GGML_OP_MUL_MAT_ID || glu->op != GGML_OP_GLU || down->op != GGML_OP_MUL_MAT_ID) return "order";
    if (!GGML_CUDA_CC_IS_RDNA3(ggml_cuda_info().devices[ctx.device].cc) || ggml_cuda_info().devices[ctx.device].warp_size != 32) return "device";
    if (moe_cache_enabled() && moe_cache_has_tables()) return "expert cache";
    if (!ctx.stream_context().concurrent_events.empty()) return "parallel branches";
    const ggml_tensor * gate = glu->src[0], * up = glu->src[1];
    if (ggml_get_glu_op(glu) != GGML_GLU_OP_SWIGLU || ggml_get_op_params_i32(glu, 1) != 0 ||
            !((gate == n0 && up == n1) || (gate == n1 && up == n0))) return "glu";
    const ggml_tensor * x = gate->src[1], * ids = gate->src[2], * gw = gate->src[0], * uw = up->src[0], * dw = down->src[0];
    if (up->src[1] != x || up->src[2] != ids || down->src[1] != glu || down->src[2] != ids) return "inputs";
    if (moe_few_format(gw->type) < 0 || uw->type != gw->type || moe_few_format(dw->type) < 0) return "type";
    if (x->type != GGML_TYPE_F32 || ids->type != GGML_TYPE_I32 || glu->type != GGML_TYPE_F32) return "data type";
    const int64_t T = n0->ne[2];
    if (gw->ne[0] != MF_K || gw->ne[1] != MF_M || dw->ne[0] != MF_M || dw->ne[1] != MF_K || gw->ne[3] != 1 || dw->ne[3] != 1 ||
            !ggml_are_same_shape(gw, uw) || gw->ne[2] != dw->ne[2] ||
            !ggml_is_contiguous(gw) || !ggml_is_contiguous(uw) || !ggml_is_contiguous(dw)) return "weights";
    if (x->ne[0] != MF_K || x->ne[1] != 1 || x->ne[2] != T || x->ne[3] != 1 || !ggml_is_contiguous(x)) return "x";
    if (ids->ne[0] != MF_USED || ids->ne[1] != T || ids->nb[0] != sizeof(int32_t) || ids->ne[2] != 1 || ids->ne[3] != 1) return "ids";
    for (const ggml_tensor * n : { gate, up, down }) {
        if (ggml_get_src_scale(n, 0) != nullptr) return "weight scale";
    }
    if (!ggml_match_moe_weighted_reduction(cgraph, i + 4, match) || match.experts != down || match.expert_scale != nullptr) return "weighted sum";
    if (match.dst->type != GGML_TYPE_F32 || !ggml_is_contiguous(match.dst) || ggml_nelements(match.dst) != MF_K * T) return "output";
    if (ggml_cuda_mmb_blk16() || ggml_cuda_mmb_is_bf16_only(x) || ggml_cuda_mmb_is_bf16_only(glu) || ggml_cuda_mmb_is_bf16_only(down) ||
            ggml_cuda_mmb_is_bf16_only(match.dst)) return "bf16";
    const int total = 4 + match.node_count;
    ggml_op ops[4 + 2 * MF_USED];
    if (total > (int) (sizeof(ops) / sizeof(ops[0]))) return "length";
    for (int k = 0; k < total; ++k) ops[k] = cgraph->nodes[i + k]->op;
    const int out = i + total - 1;
    if (!ggml_can_fuse_subgraph(cgraph, i, total, ops, &out, 1)) return "other readers";
    return nullptr;
}

int ggml_cuda_moe_few_try_fuse(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i) {
    static const bool on    = [] { const char * e = getenv("GGML_CUDA_MOE_FEW"); return e == nullptr || atoi(e) != 0; }();
    static const bool debug = getenv("GGML_CUDA_MOE_FEW_DEBUG") != nullptr;
    const ggml_tensor * node = cgraph->nodes[i];
    if (!on || node->op != GGML_OP_MUL_MAT_ID || node->ne[2] < 2 || node->ne[2] > MF_TOKENS || i + 4 >= cgraph->n_nodes) {
        return 0;
    }
    ggml_moe_weighted_reduction_match match;
    const char * why = moe_few_match(ctx, cgraph, i, match);
    if (debug) {
        static std::map<std::string, int> seen;
        const std::string k = std::string(why ? why : "taken") + " T=" + std::to_string(node->ne[2]);
        const int n = ++seen[k];
        if ((n & (n - 1)) == 0) GGML_LOG_WARN("MOE_FEW %s x%d (%s)\n", k.c_str(), n, node->name);
    }
    if (why) {
        return 0;
    }
    const ggml_tensor * glu = cgraph->nodes[i + 2], * down = cgraph->nodes[i + 3], * gate = glu->src[0], * up = glu->src[1];
    const ggml_tensor * x = gate->src[1], * ids = gate->src[2];
    const int T = (int) node->ne[2];
    cudaStream_t stream = ctx.stream();

    // the Q8_1 rows of the activation, shared with the other products of this tensor (as in ggml_cuda_mul_mat_vec_q)
    const void * xq = ggml_cuda_convert_lookup(ctx, x, GGML_TYPE_Q8_1);
    if (xq == nullptr) {
        const ggml_tensor * key = x;
        while (key->view_src != nullptr && x->data == key->data) {
            key = key->view_src;
        }
        const int64_t s1 = x->nb[1] / sizeof(float), s2 = x->nb[2] / sizeof(float), s3 = x->nb[3] / sizeof(float);
        bool found = false;
        void * q = ctx.q8_1_cache_get(key, ctx.curr_stream_no, (size_t) T * MF_K / QK8_1 * sizeof(block_q8_1), MF_K, x->ne[1], x->ne[2], x->ne[3],
                s1, s2, s3, found);
        if (!found) {
            GGML_ASSERT(ctx.q8_1_src_range_ok(x, (const char *) x->data));
            quantize_row_q8_1_cuda(x->data, x->type, q, MF_K, s1, s2, s3, MF_K, x->ne[1], x->ne[2], x->ne[3], stream);
        }
        xq = q;
    }
    ggml_cuda_pool_alloc<uint8_t> y(ctx.pool(), mf_bytes(mf_halves(T)));
    const auto gate_up_h = [&](auto f, auto h) {
        moe_few_gate_up_kernel<decltype(f)::value, decltype(h)::value><<<dim3(MF_M / 32, MF_USED * T), 128, 0, stream>>>((const uint8_t *) gate->src[0]->data,
                (const uint8_t *) up->src[0]->data, (const uint8_t *) xq, (const int32_t *) ids->data, (const float *) match.weights->data, y.get(), T,
                (int) (ids->nb[1] / sizeof(int32_t)), MF_K / QK8_1 * (int) sizeof(block_q8_1));
    };
    const auto gate_up = [&](auto f) {
        mf_halves(T) == 1 ? gate_up_h(f, std::integral_constant<int, 1>{}) : gate_up_h(f, std::integral_constant<int, 2>{});
    };
    const auto down_t = [&](auto f, auto t) {
        moe_few_down_kernel<decltype(f)::value, decltype(t)::value><<<MF_K / 32, 128, 0, stream>>>((const uint8_t *) down->src[0]->data, y.get(),
                (float *) match.dst->data);
    };
    const auto down_f = [&](auto f) {
        switch (T) {
            case 2: down_t(f, std::integral_constant<int, 2>{}); break;
            case 3: down_t(f, std::integral_constant<int, 3>{}); break;
            case 4: down_t(f, std::integral_constant<int, 4>{}); break;
            case 5: down_t(f, std::integral_constant<int, 5>{}); break;
            case 6: down_t(f, std::integral_constant<int, 6>{}); break;
            case 7: down_t(f, std::integral_constant<int, 7>{}); break;
            case 8: down_t(f, std::integral_constant<int, 8>{}); break;
        }
    };
    moe_few_format(gate->src[0]->type) == 0 ? gate_up(std::integral_constant<int, 0>{}) : gate_up(std::integral_constant<int, 1>{});
    moe_few_format(down->src[0]->type) == 0 ? down_f(std::integral_constant<int, 0>{}) : down_f(std::integral_constant<int, 1>{});
    CUDA_CHECK(cudaGetLastError());
    return 4 + match.node_count - 1;
}
#else
int ggml_cuda_moe_few_try_fuse(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i) {
    GGML_UNUSED_VARS(ctx, cgraph, i);
    return 0;
}
#endif
