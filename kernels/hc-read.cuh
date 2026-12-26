// Host side of hc-read-kernel.cuh for ggml-cuda (HIP build).  Included by mmb.cu after moe-pair.cuh.
//
// One hyper-connection step of Qwen4 in a prompt batch, from the update of the 4 streams to the input of the next block:
//   REPEAT, MUL, ADD, RMS_NORM, MUL (gamma), MUL_MAT (down + inject), SCALE, SILU, MUL_MAT (up), DSV4_HC_PRE
// The normalized streams live in a scratch buffer as fp16 and never reach the graph's memory.
//
// GGML_CUDA_HC_READ=n         smallest batch in tokens, default 128; 0: off
// GGML_CUDA_HC_READ_DEBUG=1   print what was taken and why a step was not
#include "hyperconn.cuh"

#if defined(GGML_USE_HIP)
#include "hc-read-kernel.cuh"

static int hc_read_no(const char * why, const int64_t T) {
    static const bool dbg = getenv("GGML_CUDA_HC_READ_DEBUG") != nullptr;
    static int n = 0;
    if (dbg && n++ < 100) {
        fprintf(stderr, "HC_READ T=%lld %s\n", (long long)T, why);
    }
    return 0;
}
#endif

// m, g: the ADD and the MUL by gamma of the combine + norm window that starts at node i.  Returns the number of nodes to skip.
int ggml_cuda_hc_read_try_fuse(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, const int i, const int m, const int g,
        const ggml_cuda_hc_combine_norm_args & a) {
#if defined(GGML_USE_HIP)
    static const int min_t = [] {
        const char * e = getenv("GGML_CUDA_HC_READ");
        return e == nullptr ? 128 : atoi(e);
    }();
    const ggml_tensor * add = a.out_res, * xn = a.out_xn;
    const int64_t E = add->ne[0], T = add->ne[2];
    if (min_t <= 0 || T < min_t) return 0;
    if (ctx.capturing || !GGML_CUDA_CC_IS_RDNA3(ggml_cuda_info().devices[ctx.device].cc)) return hc_read_no("device", T);
    if (E != 2048 || add->ne[1] != HC_N || T > 65535 || a.block_out_hc || a.s1 != 1.0f || a.b1 != 0.0f) return hc_read_no("shape", T);
    const auto root = [](const ggml_tensor * t) {
        while (t != nullptr && t->view_src != nullptr) t = t->view_src;
        return t;
    };
    int dn = -1, sc = -1, ct = -1, si = -1, up = -1, pre = -1;
    const int limit = std::min(cgraph->n_nodes, i + 30);
    for (int k = g + 1; k < limit && pre < 0; ++k) {
        const ggml_tensor * t = cgraph->nodes[k];
        if (ggml_is_empty(t)) return hc_read_no("empty node", T);
        if (ggml_cuda_is_view_or_noop(t)) continue;
        if (dn < 0) {
            if (t->op != GGML_OP_MUL_MAT || root(t->src[1]) != xn) return hc_read_no("no down product", T);
            dn = k;
        } else if (sc < 0) {
            if (t->op != GGML_OP_SCALE || t->src[0] != cgraph->nodes[dn] || t->view_src || ggml_get_op_params_f32(t, 1) != 0.0f) return hc_read_no("no scale", T);
            sc = k;
        } else if (ct < 0 && t->op == GGML_OP_CONT) {
            ct = k;
        } else if (si < 0) {
            if (t->op != GGML_OP_UNARY || ggml_get_unary_op(t) != GGML_UNARY_OP_SILU || root(t->src[0]) != cgraph->nodes[sc]) return hc_read_no("no silu", T);
            si = k;
        } else if (up < 0) {
            if (t->op != GGML_OP_MUL_MAT || t->src[1] != cgraph->nodes[si]) return hc_read_no("no up product", T);
            up = k;
        } else {
            if (t->op != GGML_OP_DSV4_HC_PRE || ggml_get_op_params_i32(t, 1) == 0 || root(t->src[0]) != xn || root(t->src[1]) != cgraph->nodes[up]) {
                return hc_read_no("no mix", T);
            }
            pre = k;
        }
    }
    if (pre < 0) return hc_read_no("window", T);
    const ggml_tensor * low = cgraph->nodes[sc], * wd = cgraph->nodes[dn]->src[0], * wu = cgraph->nodes[up]->src[0];
    const ggml_tensor * out = cgraph->nodes[pre], * lv = cgraph->nodes[si]->src[0];
    const auto weight = [](const ggml_tensor * w, const int64_t k, const int64_t n) {
        return w->type == GGML_TYPE_Q8_0 && w->ne[0] == k && w->ne[1] == n && w->ne[2] == 1 && w->ne[3] == 1 && ggml_is_contiguous(w);
    };
    if (!weight(wd, E * HC_N, HC_LO + HC_N) || !weight(wu, HC_LO, E * HC_N)) return hc_read_no("weights", T);
    if (low->type != GGML_TYPE_F32 || !ggml_is_contiguous(low) || low->ne[0] != HC_LO + HC_N || ggml_nrows(low) != T || root(cgraph->nodes[dn]->src[1]) != xn ||
            lv->view_offs != 0 || lv->ne[0] != HC_LO || ggml_nrows(lv) != T || lv->nb[1] != low->nb[1]) return hc_read_no("low", T);
    if (out->type != GGML_TYPE_F32 || !ggml_is_contiguous(out) || out->ne[0] != E || ggml_nrows(out) != T) return hc_read_no("mix", T);
    // the 4 injection weights are the only part of `low` that anything else may read
    const auto is_inject = [&](const ggml_tensor * v) {
        return v->view_src == low && v->view_offs == HC_LO * sizeof(float) && v->ne[0] == HC_N && ggml_nrows(v) == T && v->nb[1] == low->nb[1];
    };
    if (ggml_node_get_use_count(cgraph, sc) != 2 || (low->flags & GGML_TENSOR_FLAG_OUTPUT)) return hc_read_no("low is read elsewhere", T);
    float * inject = nullptr;
    int stride = HC_N;
    if (ct >= 0) {
        const ggml_tensor * c = cgraph->nodes[ct];
        if (!is_inject(c->src[0]) || c->type != GGML_TYPE_F32 || !ggml_is_contiguous(c)) return hc_read_no("inject", T);
        inject = (float *)c->data;
    } else {
        const ggml_tensor * v = nullptr;
        for (int k = g + 1; k < cgraph->n_nodes && v == nullptr; ++k) {
            const ggml_tensor * t = cgraph->nodes[k];
            if (t != lv && (t->view_src == low || t->src[0] == low)) v = t;
        }
        if (v == nullptr || !is_inject(v)) return hc_read_no("inject view", T);
        inject = (float *)low->data + HC_LO;
        stride = HC_LO + HC_N;
    }
    int idx[32], n = 0;
    enum ggml_op ops[32];
    for (int k = i; k <= pre; ++k, ++n) {
        idx[n] = k;
        ops[n] = cgraph->nodes[k]->op;
    }
    const int outs[] = { m, pre, ct >= 0 ? ct : sc };
    if (!ggml_can_fuse_subgraph_ext(cgraph, idx, n, ops, outs, 3)) return hc_read_no("subgraph", T);
    const auto overlap = [](const ggml_tensor * p, const ggml_tensor * q) {
        const uintptr_t p0 = (uintptr_t)p->data, p1 = p0 + ggml_nbytes(p), q0 = (uintptr_t)q->data, q1 = q0 + ggml_nbytes(q);
        return p0 < q1 && q0 < p1;
    };
    // only the first kernel reads graph memory, a token at a time and before it writes
    if (overlap(add, a.inject) || overlap(add, a.gamma) || overlap(add, a.block_out) ||
            (overlap(add, a.residual) && add->data != a.residual->data)) return hc_read_no("aliasing", T);
    for (const ggml_tensor * t : { add, xn, a.residual, a.block_out, low, out }) {
        if (ggml_cuda_mmb_is_bf16_only(t)) return hc_read_no("bf16 tensor", T);
    }
    for (const ggml_tensor * t : { add, xn, low, out }) {
        mmb_fp8_invalidate_tensor(ctx, t);
    }
    cudaStream_t stream = ctx.stream();
    // a bf16 copy of the result for the products that take one, as ggml_cuda_hc_gate_mix leaves it; reserved ahead of the scratch buffers
    uint16_t * out16 = ggml_cuda_mmb_wants_bf16_copy(out) ? ggml_cuda_mmb_slot_reserve(ctx, 3, out, (size_t)T * E) : nullptr;
    if (out16 == nullptr && ggml_cuda_bf16_producer_mode() != 0 && ggml_cuda_bf16_src1_cache_on() && out->view_src == nullptr) {
        out16 = (uint16_t *)ctx.bf16_src1_cache_put(out, T * E);
    }
    ggml_cuda_pool_alloc<uint8_t> x(ctx.pool(), (size_t)T * hc_xn_pitch((int)E));
    ggml_cuda_pool_alloc<uint8_t> lo(ctx.pool(), (size_t)T * hc_lo_pitch());
    constexpr int nt = 32 * HC_W, TB = 8; // TB: groups of 64 tokens that share a pass over the weights
    const int nb = (int)(T + 63) / 64;
    hc_cn_kernel<16><<<(int)T, 32 * HC_N, 0, stream>>>((const float *)a.inject->data, (const float *)a.residual->data, (const float *)a.block_out->data,
            (const float *)a.gamma->data, (float *)add->data, x.get(), a.s2, a.b2, a.eps);
    hc_down_kernel<<<nb, nt, 0, stream>>>((const uint8_t *)wd->data, x.get(), lo.get(), inject, stride, (int)E, (int)T, ggml_get_op_params_f32(low, 0));
    hc_gate_kernel<<<(nb + TB - 1) / TB * TB * ((int)E / (16 * HC_W)), nt, 0, stream>>>((const uint8_t *)wu->data, lo.get(), x.get(), (float *)out->data, out16,
            (int)E, (int)T, ggml_get_op_params_f32(out, 0), TB);
    CUDA_CHECK(cudaGetLastError());
    hc_read_no(ct >= 0 ? "taken" : "taken, inject in place", T);
    return pre - i;
#else
    GGML_UNUSED(ctx); GGML_UNUSED(cgraph); GGML_UNUSED(i); GGML_UNUSED(m); GGML_UNUSED(g); GGML_UNUSED(a);
    return 0;
#endif
}
