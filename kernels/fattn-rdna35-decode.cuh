// Host side of fattn-rdna35-decode-kernel.cuh: attention for 1 to 4 new tokens (answers and draft checks) over a q8_0 cache.
// Included by fattn-rdna35.cu.
//
// Taken: 256-dim heads, two query heads per KV head, an ordinary fp16 mask or none, up to 32768 cells.
//
// GGML_CUDA_FA_RDNA35_DECODE=0   stock kernels
#include "fattn.cuh"
#if defined(RDNA35_FA_DEVICE)
#include "fattn-rdna35-decode-kernel.cuh"
#endif

template <int R>
RDNA35_FA_WG __global__ void rdna35_fa_decode_kernel(const uint8_t * __restrict__ Q, const size_t qs, const size_t qh,
        const uint8_t * __restrict__ K, const size_t ks, const size_t kh, const uint8_t * __restrict__ V, const size_t vs,
        const size_t vh, const uint8_t * __restrict__ mask, const size_t ms, float * __restrict__ O, float * __restrict__ rotated,
        uint8_t * __restrict__ q8_1, const int nq, const int nh, const int nblk, const float scale) {
#if defined(RDNA35_FA_DEVICE)
    rdna35_fa_decode<R>(Q, qs, qh, K, ks, kh, V, vs, vh, mask, ms, O, rotated, q8_1, nq, nh, nblk, scale);
#endif
}

static bool rdna35_fa_decode_applies(const int device, const ggml_tensor * dst) {
    static const bool on = [] {
        const char * e = getenv("GGML_CUDA_FA_RDNA35_DECODE");
        return e == nullptr || atoi(e) != 0;
    }();
    if (!on || !GGML_CUDA_CC_IS_RDNA3(ggml_cuda_info().devices[device].cc)) {
        return false;
    }
    const ggml_tensor *Q = dst->src[0], *K = dst->src[1], *V = dst->src[2], *M = dst->src[3];
    if (!Q || !K || !V) {
        return false;
    }
    for (int i = 4; i < GGML_MAX_SRC; i++) { // sinks, row lists, bias, positions instead of a mask: not here
        if (dst->src[i] != nullptr) {
            return false;
        }
    }
    const int64_t nq = Q->ne[1], nh = Q->ne[2], nkv = K->ne[1];
    if (Q->ne[0] != 256 || K->ne[0] != 256 || V->ne[0] != 256 || nq < 1 || nq > 4 || nkv <= 0 || nkv % 32 || nkv > 32768 ||
            K->ne[2] * 2 != nh || V->ne[1] != nkv || V->ne[2] != K->ne[2] || Q->ne[3] != 1 || K->ne[3] != 1 || V->ne[3] != 1) {
        return false;
    }
    if (Q->type != GGML_TYPE_F32 || K->type != GGML_TYPE_Q8_0 || V->type != GGML_TYPE_Q8_0 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    if (Q->nb[0] != 4 || !ggml_is_contiguous(dst) || ((K->nb[1] | K->nb[2] | V->nb[1] | V->nb[2]) & 1)) {
        return false;
    }
    if (M && (M->type != GGML_TYPE_F16 || M->nb[0] != 2 || M->ne[0] != nkv || M->ne[1] < nq || M->ne[2] != 1 || M->ne[3] != 1)) {
        return false;
    }
    float bias = 0.0f, cap = 0.0f;
    memcpy(&bias, (const float *)dst->op_params + 1, sizeof(float));
    memcpy(&cap, (const float *)dst->op_params + 2, sizeof(float));
    return bias == 0.0f && cap == 0.0f;
}

// The kernel writes the rotated output of a pair of heads after it has read their queries, so it may take the queries' own place
// (the graph allocator reuses it).  Any other overlap with the inputs is left to the stock kernels.
static bool rdna35_fa_decode_can_rotate(const ggml_tensor * rotated, const ggml_tensor * Q, const ggml_tensor * M) {
    const char *r = (const char *)rotated->data, *q = (const char *)Q->data, *m = M ? (const char *)M->data : nullptr;
    const size_t nr = ggml_nbytes(rotated), nq = ggml_nbytes(Q), nm = M ? ggml_nbytes(M) : 0;
    const bool in_place = r == q && Q->nb[2] == 256 * sizeof(float);
    return (in_place || r + nr <= q || q + nq <= r) && (!m || r + nr <= m || m + nm <= r);
}

static void rdna35_fa_decode_launch(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor *Q = dst->src[0], *K = dst->src[1], *V = dst->src[2], *M = dst->src[3];
    const int nq = (int)Q->ne[1], nh = (int)Q->ne[2], nblk = (int)(K->ne[1] / 32);
    float scale = 1.0f;
    memcpy(&scale, (const float *)dst->op_params + 0, sizeof(float));
    // Like the stock combine kernel: leave the Q8_1 copy that the output projection needs, after the output rotation when the
    // fusion dispatcher offered one (ggml_cuda_fa_had_try_fuse checked the pattern).
    static_assert(sizeof(block_q8_1) == 36, "unexpected block_q8_1");
    static const bool combine_q8 = [] {
        const char * e = getenv("GGML_CUDA_FA_COMBINE_Q8");
        return e == nullptr || atoi(e) != 0;
    }();
    uint8_t * q8_1 = nullptr;
    float * rotated = nullptr;
    const ggml_tensor *had = ggml_cuda_fa_had.had, *rs = ggml_cuda_fa_had.reshape;
    if (had != nullptr && nq == 1 && had->src[1]->data == dst->data && ggml_nelements(had) == ggml_nelements(dst) &&
            rdna35_fa_decode_can_rotate(had, Q, M)) {
        const size_t ts = ggml_type_size(rs->type);
        const int64_t n = GGML_PAD(rs->ne[0], MATRIX_ROW_PADDING);
        bool found = false;
        void * p = ctx.q8_1_cache_get(had, ctx.curr_stream_no, rs->ne[3] * rs->ne[2] * rs->ne[1] * n * sizeof(block_q8_1) / QK8_1,
                rs->ne[0], rs->ne[1], rs->ne[2], rs->ne[3], rs->nb[1] / ts, rs->nb[2] / ts, rs->nb[3] / ts, found);
        if (!found) {
            q8_1 = (uint8_t *)p;
            rotated = (float *)had->data;
            ggml_cuda_fa_had.done = true;
        }
    }
    const int64_t ne10 = dst->ne[0] * dst->ne[1], rows = dst->ne[2] * dst->ne[3];
    if (rotated == nullptr && combine_q8 && ne10 % MATRIX_ROW_PADDING == 0) {
        bool found = false;
        void * p = ctx.q8_1_cache_get(dst, ctx.curr_stream_no, rows * ne10 / QK8_1 * sizeof(block_q8_1), ne10, dst->ne[2],
                dst->ne[3], 1, ne10, ne10 * dst->ne[2], rows * ne10, found);
        q8_1 = found ? nullptr : (uint8_t *)p;
    }
    const uint8_t *q = (const uint8_t *)Q->data, *k = (const uint8_t *)K->data, *v = (const uint8_t *)V->data,
                  *m = M ? (const uint8_t *)M->data : nullptr;
    cudaStream_t stream = ctx.stream();
    if (nq == 1) {
        rdna35_fa_decode_kernel<1><<<dim3(nh / 2, 1), 256, 0, stream>>>(q, Q->nb[1], Q->nb[2], k, K->nb[1], K->nb[2], v, V->nb[1],
                V->nb[2], m, M ? M->nb[1] : 0, (float *)dst->data, rotated, q8_1, nq, nh, nblk, scale);
    } else {
        rdna35_fa_decode_kernel<2><<<dim3(nh / 2, (nq + 1) / 2), 256, 0, stream>>>(q, Q->nb[1], Q->nb[2], k, K->nb[1], K->nb[2], v,
                V->nb[1], V->nb[2], m, M ? M->nb[1] : 0, (float *)dst->data, rotated, q8_1, nq, nh, nblk, scale);
    }
    CUDA_CHECK(cudaGetLastError());
}
