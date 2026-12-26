// Host side of fattn-rdna35-kernel.cuh for ggml-cuda (HIP build).  fattn.cu calls ggml_cuda_fa_rdna35() before its own kernels.
//
// Taken: prompt batches of 256- and 512-dim heads over a q8_0 cache, without a mask or with the mask given as positions.
// Not taken: ready-made (packed) masks, because they may hold finite values, and batches shorter than GGML_CUDA_FA_RDNA35_MIN_Q rows.
// Batches of 1 to 4 rows go to fattn-rdna35-decode.cuh.
//
// GGML_CUDA_FA_RDNA35=0         stock kernels
// GGML_CUDA_FA_RDNA35_MIN_Q=n   least number of query rows (default 17)
#include "common-context.cuh"
#include "common-launch.cuh"
#include "ggml-ext.h"
#include <cstring>
#if defined(GGML_USE_HIP)
#if defined(RDNA3) && !defined(RDNA4)
#define RDNA35_FA_DEVICE 1
#endif
#if defined(RDNA35_FA_DEVICE)
#include "fattn-rdna35-kernel.cuh"
#endif
#define RDNA35_FA_WG __attribute__((amdgpu_flat_work_group_size(256, 256)))

RDNA35_FA_WG __global__ void rdna35_fa_mask_kernel(const int * __restrict__ pos, const int * __restrict__ lo,
        const int * __restrict__ hi, unsigned * __restrict__ bits, unsigned * __restrict__ st, const int nq, const int nblk) {
#if defined(RDNA35_FA_DEVICE)
    rdna35_fa_mask(pos, lo, hi, bits, st, nq, nblk);
#endif
}
template <int D>
__attribute__((amdgpu_flat_work_group_size(D, D))) __global__ void rdna35_fa_kernel(const uint8_t * __restrict__ Q, const size_t qs,
        const size_t qh, const uint8_t * __restrict__ K, const size_t ks, const size_t kh, const uint8_t * __restrict__ V,
        const size_t vs, const size_t vh, const unsigned * __restrict__ bits, const unsigned * __restrict__ st,
        float * __restrict__ O, const int nq, const int nblk, const int nh, const int gqa, const float scale) {
#if defined(RDNA35_FA_DEVICE)
    rdna35_fa<D>(Q, qs, qh, K, ks, kh, V, vs, vh, bits, st, O, nq, nblk, nh, gqa, scale);
#endif
}

static bool rdna35_fa_applies(const int device, const ggml_tensor * dst) {
    static const bool on = [] {
        const char * e = getenv("GGML_CUDA_FA_RDNA35");
        return e == nullptr || atoi(e) != 0;
    }();
    static const int min_q = [] {
        const char * e = getenv("GGML_CUDA_FA_RDNA35_MIN_Q");
        const int x = e ? atoi(e) : 17;
        return x > 0 ? x : 17;
    }();
    if (!on || !GGML_CUDA_CC_IS_RDNA3(ggml_cuda_info().devices[device].cc)) {
        return false;
    }
    const ggml_tensor *Q = dst->src[0], *K = dst->src[1], *V = dst->src[2], *M = dst->src[3];
    if (!Q || !K || !V || M) {
        return false;
    }
    const ggml_tensor *P = dst->src[GGML_FA_EXT_SRC_KQ_DERIVED_CELL_POS], *L = dst->src[GGML_FA_EXT_SRC_KQ_DERIVED_TOK_LO],
                      *H = dst->src[GGML_FA_EXT_SRC_KQ_DERIVED_TOK_HI];
    for (int i = 4; i < GGML_MAX_SRC; i++) { // sinks, row lists, bias: not here
        if (dst->src[i] != nullptr && i != GGML_FA_EXT_SRC_KQ_DERIVED_CELL_POS && i != GGML_FA_EXT_SRC_KQ_DERIVED_TOK_LO &&
                i != GGML_FA_EXT_SRC_KQ_DERIVED_TOK_HI) {
            return false;
        }
    }
    const int64_t D = Q->ne[0], nq = Q->ne[1], nh = Q->ne[2], nkv = K->ne[1], nk = K->ne[2];
    if ((D != 256 && D != 512) || K->ne[0] != D || V->ne[0] != D || nq < min_q || nkv % 32 || nk <= 0 || nh % nk ||
            V->ne[1] != nkv || V->ne[2] != nk) {
        return false;
    }
    if (Q->ne[3] != 1 || K->ne[3] != 1 || V->ne[3] != 1 || (nh / nk) % 2) {
        return false; // two heads that share K and V per group
    }
    if (Q->type != GGML_TYPE_F32 || K->type != GGML_TYPE_Q8_0 || V->type != GGML_TYPE_Q8_0 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    if (Q->nb[0] != 4 || !ggml_is_contiguous(dst) || (Q->nb[1] | Q->nb[2] | (uintptr_t)Q->data | (uintptr_t)dst->data) & 15) {
        return false;
    }
    if (32 * K->nb[1] >= ((size_t)1 << 31) || 32 * V->nb[1] >= ((size_t)1 << 31) ||
            ((K->nb[1] | K->nb[2] | V->nb[1] | V->nb[2]) & 1)) {
        return false;
    }
    if (P && (!L || !H || P->type != GGML_TYPE_I32 || L->type != GGML_TYPE_I32 || H->type != GGML_TYPE_I32 || P->ne[0] != nkv ||
                     L->ne[0] != nq || H->ne[0] != nq)) {
        return false;
    }
    float bias = 0.0f, cap = 0.0f;
    memcpy(&bias, (const float *)dst->op_params + 1, sizeof(float));
    memcpy(&cap, (const float *)dst->op_params + 2, sizeof(float));
    return bias == 0.0f && cap == 0.0f;
}

static void rdna35_fa_launch(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor *Q = dst->src[0], *K = dst->src[1], *V = dst->src[2];
    const int D = (int)Q->ne[0], nq = (int)Q->ne[1], nh = (int)Q->ne[2], nblk = (int)(K->ne[1] / 32),
              gqa = (int)(Q->ne[2] / K->ne[2]);
    const int tiles = (nq + 63) / 64, words = (nblk + 31) / 32;
    float scale = 1.0f;
    memcpy(&scale, (const float *)dst->op_params + 0, sizeof(float));
    cudaStream_t stream = ctx.stream();
    ggml_cuda_pool_alloc<unsigned> bits(ctx.pool(), (size_t)tiles * 64 * nblk);
    ggml_cuda_pool_alloc<unsigned> st(ctx.pool(), (size_t)tiles * words * 2);
    const ggml_tensor * P = dst->src[GGML_FA_EXT_SRC_KQ_DERIVED_CELL_POS];
    rdna35_fa_mask_kernel<<<dim3(words, tiles), 256, 0, stream>>>(P ? (const int *)P->data : nullptr,
            P ? (const int *)dst->src[GGML_FA_EXT_SRC_KQ_DERIVED_TOK_LO]->data : nullptr,
            P ? (const int *)dst->src[GGML_FA_EXT_SRC_KQ_DERIVED_TOK_HI]->data : nullptr, bits.ptr, st.ptr, nq, nblk);
    CUDA_CHECK(cudaGetLastError());
    const uint8_t *q = (const uint8_t *)Q->data, *k = (const uint8_t *)K->data, *v = (const uint8_t *)V->data;
    if (D == 256) {
        rdna35_fa_kernel<256><<<tiles * (nh / 2), 256, 0, stream>>>(q, Q->nb[1], Q->nb[2], k, K->nb[1], K->nb[2], v, V->nb[1],
                V->nb[2], bits.ptr, st.ptr, (float *)dst->data, nq, nblk, nh, gqa, scale);
    } else {
        rdna35_fa_kernel<512><<<tiles * (nh / 2), 512, 0, stream>>>(q, Q->nb[1], Q->nb[2], k, K->nb[1], K->nb[2], v, V->nb[1],
                V->nb[2], bits.ptr, st.ptr, (float *)dst->data, nq, nblk, nh, gqa, scale);
    }
    CUDA_CHECK(cudaGetLastError());
}

#include "fattn-rdna35-decode.cuh"
#endif

bool ggml_cuda_fa_rdna35(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
#if defined(GGML_USE_HIP)
    if (rdna35_fa_applies(ggml_cuda_get_device(), dst)) {
        rdna35_fa_launch(ctx, dst);
        return true;
    }
    if (rdna35_fa_decode_applies(ggml_cuda_get_device(), dst)) {
        rdna35_fa_decode_launch(ctx, dst);
        return true;
    }
#endif
    return false;
}
