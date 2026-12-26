// Block scores of Qwen4's sparse attention for up to 8 new tokens (HIP build).  Included by indexer-score.cu.
//
// The same scores as indexer_score_derived_kernel, for a contiguous pool with 4 query heads.  That kernel spends 10 shuffles of a
// whole wave on every dot product.  Here the partial sums of all dots of a row go through the xor tree together: at each level a
// lane keeps one half of the values and gets the other lane's share of them, so NV values take NV - 1 shuffles in all.  Every sum
// has the same operands in the same tree, and floating-point addition commutes, so the scores are bit-identical.  A wave keeps its
// part of the queries in registers for 8 rows.
//
// GGML_CUDA_QSA_SCORE_BUTTERFLY=0    off: indexer_score_derived_kernel

// One level per instantiation: a loop over the levels would leave the inner trip count unknown when the arrays are split into
// registers, and the values would live in scratch memory.
template <int OFF, int HALF>
static __device__ __forceinline__ void indexer_score_halve(float * v, const int lane) {
    const bool up = (lane & OFF) != 0;
#pragma unroll
    for (int j = 0; j < HALF; ++j) {
        const float keep = up ? v[j + HALF] : v[j], give = up ? v[j] : v[j + HALF];
        v[j] = keep + ggml_cuda_shfl_xor(give, OFF, IDX_SCORE_WARP);
    }
    if constexpr (HALF > 1) {
        indexer_score_halve<OFF / 2, HALF / 2>(v, lane);
    }
}
template <int NT>   // tokens: 1, 2 or 4
static __global__ __launch_bounds__(256) void indexer_score_butterfly_kernel(
        const float * __restrict__ Q, const float * __restrict__ B, float * __restrict__ dst, const float * __restrict__ P,
        const int * __restrict__ LIM, const int n_blocks, const int t0, const int n_tps) {
    constexpr int H = 4, D = NT * H, NV = 2 * D, ROWS = 8;
    constexpr int LG = NT == 1 ? 3 : NT == 2 ? 4 : 5, U = 1 << (5 - LG);   // value i ends up in lane i * U
    const int lane = threadIdx.x & 31;
    const int b0   = (blockIdx.x * 8 + (threadIdx.x >> 5)) * ROWS;
    const int lim  = min(LIM[1], n_blocks);
    if (b0 >= lim) {
        return;
    }
    float2 q[D][2], x[ROWS][2];
#pragma unroll
    for (int d = 0; d < D; ++d) {
        const float2 * p = reinterpret_cast<const float2 *>(Q + (size_t) (min(t0 + d / H, n_tps - 1) * H + d % H) * 128) + lane;
        q[d][0] = p[0];
        q[d][1] = p[32];
    }
#pragma unroll
    for (int i = 0; i < ROWS; ++i) {
        const float2 * p = reinterpret_cast<const float2 *>(P + (size_t) min(b0 + i, lim - 1) * 128) + lane;
        x[i][0] = p[0];
        x[i][1] = p[32];
    }
#pragma unroll
    for (int i = 0; i < ROWS; ++i) {
        float v[NV];
#pragma unroll
        for (int d = 0; d < D; ++d)
#pragma unroll
            for (int g = 0; g < 2; ++g) {
                float a = 0.0f;
                a += x[i][g].x * q[d][g].x;
                a += x[i][g].y * q[d][g].y;
                v[2 * d + g] = a;
            }
        indexer_score_halve<16, NV / 2>(v, lane);
#pragma unroll
        for (int off = U >> 1; off > 0; off >>= 1) {
            v[0] += ggml_cuda_shfl_xor(v[0], off, IDX_SCORE_WARP);
        }
        const float rv = fmaxf(v[0] + ggml_cuda_shfl_xor(v[0], U, IDX_SCORE_WARP), 0.0f);
        float acc = rv;
#pragma unroll
        for (int h = 1; h < H; ++h) {
            acc += __shfl_down(rv, 2 * h * U);
        }
        const int t = t0 + lane / (2 * H * U);
        if (lane % (2 * H * U) == 0 && t < n_tps && b0 + i < lim) {
            const size_t o = (size_t) b0 + i + (size_t) n_blocks * t;
            if (B != nullptr) {
                acc += B[o];
            }
            dst[o] = acc;
        }
    }
}

static bool indexer_score_butterfly_run(const ggml_tensor * Q, const ggml_tensor * B, const ggml_tensor * P, const ggml_tensor * LIM,
        ggml_tensor * dst, const int n_blocks, const int n_stream, const int n_tps, const int n_idx_h, cudaStream_t stream) {
    static const bool on = [] { const char * e = getenv("GGML_CUDA_QSA_SCORE_BUTTERFLY"); return e == nullptr || atoi(e) != 0; }();
    if (!on || n_stream != 1 || n_idx_h != 4 || n_tps > 8 || P->ne[0] != 128 || P->nb[0] != sizeof(float) || P->nb[1] != 128 * sizeof(float) ||
            (uintptr_t) P->data % 8 != 0 || (uintptr_t) Q->data % 8 != 0) {
        return false;
    }
    const ggml_cuda_kernel_launch_params params = {dim3((n_blocks + 63) / 64), dim3(256), 0, stream};
    for (int t0 = 0; t0 < n_tps; t0 += 4) {
        const auto run = [&](auto kernel) {
            ggml_cuda_kernel_launch(kernel, params, (const float *) Q->data, B != nullptr ? (const float *) B->data : nullptr,
                (float *) dst->data, (const float *) P->data, (const int *) LIM->data, n_blocks, t0, n_tps);
        };
        switch (n_tps - t0) {
            case 1:  run(indexer_score_butterfly_kernel<1>); break;
            case 2:  run(indexer_score_butterfly_kernel<2>); break;
            default: run(indexer_score_butterfly_kernel<4>); break;
        }
    }
    return true;
}
