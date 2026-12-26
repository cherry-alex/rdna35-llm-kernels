// The causal conv in front of Qwen4's per-layer embeddings, for prompt batches (HIP build).  Included by ple-conv.cu.
//
// The input is the concat tensor, whose rows run along the tokens.  Here a lane takes one channel and TT of its tokens at once.
// ple_conv_kernel walks 256 rows a float at a time, and the cache lines of those rows are evicted before they are used up.
// The arithmetic and its order are the same, so the result is bit-identical.
//
// GGML_CUDA_PLE_CONV_TILE=0    off: ple_conv_kernel
#include <type_traits>

typedef float ple_f4_a4 __attribute__((ext_vector_type(4), aligned(4)));
template <int K, int DIL, int TT, typename W>
static __global__ void __launch_bounds__(32) ple_conv_tile_kernel(const W * __restrict__ w, float * __restrict__ y, const int C, const int T,
        const float * __restrict__ cc, const int cc_rs) {
    constexpr int H = (K - 1) * DIL, N = H + TT;
    const int c = blockIdx.x * 32 + threadIdx.x, t0 = blockIdx.y * TT;
    if (c >= C) return;
    const float * p = cc + (size_t) c * cc_rs + t0;
    float wr[K], v[N];
#pragma unroll
    for (int k = 0; k < K; ++k) wr[k] = ggml_cuda_cast<float>(w[c * K + k]);
    if (t0 + TT <= T) {
#pragma unroll
        for (int k = 0; k < N / 4; ++k) {
            const ple_f4_a4 q = *reinterpret_cast<const ple_f4_a4 *>(p + 4 * k);
            v[4 * k] = q.x; v[4 * k + 1] = q.y; v[4 * k + 2] = q.z; v[4 * k + 3] = q.w;
        }
#pragma unroll
        for (int k = N / 4 * 4; k < N; ++k) v[k] = p[k];
    } else {
#pragma unroll
        for (int k = 0; k < N; ++k) v[k] = t0 + k < H + T ? p[k] : 0.0f;
    }
#pragma unroll
    for (int j = 0; j < TT; ++j) {
        if (t0 + j < T) {
            float s = ple_mul_rn(v[j], wr[0]);
#pragma unroll
            for (int k = 1; k < K; ++k) s = ple_add_rn(s, ple_mul_rn(v[j + k * DIL], wr[k]));
            y[(size_t) (t0 + j) * C + c] = ggml_cuda_op_silu_single(s);
        }
    }
}

static bool ple_conv_tile_run(ggml_backend_cuda_context & ctx, const ggml_cuda_ple_conv_match & m) {
    static const bool on = [] { const char * e = getenv("GGML_CUDA_PLE_CONV_TILE"); return e == nullptr || atoi(e) != 0; }();
    constexpr int TW = 64;   // tokens per lane
    if (!on || m.T < TW) {
        return false;
    }
    const dim3 grid((unsigned) ((m.C + 31) / 32), (unsigned) ((m.T + TW - 1) / TW));
    const auto run = [&](auto * w) {
        using W = std::remove_cv_t<std::remove_pointer_t<decltype(w)>>;
        ple_conv_tile_kernel<4, 3, TW, W><<<grid, 32, 0, ctx.stream()>>>(w, (float *) m.out->data, (int) m.C, (int) m.T,
            (const float *) m.concat->data, (int) (m.concat->nb[1] / sizeof(float)));
    };
    if (m.w->type == GGML_TYPE_F32) {
        run((const float *) m.w->data);
    } else if (m.w->type == GGML_TYPE_BF16) {
        run((const nv_bfloat16 *) m.w->data);
    } else {
        run((const half *) m.w->data);
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}
