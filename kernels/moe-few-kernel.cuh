// Routed experts of a MoE layer for 2 to 8 tokens (the verify step of speculative decoding) on gfx11, wave32: gate, up, SwiGLU, down
// and the weighted sum in two launches.  Device code only.
//
// Neighbouring tokens pick many of the same experts (measured on Qwen4 35B: 16 different ones among 4 x 8), and a kernel with one wave
// per token reads the weights of a shared expert once per token.  Here
//   * every distinct expert is read and decoded once and multiplied by all the tokens that picked it;
//   * the first launch keeps gate and up in LDS and writes only the Q8_1 rows of silu(gate) * up;
//   * a wave of the second launch owns 8 output rows and walks all experts: the routing weight goes into the running sum, so there is
//     one reduction per output value instead of one per expert, and no pass for the weighted sum.
// A wave holds the picks of four tokens in one register: up to 4 tokens take one (H = 1), 5 to 8 take two (H = 2).
// The first launch also copies the ids and the routing weights: the output may reuse the memory of those tensors.
constexpr int MF_K = 2048, MF_M = 512, MF_USED = 8, MF_TOKENS = 8;   // model width, hidden width, experts per token, tokens
constexpr int MF_YROW = MF_M / 32 * 36;                              // bytes of a Q8_1 row
constexpr int mf_halves(const int T) { return T > 4 ? 2 : 1; }
constexpr int mf_bytes(const int H) { return 32 * H * (MF_YROW + 8); } // Q8_1 rows, ids, routing weights of 32 H picks
constexpr int mf_block(const int F) { return F == 0 ? 110 : 98; }    // bytes of 256 weights: IQ3_S, IQ3_XXS
constexpr int mf_grid(const int F) { return F == 0 ? 512 : 256; }

typedef unsigned long long mf_u64 __attribute__((aligned(1)));
typedef uint32_t mf_u32 __attribute__((aligned(1)));
struct mf_raw { unsigned long long q; uint32_t s, h; };   // 32 weights as stored
struct mf_dec { uint32_t w[8]; float d; };                // the same as int8 with one scale

__device__ __forceinline__ float mf_half(const uint32_t h) { return (float) __builtin_bit_cast(_Float16, (uint16_t) h); }
template <int F>
__device__ __forceinline__ void mf_load(const uint8_t * b, const int l, mf_raw & r) {   // b: block of 256 weights, l: its part of 32
    r.q = *(const mf_u64 *) (b + 2 + l * 8);
    r.h = (uint32_t) *(const uint16_t *) b;
    if constexpr (F == 0) {
        r.s = *(const mf_u32 *) (b + 74 + l * 4);
        r.h |= ((uint32_t) b[66 + l] << 16) | ((uint32_t) b[106 + (l >> 1)] << 24);
    } else {
        r.s = *(const mf_u32 *) (b + 66 + l * 4);
    }
}
template <int F>
__device__ __forceinline__ void mf_decode(const mf_raw & r, const int l, const uint32_t * grid, mf_dec & o) {
    const uint32_t q[2] = { (uint32_t) r.q, (uint32_t) (r.q >> 32) };
    uint32_t s = r.s;
    if constexpr (F == 1) {   // 7 sign bits per 8 weights, the number of minus signs is even
        s = (s & 0x7Fu) | ((s << 1) & 0x7F00u) | ((s << 2) & 0x7F0000u) | ((s << 3) & 0x7F000000u);
        uint32_t y = s ^ (s >> 4); y ^= y >> 2; y ^= y >> 1;
        s |= (y & 0x01010101u) << 7;
    }
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        uint32_t i = (q[k >> 2] >> (8 * (k & 3))) & 255u;
        if constexpr (F == 0) i |= ((r.h >> (16 + k)) & 1u) << 8;
        const uint32_t n = s >> (4 * k), m = (n & 1u) | ((n & 2u) << 7) | ((n & 4u) << 14) | ((n & 8u) << 21);
        if constexpr (F == 0) o.w[k] = grid[i] ^ (m * 0xFEu);           // grid bytes are odd: -g == g ^ 0xFE
        else                  o.w[k] = (grid[i] ^ (m * 0xFFu)) + m;     // never 0: no carry into the next byte
    }
    if constexpr (F == 0) o.d = (float) (int) (1 + 2 * ((r.h >> (24 + (l & 1) * 4)) & 15u)) * mf_half(r.h);
    else                  o.d = (float) (int) (1 + 2 * (r.s >> 28)) * 0.25f * mf_half(r.h);
}
__device__ __forceinline__ int mf_dot(const uint32_t * w, const uint32_t * x) {
    int s = 0;
#pragma unroll
    for (int k = 0; k < 8; ++k) s = __builtin_amdgcn_sudot4(true, w[k], true, x[k], s, false);
    return s;
}
template <int F>
__device__ __forceinline__ void mf_table(uint32_t * grid) {
    for (int i = threadIdx.x; i < mf_grid(F); i += blockDim.x) grid[i] = F == 0 ? iq3s_grid[i] : iq3xxs_grid[i & 255];
}

// the lowest pick in a mask of 32 H
template <int H>
__device__ __forceinline__ int mf_first(const uint32_t * m) {
    if constexpr (H == 2) {
        if (m[0] == 0) return 32 + __builtin_ctz(m[1]);
    }
    return __builtin_ctz(m[0]);
}
template <int H>
__device__ __forceinline__ int mf_pick(const int * v, const int slot) {   // the value of one pick, for the whole wave
    if constexpr (H == 2) {
        if (slot >= 32) return __builtin_amdgcn_readlane(v[1], slot & 31);
    }
    return __builtin_amdgcn_readlane(v[0], slot);
}

// grid: (M / 32, 8 T) groups of 4 waves.  A group owns 32 rows of the expert in slot blockIdx.y, if no earlier slot has the same one.
template <int F, int H>
__launch_bounds__(128, 1) __global__ void moe_few_gate_up_kernel(
        const uint8_t * __restrict__ gw, const uint8_t * __restrict__ uw, const uint8_t * __restrict__ xq, const int32_t * __restrict__ ids,
        const float * __restrict__ wt, uint8_t * __restrict__ y, const int T, const int ids_stride, const int x_stride) {
    __shared__ uint32_t grid[512];
    __shared__ float    hid[4 * H][32];
    constexpr int W = 4, R = 32 / W, B = mf_block(F);
    const int t = threadIdx.x, lane = t & 31, wave = t >> 5, g = lane >> 3, l = lane & 7, me = blockIdx.y;
    int idv[H];
#pragma unroll
    for (int h = 0; h < H; ++h) {
        const int s = 32 * h + lane;
        idv[h] = s < T * MF_USED ? ids[(s >> 3) * ids_stride + (s & 7)] : -1;
        if (blockIdx.x == 0 && me == 0 && wave == 0) {
            ((int32_t *) (y + 32 * H * MF_YROW))[s] = idv[h];
            ((float *) (y + 32 * H * MF_YROW))[32 * H + s] = s < T * MF_USED ? wt[s] : 0.0f;
        }
    }
    const int id = mf_pick<H>(idv, me);
    uint32_t users[H];   // the picks of this expert
#pragma unroll
    for (int h = 0; h < H; ++h) users[h] = __builtin_amdgcn_ballot_w32(idv[h] == id);
    if (id < 0 || mf_first<H>(users) != me) {
        return;
    }
    mf_table<F>(grid);
    __syncthreads();
    const size_t first = ((size_t) id * MF_M + blockIdx.x * 32 + wave * R) * (MF_K / 256 * B) + g * B;
    const uint8_t * p[2] = { gw + first, uw + first };
    for (int r = 0; r < R; ++r) {
        mf_raw raw[2][2]; mf_dec w[2][2];
#pragma unroll
        for (int a = 0; a < 2; ++a)
#pragma unroll
            for (int b = 0; b < 2; ++b) mf_load<F>(p[a] + (r * 8 + 4 * b) * B, l, raw[a][b]);
#pragma unroll
        for (int a = 0; a < 2; ++a)
#pragma unroll
            for (int b = 0; b < 2; ++b) mf_decode<F>(raw[a][b], l, grid, w[a][b]);
        int j = 0;
#pragma unroll
        for (int h = 0; h < H; ++h)
        for (uint32_t m = users[h]; m; ++j, m &= m - 1) {
            const uint8_t * x = xq + (size_t) (4 * h + (__builtin_ctz(m) >> 3)) * x_stride + (g * 8 + l) * 36;
            float s[2];
#pragma unroll
            for (int b = 0; b < 2; ++b) {
                const uint8_t * xb = x + b * (32 * 36);
                const float xd = (float) *(const _Float16 *) xb;
                uint32_t v[8];
#pragma unroll
                for (int k = 0; k < 8; ++k) v[k] = ((const uint32_t *) (xb + 4))[k];
#pragma unroll
                for (int a = 0; a < 2; ++a) {
                    const float f = (float) mf_dot(w[a][b].w, v) * (w[a][b].d * xd);
                    s[a] = b ? s[a] + f : f;
                }
            }
#pragma unroll
            for (int a = 0; a < 2; ++a)
#pragma unroll
                for (int o = 16; o; o >>= 1) s[a] += __shfl_xor(s[a], o, 32);
            if (lane == 0) hid[j][wave * R + r] = s[1] * (s[0] / (1.0f + expf(-s[0])));
        }
    }
    __syncthreads();
    int j = 0;
#pragma unroll
    for (int h = 0; h < H; ++h)
    for (uint32_t m = users[h]; m; ++j, m &= m - 1) {
        if ((j & (W - 1)) != wave) {
            continue;
        }
        const float v = hid[j][lane];
        float d = fabsf(v);
#pragma unroll
        for (int o = 16; o; o >>= 1) d = fmaxf(d, __shfl_xor(d, o, 32));
        d /= 127.0f;
        uint8_t * o = y + (32 * h + __builtin_ctz(m)) * MF_YROW + blockIdx.x * 36;
        o[4 + lane] = d == 0.0f ? 0 : (uint8_t) (int8_t) (int) roundf(v / d);
        if (lane == 0) *(_Float16 *) o = (_Float16) d;
    }
}

// grid: K / 32 groups of 4 waves; a wave computes 8 output rows of all T tokens
template <int F, int T>
__launch_bounds__(128, 1) __global__ void moe_few_down_kernel(const uint8_t * __restrict__ dw, const uint8_t * __restrict__ y, float * __restrict__ dst) {
    __shared__ uint32_t grid[512];
    constexpr int R = 8, P = R / 2, B = mf_block(F), H = mf_halves(T);   // two rows of two blocks fill a wave
    const int t = threadIdx.x, lane = t & 31, g = lane >> 3, l = lane & 7, kb = g & 1, row = blockIdx.x * 32 + (t >> 5) * R;
    int idv[H], wtv[H];
#pragma unroll
    for (int h = 0; h < H; ++h) {
        idv[h] = ((const int32_t *) (y + 32 * H * MF_YROW))[32 * h + lane];
        wtv[h] = ((const int32_t *) (y + 32 * H * MF_YROW))[32 * (H + h) + lane];
    }
    mf_table<F>(grid);
    __syncthreads();
    float s[P][T];
#pragma unroll
    for (int i = 0; i < P; ++i)
#pragma unroll
        for (int j = 0; j < T; ++j) s[i][j] = 0.0f;
    uint32_t todo[H], users[H];
#pragma unroll
    for (int h = 0; h < H; ++h) todo[h] = __builtin_amdgcn_ballot_w32(idv[h] >= 0);
    while (todo[0] | todo[H - 1]) {
        const int id = mf_pick<H>(idv, mf_first<H>(todo));
#pragma unroll
        for (int h = 0; h < H; ++h) {
            users[h] = __builtin_amdgcn_ballot_w32(idv[h] == id);
            todo[h] &= ~users[h];
        }
        const uint8_t * p = dw + ((size_t) id * MF_K + row + (g >> 1)) * (2 * B) + kb * B;
        mf_raw raw[P]; mf_dec w[P];
#pragma unroll
        for (int i = 0; i < P; ++i) mf_load<F>(p + i * (4 * B), l, raw[i]);
#pragma unroll
        for (int i = 0; i < P; ++i) mf_decode<F>(raw[i], l, grid, w[i]);
#pragma unroll
        for (int j = 0; j < T; ++j) {
            const uint32_t mine = (users[j >> 2] >> (8 * (j & 3))) & 255u;
            if (mine) {
                const int slot = j * 8 + __builtin_ctz(mine);
                const uint8_t * yb = y + slot * MF_YROW + (kb * 8 + l) * 36;
                const float yd = (float) *(const _Float16 *) yb * __builtin_bit_cast(float, __builtin_amdgcn_readlane(wtv[j >> 2], slot & 31));
                uint32_t v[8];
#pragma unroll
                for (int k = 0; k < 8; ++k) v[k] = ((const uint32_t *) (yb + 4))[k];
#pragma unroll
                for (int i = 0; i < P; ++i) s[i][j] += (float) mf_dot(w[i].w, v) * (w[i].d * yd);
            }
        }
    }
#pragma unroll
    for (int j = 0; j < T; ++j)
#pragma unroll
        for (int i = 0; i < P; ++i) {
            float v = s[i][j];
#pragma unroll
            for (int o = 8; o; o >>= 1) v += __shfl_xor(v, o, 32);
            if (l == 0 && kb == 0) dst[j * MF_K + row + 2 * i + (g >> 1)] = v;
        }
}
