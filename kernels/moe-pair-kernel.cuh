// Routed gate + up + SwiGLU of a MoE layer in one pass on gfx11 (RDNA 3 / 3.5, wave32): fp16 activations x IQ1_M ... IQ3_S weights.
// Device code only.  Needs moe-pack-kernel.cuh (moe_pack_swap, MOE_PACK_WG, the unaligned types) and the grids of ggml-common.h.
//
//   * a wave owns 16 rows of gate and the same 16 rows of up, and C x 16 tokens of one expert (C = 1 ... 4).  It writes silu(gate) * up,
//     so neither product goes through memory;
//   * weights are decoded in registers into fp16: grid value (table in LDS, shared by the W waves of a group) x sign x scale;
//   * activations are fp16 with one power-of-two scale per token.  v_wmma_f32_16x16x16_f16 is as fast as the int8 form on this chip and
//     adds into fp32 directly: the int8 form needs a conversion, a multiplication and an addition per 32 weights and result;
//   * no Q8 rounding of the activations: the result is closer to the exact product than that of the MMQ path.
typedef _Float16 moe_h2 __attribute__((ext_vector_type(2)));
typedef _Float16 moe_h16 __attribute__((ext_vector_type(16)));
typedef uint32_t moe_u8v __attribute__((ext_vector_type(8)));
constexpr float MOE_PAIR_WS = 64.0f; // weights are scaled up to stay clear of fp16 subnormals
constexpr int MOE_PAIR_CMAX = 4, MOE_PAIR_W = 4;
enum { MOE_IQ3_S, MOE_IQ3_XXS, MOE_IQ2_S, MOE_IQ2_XS, MOE_IQ2_XXS, MOE_IQ1_M };

__host__ __device__ __forceinline__ uint32_t moe_pair_pitch(const int K) {
    return (uint32_t)K * 2u + 128u; // the row scale is behind the values; not a power of two, so rows do not share cache sets
}
constexpr uint32_t moe_pair_bytes(const int F) { // of 256 weights
    return F == MOE_IQ3_S ? 110u : F == MOE_IQ3_XXS ? 98u : F == MOE_IQ2_S ? 82u : F == MOE_IQ2_XS ? 74u : F == MOE_IQ2_XXS ? 66u : 56u;
}
constexpr int moe_pair_entries(const int F) { // table size in words of 4 weights
    return F == MOE_IQ3_S ? 512 : F == MOE_IQ3_XXS ? 256 : F == MOE_IQ2_S ? 2048 : F == MOE_IQ2_XS ? 1024 : F == MOE_IQ2_XXS ? 512 : 4096;
}

MOE_PACK_WG(256)
__global__ void moe_pair_act_kernel(const float * __restrict__ X, uint8_t * __restrict__ Y, const int T, const int K) {
    __shared__ float mx[8];
    const int row = blockIdx.x, tid = threadIdx.x;
    if (row >= T) {
        return;
    }
    const float * x = X + (size_t)row * K;
    float m = 0;
    for (int i = tid; i < K; i += 256) {
        m = fmaxf(m, fabsf(x[i]));
    }
#pragma unroll
    for (int s = 16; s; s >>= 1) {
        m = fmaxf(m, __shfl_xor(m, s, 32));
    }
    if ((tid & 31) == 0) {
        mx[tid >> 5] = m;
    }
    __syncthreads();
    m = mx[0];
#pragma unroll
    for (int i = 1; i < 8; ++i) {
        m = fmaxf(m, mx[i]);
    }
    int ex = 0;
    if (m > 0) {
        frexpf(m, &ex);
    }
    ex = min(max(ex, -100), 100);
    const float up = ldexpf(1.0f, 9 - ex), down = ldexpf(1.0f, ex - 9); // largest value of the row: 256 ... 512
    uint8_t * y = Y + (size_t)row * moe_pair_pitch(K);
    for (int i = tid * 2; i < K; i += 512) {
        const float2 v = *reinterpret_cast<const float2 *>(x + i);
        *reinterpret_cast<moe_h2 *>(y + i * 2) = moe_h2{ (_Float16)(v.x * up), (_Float16)(v.y * up) };
    }
    if (tid == 0) {
        *reinterpret_cast<float *>(y + (size_t)K * 2) = down / MOE_PAIR_WS;
    }
}

// room for each class: at most one tile of 1, 2 and 3 columns per expert, the rest are full tiles
__host__ __device__ __forceinline__ int moe_pair_cap(const int c, const int n_rows, const int E) {
    return c < MOE_PAIR_CMAX - 1 ? E : n_rows / (16 * MOE_PAIR_CMAX) + E / MOE_PAIR_CMAX + 1;
}
// tiles of every expert: descriptor = expert | first row << 10; class c (0-based) has c + 1 columns of 16 rows
MOE_PACK_WG(1024)
__global__ void moe_pair_desc_kernel(
        const int32_t * __restrict__ bounds, uint32_t * __restrict__ desc, const int E, const int n_rows) {
    __shared__ int s[MOE_PAIR_CMAX][1024];
    const int e = threadIdx.x;
    for (int i = e; i < (MOE_PAIR_CMAX - 1) * E + moe_pair_cap(MOE_PAIR_CMAX - 1, n_rows, E); i += 1024) {
        desc[i] = UINT32_MAX;
    }
    __syncthreads();
    const int n = e < E ? (bounds[e + 1] - bounds[e] + 15) >> 4 : 0; // groups of 16 rows
    int cnt[MOE_PAIR_CMAX] = { 0, 0, 0, 0 };
    int full = n / 4, rest = n % 4;
    if (rest == 1 && full > 0) { // 5 = 3 + 2
        --full;
        rest = 0;
        cnt[2] = cnt[1] = 1;
    }
    if (rest) {
        cnt[rest - 1] = 1;
    }
    cnt[3] = full;
#pragma unroll
    for (int c = 0; c < MOE_PAIR_CMAX; ++c) {
        s[c][e] = cnt[c];
    }
    __syncthreads();
    for (int off = 1; off < 1024; off <<= 1) {
        int v[MOE_PAIR_CMAX];
#pragma unroll
        for (int c = 0; c < MOE_PAIR_CMAX; ++c) {
            v[c] = e >= off ? s[c][e - off] : 0;
        }
        __syncthreads();
#pragma unroll
        for (int c = 0; c < MOE_PAIR_CMAX; ++c) {
            s[c][e] += v[c];
        }
        __syncthreads();
    }
    int r = 0;
    for (int c = MOE_PAIR_CMAX - 1; c >= 0; --c) {
        const int first = s[c][e] - cnt[c];
        for (int i = 0; i < cnt[c]; ++i, r += 16 * (c + 1)) {
            if (first + i < moe_pair_cap(c, n_rows, E)) {
                desc[c * E + first + i] = (uint32_t)e | ((uint32_t)r << 10);
            }
        }
    }
}

__device__ __forceinline__ uint32_t moe_pair_h2(const float a, const float b) {
    return __builtin_bit_cast(uint32_t, moe_h2{ (_Float16)a, (_Float16)b });
}
__device__ __forceinline__ uint32_t moe_pair_mul(const uint32_t g, const uint32_t s) {
    return __builtin_bit_cast(uint32_t, __builtin_bit_cast(moe_h2, g) * __builtin_bit_cast(moe_h2, s));
}
// bits p and p + 1 of s (p even) become the signs of the two halves of g
__device__ __forceinline__ uint32_t moe_pair_sign(const uint32_t g, const uint32_t s, const int p) {
    const uint32_t t = p <= 15 ? s << (15 - p) : s >> (p - 15);
    return ((s << (30 - p)) & 0x80000000u) | ((t & 0x8000u) | g);
}
// 7 sign bits per byte -> 8: the number of minus signs in a group of 8 is even
__device__ __forceinline__ uint32_t moe_pair_parity(const uint32_t x) {
    uint32_t y = x ^ (x >> 4);
    y ^= y >> 2;
    y ^= y >> 1;
    return x | ((y & 0x01010101u) << 7);
}
__device__ __forceinline__ uint32_t moe_pair_spread7(const uint32_t x) { // 4 x 7 bits -> 4 bytes
    return (x & 0x7Fu) | ((x << 1) & 0x7F00u) | ((x << 2) & 0x7F0000u) | ((x << 3) & 0x7F000000u);
}

struct moe_pair_raw { // what a lane needs for its 32 weights of a group of 64
    uint32_t i0, i1, sg, h, f0, f1;
};

template <int F>
__device__ __forceinline__ void moe_pair_fetch(moe_pair_raw (&o)[4], const uint8_t * p, const uint32_t ow, const int hi) {
    const auto scale = [](const float d, const uint32_t s) {
        const float f = d * (float)(1 + 2 * (int)s);
        return moe_pair_h2(f, f);
    };
    constexpr float WS = MOE_PAIR_WS * (F == MOE_IQ3_S || F == MOE_IQ1_M ? 1.0f : F == MOE_IQ3_XXS ? 0.25f : 0.125f);
    const auto u4 = [&](const int off, const int per) { return *(const moe_u1_a2 *)(p + off + (size_t)(ow + (uint32_t)(per * hi))); };
    const auto u8 = [&](const int off, const int per) { return *(const moe_u2_a2 *)(p + off + (size_t)(ow + (uint32_t)(per * hi))); };
    if constexpr (F == MOE_IQ1_M) {
        const uint2 sc = *(const moe_u2_a2 *)(p + 48 + (size_t)ow);
        const uint32_t db = ((sc.x >> 12) & 0xFu) | ((sc.x >> 24) & 0xF0u) | ((sc.y >> 4) & 0xF00u) | ((sc.y >> 16) & 0xF000u);
        const float d = mmb_h2f((uint16_t)db) * WS;
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const uint32_t s = ((q < 2 ? sc.x : sc.y) >> (16 * (q & 1))) >> (6 * hi);
            o[q] = { u4(8 * q, 4), 0, 0, *(const uint16_t *)(p + 32 + 4 * q + (size_t)(ow + 2 * hi)), scale(d, s & 7u), scale(d, (s >> 3) & 7u) };
        }
    } else {
        const float d = mmb_h2f(*(const uint16_t *)(p + (size_t)ow)) * WS;
        if constexpr (F == MOE_IQ3_S) {
            const uint2 qh = *(const moe_u2_a2 *)(p + 66 + (size_t)ow);
            const uint32_t sc = *(const moe_u1_a2 *)(p + 106 + (size_t)ow);
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const uint2 v = u8(2 + 16 * q, 8);
                o[q] = { v.x, v.y, u4(74 + 8 * q, 4), ((q < 2 ? qh.x : qh.y) >> (16 * (q & 1) + 8 * hi)) & 255u, scale(d, (sc >> (8 * q + 4 * hi)) & 15u), 0 };
            }
        } else if constexpr (F == MOE_IQ3_XXS) {
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const uint2 v = u8(2 + 16 * q, 8);
                const uint32_t x = u4(66 + 8 * q, 4);
                o[q] = { v.x, v.y, moe_pair_parity(moe_pair_spread7(x)), 0, scale(d, x >> 28), 0 };
            }
        } else if constexpr (F == MOE_IQ2_XXS) {
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const uint2 v = u8(2 + 16 * q, 8);
                o[q] = { v.x, 0, moe_pair_parity(moe_pair_spread7(v.y)), 0, scale(d, v.y >> 28), 0 };
            }
        } else {
            const uint2 a = *(const moe_u2_a2 *)(p + 66 + (size_t)ow), b = F == MOE_IQ2_S ? *(const moe_u2_a2 *)(p + 74 + (size_t)ow) : a;
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const int sh = 16 * (q & 1) + 8 * hi;
                const uint32_t s = (q < 2 ? b.x : b.y) >> sh;
                if constexpr (F == MOE_IQ2_S) {
                    o[q] = { u4(2 + 8 * q, 4), 0, u4(34 + 8 * q, 4), (q < 2 ? a.x : a.y) >> sh, scale(d, s & 15u), scale(d, (s >> 4) & 15u) };
                } else {
                    const uint2 v = u8(2 + 16 * q, 8);
                    const uint32_t g = ((v.x >> 9) & 0x7Fu) | ((v.x >> 17) & 0x7F00u) | ((v.y << 7) & 0x7F0000u) | ((v.y >> 1) & 0x7F000000u);
                    o[q] = { v.x, v.y, moe_pair_parity(g), 0, scale(d, s & 15u), scale(d, (s >> 4) & 15u) };
                }
            }
        }
    }
}

// 32 weights as 16 pairs of fp16
template <int F>
__device__ __forceinline__ void moe_pair_decode(uint32_t (&a)[16], const moe_pair_raw & w, const uint2 * lut) {
    if constexpr (F == MOE_IQ3_S || F == MOE_IQ3_XXS) {
#pragma unroll
        for (int l = 0; l < 8; ++l) {
            uint32_t i = ((l < 4 ? w.i0 : w.i1) >> (8 * (l & 3))) & 255u;
            if constexpr (F == MOE_IQ3_S) {
                i |= (w.h << (8 - l)) & 256u;
            }
            const uint2 g = lut[i];
            a[2 * l] = moe_pair_mul(moe_pair_sign(g.x, w.sg, 4 * l), w.f0);
            a[2 * l + 1] = moe_pair_mul(moe_pair_sign(g.y, w.sg, 4 * l + 2), w.f0);
        }
    } else {
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            uint32_t i = F == MOE_IQ2_XS ? ((l < 2 ? w.i0 : w.i1) >> (16 * (l & 1))) & 511u : (w.i0 >> (8 * l)) & 255u;
            if constexpr (F == MOE_IQ2_S) {
                i |= (w.h << (8 - 2 * l)) & 0x300u;
            }
            if constexpr (F == MOE_IQ1_M) {
                i |= (l < 2 ? w.h << (8 - 4 * l) : w.h >> (4 * l - 8)) & 0x700u;
            }
            const uint4 g = *reinterpret_cast<const uint4 *>(lut + 2 * i);
            const uint32_t v[4] = { g.x, g.y, g.z, g.w }, f = F != MOE_IQ2_XXS && l >= 2 ? w.f1 : w.f0;
            if constexpr (F == MOE_IQ1_M) { // (grid +- 1/8) * scale
                const moe_h2 s = __builtin_bit_cast(moe_h2, f), d8 = s * (_Float16)0.125f;
                const moe_h2 d = __builtin_bit_cast(moe_h2, __builtin_bit_cast(uint32_t, d8) ^ ((w.h >> (4 * l + 3)) & 1u ? 0x80008000u : 0u));
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    a[4 * l + k] = __builtin_bit_cast(uint32_t, __builtin_bit_cast(moe_h2, v[k]) * s + d);
                }
            } else {
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    a[4 * l + k] = moe_pair_mul(moe_pair_sign(v[k], w.sg, 8 * l + 2 * k), f);
                }
            }
        }
    }
}

template <int F>
__device__ __forceinline__ uint2 moe_pair_table(const int i) { // word i: 4 weights as fp16
    uint32_t g;
    if constexpr (F == MOE_IQ3_S) {
        g = iq3s_grid[i];
    } else if constexpr (F == MOE_IQ3_XXS) {
        g = iq3xxs_grid[i];
    } else if constexpr (F == MOE_IQ1_M) { // values 0, 1, 2 in nibbles: byte k holds weights k and k + 4
        g = ((iq1s_grid_gpu[i >> 1] >> (4 * (i & 1))) & 0x0F0F0F0Fu);
        return make_uint2(moe_pair_h2((float)(int)(g & 3u) - 1.0f, (float)(int)((g >> 8) & 3u) - 1.0f),
                moe_pair_h2((float)(int)((g >> 16) & 3u) - 1.0f, (float)(int)((g >> 24) & 3u) - 1.0f));
    } else {
        const uint64_t v = F == MOE_IQ2_S ? iq2s_grid[(i >> 1) & 1023] : F == MOE_IQ2_XS ? iq2xs_grid[(i >> 1) & 511] : iq2xxs_grid[(i >> 1) & 255];
        g = (uint32_t)(v >> (32 * (i & 1)));
    }
    return make_uint2(moe_pair_h2((int8_t)g, (int8_t)(g >> 8)), moe_pair_h2((int8_t)(g >> 16), (int8_t)(g >> 24)));
}

template <int F, int C>
MOE_PACK_WG(32 * MOE_PAIR_W)
__global__ void moe_pair_gemm_kernel(const uint8_t * __restrict__ Wg, const uint8_t * __restrict__ Wu, const size_t expert_bytes,
        const uint8_t * __restrict__ X, const int32_t * __restrict__ ids_src, const int32_t * __restrict__ ids_dst,
        const int32_t * __restrict__ bounds, const uint32_t * __restrict__ desc, float * __restrict__ D, const int M, const int K) {
#if defined(MOE_PACK_DEVICE)
    const uint32_t dsc = desc[blockIdx.y];
    if (dsc == UINT32_MAX) {
        return;
    }
    const int lane = threadIdx.x & 31, l16 = lane & 15, hi = lane >> 4, nb = K >> 6;
    const int m0 = (blockIdx.x * MOE_PAIR_W + (threadIdx.x >> 5)) * 16;
    const int e = dsc & 1023, r0 = bounds[e] + (int)(dsc >> 10), cnt = min(bounds[e + 1] - r0, 16 * C);

    __shared__ __align__(16) uint2 lut[moe_pair_entries(F)];
    for (int i = threadIdx.x; i < moe_pair_entries(F); i += 32 * MOE_PAIR_W) {
        lut[i] = moe_pair_table<F>(i);
    }
    __syncthreads();

    const uint32_t rb = (uint32_t)(K >> 8) * moe_pair_bytes(F), xb = moe_pair_pitch(K);
    const uint8_t * We[2] = { Wg + (size_t)e * expert_bytes, Wu + (size_t)e * expert_bytes };
    const uint32_t ow = (uint32_t)min(m0 + l16, M - 1) * rb;
    uint32_t ox[C];
    v8f acc[2][C];
#pragma unroll
    for (int j = 0; j < C; ++j) {
        ox[j] = (uint32_t)ids_src[r0 + min(16 * j + l16, cnt - 1)] * xb;
        acc[0][j] = { 0, 0, 0, 0, 0, 0, 0, 0 };
        acc[1][j] = { 0, 0, 0, 0, 0, 0, 0, 0 };
    }
    moe_pair_raw raw[2][4];
#pragma clang loop unroll(disable)
    for (int kb = 0; kb < nb; ++kb) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            if ((kb & 3) == 0) {
                moe_pair_fetch<F>(raw[i], We[i] + (size_t)((uint32_t)(kb >> 2) * moe_pair_bytes(F)), ow, hi);
            } else {
                raw[i][0] = raw[i][1];
                raw[i][1] = raw[i][2];
                raw[i][2] = raw[i][3];
            }
        }
        uint32_t a[2][16];
        moe_pair_decode<F>(a[0], raw[0][0], lut);
        moe_pair_decode<F>(a[1], raw[1][0], lut);
#pragma unroll
        for (int s = 0; s < 4; ++s) { // 16 weights at a time; the lanes of half s >> 1 have decoded them
            const bool own = hi == (s >> 1);
            moe_h16 b[C], t[2];
            const uint8_t * x = X + (size_t)(kb * 128 + s * 32);
#pragma unroll
            for (int j = 0; j < C; ++j) {
                b[j] = __builtin_bit_cast(moe_h16, *(const moe_u8v *)(x + (size_t)ox[j]));
            }
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                moe_u8v v;
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const uint32_t c = a[i][(s & 1) * 8 + k], o = moe_pack_swap(c);
                    v[k] = own ? c : o;
                }
                t[i] = __builtin_bit_cast(moe_h16, v);
            }
#pragma unroll
            for (int i = 0; i < 2; ++i)
#pragma unroll
                for (int j = 0; j < C; ++j) {
                    acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(t[i], b[j], acc[i][j]);
                }
        }
    }
#pragma unroll
    for (int j = 0; j < C; ++j) {
        const int r = 16 * j + l16;
        if (r < cnt) {
            const int dr = ids_dst[r0 + r];
            const float f = *(const float *)(X + (size_t)ox[j] + (size_t)K * 2);
            if (dr >= 0) {
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const int m = m0 + 2 * k + hi;
                    const float g = acc[0][j][k] * f, u = acc[1][j][k] * f;
                    if (m < M) {
                        D[(size_t)dr * (size_t)M + m] = g / (1.0f + expf(-g)) * u;
                    }
                }
            }
        }
    }
#else
    GGML_UNUSED(Wg); GGML_UNUSED(Wu); GGML_UNUSED(expert_bytes); GGML_UNUSED(X); GGML_UNUSED(ids_src); GGML_UNUSED(ids_dst);
    GGML_UNUSED(bounds); GGML_UNUSED(desc); GGML_UNUSED(D); GGML_UNUSED(M); GGML_UNUSED(K);
#endif
}
