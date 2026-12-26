// Routed-expert matrix multiplication for MoE layers on gfx11 (RDNA 3 / 3.5, wave32): Q8_1 activations x IQ3_S or IQ4_NL weights.
// Device code only.
//
// The arithmetic is that of the stock MMQ path: integer dot products of 32 values, then fmaf((float) ic * dA, dB, acc) in
// ascending K order.  What differs is how the data moves:
//   * every wave owns 2 x C tiles of 16 x 16 and decodes its weights straight into registers: no barrier and no weight copy in LDS.
//     Lanes 0-15 decode values 0-31 of each 64, lanes 16-31 decode values 32-63, and v_permlanex16 swaps the halves;
//   * weights are fetched 256 values at a time (one IQ3_S super-block), so a cache line is read once;
//   * activations are stored as 72-byte groups (64 values + their two scales) instead of two arrays that are far apart;
//   * every expert gets tiles of 16, 32 or 48 rows, whatever fits its row count, with one launch per width.
//
// Needs from the including file: v8f, mmb_h2f, mmb_iq4nl_i4, mmb_i8_frag_t, mmb_i8_v8i, mmb_i8_wmma, iq3s_grid (all in mmb.cu;
// bench/ggml_shim.h has the same definitions for the stand-alone bench).

#if defined(RDNA3) && !defined(RDNA4)
#define MOE_PACK_DEVICE 1
#endif
constexpr int MOE_PACK_CMAX = 3; // widest tile: 48 rows
#define MOE_PACK_WG(n) __attribute__((amdgpu_flat_work_group_size(n, n)))

__device__ __forceinline__ uint32_t moe_pack_swap(const uint32_t v) {
#if defined(MOE_PACK_DEVICE)
    return __builtin_amdgcn_permlanex16(v, v, 0x76543210u, 0xfedcba98u, true, false);
#else
    return v;
#endif
}
// the grid bytes are odd (1, 3, 5, 7), so -g == g ^ 0xFE
__device__ __forceinline__ uint32_t moe_pack_sign(const uint32_t g, const uint32_t s, const int sh) {
    return g ^ (((((s >> sh) & 15u) * 0x00204081u) & 0x01010101u) * 0xFEu);
}

typedef uint2 moe_u2_a2 __attribute__((aligned(2)));
typedef uint4 moe_u4_a2 __attribute__((aligned(2)));
typedef uint4 moe_u4_a8 __attribute__((aligned(8)));
typedef uint32_t moe_u1_a2 __attribute__((aligned(2)));

// fp32 activations -> Q8_1 (same rounding as mmb_q80_quant_act_kernel), stored as 72-byte groups: 64 values + their two scales
MOE_PACK_WG(256)
__global__ void moe_pack_quant_kernel(const float * __restrict__ X, uint8_t * __restrict__ Y, const int T, const int K) {
    const int tid = threadIdx.x, r_loc = tid >> 4, c_loc = tid & 15, row = (int)blockIdx.y * 16 + r_loc, kb64 = (int)blockIdx.x;
    if (row >= T) {
        return;
    }
    const float4 x = *reinterpret_cast<const float4 *>(X + (size_t)row * K + (size_t)kb64 * 64 + c_loc * 4);
    float amax = fmaxf(fmaxf(fmaxf(fabsf(x.x), fabsf(x.y)), fabsf(x.z)), fabsf(x.w));
    amax = fmaxf(amax, __shfl_xor(amax, 4, 32));
    amax = fmaxf(amax, __shfl_xor(amax, 2, 32));
    amax = fmaxf(amax, __shfl_xor(amax, 1, 32));
    const bool ok = (amax >= 127.0f * FLT_MIN);
    const float d_inv = ok ? (127.0f / amax) : 0.0f;
    const float d = ok ? (1.0f / d_inv) : 0.0f;
    const uint32_t pq = ((uint32_t)(uint8_t)(int8_t)roundf(x.x * d_inv)) | ((uint32_t)(uint8_t)(int8_t)roundf(x.y * d_inv) << 8) |
                        ((uint32_t)(uint8_t)(int8_t)roundf(x.z * d_inv) << 16) |
                        ((uint32_t)(uint8_t)(int8_t)roundf(x.w * d_inv) << 24);
    uint8_t * y = Y + (size_t)row * (size_t)(K / 64 * 72) + (size_t)kb64 * 72;
    *reinterpret_cast<uint32_t *>(y + c_loc * 4) = pq;
    if ((c_loc & 7) == 0) {
        *reinterpret_cast<float *>(y + 64 + (c_loc >> 1)) = d;
    }
}

// room for each class: at most one 1-column and two 2-column tiles per expert, the rest are full tiles
__host__ __device__ __forceinline__ int moe_pack_cap(const int c, const int n_rows, const int E) {
    return c == 0 ? E : c == 1 ? 2 * E : n_rows / 48 + E / 3 + 1;
}
__host__ __device__ __forceinline__ int moe_pack_off(const int c, const int E) {
    return c == 0 ? 0 : c == 1 ? E : 3 * E;
}

// tiles of every expert: descriptor = expert | first row << 10; class c (0-based) has c + 1 columns of 16 rows
MOE_PACK_WG(1024)
__global__ void moe_pack_desc_kernel(
        const int32_t * __restrict__ bounds, uint32_t * __restrict__ desc, const int E, const int n_rows) {
    __shared__ int s[MOE_PACK_CMAX][1024];
    const int e = threadIdx.x;
    for (int i = e; i < 3 * E + moe_pack_cap(2, n_rows, E); i += 1024) {
        desc[i] = UINT32_MAX;
    }
    __syncthreads();
    const int n = e < E ? (bounds[e + 1] - bounds[e] + 15) >> 4 : 0; // groups of 16 rows
    int cnt[MOE_PACK_CMAX];
#pragma unroll
    for (int c = 0; c < MOE_PACK_CMAX; ++c) {
        cnt[c] = 0;
    }
    // full tiles, but 4 groups are 2 + 2 instead of 3 + 1
    int full = n / 3, rest = n % 3, two = 0;
    if (rest == 1 && full > 0) {
        --full;
        rest = 0;
        two = 2;
    }
    cnt[2] = full;
    cnt[1] = two + (rest == 2);
    cnt[0] = rest == 1;
#pragma unroll
    for (int c = 0; c < MOE_PACK_CMAX; ++c) {
        s[c][e] = cnt[c];
    }
    __syncthreads();
    for (int off = 1; off < 1024; off <<= 1) {
        int v[MOE_PACK_CMAX];
#pragma unroll
        for (int c = 0; c < MOE_PACK_CMAX; ++c) {
            v[c] = e >= off ? s[c][e - off] : 0;
        }
        __syncthreads();
#pragma unroll
        for (int c = 0; c < MOE_PACK_CMAX; ++c) {
            s[c][e] += v[c];
        }
        __syncthreads();
    }
    int r = 0;
    for (int c = MOE_PACK_CMAX - 1; c >= 0; --c) {
        const int first = s[c][e] - cnt[c];
        for (int i = 0; i < cnt[c]; ++i, r += 16 * (c + 1)) {
            if (first + i < moe_pack_cap(c, n_rows, E)) {
                desc[moe_pack_off(c, E) + first + i] = (uint32_t)e | ((uint32_t)r << 10);
            }
        }
    }
}

template <bool IQ3, int C>
MOE_PACK_WG(32)
__global__ void moe_pack_gemm_kernel(const uint8_t * __restrict__ W, const size_t expert_bytes, const uint8_t * __restrict__ X,
        const int32_t * __restrict__ ids_src, const int32_t * __restrict__ ids_dst, const int32_t * __restrict__ bounds,
        const uint32_t * __restrict__ desc, float * __restrict__ D, const int M, const int K) {
#if defined(MOE_PACK_DEVICE)
    constexpr int R = 2;
    const uint32_t dsc = desc[blockIdx.y];
    if (dsc == UINT32_MAX) {
        return;
    }
    const int m0 = blockIdx.x * 16 * R;
    const int e = dsc & 1023, r0 = bounds[e] + (int)(dsc >> 10), cnt = min(bounds[e + 1] - r0, 16 * C);
    const int lane = threadIdx.x, l16 = lane & 15, hi = lane >> 4, nb = K >> 6;

    __shared__ uint32_t lut[IQ3 ? 512 : 1];
    __shared__ __align__(16) float sw[2][R][16];
    if constexpr (IQ3) {
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            lut[lane + i * 32] = iq3s_grid[lane + i * 32];
        }
    }
    const uint32_t rb = IQ3 ? (uint32_t)(K >> 8) * 110u : (uint32_t)(K >> 5) * 18u;
    const uint32_t xb = (uint32_t)nb * 72u;
    const uint8_t * We = W + (size_t)e * expert_bytes;
    uint32_t ow[R], ox[C];
#pragma unroll
    for (int i = 0; i < R; ++i) {
        ow[i] = (uint32_t)min(m0 + 16 * i + l16, M - 1) * rb;
    }
#pragma unroll
    for (int j = 0; j < C; ++j) {
        ox[j] = (uint32_t)ids_src[r0 + min(16 * j + l16, cnt - 1)] * xb;
    }
    const int slot = (l16 & 1) * 8 + (l16 >> 1); // accumulator element k of half hi is row 2 * k + hi

    v8f acc[R][C];
#pragma unroll
    for (int i = 0; i < R; ++i)
#pragma unroll
        for (int j = 0; j < C; ++j) {
            acc[i][j] = { 0, 0, 0, 0, 0, 0, 0, 0 };
        }

    uint32_t raw[R][4][5];
    auto fetch = [&](const int kb) {
#pragma unroll
        for (int i = 0; i < R; ++i) {
            if constexpr (IQ3) {
                const uint8_t * p = We + (size_t)((kb >> 2) * 110);
                const uint32_t q0 = *(const moe_u1_a2 *)(p + 66 + (size_t)ow[i]), q1 = *(const moe_u1_a2 *)(p + 70 + (size_t)ow[i]);
                const uint32_t sc = *(const moe_u1_a2 *)(p + 106 + (size_t)ow[i]);
                const float d = mmb_h2f(*(const uint16_t *)(p + (size_t)ow[i]));
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const uint2 v = *(const moe_u2_a2 *)(p + 2 + 16 * q + (size_t)(ow[i] + 8 * hi));
                    raw[i][q][0] = v.x;
                    raw[i][q][1] = v.y;
                    raw[i][q][2] = *(const moe_u1_a2 *)(p + 74 + 8 * q + (size_t)(ow[i] + 4 * hi));
                    raw[i][q][3] = ((q < 2 ? q0 : q1) >> (16 * (q & 1) + 8 * hi)) & 255u;
                    raw[i][q][4] = __float_as_uint(d * (float)(1 + 2 * ((sc >> (8 * q + 4 * hi)) & 15u)));
                }
            } else {
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const uint8_t * p = We + (size_t)(min(kb + q, nb - 1) * 36);
                    const uint4 v = *(const moe_u4_a2 *)(p + 2 + (size_t)(ow[i] + 18 * hi));
                    raw[i][q][0] = v.x;
                    raw[i][q][1] = v.y;
                    raw[i][q][2] = v.z;
                    raw[i][q][3] = v.w;
                    raw[i][q][4] = __float_as_uint(mmb_h2f(*(const uint16_t *)(p + (size_t)(ow[i] + 18 * hi))));
                }
            }
        }
    };
    constexpr uint32_t T0 = 0xBFAD9881u, T1 = 0xF6EADDCFu, T2 = 0x26190D01u, T3 = 0x71594535u;

#pragma clang loop unroll(disable)
    for (int kb = 0; kb < nb; ++kb) {
        if ((kb & 3) == 0) {
            fetch(kb);
        } else {
#pragma unroll
            for (int i = 0; i < R; ++i)
#pragma unroll
                for (int q = 0; q < 3; ++q)
#pragma unroll
                    for (int k = 0; k < 5; ++k) {
                        raw[i][q][k] = raw[i][q + 1][k];
                    }
        }
        uint32_t a[R][8], o[R][8];
#pragma unroll
        for (int i = 0; i < R; ++i) {
            const uint32_t * w = raw[i][0];
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                if constexpr (IQ3) {
                    const uint32_t qs2 = w[l >> 1] >> (16 * (l & 1)), g = w[2] >> (8 * l), qh = w[3];
                    a[i][2 * l] = moe_pack_sign(lut[(qs2 & 255u) | ((qh << (8 - 2 * l)) & 256u)], g, 0);
                    a[i][2 * l + 1] = moe_pack_sign(lut[((qs2 >> 8) & 255u) | ((qh << (7 - 2 * l)) & 256u)], g, 4);
                } else {
                    a[i][l] = mmb_iq4nl_i4(w[l], false, T0, T1, T2, T3);
                    a[i][4 + l] = mmb_iq4nl_i4(w[l], true, T0, T1, T2, T3);
                }
            }
            sw[hi][i][slot] = __uint_as_float(w[4]);
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                o[i][k] = moe_pack_swap(a[i][k]);
            }
        }
        __atomic_signal_fence(__ATOMIC_SEQ_CST); // one wave per group: LDS is in order, only the compiler must not reorder
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const bool own = hi == h;
            mmb_i8_frag_t b0[C], b1[C];
            float db[C];
            const uint8_t *x = X + (size_t)(kb * 72 + h * 32), *z = X + (size_t)(kb * 72 + 64 + h * 4);
#pragma unroll
            for (int j = 0; j < C; ++j) {
                b0[j] = __builtin_bit_cast(mmb_i8_frag_t, *(const moe_u4_a8 *)(x + (size_t)ox[j]));
                b1[j] = __builtin_bit_cast(mmb_i8_frag_t, *(const moe_u4_a8 *)(x + 16 + (size_t)ox[j]));
                db[j] = *(const float *)(z + (size_t)ox[j]);
            }
#pragma unroll
            for (int i = 0; i < R; ++i) {
                mmb_i8_frag_t a0, a1;
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    a0[k] = own ? a[i][k] : o[i][k];
                    a1[k] = own ? a[i][4 + k] : o[i][4 + k];
                }
                const float4 z0 = *(const float4 *)&sw[h][i][8 * hi], z1 = *(const float4 *)&sw[h][i][8 * hi + 4];
                const float da[8] = { z0.x, z0.y, z0.z, z0.w, z1.x, z1.y, z1.z, z1.w };
                mmb_i8_v8i c[C];
#pragma unroll
                for (int j = 0; j < C; ++j) {
                    mmb_i8_v8i y = { 0, 0, 0, 0, 0, 0, 0, 0 };
                    c[j] = mmb_i8_wmma(a0, b0[j], y);
                }
#pragma unroll
                for (int j = 0; j < C; ++j) {
                    c[j] = mmb_i8_wmma(a1, b1[j], c[j]);
                }
#pragma unroll
                for (int j = 0; j < C; ++j)
#pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        acc[i][j][k] = fmaf((float)c[j][k] * da[k], db[j], acc[i][j][k]);
                    }
            }
        }
        __atomic_signal_fence(__ATOMIC_SEQ_CST);
    }
#pragma unroll
    for (int j = 0; j < C; ++j) {
        const int r = 16 * j + l16;
        if (r < cnt) {
            const int dr = ids_dst[r0 + r];
            if (dr >= 0) {
#pragma unroll
                for (int i = 0; i < R; ++i)
#pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        const int m = m0 + 16 * i + 2 * k + hi;
                        if (m < M) {
                            D[(size_t)dr * (size_t)M + m] = acc[i][j][k];
                        }
                    }
            }
        }
    }
#else
    GGML_UNUSED(W);
    GGML_UNUSED(expert_bytes);
    GGML_UNUSED(X);
    GGML_UNUSED(ids_src);
    GGML_UNUSED(ids_dst);
    GGML_UNUSED(bounds);
    GGML_UNUSED(desc);
    GGML_UNUSED(D);
    GGML_UNUSED(M);
    GGML_UNUSED(K);
#endif
}
