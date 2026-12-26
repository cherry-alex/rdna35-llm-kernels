// Hyper-connection step of Qwen4 (4 streams) for prompt batches on gfx11 (RDNA 3 / 3.5, wave32).  Device code only.
// Needs the types of moe-pack-kernel.cuh and moe-pair-kernel.cuh.
//
//   hc_cn_kernel     streams += block output x weight; grouped RMS norm x gamma, written once as fp16 (half the traffic of fp32, and the
//                    two products below read it as it is);
//   hc_down_kernel   Q8_0 [8192 x (256 + 4)] x norm: silu(low / 4) as fp16 for the next product, the 4 injection weights as fp32;
//   hc_gate_kernel   Q8_0 [256 x 8192] x low, sigmoid, mean of the gated streams.
typedef uint32_t hc_u4_a2 __attribute__((ext_vector_type(4), aligned(2)));
constexpr int HC_N = 4, HC_LO = 256, HC_W = 4;
constexpr float HC_WS = 64.0f; // weights are scaled up to stay clear of fp16 subnormals

__host__ __device__ __forceinline__ uint32_t hc_xn_pitch(const int E) {
    return (uint32_t)E * HC_N * 2u + 128u; // not a power of two, so rows do not share cache sets
}
__host__ __device__ __forceinline__ uint32_t hc_lo_pitch() {
    return HC_LO * 2u + 16u; // the row scale is behind the values
}
__device__ __forceinline__ moe_h2 hc_h2(const float a, const float b) {
    return moe_h2{ (_Float16)fminf(fmaxf(a, -65504.0f), 65504.0f), (_Float16)fminf(fmaxf(b, -65504.0f), 65504.0f) };
}
// 4 bytes of a Q8_0 block as 2 pairs of fp16: 1024 + 128 + q is exact in fp16
__device__ __forceinline__ uint2 hc_q8(uint32_t q, const moe_h2 s) {
#if defined(MOE_PACK_DEVICE)
    q ^= 0x80808080u;
    const moe_h2 o = { (_Float16)-1152.0f, (_Float16)-1152.0f };
    const moe_h2 a = __builtin_bit_cast(moe_h2, __builtin_amdgcn_perm(0x64646464u, q, 0x04010400u)) + o;
    const moe_h2 b = __builtin_bit_cast(moe_h2, __builtin_amdgcn_perm(0x64646464u, q, 0x04030402u)) + o;
    return make_uint2(__builtin_bit_cast(uint32_t, a * s), __builtin_bit_cast(uint32_t, b * s));
#else
    GGML_UNUSED(q); GGML_UNUSED(s); return make_uint2(0, 0);
#endif
}

__device__ __forceinline__ moe_h16 hc_frag(const uint4 a, const uint4 b) { // 16 values of a row; both half lanes hold the same row
    const moe_u8v v = { a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w };
    return __builtin_bit_cast(moe_h16, v);
}

__device__ __forceinline__ float hc_sigm(const float x) { // native instructions, 1 ulp each: far below the fp16 rounding of the inputs
#if defined(MOE_PACK_DEVICE)
    return __builtin_amdgcn_rcpf(1.0f + __builtin_amdgcn_exp2f(-1.44269504f * x));
#else
    return 1.0f / (1.0f + expf(-x));
#endif
}

// a group is a token, a wave is one of its streams: no barrier, no LDS
template <int NJ> // E / 128
MOE_PACK_WG(32 * HC_N)
__global__ void hc_cn_kernel(const float * __restrict__ inject, const float * residual, const float * __restrict__ block, const float * __restrict__ gamma,
        float * out, uint8_t * __restrict__ xn, const float s2, const float b2, const float eps) {
    constexpr int E = NJ * 128;
    const int t = blockIdx.x, lane = threadIdx.x & 31, c = threadIdx.x >> 5;
    const float w = s2 * (1.0f / (1.0f + expf(-inject[(size_t)t * HC_N + c]))) + b2;
    const float4 * r = reinterpret_cast<const float4 *>(residual + ((size_t)t * HC_N + c) * E) + lane;
    const float4 * b = reinterpret_cast<const float4 *>(block + (size_t)t * E) + lane;
    const float4 * g = reinterpret_cast<const float4 *>(gamma + (size_t)c * E) + lane;
    float4 * o = reinterpret_cast<float4 *>(out + ((size_t)t * HC_N + c) * E) + lane;
    float4 v[NJ];
    float sum = 0;
#pragma unroll
    for (int j = 0; j < NJ; ++j) {
        v[j] = r[j * 32];
    }
#pragma unroll
    for (int j = 0; j < NJ; ++j) {
        const float4 d = b[j * 32];
        v[j] = make_float4(v[j].x + d.x * w, v[j].y + d.y * w, v[j].z + d.z * w, v[j].w + d.w * w);
        o[j * 32] = v[j];
        sum += v[j].x * v[j].x + v[j].y * v[j].y + v[j].z * v[j].z + v[j].w * v[j].w;
    }
#pragma unroll
    for (int s = 16; s; s >>= 1) {
        sum += __shfl_xor(sum, s, 32);
    }
    const float f = rsqrtf(sum / (float)E + eps);
    uint2 * x = reinterpret_cast<uint2 *>(xn + (size_t)t * hc_xn_pitch(E) + (size_t)c * E * 2) + lane;
#pragma unroll
    for (int j = 0; j < NJ; ++j) {
        const float4 m = g[j * 32];
        x[j * 32] = make_uint2(__builtin_bit_cast(uint32_t, hc_h2(v[j].x * f * m.x, v[j].y * f * m.y)),
                __builtin_bit_cast(uint32_t, hc_h2(v[j].z * f * m.z, v[j].w * f * m.w)));
    }
}

// a wave owns 16 tokens and all rows of the matrix; the waves of a group share the unpacked weights in LDS
MOE_PACK_WG(32 * HC_W)
__global__ void hc_down_kernel(const uint8_t * __restrict__ W, const uint8_t * __restrict__ xn, uint8_t * __restrict__ lo, float * __restrict__ inject,
        const int inject_stride, const int E, const int T, const float scale) {
#if defined(MOE_PACK_DEVICE)
    constexpr int ROWS = HC_LO + HC_N, TM = (ROWS + 15) / 16, SW = 20; // words of a row of 32 weights in LDS: rows start in different banks
    __shared__ __align__(16) uint32_t As[TM * 16 * SW];
    const int tid = threadIdx.x, lane = tid & 31, l16 = lane & 15, hi = lane >> 4, K = E * HC_N, nb = K >> 5;
    const int t = (blockIdx.x * HC_W + (tid >> 5)) * 16 + l16;
    const uint32_t rb = (uint32_t)nb * 34u;
    const uint8_t * x = xn + (size_t)min(t, T - 1) * hc_xn_pitch(E);
    for (int i = tid + ROWS * SW; i < TM * 16 * SW; i += 32 * HC_W) {
        As[i] = 0;
    }
    struct raw { hc_u4_a2 a, b; uint32_t s; };
    raw w[2], n[2];
    uint2 r3 = make_uint2(0, 0), n3 = r3;
    uint32_t s3 = 0, m3 = 0;
    const auto fetch = [&](const int kb, raw (&o)[2], uint2 & p3, uint32_t & q3) {
        const uint8_t * p = W + (size_t)((uint32_t)kb * 34u);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const uint8_t * q = p + (size_t)((uint32_t)(tid + i * 128) * rb);
            o[i] = { *(const hc_u4_a2 *)(q + 2), *(const hc_u4_a2 *)(q + 18), *(const uint16_t *)q };
        }
        if (tid < 4 * HC_N) { // the injection rows, 8 weights per thread
            const uint8_t * q = p + (size_t)((uint32_t)(HC_LO + (tid >> 2)) * rb);
            const moe_u2_a2 v = *(const moe_u2_a2 *)(q + 2 + 8 * (tid & 3));
            p3 = make_uint2(v.x, v.y);
            q3 = *(const uint16_t *)q;
        }
    };
    const auto hs = [](const uint32_t h) {
        const float f = mmb_h2f((uint16_t)h) * HC_WS;
        return moe_h2{ (_Float16)f, (_Float16)f };
    };
    const auto unpack = [&]() {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const moe_h2 s = hs(w[i].s);
            uint2 * d = reinterpret_cast<uint2 *>(As + (tid + i * 128) * SW);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                d[j] = hc_q8(w[i].a[j], s);
                d[j + 4] = hc_q8(w[i].b[j], s);
            }
        }
        if (tid < 4 * HC_N) {
            const moe_h2 s = hs(s3);
            uint2 * d = reinterpret_cast<uint2 *>(As + (HC_LO + (tid >> 2)) * SW + 4 * (tid & 3));
            d[0] = hc_q8(r3.x, s);
            d[1] = hc_q8(r3.y, s);
        }
    };
    v8f acc[TM];
#pragma unroll
    for (int i = 0; i < TM; ++i) {
        acc[i] = { 0, 0, 0, 0, 0, 0, 0, 0 };
    }
    uint4 bx[4], bn[4];
    const auto row = [&](const int kb) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            bn[i] = reinterpret_cast<const uint4 *>(x + (size_t)kb * 64)[i];
        }
    };
    fetch(0, n, n3, m3);
    row(0);
#pragma clang loop unroll(disable)
    for (int kb = 0; kb < nb; ++kb) {
        w[0] = n[0]; w[1] = n[1]; r3 = n3; s3 = m3; bx[0] = bn[0]; bx[1] = bn[1]; bx[2] = bn[2]; bx[3] = bn[3];
        if (kb + 1 < nb) {
            fetch(kb + 1, n, n3, m3);
            row(kb + 1);
        }
        __syncthreads();
        unpack();
        __syncthreads();
#pragma unroll
        for (int s = 0; s < 2; ++s) {
            const moe_h16 b = hc_frag(bx[2 * s], bx[2 * s + 1]);
#pragma unroll
            for (int i = 0; i < TM; ++i) {
                const uint4 * a = reinterpret_cast<const uint4 *>(As + (16 * i + l16) * SW + 8 * s);
                acc[i] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(hc_frag(a[0], a[1]), b, acc[i]);
            }
        }
    }
    if (t >= T) {
        return;
    }
    const float f = scale / HC_WS;
    float m = 0;
#pragma unroll
    for (int i = 0; i < TM - 1; ++i)
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float v = acc[i][k] * f;
            acc[i][k] = v * hc_sigm(v);
            m = fmaxf(m, fabsf(acc[i][k]));
        }
    m = fmaxf(m, __uint_as_float(moe_pack_swap(__float_as_uint(m))));
    int ex = 0;
    if (m > 0) {
        frexpf(m, &ex);
    }
    ex = min(max(ex, -100), 100);
    const float up = ldexpf(1.0f, 9 - ex), down = ldexpf(1.0f, ex - 9);
    uint8_t * o = lo + (size_t)t * hc_lo_pitch();
#pragma unroll
    for (int i = 0; i < (TM - 1) / 2; ++i) { // the first half lane writes tiles 0 ... 7, the second 8 ... 15
        uint32_t d[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float give = hi ? acc[i][k] : acc[i + 8][k], own = hi ? acc[i + 8][k] : acc[i][k];
            const float got = __uint_as_float(moe_pack_swap(__float_as_uint(give)));
            d[k] = hi ? moe_pair_h2(got * up, own * up) : moe_pair_h2(own * up, got * up);
        }
        uint4 * q = reinterpret_cast<uint4 *>(o + 32 * (i + 8 * hi));
        q[0] = make_uint4(d[0], d[1], d[2], d[3]);
        q[1] = make_uint4(d[4], d[5], d[6], d[7]);
    }
    if (hi == 0) {
        *reinterpret_cast<float *>(o + HC_LO * 2) = down / HC_WS;
    }
    inject[(size_t)t * inject_stride + hi] = acc[TM - 1][0] * f;
    inject[(size_t)t * inject_stride + 2 + hi] = acc[TM - 1][1] * f;
#else
    GGML_UNUSED(W); GGML_UNUSED(xn); GGML_UNUSED(lo); GGML_UNUSED(inject); GGML_UNUSED(inject_stride); GGML_UNUSED(E); GGML_UNUSED(T); GGML_UNUSED(scale);
#endif
}

// a wave owns 16 channels of all streams and 64 tokens; weights are unpacked in registers.  blockIdx.x runs over the tokens, so the
// rows of a group of channels stay in the cache for all of them
MOE_PACK_WG(32 * HC_W)
__global__ void hc_gate_kernel(const uint8_t * __restrict__ W, const uint8_t * __restrict__ lo, const uint8_t * __restrict__ xn, float * __restrict__ D,
        uint16_t * __restrict__ D16, const int E, const int T, const float scale, const int TB) {
#if defined(MOE_PACK_DEVICE)
    constexpr int C = 4, NB = HC_LO / 32;
    const int lane = threadIdx.x & 31, l16 = lane & 15, hi = lane >> 4;
    const int ne = E / (16 * HC_W), id = blockIdx.x % (TB * ne);
    const int e0 = (id / TB * HC_W + (threadIdx.x >> 5)) * 16, t0 = (blockIdx.x / (TB * ne) * TB + id % TB) * 16 * C + l16;
    if (t0 - l16 >= T) {
        return;
    }
    constexpr uint32_t rb = NB * 34u;
    v8f acc[HC_N][C];
#pragma unroll
    for (int c = 0; c < HC_N; ++c)
#pragma unroll
        for (int j = 0; j < C; ++j) {
            acc[c][j] = { 0, 0, 0, 0, 0, 0, 0, 0 };
        }
    const uint8_t * w = W + (size_t)((uint32_t)(e0 + l16) * rb);
    const uint32_t sr = (uint32_t)E * rb;
#pragma clang loop unroll(disable)
    for (int kb = 0; kb < NB; ++kb) {
        hc_u4_a2 q[HC_N][2];
        moe_h2 s[HC_N];
#pragma unroll
        for (int c = 0; c < HC_N; ++c) {
            const uint8_t * p = w + (size_t)((uint32_t)c * sr + (uint32_t)kb * 34u);
            const uint32_t h = *(const uint16_t *)p;
            q[c][0] = *(const hc_u4_a2 *)(p + 2);
            q[c][1] = *(const hc_u4_a2 *)(p + 18);
            const float f = mmb_h2f((uint16_t)h) * HC_WS;
            s[c] = moe_h2{ (_Float16)f, (_Float16)f };
        }
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            moe_h16 b[C];
#pragma unroll
            for (int j = 0; j < C; ++j) {
                const uint4 * p = reinterpret_cast<const uint4 *>(lo + (size_t)min(t0 + 16 * j, T - 1) * hc_lo_pitch() + (size_t)(kb * 64 + i * 32));
                b[j] = hc_frag(p[0], p[1]);
            }
#pragma unroll
            for (int c = 0; c < HC_N; ++c) {
                const uint2 u0 = hc_q8(q[c][i][0], s[c]), u1 = hc_q8(q[c][i][1], s[c]), u2 = hc_q8(q[c][i][2], s[c]), u3 = hc_q8(q[c][i][3], s[c]);
                const moe_h16 a = hc_frag(make_uint4(u0.x, u0.y, u1.x, u1.y), make_uint4(u2.x, u2.y, u3.x, u3.y));
#pragma unroll
                for (int j = 0; j < C; ++j) {
                    acc[c][j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b[j], acc[c][j]);
                }
            }
        }
    }
#pragma unroll
    for (int j = 0; j < C; ++j) {
        const int t = t0 + 16 * j;
        if (t < T) {
            const float f = *reinterpret_cast<const float *>(lo + (size_t)t * hc_lo_pitch() + HC_LO * 2);
            const uint8_t * x = xn + (size_t)t * hc_xn_pitch(E) + (size_t)e0 * 2;
            float o[8] = { 0, 0, 0, 0, 0, 0, 0, 0 }, d[8];
#pragma unroll
            for (int c = 0; c < HC_N; ++c) {
                const uint4 * y = reinterpret_cast<const uint4 *>(x + (size_t)c * E * 2);
                const uint4 y0 = y[0], y1 = y[1];
                const uint32_t v[8] = { y0.x, y0.y, y0.z, y0.w, y1.x, y1.y, y1.z, y1.w };
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    o[k] += (float)__builtin_bit_cast(moe_h2, v[k])[hi] * hc_sigm(acc[c][j][k] * f);
                }
            }
#pragma unroll
            for (int k = 0; k < 4; ++k) { // each half lane ends up with 8 neighbouring channels
                const float got = __uint_as_float(moe_pack_swap(__float_as_uint(hi ? o[k] : o[k + 4])));
                d[2 * k] = (hi ? got : o[k]) * scale;
                d[2 * k + 1] = (hi ? o[k + 4] : got) * scale;
            }
            float4 * p = reinterpret_cast<float4 *>(D + (size_t)t * E + e0 + 8 * hi);
            p[0] = make_float4(d[0], d[1], d[2], d[3]);
            p[1] = make_float4(d[4], d[5], d[6], d[7]);
            if (D16 != nullptr) { // the bf16 copy that later products would make for themselves, round to nearest even
                uint32_t h[4];
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const uint32_t a = __float_as_uint(d[2 * k]), b = __float_as_uint(d[2 * k + 1]);
                    h[k] = ((a + 0x7fffu + ((a >> 16) & 1u)) >> 16) | ((b + 0x7fffu + ((b >> 16) & 1u)) & 0xffff0000u);
                }
                *reinterpret_cast<uint4 *>(D16 + (size_t)t * E + e0 + 8 * hi) = make_uint4(h[0], h[1], h[2], h[3]);
            }
        }
    }
#else
    GGML_UNUSED(W); GGML_UNUSED(lo); GGML_UNUSED(xn); GGML_UNUSED(D); GGML_UNUSED(D16); GGML_UNUSED(E); GGML_UNUSED(T); GGML_UNUSED(scale); GGML_UNUSED(TB);
#endif
}
