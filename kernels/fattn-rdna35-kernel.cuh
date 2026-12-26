// Flash attention over a q8_0 KV cache for gfx1150 (RDNA 3.5, wave32).  Device code only.
//
// Shapes: head size D = 256 or 512, any even number of query heads per KV head.
//
// One workgroup serves 64 query rows x 2 heads and has D threads:
//   D = 256:  8 waves = 2 heads x 4 row groups of 16
//   D = 512: 16 waves = 2 heads x 2 halves of the head x 4 row groups; the halves exchange partial scores through LDS
//
// How the data moves:
//   * Q stays in registers for the whole kernel.  gfx11 WMMA wants the full row in both wave halves, so each lane keeps its own
//     half and v_permlanex16 produces the other one when it is needed.
//   * K and V are dequantized once per workgroup, 32 cells at a time, into LDS.  D = 256 has room for both; D = 512 would need
//     64 KB for that, so K and V take turns in the same 32 KB.
//   * Softmax is online (running maximum and sum) in fp32; the two matrix products are fp16 WMMA with fp32 accumulation.
//   * Visibility is one bit per (row, cell).  Blocks of 32 cells that no row of the tile can see are skipped.
//
// Why some lines look odd: a wave of a 256-thread group has at most 256 VGPRs here, and the compiler likes to hoist cheap address
// math and mirrored copies of Q out of the loop, which fills them and spills to scratch.  rdna35_opaque() keeps such values inside
// the loop.  LDS addresses are split into a swizzled low part and an immediate offset for the same reason.  See docs/NOTES.md.

typedef unsigned rdna35_u4 __attribute__((ext_vector_type(4)));
typedef unsigned rdna35_u8 __attribute__((ext_vector_type(8)));
typedef float rdna35_f8 __attribute__((ext_vector_type(8)));
typedef _Float16 rdna35_h2 __attribute__((ext_vector_type(2)));
typedef _Float16 rdna35_h16 __attribute__((ext_vector_type(16)));
typedef unsigned rdna35_u4_a2 __attribute__((ext_vector_type(4), aligned(2)));

// c + a * b for 16x16x16 fp16 fragments
__device__ __forceinline__ rdna35_f8 rdna35_wmma(const rdna35_u8 a, const rdna35_u8 b, const rdna35_f8 c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(__builtin_bit_cast(rdna35_h16, a), __builtin_bit_cast(rdna35_h16, b), c);
}

// the value of the same lane in the other half of the wave
__device__ __forceinline__ unsigned rdna35_swap(const unsigned v) {
    return __builtin_amdgcn_permlanex16(v, v, 0x76543210u, 0xfedcba98u, true, false);
}
__device__ __forceinline__ float rdna35_swapf(const float v) {
    return __builtin_bit_cast(float, rdna35_swap(__builtin_bit_cast(unsigned, v)));
}

__device__ __forceinline__ float rdna35_exp2(const float x) {
    float r;
    asm("v_exp_f32 %0, %1" : "=v"(r) : "v"(x));
    return r;
}

__device__ __forceinline__ unsigned rdna35_pack(const float a, const float b) {
    const rdna35_h2 h = { (_Float16)a, (_Float16)b };
    return __builtin_bit_cast(unsigned, h);
}

// hides a value from loop-invariant code motion
template <class T> __device__ __forceinline__ T rdna35_opaque(T v) {
    asm volatile("" : "+v"(v));
    return v;
}

// Two of the four int8 in x (already xor 0x80, so 0..255) times two scales.
// Byte b glued to 0x64 is the fp16 number 1024 + b, so subtracting 1152 gives b - 128 exactly.
__device__ __forceinline__ unsigned rdna35_dequant(const unsigned x, const bool high, const rdna35_h2 scale) {
    const unsigned h = __builtin_amdgcn_perm(0x64646464u, x, high ? 0x04030402u : 0x04010400u);
    const rdna35_h2 c = { (_Float16)-1152.f, (_Float16)-1152.f };
    return __builtin_bit_cast(unsigned, (__builtin_bit_cast(rdna35_h2, h) + c) * scale);
}

// Visibility bits from positions: row r sees cell i when lo[r] <= pos[i] <= hi[r]; an empty cell has pos = INT_MIN.
// pos == nullptr means that everything is visible.  Runs with 256 threads on a grid of (blocks / 32, tiles).
//   bits[row * n_blocks + block]  = 32 visibility bits
//   state[tile][chunk of 32 blocks] = { blocks with a visible cell, blocks with a hidden cell }
__device__ __forceinline__ void rdna35_fa_mask(const int * __restrict__ pos, const int * __restrict__ lo,
        const int * __restrict__ hi, unsigned * __restrict__ bits, unsigned * __restrict__ state, const int n_rows,
        const int n_blocks) {
    __shared__ unsigned any_visible, any_hidden;
    __shared__ int cell_pos[1024];
    const int tid = threadIdx.x, tile = blockIdx.y, chunk = blockIdx.x;
    if (tid == 0) {
        any_visible = 0;
        any_hidden = 0;
    }
#pragma unroll
    for (int u = tid; u < 1024; u += 256) {
        const int i = chunk * 1024 + u;
        cell_pos[u] = i < n_blocks * 32 ? (pos ? pos[i] : 0) : (int)0x80000000;
    }
    __syncthreads();
    unsigned visible = 0, hidden = 0;
#pragma unroll 1
    for (int u = tid; u < 2048; u += 256) {
        const int b = u & 31, row = tile * 64 + (u >> 5), block = chunk * 32 + b;
        if (block >= n_blocks) {
            continue;
        }
        const int l = pos ? lo[min(row, n_rows - 1)] : 0, h = pos ? hi[min(row, n_rows - 1)] : 0;
        unsigned w = 0;
#pragma unroll 8
        for (int i = 0; i < 32; i++) {
            const int p = cell_pos[b * 32 + i];
            w |= (unsigned)(p >= l && p <= h) << i;
        }
        bits[(size_t)row * n_blocks + block] = w;
        if (w) {
            visible |= 1u << b;
        }
        if (~w) {
            hidden |= 1u << b;
        }
    }
    if (visible) {
        __atomic_fetch_or(&any_visible, visible, __ATOMIC_RELAXED);
    }
    if (hidden) {
        __atomic_fetch_or(&any_hidden, hidden, __ATOMIC_RELAXED);
    }
    __syncthreads();
    if (tid == 0) {
        const int at = (tile * ((n_blocks + 31) / 32) + chunk) * 2;
        state[at] = any_visible;
        state[at + 1] = any_hidden;
    }
}

// Q: fp32, K and V: q8_0 (34 bytes per 32 values), O: fp32 [n_rows][n_head][D].
// *s = bytes between rows / cells, *h = bytes between heads.  Launch: D threads, tiles * n_head / 2 groups.
template <int D>
__device__ __forceinline__ void rdna35_fa(const unsigned char * __restrict__ Q, const size_t qs, const size_t qh,
        const unsigned char * __restrict__ K, const size_t ks, const size_t kh, const unsigned char * __restrict__ V,
        const size_t vs, const size_t vh, const unsigned * __restrict__ bits, const unsigned * __restrict__ state,
        float * __restrict__ O, const int n_rows, const int n_blocks, const int n_head, const int heads_per_kv, const float scale) {
    static_assert(D == 256 || D == 512, "unsupported head size");
    constexpr bool SPLIT = D == 512; // the head is split over two groups of four waves
    constexpr int HEADS = 2;

    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31, l16 = lane & 15, half = lane >> 4;
    const int row_group = wave & 3, part = SPLIT ? (wave >> 2) & 1 : 0, head_in_group = SPLIT ? wave >> 3 : wave >> 2;
    const int tiles = (n_rows + 63) >> 6, group = blockIdx.x, tile = group % tiles, head0 = group / tiles * HEADS;
    const int head = head0 + head_in_group, dim0 = part * 256;
    const int row0 = tile * 64 + row_group * 16 + l16, row = min(row0, n_rows - 1);
    const unsigned char * Kh = K + (size_t)(head0 / heads_per_kv) * kh;
    const unsigned char * Vh = V + (size_t)(head0 / heads_per_kv) * vh;

    // K: 32 cells x D / 8 quads of fp16 pairs.  V: D dims x 16 pairs of cells.  Both are swizzled (xor on the low part of the
    // address) so that neighbouring lanes read different LDS banks.
    union kv_block {
        rdna35_u4 quads[32 * (D / 8)];
        unsigned words[D * 16];
    };
    __shared__ kv_block lds_k;
    __shared__ kv_block lds_v_own; // not referenced, and so not allocated, when SPLIT
    kv_block & lds_v = SPLIT ? lds_k : lds_v_own;
    __shared__ float lds_scores[SPLIT ? HEADS : 1][SPLIT ? 2 : 1][SPLIT ? 4 : 1][32][16];

    // 16 rows x 256 dims of Q as fp16 pairs: q[j][i] holds dims 32 * j + 16 * half + 2 * i and + 1
    unsigned q[8][8];
    {
        const uint4 * p = (const uint4 *)(Q + (size_t)row * qs + (size_t)head * qh) + dim0 / 4;
#pragma unroll
        for (int j = 0; j < 8; j++) {
#pragma unroll
            for (int i = 0; i < 4; i++) {
                const float4 f = __builtin_bit_cast(float4, p[(2 * j + half) * 4 + i]);
                q[j][2 * i] = rdna35_pack(f.x, f.y);
                q[j][2 * i + 1] = rdna35_pack(f.z, f.w);
            }
        }
    }

    // Every thread dequantizes 32 values of K: 2 x 16 bytes of one q8_0 block, for one cell.
    rdna35_u4 k_raw[2], v_raw[2];
    unsigned k_scale, v_scale;
    auto load_k = [&](const int block) {
        const unsigned u = rdna35_opaque(tid), b = u % (D / 32), cell = u / (D / 32);
        const unsigned char * p = Kh + (size_t)(block * 32) * ks + (size_t)(cell * (unsigned)ks + b * 34);
        k_raw[0] = *(const rdna35_u4_a2 *)(p + 2);
        k_raw[1] = *(const rdna35_u4_a2 *)(p + 18);
        k_scale = *(const unsigned short *)p;
    };
    auto store_k = [&] {
        const unsigned u = rdna35_opaque(tid);
        const int b = u % (D / 32), cell = u / (D / 32);
        char * base = (char *)lds_k.quads + cell * (D / 8) * 16 + (b >> 1) * 128;
        const int swizzle = rdna35_opaque(((cell & 7) ^ ((b & 1) * 4)) * 16);
        const rdna35_h2 scale2 = __builtin_bit_cast(rdna35_h2, k_scale | (k_scale << 16));
#pragma unroll
        for (int m = 0; m < 2; m++) {
            const unsigned x[4] = { k_raw[m][0] ^ 0x80808080u, k_raw[m][1] ^ 0x80808080u, k_raw[m][2] ^ 0x80808080u,
                k_raw[m][3] ^ 0x80808080u };
#pragma unroll
            for (int z = 0; z < 2; z++) {
                *(rdna35_u4 *)(base + (swizzle ^ ((m * 2 + z) * 16))) =
                        rdna35_u4{ rdna35_dequant(x[2 * z], false, scale2), rdna35_dequant(x[2 * z], true, scale2),
                            rdna35_dequant(x[2 * z + 1], false, scale2), rdna35_dequant(x[2 * z + 1], true, scale2) };
            }
        }
    };
    // ... and 16 dims of V for two neighbouring cells, stored transposed.
    auto load_v = [&](const int block) {
        const unsigned u = rdna35_opaque(tid), hb = u % (D / 16), pair = u / (D / 16);
        const unsigned at_scale = 2 * pair * (unsigned)vs + (hb >> 1) * 34, at_data = at_scale + (hb & 1) * 16 + 2;
        const unsigned char * v0 = Vh + (size_t)(block * 32) * vs;
        const unsigned char * v1 = v0 + vs;
        v_raw[0] = *(const rdna35_u4_a2 *)(v0 + (size_t)at_data);
        v_raw[1] = *(const rdna35_u4_a2 *)(v1 + (size_t)at_data);
        v_scale = *(const unsigned short *)(v0 + (size_t)at_scale) |
                  ((unsigned)*(const unsigned short *)(v1 + (size_t)at_scale) << 16);
    };
    auto store_v = [&] {
        const unsigned u = rdna35_opaque(tid);
        const int hb = u % (D / 16), pair = u / (D / 16);
        char * base = (char *)lds_v.words + hb * 1024 + (pair & 3) * 4;
        const int swizzle = rdna35_opaque(((pair >> 2) ^ ((hb & 1) * 2)) * 16);
        const rdna35_h2 scale2 = __builtin_bit_cast(rdna35_h2, v_scale);
#pragma unroll
        for (int m = 0; m < 4; m++) {
            const unsigned a = __builtin_amdgcn_perm(v_raw[1][m], v_raw[0][m], 0x05010400u) ^ 0x80808080u;
            const unsigned b = __builtin_amdgcn_perm(v_raw[1][m], v_raw[0][m], 0x07030602u) ^ 0x80808080u;
            const unsigned r[4] = { rdna35_dequant(a, false, scale2), rdna35_dequant(a, true, scale2),
                rdna35_dequant(b, false, scale2), rdna35_dequant(b, true, scale2) };
#pragma unroll
            for (int n = 0; n < 4; n++) {
                const int d = 4 * m + n, w = (((d >> 1) & 3) ^ (d >> 3)) * 16;
                *(unsigned *)(base + (swizzle ^ w) + d * 64) = r[n];
            }
        }
    };

    // next block with a visible cell; bit 30 = some of its cells are hidden from some row
    const int chunks = (n_blocks + 31) >> 5;
    const unsigned * tile_state = state + (size_t)tile * chunks * 2;
    int chunk = 0;
    unsigned visible = tile_state[0], hidden = tile_state[1];
    auto next_block = [&]() -> int {
        while (!visible) {
            if (++chunk >= chunks) {
                return -1;
            }
            visible = tile_state[2 * chunk];
            hidden = tile_state[2 * chunk + 1];
        }
        const int b = __builtin_ctz(visible);
        visible &= visible - 1;
        return (chunk * 32 + b) | (((hidden >> b) & 1) << 30);
    };

    rdna35_f8 acc[16] = {};
    float running_max = -1e30f, sum = 0;
    const float scale_log2 = scale * 1.44269504088896340736f; // exp(x) = exp2(x * log2(e))

    int current = next_block();
#pragma unroll 1
    while (current >= 0) {
        const int block = current & 0xffffff;
        const bool partial = (current >> 30) & 1;
        load_k(block);
        store_k();
        __syncthreads();

        // scores of 16 rows x 32 cells; element g of half h is cell 2 * g + h
        rdna35_f8 s[2] = {};
        const int k_lane = rdna35_opaque(l16), k_swizzle = (k_lane & 7) * 16;
        const char * k_base = (const char *)lds_k.quads + k_lane * (D / 8) * 16 + (dim0 / 8) * 16;
#pragma unroll
        for (int j = 0; j < 8; j++) {
            rdna35_u8 q0, q1; // dims 32 * j .. + 15 and + 16 .. + 31, complete in both halves
#pragma unroll
            for (int i = 0; i < 8; i++) {
                const unsigned own = rdna35_opaque(q[j][i]), other = rdna35_swap(own);
                q0[i] = half ? other : own;
                q1[i] = half ? own : other;
            }
#pragma unroll
            for (int h = 0; h < 2; h++) {
                const int quad = (2 * j + h) * 2;
                const char * k0 = k_base + (k_swizzle ^ ((quad & 7) * 16));
                const char * k1 = k_base + (k_swizzle ^ ((quad & 7) * 16 + 16));
#pragma unroll
                for (int b = 0; b < 2; b++) {
                    const int offset = b * 16 * (D / 8) * 16 + (quad & ~7) * 16;
                    const rdna35_u4 a0 = *(const rdna35_u4 *)(k0 + offset), a1 = *(const rdna35_u4 *)(k1 + offset);
                    const rdna35_u8 k = { a0[0], a0[1], a0[2], a0[3], a1[0], a1[1], a1[2], a1[3] };
                    s[b] = rdna35_wmma(k, h ? q1 : q0, s[b]);
                }
            }
        }
        if constexpr (SPLIT) {
#pragma unroll
            for (int b = 0; b < 2; b++) {
#pragma unroll
                for (int g = 0; g < 8; g++) {
                    lds_scores[head_in_group][part][row_group][lane][b * 8 + g] = s[b][g];
                }
            }
            __syncthreads();
#pragma unroll
            for (int b = 0; b < 2; b++) {
#pragma unroll
                for (int g = 0; g < 8; g++) {
                    s[b][g] += lds_scores[head_in_group][1 - part][row_group][lane][b * 8 + g];
                }
            }
        }

        load_v(block);
        const int next = next_block();
        store_v();

        // online softmax: rescale what is accumulated when the maximum grows
#pragma unroll
        for (int b = 0; b < 2; b++) {
#pragma unroll
            for (int g = 0; g < 8; g++) {
                s[b][g] *= scale_log2;
            }
        }
        if (partial) {
            const unsigned w = bits[(size_t)block + (size_t)((unsigned)rdna35_opaque(row0) * (unsigned)n_blocks)] >> half;
#pragma unroll
            for (int b = 0; b < 2; b++) {
#pragma unroll
                for (int g = 0; g < 8; g++) {
                    s[b][g] = (w >> (b * 16 + 2 * g)) & 1u ? s[b][g] : -3e38f;
                }
            }
        }
        float m = s[0][0];
#pragma unroll
        for (int b = 0; b < 2; b++) {
#pragma unroll
            for (int g = 0; g < 8; g++) {
                m = __builtin_fmaxf(m, s[b][g]);
            }
        }
        m = __builtin_fmaxf(running_max, __builtin_fmaxf(m, rdna35_swapf(m)));
        const float rescale = rdna35_exp2(running_max - m);
        running_max = m;
        if (__builtin_amdgcn_ballot_w32(rescale != 1.f)) {
            sum *= rescale;
#pragma unroll
            for (int c = 0; c < 16; c++) {
#pragma unroll
                for (int g = 0; g < 8; g++) {
                    acc[c][g] *= rescale;
                }
            }
        }
        rdna35_u8 p[2]; // probabilities as fp16, cells in order, complete in both halves
        float local_sum = 0;
#pragma unroll
        for (int b = 0; b < 2; b++) {
#pragma unroll
            for (int j = 0; j < 4; j++) {
                const float p0 = rdna35_exp2(s[b][2 * j] - m), p1 = rdna35_exp2(s[b][2 * j + 1] - m);
                local_sum += p0 + p1;
                const unsigned own = rdna35_pack(p0, p1), other = rdna35_swap(own);
                const unsigned even = half ? other : own, odd = half ? own : other;
                p[b][2 * j] = (even & 0xffffu) | (odd << 16);
                p[b][2 * j + 1] = (even >> 16) | (odd & 0xffff0000u);
            }
        }
        sum += local_sum + rdna35_swapf(local_sum);
        __syncthreads();

        const int v_lane = rdna35_opaque(l16), v_swizzle = (((v_lane >> 1) & 3) ^ (v_lane >> 3)) * 16;
        const char * v_base = (const char *)lds_v.quads + (dim0 + v_lane) * 64;
#pragma unroll
        for (int b = 0; b < 2; b++) {
#pragma unroll
            for (int c = 0; c < 16; c++) {
                const int x = ((2 * b) ^ ((c & 1) * 2)) * 16;
                const rdna35_u4 a0 = *(const rdna35_u4 *)(v_base + (v_swizzle ^ x) + c * 1024);
                const rdna35_u4 a1 = *(const rdna35_u4 *)(v_base + (v_swizzle ^ (x + 16)) + c * 1024);
                const rdna35_u8 v = { a0[0], a0[1], a0[2], a0[3], a1[0], a1[1], a1[2], a1[3] };
                acc[c] = rdna35_wmma(v, p[b], acc[c]);
            }
        }
        if constexpr (SPLIT) {
            __syncthreads(); // the same LDS takes K of the next block
        }
        current = next;
    }

    const float inv = sum > 0 ? 1.f / sum : 0.f;
#pragma unroll
    for (int c = 0; c < 16; c++) {
        float own[8], other[8];
#pragma unroll
        for (int g = 0; g < 8; g++) {
            own[g] = acc[c][g] * inv;
            other[g] = rdna35_swapf(own[g]);
        }
        if (row0 < n_rows) {
            float4 * o = (float4 *)(O + ((size_t)row0 * n_head + head) * D + dim0 + c * 16 + half * 8);
            if (half) {
                o[0] = make_float4(other[4], own[4], other[5], own[5]);
                o[1] = make_float4(other[6], own[6], other[7], own[7]);
            } else {
                o[0] = make_float4(own[0], other[0], own[1], other[1]);
                o[1] = make_float4(own[2], other[2], own[3], other[3]);
            }
        }
    }
}
