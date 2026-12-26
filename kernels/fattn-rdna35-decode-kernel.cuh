// Flash attention for a few new tokens (answers, draft checks) over a q8_0 cache on RDNA 3.5: heads of 256, two query heads per KV head.
//
// One group of 256 threads per KV head.  A wave owns 32 of the 256 dimensions, a lane owns one cell of a block of 32 cells.
// - Only blocks with a visible cell are read, so a sliding window costs its own length and not the length of the ring that holds it.
// - Everything is fp32.  The signed bytes of the cache are read as unsigned ones (xor 0x80), because the hardware converts those directly;
//   the offset of 128 is subtracted from the finished sums.
// - Softmax runs along: the sums are kept relative to the largest score so far and rescaled when a larger one appears.
// - The result can also be left rotated and as Q8_1 blocks, the input of the output projection, which saves the launches for that.
//
// Needs rdna35_u4_a2 and rdna35_exp2() from fattn-rdna35-kernel.cuh.

__device__ __forceinline__ unsigned rdna35_ballot(const bool b) {
    return __builtin_amdgcn_ballot_w32(b);
}
__device__ __forceinline__ float rdna35_readlane(const float v, const int lane) {
    return __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(unsigned, v), lane));
}
__device__ __forceinline__ float rdna35_byte(const unsigned x, const int i) { // becomes v_cvt_f32_ubyte0..3
    return (float)((x >> (8 * i)) & 0xffu);
}

// The value that lane ^ X holds
template <int X> __device__ __forceinline__ float rdna35_lane_xor(const float v) {
    const unsigned u = __builtin_bit_cast(unsigned, v);
    unsigned r;
    if constexpr (X == 16) {
        r = __builtin_amdgcn_permlanex16(u, u, 0x76543210u, 0xfedcba98u, true, false);
    } else if constexpr (X == 8) {
        r = __builtin_amdgcn_permlane16(u, u, 0xfedcba98u, 0x76543210u, true, false);
    } else if constexpr (X == 4) {
        r = __builtin_amdgcn_permlane16(u, u, 0x32107654u, 0xba98fedcu, true, false);
    } else if constexpr (X == 2) {
        r = __builtin_amdgcn_permlane16(u, u, 0x54761032u, 0xdcfe98bau, true, false);
    } else {
        r = __builtin_amdgcn_permlane16(u, u, 0x67452301u, 0xefcdab89u, true, false);
    }
    return __builtin_bit_cast(float, r);
}
__device__ __forceinline__ float rdna35_wave_max(float v) {
    v = fmaxf(v, rdna35_lane_xor<16>(v));
    v = fmaxf(v, rdna35_lane_xor<8>(v));
    v = fmaxf(v, rdna35_lane_xor<4>(v));
    v = fmaxf(v, rdna35_lane_xor<2>(v));
    return fmaxf(v, rdna35_lane_xor<1>(v));
}
__device__ __forceinline__ float rdna35_wave_sum(float v) {
    v += rdna35_lane_xor<16>(v);
    v += rdna35_lane_xor<8>(v);
    v += rdna35_lane_xor<4>(v);
    v += rdna35_lane_xor<2>(v);
    return v + rdna35_lane_xor<1>(v);
}
// v[0] of lane i becomes the sum of v[i] over all lanes
template <int N> __device__ __forceinline__ void rdna35_wave_fold(float * v, const int lane) {
    if constexpr (N > 1) {
        constexpr int H = N / 2;
        const bool up = lane & H;
#pragma unroll
        for (int i = 0; i < H; i++) {
            const float keep = up ? v[i + H] : v[i], send = up ? v[i] : v[i + H];
            v[i] = keep + rdna35_lane_xor<H>(send);
        }
        rdna35_wave_fold<H>(v, lane);
    }
}
// One step of a Walsh-Hadamard transform over the lanes
template <int X> __device__ __forceinline__ float rdna35_wave_butterfly(const float v, const int lane) {
    const float w = rdna35_lane_xor<X>(v);
    return lane & X ? w - v : v + w;
}

// What a lane loads for its cell: 32 values of K and of V, their scales, and the cell's mask for every row
template <int R> struct rdna35_cell {
    rdna35_u4_a2 k[2], v[2];
    unsigned k_scale, v_scale;
    float mask[R];
};

// R: rows (new tokens) per group.  Launch: 256 threads, (n_head / 2, ceil(n_rows / R)) groups.
// Q: fp32, K and V: q8_0 (34 bytes per 32 values), mask: fp16, added to the scores, or nullptr, O: fp32 [n_rows][n_head][256].
// *s = bytes between rows / cells, *h = bytes between heads.
// rotated (R = 1 only, or nullptr): O after a 64-wide Walsh-Hadamard transform with factor 1/8
// q8_1 (or nullptr): the rotated output, or O without one, as blocks { fp16 d, fp16 d * sum, int8[32] } like quantize_q8_1 makes them
template <int R>
__device__ __forceinline__ void rdna35_fa_decode(const unsigned char * __restrict__ Q, const size_t qs, const size_t qh,
        const unsigned char * __restrict__ K, const size_t ks, const size_t kh, const unsigned char * __restrict__ V,
        const size_t vs, const size_t vh, const unsigned char * __restrict__ mask, const size_t ms, float * __restrict__ O,
        float * __restrict__ rotated, unsigned char * __restrict__ q8_1, const int n_rows, const int n_head, const int n_blocks,
        const float scale) {
    constexpr int MAX_BLOCKS = 1024, NQ = 2 * R; // NQ queries per group: two heads of R rows
    constexpr float LOG2E = 1.44269504088896340736f, HIDDEN = -1e30f;
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5, kv_head = blockIdx.x, row0 = blockIdx.y * R;
    __shared__ unsigned visible[MAX_BLOCKS];
    __shared__ float part[2][NQ][8]
                         [32]; // scores of one block, one part per wave; two sets, so that one barrier per block is enough

    auto mask_at = [&](const int r, const int cell) {
        const size_t row = min(row0 + r, n_rows - 1);
        return mask ? (float)*(const _Float16 *)(mask + row * ms + (size_t)cell * 2) : 0.f;
    };

    // Which blocks hold a cell that some row of this group sees
#pragma unroll 1
    for (int b = wave; b < n_blocks; b += 8) {
        bool any = false;
#pragma unroll
        for (int r = 0; r < R; r++) {
            any |= mask_at(r, b * 32 + lane) > HIDDEN;
        }
        const unsigned w = rdna35_ballot(any);
        if (lane == 0) {
            visible[b] = w;
        }
    }

    // This wave's 32 dimensions of every query, one per lane.  Scores are in units of log2.
    float query[NQ], query_offset[NQ];
#pragma unroll
    for (int q = 0; q < NQ; q++) {
        const size_t row = min(row0 + (q >> 1), n_rows - 1), head = kv_head * 2 + (q & 1);
        query[q] = *(const float *)(Q + row * qs + head * qh + (size_t)(wave * 32 + lane) * 4) * scale * LOG2E;
        query_offset[q] = 128.f * rdna35_wave_sum(query[q]);
    }
    __syncthreads();

    // The visible blocks in order; a chunk is 32 blocks, one per lane
    const int chunks = (n_blocks + 31) >> 5;
    auto chunk_bits = [&](const int c) {
        const int b = c * 32 + lane;
        return rdna35_ballot(b < n_blocks && visible[min(b, MAX_BLOCKS - 1)] != 0);
    };
    int total = 0;
#pragma unroll 1
    for (int c = 0; c < chunks; c++) {
        total += __builtin_popcount(chunk_bits(c));
    }
    int chunk = -1;
    unsigned bits = 0;
    auto next_block = [&]() -> int {
        while (!bits) {
            if (++chunk >= chunks) {
                return -1;
            }
            bits = chunk_bits(chunk);
        }
        const int b = __builtin_ctz(bits);
        bits &= bits - 1;
        return chunk * 32 + b;
    };
    const unsigned char * Kh = K + (size_t)kv_head * kh + wave * 34;
    const unsigned char * Vh = V + (size_t)kv_head * vh + wave * 34;
    auto load = [&](const int block, rdna35_cell<R> & c) {
        const int cell = block * 32 + lane;
        const unsigned char *k = Kh + (size_t)cell * ks, *v = Vh + (size_t)cell * vs;
        c.k[0] = *(const rdna35_u4_a2 *)(k + 2);
        c.k[1] = *(const rdna35_u4_a2 *)(k + 18);
        c.k_scale = *(const unsigned short *)k;
        c.v[0] = *(const rdna35_u4_a2 *)(v + 2);
        c.v[1] = *(const rdna35_u4_a2 *)(v + 18);
        c.v_scale = *(const unsigned short *)v;
#pragma unroll
        for (int r = 0; r < R; r++) {
            c.mask[r] = mask_at(r, cell);
        }
    };

    float acc[NQ][32], acc_offset[NQ], sum[NQ], top[NQ];
#pragma unroll
    for (int q = 0; q < NQ; q++) {
        acc_offset[q] = 0.f;
        sum[q] = 0.f;
        top[q] = HIDDEN;
#pragma unroll
        for (int d = 0; d < 32; d++) {
            acc[q][d] = 0.f;
        }
    }
    rdna35_cell<R> now, ahead; // the next block is on its way while this one is worked on
    if (total > 0) {
        load(next_block(), now);
    }
#pragma unroll 1
    for (int step = 0; step < total; step++) {
        const int block = next_block();
        if (block >= 0) {
            load(block, ahead);
        }
        const float k_scale = (float)__builtin_bit_cast(_Float16, (unsigned short)now.k_scale);
#pragma unroll
        for (int q = 0; q < NQ; q++) {
            float s = 0.f;
#pragma unroll
            for (int d = 0; d < 32; d++) {
                s = fmaf(rdna35_byte(now.k[d >> 4][(d >> 2) & 3] ^ 0x80808080u, d & 3), rdna35_readlane(query[q], d), s);
            }
            part[step & 1][q][wave][lane] = (s - query_offset[q]) * k_scale;
        }
        __syncthreads();
        const float v_scale = (float)__builtin_bit_cast(_Float16, (unsigned short)now.v_scale);
        float weight[NQ];
#pragma unroll
        for (int q = 0; q < NQ; q++) {
            float s = 0.f;
#pragma unroll
            for (int w = 0; w < 8; w++) {
                s += part[step & 1][q][w][lane];
            }
            const float m = now.mask[q >> 1];
            s = m > HIDDEN ? s + m * LOG2E : -3e38f;
            const float t = fmaxf(top[q], rdna35_wave_max(s)), f = rdna35_exp2(top[q] - t);
            top[q] = t;
            if (rdna35_ballot(f != 1.f)) {
                sum[q] *= f;
                acc_offset[q] *= f;
#pragma unroll
                for (int d = 0; d < 32; d++) {
                    acc[q][d] *= f;
                }
            }
            const float p = rdna35_exp2(s - t);
            sum[q] += p;
            weight[q] = p * v_scale;
            acc_offset[q] += weight[q];
        }
#pragma unroll
        for (int d = 0; d < 32; d++) {
            const float x = rdna35_byte(now.v[d >> 4][(d >> 2) & 3] ^ 0x80808080u, d & 3);
#pragma unroll
            for (int q = 0; q < NQ; q++) {
                acc[q][d] = fmaf(x, weight[q], acc[q][d]);
            }
        }
        now = ahead;
    }

    // Sum over the cells; afterwards a lane holds one dimension of the result
    float out[NQ];
    auto is_real = [&](const int q) { return row0 + (q >> 1) < n_rows; };
    auto block_of = [&](const int q) {
        return ((size_t)(row0 + (q >> 1)) * n_head + kv_head * 2 + (q & 1)) * 8 + wave;
    }; // 32 values each
#pragma unroll
    for (int q = 0; q < NQ; q++) {
        const float offset = 128.f * rdna35_wave_sum(acc_offset[q]), z = rdna35_wave_sum(sum[q]);
        rdna35_wave_fold<32>(acc[q], lane);
        out[q] = z > 0.f ? (acc[q][0] - offset) / z : 0.f;
        if (is_real(q)) {
            O[block_of(q) * 32 + lane] = out[q];
        }
    }
    if constexpr (R == 1) {
        if (rotated) { // 32 lanes, then two neighbouring waves
            __shared__ float turn[NQ][256];
#pragma unroll
            for (int q = 0; q < NQ; q++) {
                float v = out[q] * .125f;
                v = rdna35_wave_butterfly<1>(v, lane);
                v = rdna35_wave_butterfly<2>(v, lane);
                v = rdna35_wave_butterfly<4>(v, lane);
                v = rdna35_wave_butterfly<8>(v, lane);
                turn[q][wave * 32 + lane] = rdna35_wave_butterfly<16>(v, lane);
            }
            __syncthreads();
#pragma unroll
            for (int q = 0; q < NQ; q++) {
                const float x = turn[q][(wave & ~1) * 32 + lane], y = turn[q][(wave | 1) * 32 + lane];
                out[q] = wave & 1 ? x - y : x + y;
                rotated[block_of(q) * 32 + lane] = out[q];
            }
        }
    }
    if (q8_1) {
#pragma unroll
        for (int q = 0; q < NQ; q++) {
            const float d = rdna35_wave_max(fabsf(out[q])) / 127.f;
            const int x = d == 0.f ? 0 : (int)roundf(out[q] / d);
            const float n = rdna35_wave_sum((float)x);
            if (!is_real(q)) {
                continue;
            }
            unsigned char * y = q8_1 + block_of(q) * 36;
            ((signed char *)y)[4 + lane] = (signed char)x;
            if (lane == 0) {
                ((_Float16 *)y)[0] = (_Float16)d;
                ((_Float16 *)y)[1] = (_Float16)(d * n);
            }
        }
    }
}
