// Qwen4's sparse attention for prompt batches over a q4_0 KV cache (HIP build).  Included by fattn-qsa3.cu.
//
// The attention is bound by memory, and the two F16 packages of fattn-qsa3.cu are 3.6 times the size of the cache they are made
// from.  The keys need no package at all: a lane wants 32 consecutive dims of one key, which is one block_q4_0.  The values are
// needed by dim with 16 keys side by side, so they get a package of the same 4 bits, transposed inside 4-key blocks:
//   data  [16, 8, n_kv/4*n_kvh] dwords, (r, w, n): dims 32w+r and 32w+16+r of the 4 keys; the nibble of key k and
//                                                  half t is at bit 16*(k&1) + 4*(k>>1) + 8*t
//   scale [4, 8, n_kv/4*n_kvh]  F16,    (k, w, n), after the data
// A nibble q becomes the F16 value q-8 by placing it in the mantissa of 16+q and subtracting 24, two values at a time,
// and the product with the block's scale rounds once: the same F16 bits as in the F16 packages.
//
// GGML_CUDA_QSA3_Q4=0    off: keys and values are unpacked to F16 first
typedef _Float16 qsa3_h2 __attribute__((ext_vector_type(2)));
typedef uint32_t qsa3_u4a2 __attribute__((ext_vector_type(4), aligned(2)));
typedef uint32_t qsa3_u1a2 __attribute__((aligned(2)));
static_assert(sizeof(block_q4_0) == 18, "qsa3 reads 18-byte Q4_0 blocks");

static __device__ __forceinline__ uint32_t qsa3_nib2(const uint32_t n6, const uint32_t scale2) {   // n6: nibbles at bits 6 and 22
    const qsa3_h2 x = __builtin_bit_cast(qsa3_h2, n6 | 0x4C004C00u);
    const qsa3_h2 c = {(_Float16) 24.0f, (_Float16) 24.0f};
    const qsa3_h2 y = (x - c) * __builtin_bit_cast(qsa3_h2, scale2);
    return __builtin_bit_cast(uint32_t, y);
}

static __global__ __launch_bounds__(256) void qsa3_pack_values_q4_t_kernel(
        const uint8_t * __restrict__ nat, uint32_t * __restrict__ data, uint32_t * __restrict__ scale, const int H, const int N) {
    const int q = N >> 2;
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= q * H * 32) return;
    const int r4 = t & 3, w = (t >> 2) & 7, rr = t >> 5;
    const int qq = rr % q, h = rr / q;
    const uint8_t * b0 = nat + (((size_t) (4 * qq) * H + h) * 8 + w) * 18;
    const size_t step = (size_t) H * 144;
    uint32_t x[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) { x[k] = *reinterpret_cast<const qsa3_u1a2 *>(b0 + k * step + 2 + 4 * r4); }
    uint32_t o[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t b01 = ((x[0] >> (8 * i)) & 0xFFu) | (((x[1] >> (8 * i)) & 0xFFu) << 16);
        const uint32_t b23 = ((x[2] >> (8 * i)) & 0xFFu) | (((x[3] >> (8 * i)) & 0xFFu) << 16);
        o[i] = (b01 & 0x000F000Fu) | ((b23 & 0x000F000Fu) << 4) | ((b01 & 0x00F000F0u) << 4) | ((b23 & 0x00F000F0u) << 8);
    }
    const size_t row = ((size_t) rr * 8 + w);
    *reinterpret_cast<uint4 *>(data + row * 16 + 4 * r4) = make_uint4(o[0], o[1], o[2], o[3]);
    if (r4 == 0) {
        uint32_t d[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) { d[k] = *reinterpret_cast<const uint16_t *>(b0 + k * step); }
        *reinterpret_cast<uint2 *>(scale + row * 2) = make_uint2(d[0] | (d[1] << 16), d[2] | (d[3] << 16));
    }
}

// 32 dims of one key: a block_q4_0
static __device__ __forceinline__ void qsa3_q4_keys(const uint8_t * __restrict__ b, const int hi, qsa3_frag_t * kf) {
    const uint32_t  d = *reinterpret_cast<const uint16_t *>(b), d2 = d | (d << 16);
    const qsa3_u4a2 x = *reinterpret_cast<const qsa3_u4a2 *>(b + 2);
    uint32_t o[2][8];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t a = (x[i] & 0xFFu) | ((x[i] & 0xFF00u) << 8), c = ((x[i] >> 16) & 0xFFu) | ((x[i] >> 8) & 0x00FF0000u);
        o[0][2*i]   = qsa3_nib2((a & 0x000F000Fu) << 6, d2);
        o[0][2*i+1] = qsa3_nib2((c & 0x000F000Fu) << 6, d2);
        o[1][2*i]   = qsa3_nib2((a & 0x00F000F0u) << 2, d2);
        o[1][2*i+1] = qsa3_nib2((c & 0x00F000F0u) << 2, d2);
    }
#pragma unroll
    for (int t = 0; t < 2; ++t) { kf[t] = qsa3_frag_row(reinterpret_cast<const uint16_t *>(o[t]), hi); }
}

// two dims of 16 values, from the transposed package: x and d hold the data and the scales of 4 blocks of 4 keys
static __device__ __forceinline__ void qsa3_q4_values(const uint32_t * x, const uint2 * d, const int hi, qsa3_frag_t * vf) {
    uint32_t o[2][8];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        o[0][2*j]   = qsa3_nib2((x[j] & 0x000F000Fu) << 6, d[j].x);
        o[0][2*j+1] = qsa3_nib2((x[j] & 0x00F000F0u) << 2, d[j].y);
        o[1][2*j]   = qsa3_nib2((x[j] & 0x0F000F00u) >> 2, d[j].x);
        o[1][2*j+1] = qsa3_nib2((x[j] & 0xF000F000u) >> 6, d[j].y);
    }
#pragma unroll
    for (int t = 0; t < 2; ++t) { vf[t] = qsa3_frag_row(reinterpret_cast<const uint16_t *>(o[t]), hi); }
}

// the F16 package of the keys from a q4_0 cache, for GGML_CUDA_QSA3_Q4=0
static __global__ __launch_bounds__(256) void qsa3_pack_keys_q4_0_kernel(
        const block_q4_0 * __restrict__ nat, uint16_t * __restrict__ pk, const int H, const int N) {
    const int q = N >> 2;
    const int total = H * q * 64;
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= total) return;
    const int n0 = t & 3;
    const int j  = (t >> 2) & 15;             // 16-elem chunk in [0, 15]; a block_q4_0 holds two: low nibbles, then high ones
    const int r  = t >> 6;
    const int qq = r % q;
    const int h  = r / q;
    const block_q4_0 * blk = nat + ((size_t) h + (size_t) H * (4 * qq + n0)) * 8 + (j >> 1);
    const float sc = __half2float(blk->d);
    const int   sh = (j & 1) << 2;
    uint32_t qs[4];
    memcpy(qs, blk->qs, sizeof(qs));
    uint16_t tmp[16];
#pragma unroll
    for (int a = 0; a < 16; ++a) { tmp[a] = qsa3_f2h(sc * (float) ((int) ((qs[a >> 2] >> (8 * (a & 3) + sh)) & 15u) - 8)); }
    uint16_t * d = pk + (size_t) 16 * n0 + (size_t) 64 * j + (size_t) 1024 * ((size_t) qq + (size_t) q * h);
    *reinterpret_cast<uint4 *>(d)     = *reinterpret_cast<const uint4 *>(tmp);
    *reinterpret_cast<uint4 *>(d + 8) = *reinterpret_cast<const uint4 *>(tmp + 8);
}
