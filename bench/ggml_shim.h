// The few helpers that the expert kernels take from ggml-cuda (mmb.cu, MIT, the ggml authors), for the stand-alone benches.
// The tables of the IQ formats are inserted by the benches from ggml-common.h.
#define RDNA3 1
#ifndef FLT_MIN
#define FLT_MIN 1.17549435e-38f
#endif
#ifndef UINT32_MAX
#define UINT32_MAX 0xffffffffu
#endif
#define GGML_UNUSED(x) (void) (x)

// hipRTC keeps the fixed-width types in a namespace of its own
typedef signed char    int8_t;
typedef unsigned char  uint8_t;
typedef unsigned short uint16_t;
typedef int            int32_t;
typedef unsigned int   uint32_t;

typedef float v8f __attribute__((ext_vector_type(8)));
typedef int   mmb_i8_v8i __attribute__((ext_vector_type(8)));
typedef int   mmb_i8_frag_t __attribute__((ext_vector_type(4)));

__device__ __forceinline__ float mmb_h2f(uint16_t h) { return (float) __builtin_bit_cast(_Float16, h); }

__device__ __forceinline__ mmb_i8_v8i mmb_i8_wmma(mmb_i8_frag_t a, mmb_i8_frag_t b, mmb_i8_v8i c) {
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, b, c, false);
}

// 4 packed nibbles (low or high) through the IQ4_NL table to 4 int8
__device__ __forceinline__ uint32_t mmb_iq4nl_i4(const uint32_t q4, const bool hi_nib,
        const uint32_t t0, const uint32_t t1, const uint32_t t2, const uint32_t t3) {
    const uint32_t q    = hi_nib ? (q4 >> 4) : q4;
    const uint32_t q7   = q & 0x07070707u;
    const uint32_t v_lo = __builtin_amdgcn_perm(t1, t0, q7);
    const uint32_t v_hi = __builtin_amdgcn_perm(t3, t2, q7);
    return __builtin_amdgcn_perm(v_hi, v_lo, 0x03020100u | ((q & 0x08080808u) >> 1));
}
