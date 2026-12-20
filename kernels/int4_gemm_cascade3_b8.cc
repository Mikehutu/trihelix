// Universal Single-PDI Compute-Bound Batched B=8 INT4xINT8 GEMM for Cascade-3 on AMD XDNA 2 (AIE2P).
//
// Uses AIE2P native `aie::mmul<4, 16, 8, uint8, int8>` 2D matrix tensor units across ALL
// Cascade-3 K dimensions {1856, 2688, 3712, 4096} in ONE shared PDI!
//
// Universal A chunk: 12,096 bytes (64B-aligned; depth=2 = 24,192 B).
// Universal B slot:  36,928 bytes (B_SLOT_I32 = 9232, depth=1).
// Universal C slot:  64 bf16 = 128 B (max m_input=8 x 8 tokens, depth=2 = 256 B).
// Total L1 static SRAM = 61,376 B (+ 2,048 B stack = 63,424 B / 65,536 B).
//
// `B_in` layout (`B_SLOT_I32 = 9232` i32 = 36,928 B):
//   [0..15]         : header [0]=K, [1]=m_input, [2]=c_iters_per_core
//   [64..32831]     : int8 activations: group g (0..K/32-1), half_k kh (0..1), 128B = 16x8 row-major [k_local 0..15][tok 0..7]
//   [32832..34879]  : bf16 per-32 group scales: [g * 8 + tok]
//   [34880..36927]  : int16 zero-point bias8: 8 * sum_{k=0..31} x_i8[g, k, tok]

#define NOCPP

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#include "aie_kernel_utils.h"

#include <aie_api/aie.hpp>

using MMUL4168 = aie::mmul<4, 16, 8, uint8, int8>;

template <typename T, unsigned N>
static inline aie::vector<T, N * 4> concat4(const aie::vector<T, N> &a,
                                            const aie::vector<T, N> &b,
                                            const aie::vector<T, N> &c,
                                            const aie::vector<T, N> &d)
{
    return aie::concat(aie::concat(a, b), aie::concat(c, d));
}

template <uint32_t k_dim>
static inline void int4_gemm_b8_c3_impl(uint32_t m,
                                        uint4 *__restrict a_in,
                                        const int8 *__restrict b_i8,
                                        const bfloat16 *__restrict b_scale,
                                        const int16 *__restrict b_bias8,
                                        bfloat16 *__restrict c_out)
{
    ::aie::set_rounding(aie::rounding_mode::conv_even);
    constexpr uint32_t G = 32;
    const uint32_t nib_bytes = k_dim / 2;
    const uint32_t n_groups = k_dim / G;
    const bfloat16 *__restrict sca = (const bfloat16 *)(a_in + m * nib_bytes);

    for (uint32_t r0 = 0; r0 < m; r0 += 4) {
        aie::accum<accfloat, 32> acc0 = aie::zeros<accfloat, 32>();

        uint4 *__restrict pN0 = a_in + (r0 + 0) * nib_bytes;
        uint4 *__restrict pN1 = a_in + (r0 + 1) * nib_bytes;
        uint4 *__restrict pN2 = a_in + (r0 + 2) * nib_bytes;
        uint4 *__restrict pN3 = a_in + (r0 + 3) * nib_bytes;

        const bfloat16 *__restrict pS0 = sca + (r0 + 0) * n_groups;
        const bfloat16 *__restrict pS1 = sca + (r0 + 1) * n_groups;
        const bfloat16 *__restrict pS2 = sca + (r0 + 2) * n_groups;
        const bfloat16 *__restrict pS3 = sca + (r0 + 3) * n_groups;

        const int8 *__restrict pB = b_i8;
        const bfloat16 *__restrict pBs = b_scale;
        const int16 *__restrict pBb = b_bias8;

        AIE_PREPARE_FOR_PIPELINING
        AIE_LOOP_MIN_ITERATION_COUNT(n_groups)
        for (uint32_t g = 0; g < n_groups; g++) {
            aie::vector<uint8, 32> u0 = aie::unpack(aie::load_v<32>(pN0)); pN0 += 16;
            aie::vector<uint8, 32> u1 = aie::unpack(aie::load_v<32>(pN1)); pN1 += 16;
            aie::vector<uint8, 32> u2 = aie::unpack(aie::load_v<32>(pN2)); pN2 += 16;
            aie::vector<uint8, 32> u3 = aie::unpack(aie::load_v<32>(pN3)); pN3 += 16;

            MMUL4168 mm0;
            {
                aie::vector<uint8, 64> a_lo = concat4(
                    u0.extract<16>(0), u1.extract<16>(0), u2.extract<16>(0), u3.extract<16>(0));
                mm0.mul(a_lo, aie::load_v<128>(pB)); pB += 128;
            }
            {
                aie::vector<uint8, 64> a_hi = concat4(
                    u0.extract<16>(1), u1.extract<16>(1), u2.extract<16>(1), u3.extract<16>(1));
                mm0.mac(a_hi, aie::load_v<128>(pB)); pB += 128;
            }

            aie::vector<int32, 8> bb0 = aie::unpack(aie::load_v<8>(pBb)); pBb += 8;
            aie::vector<int32, 32> bias0 = concat4(bb0, bb0, bb0, bb0);
            aie::vector<float, 32> d0_f = aie::to_float(aie::sub(mm0.to_vector<int32>(), bias0));

            aie::vector<bfloat16, 8> bs0 = aie::load_v<8>(pBs); pBs += 8;
            const bfloat16 s0 = *pS0++;
            const bfloat16 s1 = *pS1++;
            const bfloat16 s2 = *pS2++;
            const bfloat16 s3 = *pS3++;
            aie::vector<float, 32> sc0 = concat4(
                aie::mul(bs0, s0).template to_vector<float>(),
                aie::mul(bs0, s1).template to_vector<float>(),
                aie::mul(bs0, s2).template to_vector<float>(),
                aie::mul(bs0, s3).template to_vector<float>());

            acc0 = aie::mac(acc0, d0_f, sc0);
        }

        aie::vector<bfloat16, 32> out0 = acc0.template to_vector<bfloat16>();
        aie::store_v(c_out + r0 * 8, out0);
    }
}

extern "C" {

void int4_gemm_cascade3_b8(uint8_t *__restrict a_in,
                           const int32_t *__restrict b_pkt,
                           bfloat16 *__restrict c_out)
{
    const uint32_t K = static_cast<uint32_t>(b_pkt[0]);
    const uint32_t m_input = static_cast<uint32_t>(b_pkt[1]);
    const int8 *__restrict b_i8 = reinterpret_cast<const int8 *>(b_pkt + 16);
    const bfloat16 *__restrict b_scale = reinterpret_cast<const bfloat16 *>(b_pkt + 16 + 8192);
    const int16 *__restrict b_bias8 = reinterpret_cast<const int16 *>(b_pkt + 16 + 8192 + 512);
    uint4 *__restrict a_u4 = reinterpret_cast<uint4 *>(a_in);

    if (K == 2688) {
        int4_gemm_b8_c3_impl<2688>(m_input, a_u4, b_i8, b_scale, b_bias8, c_out);
    } else if (K == 4096) {
        int4_gemm_b8_c3_impl<4096>(m_input, a_u4, b_i8, b_scale, b_bias8, c_out);
    } else if (K == 3712) {
        int4_gemm_b8_c3_impl<3712>(m_input, a_u4, b_i8, b_scale, b_bias8, c_out);
    } else {
        int4_gemm_b8_c3_impl<1856>(m_input, a_u4, b_i8, b_scale, b_bias8, c_out);
    }
}

} // extern "C"
