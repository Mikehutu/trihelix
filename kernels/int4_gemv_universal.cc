// Universal Single-PDI Fused INT4 GEMV (v4 II=6 inner loop) for AMD XDNA 2 (AIE2P).
//
// ONE compiled .xclbin / PDI handles ALL (M, K) shapes (K in {512, 1024, 2048, 4096},
// arbitrary M divisible by 32 * m_input) with ZERO PDI context-switch reload!
//
// Runtime control header sits in the first 64 bytes of B (16 x int32, keeping x 64B-aligned):
//   b_hdr[0] = K (512 | 1024 | 2048 | 4096)
//   b_hdr[1] = m_input (16384 / K -> 32 | 16 | 8 | 4)
//   b_hdr[2] = c_iters_per_core (read by MLIR core_body loop!)
//   (const bfloat16 *)(b_hdr + 16) = x_in[0..K-1] (64-byte aligned!)
//
// Weight chunk A: always 9,216 bytes = 16,384 INT4 elements + 512 BF16 scales (exact IRON format).
// Output chunk C: 32 bfloat16 slots; first m_input slots written per chunk.

#define NOCPP

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#include "aie_kernel_utils.h"

#include <aie_api/aie.hpp>

template <uint32_t k_dim>
static inline void int4_matvec_v4_impl(uint32_t m,
                                       uint4 *__restrict a_in,
                                       const bfloat16 *__restrict x_in,
                                       bfloat16 *__restrict c_out)
{
    ::aie::set_rounding(aie::rounding_mode::conv_even);
    constexpr uint32_t G = 32;
    const uint32_t nib_bytes = k_dim / 2;
    const uint32_t n_groups = k_dim / G;
    const bfloat16 *__restrict sca =
        (const bfloat16 *)(a_in + m * nib_bytes);

    // Fused IEEE-754 Fix2Float + midpoint-8 centering (cuts Peano inner loop 21 -> 6 cycles!)
    const aie::accum<acc32, G> magic_add(aie::broadcast<int32, G>(0x4b010000));
    const aie::accum<accfloat, G> magic_sub8(aie::broadcast<float, G>(8454152.0f));

    for (uint32_t row = 0; row < m; row++) {
        aie::accum<accfloat, G> acc = aie::zeros<accfloat, G>();
        uint4 *__restrict pN = a_in + row * nib_bytes;
        const bfloat16 *__restrict pS = sca + row * n_groups;
        const bfloat16 *__restrict pX = x_in;

        AIE_PREPARE_FOR_PIPELINING
        AIE_LOOP_MIN_ITERATION_COUNT(n_groups)
        for (uint32_t g = 0; g < n_groups; g++) {
            aie::vector<uint4, G> I0 = aie::load_v<G>(pN);
            pN += G / 2;
            aie::vector<uint8, G> asInt8 = aie::unpack(I0);

            aie::accum<acc32, G> vint;
            vint.from_vector(asInt8, 0);
            vint = aie::add(vint, magic_add);
            aie::vector<bfloat16, G> w_centered =
                aie::sub(vint.template cast_to<accfloat>(), magic_sub8)
                    .template to_vector<bfloat16>();

            bfloat16 sf = *pS++;
            aie::vector<bfloat16, G> x_vec = aie::load_v<G>(pX);
            pX += G;
            aie::vector<bfloat16, G> xs_vec =
                aie::mul(x_vec, sf).template to_vector<bfloat16>();

            acc = aie::mac(acc, w_centered, xs_vec);
        }
        *c_out++ = static_cast<bfloat16>(aie::reduce_add(acc.template to_vector<float>()));
    }
}

extern "C" {

void int4_matvec_universal(uint4 *__restrict a_in,
                           const int32_t *__restrict b_hdr,
                           bfloat16 *__restrict c_out)
{
    const uint32_t k_dim = static_cast<uint32_t>(b_hdr[0]);
    const uint32_t m_in = static_cast<uint32_t>(b_hdr[1]);
    const bfloat16 *__restrict x_in = reinterpret_cast<const bfloat16 *>(b_hdr + 16);

    if (k_dim == 2048) {
        int4_matvec_v4_impl<2048>(m_in, a_in, x_in, c_out);
    } else if (k_dim == 512) {
        int4_matvec_v4_impl<512>(m_in, a_in, x_in, c_out);
    } else if (k_dim == 4096) {
        int4_matvec_v4_impl<4096>(m_in, a_in, x_in, c_out);
    } else {
        int4_matvec_v4_impl<1024>(m_in, a_in, x_in, c_out);
    }
}

} // extern "C"
