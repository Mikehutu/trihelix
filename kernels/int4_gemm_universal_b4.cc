// Universal Single-PDI Batched INT4 GEMM (B in {1, 2, 3, 4}, zero-spill v4) for AMD XDNA 2 (AIE2P).
//
// Keeps magic constants in vector registers (not accumulator registers) so all 4 batch accumulators
// (acc0..acc3) + vint fit inside AIE2P's 6 accumulator registers with ZERO inner-loop spills!

#define NOCPP

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#include "aie_kernel_utils.h"

#include <aie_api/aie.hpp>

template <uint32_t k_dim>
static inline void int4_gemv_b1_impl(uint32_t m,
                                     uint4 *__restrict a_in,
                                     const bfloat16 *__restrict x_in,
                                     bfloat16 *__restrict c_out)
{
    ::aie::set_rounding(aie::rounding_mode::conv_even);
    constexpr uint32_t G = 32;
    const uint32_t nib_bytes = k_dim / 2;
    const uint32_t n_groups = k_dim / G;
    const bfloat16 *__restrict sca = (const bfloat16 *)(a_in + m * nib_bytes);

    const aie::vector<int32, G> v_magic_add = aie::broadcast<int32, G>(0x4b010000);
    const aie::vector<float, G> v_magic_sub8 = aie::broadcast<float, G>(8454152.0f);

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
            vint = aie::add(vint, v_magic_add);
            aie::vector<bfloat16, G> w_centered =
                aie::sub(vint.template cast_to<accfloat>(), v_magic_sub8)
                    .template to_vector<bfloat16>();

            bfloat16 sf = *pS++;
            aie::vector<bfloat16, G> w_sc = aie::mul(w_centered, sf).template to_vector<bfloat16>();
            aie::vector<bfloat16, G> x0 = aie::load_v<G>(pX); pX += G;
            acc = aie::mac(acc, w_sc, x0);
        }
        c_out[row] = static_cast<bfloat16>(aie::reduce_add(acc.template to_vector<float>()));
    }
}

template <uint32_t k_dim>
static inline void int4_gemm_b2_impl(uint32_t m,
                                     uint4 *__restrict a_in,
                                     const bfloat16 *__restrict x_in,
                                     bfloat16 *__restrict c_out)
{
    ::aie::set_rounding(aie::rounding_mode::conv_even);
    constexpr uint32_t G = 32;
    const uint32_t nib_bytes = k_dim / 2;
    const uint32_t n_groups = k_dim / G;
    const bfloat16 *__restrict sca = (const bfloat16 *)(a_in + m * nib_bytes);

    const aie::vector<int32, G> v_magic_add = aie::broadcast<int32, G>(0x4b010000);
    const aie::vector<float, G> v_magic_sub8 = aie::broadcast<float, G>(8454152.0f);

    for (uint32_t row = 0; row < m; row++) {
        aie::accum<accfloat, G> acc0 = aie::zeros<accfloat, G>();
        aie::accum<accfloat, G> acc1 = aie::zeros<accfloat, G>();
        uint4 *__restrict pN = a_in + row * nib_bytes;
        const bfloat16 *__restrict pS = sca + row * n_groups;
        const bfloat16 *__restrict pX0 = x_in;
        const bfloat16 *__restrict pX1 = x_in + k_dim;

        AIE_PREPARE_FOR_PIPELINING
        AIE_LOOP_MIN_ITERATION_COUNT(n_groups)
        for (uint32_t g = 0; g < n_groups; g++) {
            aie::vector<uint4, G> I0 = aie::load_v<G>(pN);
            pN += G / 2;
            aie::vector<uint8, G> asInt8 = aie::unpack(I0);

            aie::accum<acc32, G> vint;
            vint.from_vector(asInt8, 0);
            vint = aie::add(vint, v_magic_add);
            aie::vector<bfloat16, G> w_centered =
                aie::sub(vint.template cast_to<accfloat>(), v_magic_sub8)
                    .template to_vector<bfloat16>();

            bfloat16 sf = *pS++;
            aie::vector<bfloat16, G> w_sc = aie::mul(w_centered, sf).template to_vector<bfloat16>();

            aie::vector<bfloat16, G> x0 = aie::load_v<G>(pX0); pX0 += G;
            aie::vector<bfloat16, G> x1 = aie::load_v<G>(pX1); pX1 += G;
            acc0 = aie::mac(acc0, w_sc, x0);
            acc1 = aie::mac(acc1, w_sc, x1);
        }
        c_out[row]      = static_cast<bfloat16>(aie::reduce_add(acc0.template to_vector<float>()));
        c_out[32 + row] = static_cast<bfloat16>(aie::reduce_add(acc1.template to_vector<float>()));
    }
}

template <uint32_t k_dim>
static inline void int4_gemm_b3_impl(uint32_t m,
                                     uint4 *__restrict a_in,
                                     const bfloat16 *__restrict x_in,
                                     bfloat16 *__restrict c_out)
{
    ::aie::set_rounding(aie::rounding_mode::conv_even);
    constexpr uint32_t G = 32;
    const uint32_t nib_bytes = k_dim / 2;
    const uint32_t n_groups = k_dim / G;
    const bfloat16 *__restrict sca = (const bfloat16 *)(a_in + m * nib_bytes);

    const aie::vector<int32, G> v_magic_add = aie::broadcast<int32, G>(0x4b010000);
    const aie::vector<float, G> v_magic_sub8 = aie::broadcast<float, G>(8454152.0f);

    for (uint32_t row = 0; row < m; row++) {
        aie::accum<accfloat, G> acc0 = aie::zeros<accfloat, G>();
        aie::accum<accfloat, G> acc1 = aie::zeros<accfloat, G>();
        aie::accum<accfloat, G> acc2 = aie::zeros<accfloat, G>();
        uint4 *__restrict pN = a_in + row * nib_bytes;
        const bfloat16 *__restrict pS = sca + row * n_groups;
        const bfloat16 *__restrict pX0 = x_in;
        const bfloat16 *__restrict pX1 = x_in + k_dim;
        const bfloat16 *__restrict pX2 = x_in + 2 * k_dim;

        AIE_PREPARE_FOR_PIPELINING
        AIE_LOOP_MIN_ITERATION_COUNT(n_groups)
        for (uint32_t g = 0; g < n_groups; g++) {
            aie::vector<uint4, G> I0 = aie::load_v<G>(pN);
            pN += G / 2;
            aie::vector<uint8, G> asInt8 = aie::unpack(I0);

            aie::accum<acc32, G> vint;
            vint.from_vector(asInt8, 0);
            vint = aie::add(vint, v_magic_add);
            aie::vector<bfloat16, G> w_centered =
                aie::sub(vint.template cast_to<accfloat>(), v_magic_sub8)
                    .template to_vector<bfloat16>();

            bfloat16 sf = *pS++;
            aie::vector<bfloat16, G> w_sc = aie::mul(w_centered, sf).template to_vector<bfloat16>();

            aie::vector<bfloat16, G> x0 = aie::load_v<G>(pX0); pX0 += G;
            aie::vector<bfloat16, G> x1 = aie::load_v<G>(pX1); pX1 += G;
            aie::vector<bfloat16, G> x2 = aie::load_v<G>(pX2); pX2 += G;
            acc0 = aie::mac(acc0, w_sc, x0);
            acc1 = aie::mac(acc1, w_sc, x1);
            acc2 = aie::mac(acc2, w_sc, x2);
        }
        c_out[row]      = static_cast<bfloat16>(aie::reduce_add(acc0.template to_vector<float>()));
        c_out[32 + row] = static_cast<bfloat16>(aie::reduce_add(acc1.template to_vector<float>()));
        c_out[64 + row] = static_cast<bfloat16>(aie::reduce_add(acc2.template to_vector<float>()));
    }
}

template <uint32_t k_dim>
static inline void int4_gemm_b4_impl(uint32_t m,
                                     uint4 *__restrict a_in,
                                     const bfloat16 *__restrict x_in,
                                     bfloat16 *__restrict c_out)
{
    ::aie::set_rounding(aie::rounding_mode::conv_even);
    constexpr uint32_t G = 32;
    const uint32_t nib_bytes = k_dim / 2;
    const uint32_t n_groups = k_dim / G;
    const bfloat16 *__restrict sca = (const bfloat16 *)(a_in + m * nib_bytes);

    const aie::vector<int32, G> v_magic_add = aie::broadcast<int32, G>(0x4b010000);
    const aie::vector<float, G> v_magic_sub8 = aie::broadcast<float, G>(8454152.0f);

    for (uint32_t row = 0; row < m; row++) {
        aie::accum<accfloat, G> acc0 = aie::zeros<accfloat, G>();
        aie::accum<accfloat, G> acc1 = aie::zeros<accfloat, G>();
        aie::accum<accfloat, G> acc2 = aie::zeros<accfloat, G>();
        aie::accum<accfloat, G> acc3 = aie::zeros<accfloat, G>();
        uint4 *__restrict pN = a_in + row * nib_bytes;
        const bfloat16 *__restrict pS = sca + row * n_groups;
        const bfloat16 *__restrict pX0 = x_in;
        const bfloat16 *__restrict pX1 = x_in + k_dim;
        const bfloat16 *__restrict pX2 = x_in + 2 * k_dim;
        const bfloat16 *__restrict pX3 = x_in + 3 * k_dim;

        AIE_PREPARE_FOR_PIPELINING
        AIE_LOOP_MIN_ITERATION_COUNT(n_groups)
        for (uint32_t g = 0; g < n_groups; g++) {
            aie::vector<uint4, G> I0 = aie::load_v<G>(pN);
            pN += G / 2;
            aie::vector<uint8, G> asInt8 = aie::unpack(I0);

            aie::accum<acc32, G> vint;
            vint.from_vector(asInt8, 0);
            vint = aie::add(vint, v_magic_add);
            aie::vector<bfloat16, G> w_centered =
                aie::sub(vint.template cast_to<accfloat>(), v_magic_sub8)
                    .template to_vector<bfloat16>();

            bfloat16 sf = *pS++;
            aie::vector<bfloat16, G> w_sc = aie::mul(w_centered, sf).template to_vector<bfloat16>();

            aie::vector<bfloat16, G> x0 = aie::load_v<G>(pX0); pX0 += G;
            aie::vector<bfloat16, G> x1 = aie::load_v<G>(pX1); pX1 += G;
            aie::vector<bfloat16, G> x2 = aie::load_v<G>(pX2); pX2 += G;
            aie::vector<bfloat16, G> x3 = aie::load_v<G>(pX3); pX3 += G;
            acc0 = aie::mac(acc0, w_sc, x0);
            acc1 = aie::mac(acc1, w_sc, x1);
            acc2 = aie::mac(acc2, w_sc, x2);
            acc3 = aie::mac(acc3, w_sc, x3);
        }
        c_out[row]      = static_cast<bfloat16>(aie::reduce_add(acc0.template to_vector<float>()));
        c_out[32 + row] = static_cast<bfloat16>(aie::reduce_add(acc1.template to_vector<float>()));
        c_out[64 + row] = static_cast<bfloat16>(aie::reduce_add(acc2.template to_vector<float>()));
        c_out[96 + row] = static_cast<bfloat16>(aie::reduce_add(acc3.template to_vector<float>()));
    }
}

extern "C" {

void int4_gemm_universal_b4(uint4 *__restrict a_in,
                            const int32_t *__restrict b_hdr,
                            bfloat16 *__restrict c_out)
{
    const uint32_t k_dim = static_cast<uint32_t>(b_hdr[0]);
    const uint32_t m_in = static_cast<uint32_t>(b_hdr[1]);
    const uint32_t batch = static_cast<uint32_t>(b_hdr[3]);
    const bfloat16 *__restrict x_in = reinterpret_cast<const bfloat16 *>(b_hdr + 16);

    if (k_dim == 2048) {
        if (batch <= 1) {
            int4_gemv_b1_impl<2048>(m_in, a_in, x_in, c_out);
        } else if (batch == 2) {
            int4_gemm_b2_impl<2048>(m_in, a_in, x_in, c_out);
        } else if (batch == 3) {
            int4_gemm_b3_impl<2048>(m_in, a_in, x_in, c_out);
        } else {
            int4_gemm_b4_impl<2048>(m_in, a_in, x_in, c_out);
        }
    } else if (k_dim == 512) {
        if (batch <= 1) {
            int4_gemv_b1_impl<512>(m_in, a_in, x_in, c_out);
        } else {
            int4_gemm_b4_impl<512>(m_in, a_in, x_in, c_out);
        }
    } else if (k_dim == 4096) {
        if (batch <= 1) {
            int4_gemv_b1_impl<4096>(m_in, a_in, x_in, c_out);
        } else {
            int4_gemm_b2_impl<4096>(m_in, a_in, x_in, c_out);
        }
    } else {
        if (batch <= 1) {
            int4_gemv_b1_impl<1024>(m_in, a_in, x_in, c_out);
        } else {
            int4_gemm_b4_impl<1024>(m_in, a_in, x_in, c_out);
        }
    }
}

} // extern "C"
