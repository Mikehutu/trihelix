# TriHelix Custom AIE2P (XDNA 2) IRON Kernels

This directory contains the custom **AMD XDNA 2 (AIE2P) IRON / MLIR-AIE** kernel sources and build scripts used by TriHelix:

- `int4_gemm_universal_b4.cc` + `build_universal_b4.py` — Universal `B=4` INT4 GEMM kernel (`universal_int4_b4.xclbin` + `txn_b4_*.bin`)
- `int4_gemm_universal_b16.cc` + `build_universal_b16.py` — Universal `B=16` INT4 GEMM kernel (`universal_int4_b16.xclbin` + `txn_b16_*.bin`)
- `int4_gemv_universal.cc` + `build_universal.py` — Universal `B=1` INT4 GEMV kernel
- `int4_gemv_cascade3.cc` + `build_cascade3_b1.py` — Single-PDI `B=1` INT4 × BF16 GEMV kernel for `Nemotron-Cascade-3-30B-A3B` (`universal_cascade3_b1.xclbin` + 14 `txn_c3_b1_*.bin`, `K ∈ {1856, 2688, 3712, 4096}`, including `k2688_m16384` for chunked LM head dispatch)
- `int4_gemm_cascade3_b8.cc` + `build_cascade3_b8.py` — Single-PDI `B=8` INT4 × INT8 GEMM kernel (`aie::mmul<4,16,8,uint8,int8>`) for `Nemotron-Cascade-3-30B-A3B` (`universal_cascade3_b8.xclbin` + 13 `txn_c3_b8_*.bin`)
- `aie_kernel_utils.h` — AIE2P kernel utility header (Apache-2.0)

> **IP Notice:** TriHelix uses **zero** proprietary third-party NPU kernels. All `.xclbin` / `.bin` artifacts in TriHelix releases are compiled from these open-source AIE2P IRON sources.

## Building Kernels

1. Install an AMD `mlir-aie` / `fastflow-sdk` Python environment with `peano` (`llvm-aie`) on `PATH`.
2. Run the universal builders:
   ```bash
   python build_universal_b4.py
   python build_universal_b16.py
   ```
3. To build the Cascade-3 `B=1` and `B=8` kernels, run:
   ```bash
   python build_cascade3_b1.py
   python build_cascade3_b8.py
   ```
4. Place the resulting `.xclbin` and `txn_*.bin` files in your kernel directory (`TRIHELIX_UNIV_B4_DIR`, `TRIHELIX_UNIV_B16_DIR`, or `--npu-dir` / `TRIHELIX_CASCADE3_NPU_DIR`).
