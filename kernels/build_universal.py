"""Compile Universal Single-PDI Multi-Shape INT4 GEMV for AMD XDNA 2 (AIE2P).

All 8 projection shapes (covering Qwen3-1.7B, Qwen4-35B-A3B, and generic K in {512, 1024, 2048, 4096}
models) share the EXACT SAME AIE2P core graph, ObjectFifos, and compiled kernel ELF
(`int4_matvec_universal.o`) — only the 3,248-byte ShimDMA Runtime `sequence` (`txn_*.bin`) varies per shape.

Output:
  - 1 shared `universal_int4.xclbin` (loaded once at `pdi_ordinal = 0` in ~0.5 ms)
  - 8 `txn_<role>.bin` files -> loaded via `hrx.MultiExecutable.loadSharedPdi`, eliminating 100%
    of the ~2.52 ms per-xclbin KMD PDI reload cliff!

Requirements:
  - AMD FastFlow-SDK / mlir-aie Python environment with Peano LLVM-AIE installed.
  - Set `FASTFLOW_SDK_COMPILER_PREFIX` and `PEANO_INSTALL_DIR` if not auto-detected.
  - Optional: `ZIG_XDNA_BUILD_DIR` or `--out <dir>` (default: `./build-univ`).
"""
import argparse
import hashlib
import os
import shutil
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from ml_dtypes import bfloat16

import aie.dialects.index as index
from aie.dialects.aie import T
from aie.helpers.dialects.scf import _for as range_
from aie.helpers.taplib import TensorAccessPattern
from aie.iron import Kernel, ObjectFifo, Program, Runtime, TaskGroup, Worker
from aie.iron.device import NPU2, Tile
import aie.utils as aie_utils
from iron.common import (
    AIEContext,
    AIERuntimeArgSpec,
    DesignGenerator,
    KernelObjectArtifact,
    MLIROperator,
    PythonGeneratedMLIRArtifact,
    SourceArtifact,
)

SCRIPT_DIR = Path(__file__).resolve().parent

# Universal tile constants (fixed across ALL shapes -> identical PDI!)
A_CHUNK_BYTES = 9216          # 16384 INT4 elems (8192 nibs + 1024 bf16 scales)
B_SLOT_I32 = 2064             # 16 i32 header (64 B) + 4096 bf16 (8192 B) = 8256 B
C_SLOT_BF16 = 32              # max m_input = 32 (for K=512)
COLS = 8
N_ROWS = 4


def my_universal_int4_matvec(dev, M, K, m_input, block_b=False, kernel_object="int4_matvec_universal.o"):
    assert m_input * K == 16384
    assert M % (COLS * N_ROWS * m_input) == 0

    rows_per_col = M // COLS
    rows_per_core = M // (COLS * N_ROWS)
    c_iters_per_core = rows_per_core // m_input
    chunks_per_col = rows_per_col // m_input

    a_total_bytes = M * (K // 2 + (K // 32) * 2)
    b_total_i32 = (COLS if block_b else 1) * B_SLOT_I32
    c_col_elems = c_iters_per_core * N_ROWS * C_SLOT_BF16
    c_total_elems = COLS * c_col_elems

    dtype_u8 = np.dtype[np.uint8]
    dtype_i32 = np.dtype[np.int32]
    dtype_bf = np.dtype[bfloat16]

    A_L1_ty = np.ndarray[(A_CHUNK_BYTES,), dtype_u8]
    A_L2_ty = np.ndarray[(N_ROWS * A_CHUNK_BYTES,), dtype_u8]
    B_L1_ty = np.ndarray[(B_SLOT_I32,), dtype_i32]
    C_L1_ty = np.ndarray[(C_SLOT_BF16,), dtype_bf]
    C_L2_ty = np.ndarray[(N_ROWS * C_SLOT_BF16,), dtype_bf]

    L3_A_ty = np.ndarray[(a_total_bytes,), dtype_u8]
    L3_B_ty = np.ndarray[(b_total_i32,), dtype_i32]
    L3_C_ty = np.ndarray[(c_total_elems,), dtype_bf]

    univ_kernel = Kernel(
        "int4_matvec_universal",
        kernel_object,
        [A_L1_ty, B_L1_ty, C_L1_ty],
    )

    A_shim_fifos = []
    A_core_fifos = [[None] * N_ROWS for _ in range(COLS)]
    B_shim_fifos = []
    C_shim_fifos = []
    C_core_fifos = [[None] * N_ROWS for _ in range(COLS)]

    for c in range(COLS):
        mem_tile = Tile(c, 1)
        a_l2 = ObjectFifo(A_L2_ty, name=f"A_L3L2_{c}", depth=2)
        A_shim_fifos.append(a_l2)
        a_splits = a_l2.cons().split(
            offsets=[r * A_CHUNK_BYTES for r in range(N_ROWS)],
            obj_types=[A_L1_ty] * N_ROWS,
            names=[f"A_L2L1_{c}_{r}" for r in range(N_ROWS)],
            depths=[2] * N_ROWS,
            tile=mem_tile,
        )
        for r in range(N_ROWS):
            A_core_fifos[c][r] = a_splits[r]

        c_l2 = ObjectFifo(C_L2_ty, name=f"C_L2L3_{c}", depth=2)
        C_shim_fifos.append(c_l2)
        c_joins = c_l2.prod().join(
            offsets=[r * C_SLOT_BF16 for r in range(N_ROWS)],
            obj_types=[C_L1_ty] * N_ROWS,
            names=[f"C_L1L2_{c}_{r}" for r in range(N_ROWS)],
            depths=[2] * N_ROWS,
            tile=mem_tile,
        )
        for r in range(N_ROWS):
            C_core_fifos[c][r] = c_joins[r]

        b_of = ObjectFifo(B_L1_ty, name=f"B_L3L1_{c}", depth=1)
        B_shim_fifos.append(b_of)

    # Identical core_body across ALL shapes: reads c_iters_per_core dynamically from b[2]!
    def core_body(A_fifo, B_fifo, C_fifo, matvec):
        for _ in range_(0xFFFFFFFF):
            b = B_fifo.acquire(1)
            n_iters_i32 = b[2]
            n_iters = index.casts(T.index(), n_iters_i32)
            for _i in range_(n_iters):
                c = C_fifo.acquire(1)
                a = A_fifo.acquire(1)
                matvec(a, b, c)
                A_fifo.release(1)
                C_fifo.release(1)
            B_fifo.release(1)

    workers = []
    for c in range(COLS):
        for r in range(N_ROWS):
            workers.append(
                Worker(
                    core_body,
                    [
                        A_core_fifos[c][r].cons(),
                        B_shim_fifos[c].cons(),
                        C_core_fifos[c][r].prod(),
                        univ_kernel,
                    ],
                    tile=Tile(c, 2 + r),
                )
            )

    A_taps = [
        TensorAccessPattern(
            tensor_dims=L3_A_ty.__args__[0],
            offset=col * chunks_per_col * A_CHUNK_BYTES,
            sizes=[1, 1, 1, chunks_per_col * A_CHUNK_BYTES],
            strides=[0, 0, 0, 1],
        )
        for col in range(COLS)
    ]
    B_taps = [
        TensorAccessPattern(
            tensor_dims=L3_B_ty.__args__[0],
            offset=(col * B_SLOT_I32) if block_b else 0,
            sizes=[1, 1, 1, B_SLOT_I32],
            strides=[0, 0, 0, 1],
        )
        for col in range(COLS)
    ]
    C_taps = [
        TensorAccessPattern(
            tensor_dims=L3_C_ty.__args__[0],
            offset=col * c_col_elems,
            sizes=[1, 1, 1, c_col_elems],
            strides=[0, 0, 0, 1],
        )
        for col in range(COLS)
    ]

    def sequence(A, B, C, B_prods, A_prods, C_cons):
        tg_b = TaskGroup()
        for col in range(COLS):
            B_prods[col].fill(B, B_taps[col], group=tg_b)
        tg_ac = TaskGroup()
        for col in range(COLS):
            A_prods[col].fill(A, A_taps[col], group=tg_ac)
        for col in range(COLS):
            C_cons[col].drain(C, C_taps[col], group=tg_ac, wait=True)
        tg_ac.finish()
        tg_b.finish()

    rt = Runtime(
        sequence,
        [
            L3_A_ty,
            L3_B_ty,
            L3_C_ty,
            [of.prod(tile=Tile(c, 0)) for c, of in enumerate(B_shim_fifos)],
            [of.prod(tile=Tile(c, 0)) for c, of in enumerate(A_shim_fifos)],
            [of.cons(tile=Tile(c, 0)) for c, of in enumerate(C_shim_fifos)],
        ],
    )
    return Program(dev, rt, workers=workers).resolve_program()


@dataclass
class UniversalInt4GEMV(MLIROperator):
    M: int
    K: int
    m_input: int
    block_b: int = 0
    context: object = field(default=None, repr=False)

    def __post_init__(self):
        MLIROperator.__init__(self, context=self.context)

    @property
    def kernel_object(self) -> str:
        return "int4_matvec_universal.o"

    def get_mlir_artifact(self):
        return PythonGeneratedMLIRArtifact(
            f"{self.name}.mlir",
            DesignGenerator(
                Path(__file__).resolve(),
                "my_universal_int4_matvec",
                (aie_utils.get_current_device(), self.M, self.K, self.m_input),
                {"block_b": bool(self.block_b), "kernel_object": self.kernel_object},
            ),
        )

    def get_kernel_artifacts(self):
        return [
            KernelObjectArtifact(
                self.kernel_object,
                dependencies=[
                    SourceArtifact(SCRIPT_DIR / "int4_gemv_universal.cc"),
                    SourceArtifact(SCRIPT_DIR / "aie_kernel_utils.h"),
                ],
                extra_flags=[],
            )
        ]

    def get_arg_spec(self):
        a_bytes = self.M * (self.K // 2 + (self.K // 32) * 2)
        b_i32 = (COLS if self.block_b else 1) * B_SLOT_I32
        c_iters = (self.M // (COLS * N_ROWS)) // self.m_input
        c_elems = COLS * c_iters * N_ROWS * C_SLOT_BF16
        return [
            AIERuntimeArgSpec("in", (a_bytes,), dtype=np.uint8),
            AIERuntimeArgSpec("in", (b_i32,), dtype=np.int32),
            AIERuntimeArgSpec("out", (c_elems,), dtype=bfloat16),
        ]


ROLES = [
    ("moe_gate_up_and_full_qgkv", dict(M=9216, K=2048, m_input=8, block_b=0)),
    ("moe_routed_down_8exp", dict(M=16384, K=512, m_input=32, block_b=1)),
    ("moe_shared_down", dict(M=2048, K=512, m_input=32, block_b=0)),
    ("gdn_qkvz", dict(M=12288, K=2048, m_input=8, block_b=0)),
    ("attn_gdn_out", dict(M=2048, K=4096, m_input=4, block_b=0)),
    ("proj_4096x2048", dict(M=4096, K=2048, m_input=8, block_b=0)),
    ("proj_2048x2048", dict(M=2048, K=2048, m_input=8, block_b=0)),
    ("moe_single_gu", dict(M=1024, K=2048, m_input=8, block_b=0)),
]


def main():
    parser = argparse.ArgumentParser(description="Compile Universal Single-PDI INT4 GEMV for AMD XDNA 2")
    parser.add_argument(
        "--out",
        default=os.environ.get("ZIG_XDNA_BUILD_DIR", str(SCRIPT_DIR.parent / "build-univ")),
        help="Output directory for universal_int4.xclbin and txn_*.bin files",
    )
    args = parser.parse_args()

    aie_utils.set_current_device(NPU2())
    bdir = Path(args.out).resolve()
    bdir.mkdir(parents=True, exist_ok=True)
    ctx = AIEContext(build_dir=str(bdir))

    xcl_hashes = {}
    first_xcl = None
    for role_name, cfg in ROLES:
        op = UniversalInt4GEMV(context=ctx, **cfg)
        print(f"=== Compiling universal :: {role_name} ({cfg}) ===")
        op.compile()
        xcl_path = bdir / f"{op.name}.xclbin"
        bin_path = bdir / f"{op.name}.bin"
        h = hashlib.sha256(xcl_path.read_bytes()).hexdigest()[:16]
        xcl_hashes[role_name] = h
        if first_xcl is None:
            first_xcl = xcl_path
            shutil.copyfile(xcl_path, bdir / "universal_int4.xclbin")
        shutil.copyfile(bin_path, bdir / f"txn_{role_name}.bin")
        print(f"  OK -> {op.name} | xclbin_sha256={h} | txn_bytes={bin_path.stat().st_size}")

    print("\nXCLBIN hash summary:", xcl_hashes)
    print(f"Shared PDI output: {bdir / 'universal_int4.xclbin'}")


if __name__ == "__main__":
    main()
