"""Compile Universal Single-PDI Multi-Shape INT4 GEMV (B=1) for Cascade-3 on AMD XDNA 2 (AIE2P).

All shapes across K in {1856, 2688, 3712, 4096} share ONE PDI (`universal_cascade3_b1.xclbin`).
"""
import argparse
import hashlib
import os
import shutil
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

A_CHUNK_BYTES = 12096         # 8 * 2688 * 0.5625 = 12,096 B (exact 64B-aligned!)
B_SLOT_I32 = 2064             # 16 i32 hdr (64 B) + 4096 bf16 (8192 B) = 8256 B
C_SLOT_BF16 = 32              # >= max m_input (8)
COLS = 8
N_ROWS = 4


def my_cascade3_int4_gemv(dev, M, K, m_input, kernel_object="int4_gemv_cascade3.o"):
    row_bytes = K // 2 + (K // 32) * 2
    assert m_input * row_bytes <= A_CHUNK_BYTES
    assert M % (COLS * N_ROWS * m_input) == 0

    rows_per_col = M // COLS
    rows_per_core = M // (COLS * N_ROWS)
    c_iters_per_core = rows_per_core // m_input
    chunks_per_col = rows_per_col // m_input

    a_total_bytes = COLS * chunks_per_col * A_CHUNK_BYTES
    b_total_i32 = B_SLOT_I32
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
        "int4_matvec_cascade3",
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
                    stack_size=2048,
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
            offset=0,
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
class Cascade3Int4GEMV(MLIROperator):
    M: int
    K: int
    m_input: int
    context: object = field(default=None, repr=False)

    def __post_init__(self):
        MLIROperator.__init__(self, context=self.context)

    @property
    def kernel_object(self) -> str:
        return "int4_gemv_cascade3.o"

    def get_mlir_artifact(self):
        return PythonGeneratedMLIRArtifact(
            f"{self.name}.mlir",
            DesignGenerator(
                Path(__file__).resolve(),
                "my_cascade3_int4_gemv",
                (aie_utils.get_current_device(), self.M, self.K, self.m_input),
                {"kernel_object": self.kernel_object},
            ),
        )

    def get_kernel_artifacts(self):
        return [
            KernelObjectArtifact(
                self.kernel_object,
                dependencies=[
                    SourceArtifact(SCRIPT_DIR / "int4_gemv_cascade3.cc"),
                    SourceArtifact(SCRIPT_DIR / "aie_kernel_utils.h"),
                ],
                extra_flags=[],
            )
        ]

    def get_arg_spec(self):
        chunks_per_col = (self.M // COLS) // self.m_input
        a_bytes = COLS * chunks_per_col * A_CHUNK_BYTES
        c_iters = (self.M // (COLS * N_ROWS)) // self.m_input
        c_elems = COLS * c_iters * N_ROWS * C_SLOT_BF16
        return [
            AIERuntimeArgSpec("in", (a_bytes,), dtype=np.uint8),
            AIERuntimeArgSpec("in", (B_SLOT_I32,), dtype=np.int32),
            AIERuntimeArgSpec("out", (c_elems,), dtype=bfloat16),
        ]


# Covers 20%, 35%, 50%, 100% splits + full/chunk LM Head across K in {1856, 2688, 3712, 4096}
ROLES = [
    ("k2688_m2048", dict(M=2048, K=2688, m_input=8)),
    ("k2688_m3584", dict(M=3584, K=2688, m_input=8)),
    ("k2688_m5120", dict(M=5120, K=2688, m_input=8)),
    ("k2688_m10240", dict(M=10240, K=2688, m_input=8)),
    ("k2688_m1280", dict(M=1280, K=2688, m_input=8)),
    ("k2688_m16384", dict(M=16384, K=2688, m_input=8)),
    ("k4096_m512", dict(M=512, K=4096, m_input=4)),
    ("k4096_m1024", dict(M=1024, K=4096, m_input=4)),
    ("k4096_m1408", dict(M=1408, K=4096, m_input=4)),
    ("k4096_m2688", dict(M=2688, K=4096, m_input=4)),
    ("k3712_m512", dict(M=512, K=3712, m_input=4)),
    ("k3712_m1024", dict(M=1024, K=3712, m_input=4)),
    ("k3712_m1408", dict(M=1408, K=3712, m_input=4)),
    ("k3712_m2688", dict(M=2688, K=3712, m_input=4)),
]


def main():
    parser = argparse.ArgumentParser(description="Compile Universal Single-PDI Cascade-3 B=1 INT4 GEMV")
    parser.add_argument("--out", default=os.environ.get("TRIHELIX_CASCADE3_NPU_DIR", str(SCRIPT_DIR.parent / "cascade3-npu-build")))
    args = parser.parse_args()

    aie_utils.set_current_device(NPU2())
    bdir = Path(args.out).resolve()
    bdir.mkdir(parents=True, exist_ok=True)
    ctx = AIEContext(build_dir=str(bdir))

    xcl_hashes = {}
    first_xcl = None
    for role_name, cfg in ROLES:
        op = Cascade3Int4GEMV(context=ctx, **cfg)
        print(f"=== Compiling cascade3 B=1 :: {role_name} ({cfg}) ===")
        op.compile()
        xcl_path = bdir / f"{op.name}.xclbin"
        bin_path = bdir / f"{op.name}.bin"
        h = hashlib.sha256(xcl_path.read_bytes()).hexdigest()[:16]
        xcl_hashes[role_name] = h
        if first_xcl is None:
            first_xcl = xcl_path
            shutil.copyfile(xcl_path, bdir / "universal_cascade3_b1.xclbin")
        shutil.copyfile(bin_path, bdir / f"txn_c3_b1_{role_name}.bin")
        print(f"  OK -> {op.name} | xclbin_sha256={h} | txn_bytes={bin_path.stat().st_size}")

    print("\nXCLBIN hash summary:", xcl_hashes)
    # xclbin metadata/UUID differs per role (same as build_universal.py); the PDI payload and size
    # are identical, so the FIRST xclbin is used as the shared PDI. Check sizes, warn on hash only.
    sizes = {p.stat().st_size for p in bdir.glob("Cascade3Int4GEMV_*_npu2.xclbin")}
    assert len(sizes) == 1, f"xclbin size mismatch across roles: {sizes}"
    if len(set(xcl_hashes.values())) != 1:
        print("WARNING: per-role xclbin hashes differ (expected: metadata only); using first xclbin as shared PDI")
    print(f"Shared PDI output: {bdir / 'universal_cascade3_b1.xclbin'}")


if __name__ == "__main__":
    main()
