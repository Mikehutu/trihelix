# TriHelix (`v0.13.4` / `TriHelix v2.2`)

Pure-Zig **AMD XDNA 2 (AIE2P) NPU + Tri-Engine LLM Inference Runtime** and **`.xdna v2` Quantizer**, built with zero Python/PyTorch/ONNX dependencies.

Three compute strands braided over one unified memory bus (**NPU + iGPU + CPU**):
- **XDNA 2 NPU:** Custom AIE2P IRON INT4 kernels (`Dual8` `Hi4+Lo4` dense, `WHT-128` + Group-32 MSE routed experts, `DFlash2 B=8` speculative drafter, built-in 8-bit `blk.40` MTP).
- **Zen 5 AVX-512 VNNI:** `Planar Q8_BF16` shared experts / 248K LM head, `F32` MoE routers, and `ZIG_XDNA_GATHER_EARLY=1` async `Q8_0` Engram prefetch.
- **Radeon iGPU (Vulkan):** Optional Tri-Engine prefill (`ZIG_XDNA_VK_PREFILL=1`), while keeping decode at **`0%` GPU**.

## Build (Windows 11 x64, Zig 0.17.0)

```powershell
zig build test
zig build --release=fast -Dcpu=native
```

Produces:
- `zig-out/bin/trihelix.exe` — OpenAI HTTP/SSE server & CLI (`serve`, `eval-kl`, `run-qwen4-mtp`, `probe`)
- `zig-out/bin/trihelix-forge.exe` — 1-step `.xdna v2` quantizer & inspector (`quantize`, `quantize-dflash`, `inspect`)

## Runtime Requirements (Windows)
- AMD Ryzen AI 300 (Strix Point / HX 370) or Ryzen AI Max+ 395 (Strix Halo, *experimental*) with AMD NPU driver installed.
- `hrx.dll` (from AMD FastFlow-SDK) via `HRX_DLL` or on `PATH`.
- Compiled XDNA 2 `.xclbin` / `.bin` universal kernels (`ZIG_XDNA_UNIV_B4_DIR`, `ZIG_XDNA_UNIV_B16_DIR`).

## Verified HX 370 Results (`TriHelix v2.2` · `Qwen4-35B-A3B` 1-Step `Q8_0`)
- **`eval-kl` vs Exact `Q8_0` FP32 Reference (`524 × 248,320`):** `Mean KL = 0.027559 nats`, `Top-1 = 500/524 (95.42%)`
- **`eval_quality.py`:** `100% PASS` (`math=6/6`, `code=2/2`, `needle4k=True`, `c4_parity=True`)
- **`hard_quality_eval.py` (21-task):** **`17/21`**
- **`bench.py` (`DFlash2 B=8` + `Engram`, `0%` GPU decode):** `28.35 tok/s` `c=1` (`31.92` peak), `26.46 tok/s` `c=2`, `37.21 tok/s` E2E / `38.47 tok/s` decode `c=4`

## Pre-Public Status
This repository is currently **private** pending completion of [`docs/PUBLIC_RELEASE_CHECKLIST.md`](docs/PUBLIC_RELEASE_CHECKLIST.md).
