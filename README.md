# TriHelix (`v1` — Actively Developed)

Pure-Zig **AMD XDNA 2 (AIE2P) NPU + Tri-Engine LLM Inference Runtime** and **`.xdna v2` Quantizer**, built with zero Python/PyTorch/ONNX runtime dependencies.

> **Status:** `v1` is **actively developed** and **silicon-verified on AMD Ryzen AI 9 HX 370 (Windows 11)**. Other XDNA 2 APUs (such as Ryzen AI Max+ 395 / Strix Halo) and Linux `amdxdna` are **experimental / unverified** until tested on real silicon.
> **Zero Models in Engine Repo:** Model weights and `.xdna` checkpoints are **not** stored here — use the **Official Model Recipes** below or convert upstream GGUF/Safetensors with `trihelix-forge`.

---

## Architecture: Three Compute Strands, One Memory Bus
- **XDNA 2 NPU:** Custom AIE2P IRON INT4 kernels ([`kernels/`](kernels/README.md)) — `Dual8` (`Hi4+Lo4`) dense projections, `WHT-128` + Group-32 MSE routed experts, `DFlash2 B=8` speculative drafter, and built-in 8-bit `blk.40` MTP.
- **Zen 5 AVX-512 VNNI:** `Planar Q8_BF16` shared experts / LM heads, `F32` MoE routers, and `TRIHELIX_GATHER_EARLY=1` async `Q8_0` Engram prefetch.
- **Radeon iGPU (Vulkan):** Optional Tri-Engine prefill (`TRIHELIX_VK_PREFILL=1`), keeping decode at **`0%` GPU**.

## Official Model Recipes (Zero-Config OpenAI Endpoints)

| Model | Recipe Repo | Verified HX 370 Speed | Exact FP32 Quality (`eval-kl`) |
| :--- | :--- | :--- | :--- |
| **`Qwen/Qwen4-35B-A3B`** + `DFlash2` + `Engram` | [`Qwen4-35B-A3B-XDNA2-Ryzen-AI-HX370`](https://github.com/Mikehutu/Qwen4-35B-A3B-XDNA2-Ryzen-AI-HX370) | **`28.35 tok/s`** solo (`31.92` peak), **`38.47 tok/s`** `c=4` (`0%` GPU decode) | `Mean KL = 0.027559 nats`, `Top-1 = 95.42%` |
| **`thinkingmachines/Inkling-2-Mini`** + `DFlash2` | `Inkling-2-Mini-XDNA2-Ryzen-AI-HX370` *(staging)* | **`11.51 tok/s`** `B=1` (`T=8`), **`12.03–14.15 tok/s`** `DFlash2` (Zen 5 VNNI `cpu`) | `Mean KL = 0.006067 nats`, `Top-5 = 100.00%` |

---

## Build (Windows 11 x64, Zig 0.17.0)

```powershell
zig build test
zig build --release=fast -Dcpu=native
```

Produces:
- `zig-out/bin/trihelix.exe` — OpenAI HTTP/SSE server & CLI (`serve`, `serve-inkling2`, `run-qwen4-mtp`, `run-inkling2`, `run-inkling2-mtp`, `eval-kl`, `eval-kl-inkling2`, `probe`, `bench-vk`)
- `zig-out/bin/trihelix-forge.exe` — 1-step `.xdna v1/v2` quantizer & inspector (`quantize`, `quantize-dflash`, `quantize-inkling-dflash`, `quantize-hgn-drafter`, `inspect`)

## Runtime Prerequisites (Windows 11)
1. **AMD Ryzen AI 300 (HX 370)** with the **AMD NPU (MCDM) driver** installed.
2. **Microsoft Visual C++ 2015–2022 Redistributable (x64)** (required by `hrx.dll`).
3. **`hrx.dll`** (Apache-2.0, from AMD FastFlow-SDK) via `HRX_DLL` or on `PATH`.
4. **Compiled XDNA 2 Kernels:** `universal_int4_b4.xclbin` + `txn_b4_*.bin` (`TRIHELIX_UNIV_B4_DIR`) and `universal_int4_b16.xclbin` + `txn_b16_*.bin` (`TRIHELIX_UNIV_B16_DIR`) — see [`kernels/README.md`](kernels/README.md).

## Key Environment Variables
TriHelix uses `TRIHELIX_*` environment variables (with silent fallback to legacy `ZIG_XDNA_*` names):
- `TRIHELIX_THREADS` — Zen 5 worker threads (default `8` for Inkling-2-Mini, `12–16` for Qwen4)
- `TRIHELIX_CTX` — Context window (default `65536` for Qwen4)
- `TRIHELIX_DFLASH` / `TRIHELIX_DFLASH_MAX_W` — Enable `DFlash2` drafter path and max draft width
- `TRIHELIX_VK_PREFILL=1` — Enable Radeon iGPU Vulkan prefill (`0` for strict `0%` GPU always)
- `TRIHELIX_GATHER_EARLY=1` — Async `PrefetchVirtualMemory` for `Q8_0` Engram

## Contributing, Credits & Notices
- **Contributing:** See [`CONTRIBUTING.md`](CONTRIBUTING.md) — bug reports, OpenAI client fixes, kernel optimizations, and silicon reports from other XDNA 2 APUs are welcome.
- **Credits:** See [`CREDITS.md`](CREDITS.md) for upstream model, paper, and tooling acknowledgments.
- **Licenses:** TriHelix is MIT-licensed ([`LICENSE`](LICENSE)). Third-party runtime notices (`hrx.dll` Apache-2.0, `fastflow-sdk` MIT, VC++ Redistributable): [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).
