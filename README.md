<p align="center">
  <img src="assets/trihelix-hero.jpg" alt="TriHelix — Pure-Zig AMD XDNA 2 NPU Inference Runtime" width="760">
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-06B6D4?style=flat-square" alt="License: MIT"></a>
  <img src="https://img.shields.io/badge/Version-v1.0.3-8B5CF6?style=flat-square" alt="Version: v1.0.3">
  <img src="https://img.shields.io/badge/Zig-0.17.0-F59E0B?style=flat-square" alt="Zig: 0.17.0">
  <img src="https://img.shields.io/badge/Platform-Windows%2011%20%7C%20Linux%20x64%20%C2%B7%20AMD%20XDNA%202-1E293B?style=flat-square" alt="Platform: Windows 11 and Linux x64 AMD XDNA 2">
</p>

<p align="center">
  Pure-Zig AMD XDNA 2 (AIE2P) NPU inference runtime and <code>.xdna</code> quantizer with zero Python, PyTorch, or ONNX runtime dependencies.<br>
  <a href="assets/trihelix-logo.svg">Vector SVG Logo</a> · <a href="#official-model-recipes">Model Recipes</a> · <a href="#build-from-source">Build</a> · <a href="CONTRIBUTING.md">Contributing</a>
</p>

---

## Quick Start (Recommended)

1. Pick a recipe from [Official Model Recipes](#official-model-recipes) below.
2. Clone that recipe repo and run `.\start.ps1` (Windows) or `./start.sh` (native Linux or WSL2). The script downloads the right release bundle (`trihelix-win-x64.zip` or `trihelix-linux-x64.tar.gz`) and the `.xdna` weights for you.
3. Point any OpenAI-compatible app to `http://127.0.0.1:8080/v1`.

---

## Architecture (Plain English + Technicals)

Think of TriHelix as a three-lane highway inside your laptop. Instead of forcing one chip to do everything, it splits each job across the processor best built for it:

- **XDNA 2 NPU (Heavy Math):** Runs custom AIE2P IRON INT4 kernels ([`kernels/README.md`](kernels/README.md)) for `Dual8` (`Hi4+Lo4`) dense projections, `WHT-128` routed experts, and `DFlash2 B=8` speculative drafting.
- **Zen 5 AVX-512 VNNI (Precision & Routing):** Runs `Planar Q8_BF16` shared experts, LM heads, `F32` MoE routers, `Q8_32` KV cache attention, and `TRIHELIX_GATHER_EARLY=1` async `Q8_0` Engram prefetch. Its cache-line-isolated futex `ThreadPool` sleeps idle workers in the kernel during NPU and GPU waits so they do not steal APU power or DDR5 bandwidth.
- **Radeon iGPU (Prompt Reading):** Accelerates long prompt prefill (`TRIHELIX_VK_PREFILL=1`) with pure-Zig SPIR-V 1.6 `16x16x16` WMMA Flash-Attention (`F16` and `Q8_32`), then releases the GPU completely (`0%` GPU decode), leaving your graphics card free for other apps.

```mermaid
flowchart LR
  M["Unified System Memory (.xdna v2 mmap)"] --> N["XDNA 2 NPU\nCustom AIE2P IRON INT4"]
  M --> C["Zen 5 CPU\nAVX-512 VNNI Planar Q8 + F32 Router"]
  M --> G["Radeon iGPU\nOptional Vulkan Prefill (0% GPU Decode)"]
  N --> S["OpenAI HTTP/SSE Server\nGET /health · /v1/models · /v1/chat/completions"]
  C --> S
  G --> S
```

---

## Why TriHelix & Who It Is For

TriHelix is built for developers, researchers, and local-AI builders on **Windows 11 and Linux x86_64 AMD Ryzen AI XDNA 2 laptops and mini-PCs** (`64–128 GB` unified RAM) who want fast 30B+ MoE models without locking up their GPU or wrestling with Python stacks.

- **Your GPU stays 100% free during decode (`0%` GPU):** Other runtimes tie up the Radeon iGPU for token generation. TriHelix runs decode on the XDNA 2 NPU + Zen 5 CPU, so your GPU stays free for displays, coding IDEs, games, local speech-to-text, or 3D apps.
- **One native executable, zero Python/PyTorch/ONNX:** `trihelix` (`trihelix.exe` on Windows, `trihelix` on Linux) loads `4096B`-aligned `.xdna v2` files directly via `mmap` with zero load-time repacking — roughly **2.6–3.2× faster startup** than GGUF runtimes.
- **1-step `Q8_0 -> .xdna v2` (halves size, keeps quality):** Instead of re-quantizing a 4-bit file, `trihelix-forge` converts directly from `Q8_0` using 4 precision tiers (`F32` routers, 8-bit `Dual8` dense layers, `Planar Q8_BF16` LM head, `WHT-128` + MSE `IRON INT4` routed experts).
- **Fast long prompts without sacrificing decode:** Optional pure-Zig Vulkan WMMA (`16x16x16`) causal flash-attention + Hybrid `80/20` GPU/CPU token split accelerates long prompt prefill, then releases the GPU completely before token 1 decodes. Optional block-32 `Q8_32` KV cache compression (`TRIHELIX_KV_QUANT=q8`, `~47%` smaller than `F16`) cuts KV memory nearly in half for long-context decode.

See each model's recipe repo below for verified head-to-head speed and KL benchmarks against `llama.cpp`.

---

## Hardware Support

TriHelix `v1.0.3` is under active iteration.

| Hardware | OS | Status | Best For |
| :--- | :--- | :--- | :--- |
| **AMD Ryzen AI 9 HX 370** (Strix Point, `64–96 GB` DDR5) | Windows 11 x64 | **Verified** | Daily local coding agents, `0%`-GPU decode, `16K–64K` context |
| **AMD Ryzen AI Max+ 395** (Strix Halo, `128 GB` LPDDR5X) | Windows 11 x64 / Linux x64 | **Experimental** | `128K` context + `~85 GB` free RAM, `0%`-GPU decode (seeking NPU silicon reports) |
| Other XDNA 2 APUs (`amdxdna` Linux kernel `>= 6.14`) | Linux x64 / Windows 11 | **Experimental** | Native `libhrx.so` + Vulkan support; community reports welcome |

---

## Official Model Recipes

This repository contains **zero** model weights or `.xdna` checkpoints. Use the separate recipe repositories below to launch an OpenAI-compatible endpoint, or convert upstream GGUF and Safetensors files with `trihelix-forge`. Each recipe's `.\start.ps1` (Windows) or `./start.sh` (native Linux or WSL2) automatically downloads the matching release bundle (`trihelix-win-x64.zip` or `trihelix-linux-x64.tar.gz`) and `.xdna` weights on first run with no Python or manual setup needed.

| Model | Recipe Repository | Verified HX 370 Speed | Exact FP32 KL Quality |
| :--- | :--- | :--- | :--- |
| **`Qwen/Qwen4-35B-A3B`** + `DFlash2` + `Engram` | [`Qwen4-35B-A3B-XDNA2-Ryzen-AI-HX370`](https://github.com/Mikehutu/Qwen4-35B-A3B-XDNA2-Ryzen-AI-HX370) | **`28.35 tok/s`** solo (`31.92` peak), **`38.47 tok/s`** `c=4` (`0%` GPU decode) | `Mean KL = 0.027559 nats`, `Top-1 = 95.42%` |
| **`tencent/Hy-MT3-1.8B`** + MV3 Browser Extension | [`trihelix-translate`](https://github.com/Mikehutu/trihelix-translate) | **`98.7 tok/s`** `B16` NPU prefill (`2×` `llama.cpp`), **`26.4`** (Win) / **`33.0 tok/s`** (Linux) hybrid decode (`0%` GPU), `124 ms` repeat TTFT | `Median KL = 0.0165 nats`, `Mean KL = 0.118 nats` (`86.9%` Top-1) |
| **`thinkingmachines/Inkling-2-Mini`** + `DFlash2` | [`Inkling-2-Mini-XDNA2-Ryzen-AI-HX370`](https://github.com/Mikehutu/Inkling-2-Mini-XDNA2-Ryzen-AI-HX370) | **`11.51 tok/s`** `B=1` (`T=8`), **`12.03–14.15 tok/s`** `DFlash2` (Zen 5 VNNI `cpu`) | `Mean KL = 0.006067 nats`, `Top-5 = 100.00%` |
| **`Qwen/Qwen4-35B-A3B`** (Strix Halo 128 GB) | [`Qwen4-35B-A3B-XDNA2-Ryzen-AI-Max-395`](https://github.com/Mikehutu/Qwen4-35B-A3B-XDNA2-Ryzen-AI-Max-395) | *Experimental — seeking Max+ 395 hardware reports* | `Mean KL = 0.027559 nats`, `Top-1 = 95.42%` |

---

## Runtime Prerequisites

### Windows 11 (x64)
1. Install the **AMD NPU (MCDM) driver** for your Ryzen AI APU.
2. Install the **Microsoft Visual C++ 2015–2022 Redistributable (x64)** (required by `hrx.dll`).
3. Download `trihelix-win-x64.zip` from GitHub Releases (which bundles `trihelix.exe`, `trihelix-forge.exe`, `hrx.dll`, and the compiled XDNA 2 kernels), or place `hrx.dll` (Apache-2.0) on `PATH` / set `HRX_DLL`.
4. If building from source, build or download the compiled XDNA 2 kernels (`universal_int4_b4.xclbin` + `txn_b4_*.bin` and `universal_int4_b16.xclbin` + `txn_b16_*.bin`). See [`kernels/README.md`](kernels/README.md).

### Linux (x86_64)
1. Use a Linux kernel with the **`amdxdna`** driver (`>= 6.14`, e.g., Fedora 42/43 or Ubuntu 25.04+) and current `linux-firmware` so `/dev/accel/accel0` exists.
2. **IOMMU requirement:** Do **not** set `amd_iommu=off` on the kernel command line. The Linux `amdxdna` driver refuses to bind without IOMMU (`aie2_init: Running without IOMMU not supported`). Use `amd_iommu=pt` (or remove `amd_iommu=off`) and allow memory locking (`ulimit -l unlimited`).
3. Download `trihelix-linux-x64.tar.gz` from GitHub Releases. It bundles `bin/trihelix`, `bin/trihelix-forge`, Apache-2.0 `lib/libhrx.so` (zero XRT/ROCm runtime deps), and the compiled XDNA 2 kernels. `trihelix` finds `../lib/libhrx.so` automatically, or you can override it with `HRX_LIB=/path/to/libhrx.so`.
4. Ensure your user has access to `/dev/accel/accel0` (typically the `render` or `video` group).

## Build from Source

1. Install **Zig 0.17.0**.
2. Run the host unit tests:
   ```bash
   zig build test --summary all
   ```
3. Build the release binaries:
   ```bash
   zig build --release=fast -Dcpu=native
   ```
   *(For portable Ryzen AI 300 / Zen 4 / Zen 5 Linux builds, use `-Dcpu=x86_64_v4+avx512vnni`.)*

The build produces two executables in `zig-out/bin/`:
- `trihelix` (`trihelix.exe` on Windows) — OpenAI HTTP/SSE server, inference CLI, KL evaluator, and hardware probe.
- `trihelix-forge` (`trihelix-forge.exe` on Windows) — 1-step `.xdna v1/v2` quantizer and checkpoint inspector.

---

## CLI Commands and Environment Variables

### Main Commands
- `trihelix probe` — Verify `hrx.dll` / `libhrx.so` ABI, detect XDNA 2 NPU devices, and print Linux `amdxdna` / `amd_iommu` diagnostics if no `/dev/accel/accel0` device is found.
- `trihelix serve <univ_b4_dir> <qwen4.xdna> <engram.gguf|none> [port=8080] [host=127.0.0.1]` — Start Qwen4 OpenAI server.
- `trihelix serve-inkling2 <univ_b4_dir|cpu> <inkling2.xdna> <dflash2.xdna|none> [port=8080] [host=127.0.0.1]` — Start Inkling-2-Mini OpenAI server.
- `trihelix serve-hymt <univ_b4_dir|cpu> <hy-mt3.xdna> [port=8082] [host=127.0.0.1]` — Start Tencent Hy-MT2/3-1.8B offline translation OpenAI server (with CORS + Private Network Access headers for Chrome/Edge extensions).
- `trihelix serve-decision <univ_b16_dir|cpu> <kev4b.xdna> [port=8082] [host=127.0.0.1] [--head <file.khead>]` — Start the `Kev-4B` HTTP decision server (`GET /health`, `GET /v1/models`, `POST /v1/systemone`, `POST /v1/reload-head`). Pass `cpu` to run on Zen 5 AVX-512 VNNI without an NPU.
- `trihelix extract-kev-features <univ_b16_dir|cpu> <kev4b.xdna> <dataset.jsonl> <output.kfeat>` — Extract post-norm `2560`-d hidden states from a labeled JSONL dataset into a checksummed `.kfeat` file.
- `trihelix eval-kl` / `trihelix eval-kl-inkling2` / `trihelix eval-kl-hymt` — Measure exact FP32 KL divergence against a `.klref` reference.
- `trihelix bench-vk` / `trihelix bench-vk-attn` — Benchmark Radeon Vulkan WMMA GEMM and causal `F16` + `Q8_32` flash-attention kernels (with `f64` reference check).
- `trihelix-forge quantize <model.gguf> <output.xdna> [--fast]` — Quantize a `Qwen4-35B-A3B`, `Qwen3`, `Inkling2`, `Hy-MT`, or `Kev-4B` GGUF checkpoint to `.xdna` (auto-detected).
- `trihelix-forge inspect <model.xdna>` — Verify FNV-1a checksum, `4096B` alignment, and per-tensor cosine metrics.

### Decision Server Endpoints (`serve-decision`)

Think of `serve-decision` as a multiple-choice grader instead of a free-form writer. In one forward pass, `Kev-4B` reads a JSON `state` and a set of schema `questions` (`choice`, `score`, or `noul`) and returns calibrated probabilities (`usage.output_tokens` is always `0`):

- **`GET /health`** — Returns `200 OK` (`"status":"ok"`) when healthy, or `503 Service Unavailable` (`"status":"degraded"`) when consecutive NPU driver errors reach `TRIHELIX_HEALTH_ERROR_THRESHOLD`. Includes `"engine":"trihelix"`, `"version":"1.0.3"`, `"model"`, `"head"`, `"temperature"`, `"requests_served"`, `"gpu_used_pct":0`, `"consecutive_hrx_errors"`, `"total_hrx_errors"`, `"stream_resets"`, and `"last_hrx_error"`.
- **`GET /v1/models`** (alias `/models`) — Lists `"kev-4b"` with `"owned_by":"trihelix"`.
- **`POST /v1/systemone`** (alias `/systemone`) — Evaluates `{"state":...,"questions":{...}}` and returns calibrated probabilities (`usage.output_tokens == 0`). Requests larger than `16 MiB` return `413 Payload Too Large`; malformed JSON, invalid chunked encoding, or truncated `Content-Length` bodies return `400 Bad Request`.
- **`POST /v1/reload-head`** — Hot-reloads a `.khead` decision-head file from `{"path":"..."}` (or falls back to the `--head` startup path when the body is empty) after verifying its magic, shape, and FNV-1a checksum. Invalid files return `400 Bad Request` and leave live weights untouched.

### Key Environment Variables
TriHelix uses `TRIHELIX_*` environment variables and keeps silent fallback to legacy `ZIG_XDNA_*` names:

| Variable | Default | Purpose |
| :--- | :--- | :--- |
| `TRIHELIX_THREADS` | `8` (Inkling) / `12–16` (Qwen4) | Set Zen 5 worker thread count |
| `TRIHELIX_SPIN_ITERS` | `2048` | Set worker spin iterations before kernel futex sleep (`0` parks immediately) |
| `TRIHELIX_KV_QUANT` | `f16` | Set KV cache format across all KV-compressed engines (`Qwen4`, `Inkling2`, `Hy-MT3`): `f16` keeps exact baseline KL parity; `q8` enables block-32 `Q8_32` compression (~47% smaller KV cache and faster long-context decode) |
| `TRIHELIX_CTX` | `65536` | Set Qwen4 context window |
| `TRIHELIX_DFLASH` | `""` | Set path to `DFlash2` `.xdna` drafter |
| `TRIHELIX_DFLASH_MAX_W` | `3` | Set maximum Inkling `DFlash2` draft width (`1..7`) |
| `TRIHELIX_VK_PREFILL` | `1` | Enable Radeon iGPU Vulkan prefill (`0` disables GPU) |
| `TRIHELIX_VK_ATTN` / `TRIHELIX_VK_ATTN_PCT` | `1` / `80` | Vulkan flash-attention mode (`0`=off, `1`=auto) and GPU token share (`%`, remainder overlaps on Zen 5) |
| `TRIHELIX_GATHER_EARLY` | `1` | Enable async `PrefetchVirtualMemory` for `Q8_0` Engram |
| `TRIHELIX_HEALTH_ERROR_THRESHOLD` | `1` | Consecutive HRX NPU errors before `/health` reports `"degraded"` (`503`) |
| `TRIHELIX_MAX_CLIENTS` | `64` | Maximum concurrent client threads in `serve` (excess clients receive `503`) |
| `TRIHELIX_DEBUG_REQUESTS` | `0` | Set `1` to write each raw request and raw model output to `.\trihelix-debug\req-<N>.request.json` and `req-<N>.output.txt` (use it to debug tool calls) |

---

## Documentation and Licenses

- **Agent Guide:** [`AGENTS.md`](AGENTS.md)
- **Contributing:** [`CONTRIBUTING.md`](CONTRIBUTING.md)
- **Credits:** [`CREDITS.md`](CREDITS.md)
- **Third-Party Notices:** [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)
- **License:** MIT ([`LICENSE`](LICENSE))
