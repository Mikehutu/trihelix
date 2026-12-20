<p align="center">
  <img src="assets/trihelix-hero.jpg" alt="TriHelix — Pure-Zig AMD XDNA 2 NPU Inference Runtime" width="760">
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-06B6D4?style=flat-square" alt="License: MIT"></a>
  <img src="https://img.shields.io/badge/Version-v1.0.0-8B5CF6?style=flat-square" alt="Version: v1.0.0">
  <img src="https://img.shields.io/badge/Zig-0.17.0-F59E0B?style=flat-square" alt="Zig: 0.17.0">
  <img src="https://img.shields.io/badge/Platform-Windows%2011%20%7C%20Linux%20x64%20%C2%B7%20AMD%20XDNA%202-1E293B?style=flat-square" alt="Platform: Windows 11 and Linux x64 AMD XDNA 2">
</p>

<p align="center">
  Pure-Zig AMD XDNA 2 (AIE2P) inference engine, TUI/WebUI studio, and Model Hub with zero Python, PyTorch, or ONNX runtime dependencies.<br>
  <a href="assets/trihelix-logo.svg">Vector SVG Logo</a> · <a href="docs/MODELS.md">Supported Models</a> · <a href="docs/CLI_AND_ENV.md">CLI &amp; Env</a> · <a href="#build-from-source">Build</a> · <a href="CONTRIBUTING.md">Contributing</a>
</p>

---

## Quick Start

1. Run `trihelix web` to open the built-in browser studio (`http://127.0.0.1:8090`), or run `trihelix tui` for the pure-Zig terminal workbench. Both let you browse the official Model Hub, download verified `.xdna` checkpoints, inspect headers, and launch an inference server with zero Python or Docker dependencies.
2. Or pull directly from the command line: run `trihelix pull <catalog_id_or_hf_repo>`, inspect local models with `trihelix models` and `trihelix info`, or follow a model recipe in [`docs/MODELS.md`](docs/MODELS.md).
3. Connect any OpenAI-compatible app (or Open WebUI) to the displayed `http://127.0.0.1:<port>/v1` URL.

---

## How TriHelix Works

Think of TriHelix as a three-lane highway inside your AMD Ryzen AI laptop or mini-PC. Instead of forcing one chip to do everything, it sends each kind of math to the processor built best for it:

- **XDNA 2 NPU (Heavy Matrix Math):** Runs custom AIE2P IRON INT4 kernels ([`kernels/README.md`](kernels/README.md)) for `Dual8` (`Hi4+Lo4`) dense layers, `WHT-128` routed MoE experts, and speculative drafters.
- **Zen 5 AVX-512 VNNI (Precision & Routing):** Runs `Planar Q8_BF16` shared experts, LM heads, `F32` routers, and optional `Q8_32` KV cache compression (`~47%` smaller KV cache). Its futex `ThreadPool` parks idle workers in the kernel so they save power and DDR5 bandwidth during NPU or GPU work.
- **Radeon iGPU (Fast Prompt Prefill, `0%` GPU Decode):** Uses pure-Zig SPIR-V `16x16x16` WMMA flash-attention to read long prompts fast, then releases the GPU completely before token 1 decodes so your graphics card stays free for displays, IDEs, and other apps.
- **4096B-Aligned `.xdna` Runtime Format:** Loads prebuilt `4096B`-aligned `.xdna` checkpoints (`IRON INT4`, `Dual8 Hi4+Lo4`, `WHT-128`, `Planar Q8_BF16`) directly via OS `mmap` with zero load-time repacking and FNV-1a checksum verification.

> **Open-Core Note:** The **TriHelix runtime engine, TUI, WebUI, Model Hub, and custom XDNA 2 IRON kernels** in this repository are open source. The offline calibration and quantization studio (`trihelix-forge`) is currently developed privately while quantization recipes mature. Request new `.xdna` models via GitHub Issues, or reach out for custom conversions and sponsorship.

```mermaid
flowchart LR
  M["Unified System Memory (.xdna v1/v2 mmap)"] --> N["XDNA 2 NPU\nCustom AIE2P IRON INT4"]
  M --> C["Zen 5 CPU\nAVX-512 VNNI Planar Q8 + F32 Router"]
  M --> G["Radeon iGPU\nOptional Vulkan Prefill (0% GPU Decode)"]
  N --> S["OpenAI HTTP/SSE & Decision Server\nGET /health · /v1/models · /v1/chat/completions"]
  C --> S
  G --> S
```

---

## Supported Models & Recipes

TriHelix focuses strictly on the **runtime engine (`trihelix`)**, custom XDNA 2 kernels, and **TUI/WebUI Model Hub**. Each supported model family has its own setup guide, benchmarks, and public recipe repository linked in [`docs/MODELS.md`](docs/MODELS.md).

---

## Hardware & Prerequisites

| Hardware | OS | Status |
| :--- | :--- | :--- |
| **AMD Ryzen AI 9 HX 370** (Strix Point, `64–96 GB` DDR5) | Windows 11 x64 / Linux x64 | **Verified** |
| **AMD Ryzen AI Max+ 395** (Strix Halo, `128 GB` LPDDR5X) | Windows 11 x64 / Linux x64 | **Experimental** |
| Other XDNA 2 APUs (`amdxdna` Linux kernel `>= 6.14`) | Linux x64 / Windows 11 | **Experimental** |

### Windows 11 (x64)
1. Install the **AMD NPU (MCDM) driver** and **Microsoft Visual C++ 2015–2022 Redistributable (x64)**.
2. Use `trihelix-win-x64.zip` from GitHub Releases (bundles `hrx.dll` and XDNA 2 kernels), or set `HRX_DLL`. See [`kernels/README.md`](kernels/README.md) when building kernels from source.

### Linux (x86_64)
1. Run Linux kernel `>= 6.14` with `amdxdna`, current `linux-firmware`, and access to `/dev/accel/accel0` (usually `render` or `video` group).
2. Enable IOMMU (`amd_iommu=pt`; do **not** set `amd_iommu=off`) and allow memory locking (`ulimit -l unlimited`).
3. Use `trihelix-linux-x64.tar.gz` from GitHub Releases (bundles `lib/libhrx.so` with zero XRT/ROCm deps, or override via `HRX_LIB`).

---

## Build from Source

1. Install **Zig 0.17.0**.
2. Run host unit tests:
   ```bash
   zig build test --summary all
   ```
3. Build release binaries (use `-Dcpu=x86_64_v4+avx512vnni` for portable Zen 4/5 Linux builds):
   ```bash
   zig build --release=fast -Dcpu=native
   ```

This produces the executable in `zig-out/bin/`:
- `trihelix` — Runtime CLI, WebUI (`trihelix web`), TUI (`trihelix tui`), Model Hub, OpenAI HTTP/SSE server, decision server, and hardware probe.

---

## Core Commands

- `trihelix web [port=8090] [host=127.0.0.1] [--no-open]` — Launch the embedded TriHelix WebUI studio (`alias: webui`) to download weights, inspect `.xdna` files, launch servers, and chat.
- `trihelix tui [--demo] [--snapshot <path>] [--color auto|truecolor|256|mono]` — Launch the pure-Zig terminal workbench for catalog downloads, local `.xdna` models, server control, and live logs.
- `trihelix pull <catalog_id_or_hf_repo_or_url> [--rev <main>] [--out <dir>] [--mode auto|prebuilt|safetensors]` — Download prebuilt `.xdna`/`.gguf` weights or repository files with resume and SHA-256 checks.
- `trihelix models [--dir <path>] [--json]` — List local `.xdna`, `.gguf`, and Safetensors directories.
- `trihelix info <catalog_id_or_xdna_path> [--json]` — Show official catalog details or verify and inspect a local `.xdna` checkpoint (FNV-1a checksum, `4096B` alignment, per-tensor metrics).
- `trihelix probe` — Check `hrx.dll` / `libhrx.so` ABI and detect XDNA 2 NPU devices.
- `trihelix serve <univ_b4_dir> <model.xdna> <engram.gguf|none> [port=8080]` — Start the OpenAI server.
- `trihelix serve-cascade3 <cascade3.xdna> [port=8085]` — Start the Cascade-3-30B-A3B OpenAI server.
- `trihelix serve-decision <univ_b16_dir|cpu> <model.xdna> [port=8082] [--head <file.khead|.chead>]` — Start the structured decision server.

See [`docs/CLI_AND_ENV.md`](docs/CLI_AND_ENV.md) for all runtime commands, `/v1/*` endpoints, and `TRIHELIX_*` variables.

---

## Documentation & Licenses

- **Supported Models & Recipes:** [`docs/MODELS.md`](docs/MODELS.md)
- **CLI, HTTP API & Environment Variables:** [`docs/CLI_AND_ENV.md`](docs/CLI_AND_ENV.md)
- **WebUI Architecture & Evaluation:** [`docs/WEBUI_EVALUATION.md`](docs/WEBUI_EVALUATION.md)
- **Terminal UI Design Notes:** [`docs/TUI_DESIGN.md`](docs/TUI_DESIGN.md)
- **Custom XDNA 2 Kernels:** [`kernels/README.md`](kernels/README.md)
- **Project Guides:** [`AGENTS.md`](AGENTS.md) · [`CONTRIBUTING.md`](CONTRIBUTING.md) · [`CREDITS.md`](CREDITS.md) · [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) · **MIT License:** [`LICENSE`](LICENSE)
