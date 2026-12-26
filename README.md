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
  Pure-Zig AMD XDNA 2 (AIE2P) inference engine, Desktop/WebUI/TUI Studio, and Model Hub with zero Python, PyTorch, or ONNX runtime dependencies.<br>
  <a href="assets/trihelix-logo.svg">Vector SVG Logo</a> · <a href="docs/MODELS.md">Supported Models</a> · <a href="docs/CLI_AND_ENV.md">CLI &amp; Env</a> · <a href="#build-from-source">Build</a> · <a href="CONTRIBUTING.md">Contributing</a>
</p>

---

## Quick Start

1. Open TriHelix Studio with one command:
   - **Windows Desktop App:** Double-click `trihelix-desktop.exe`, or run `trihelix ui` (`http://127.0.0.1:8095`). It opens a native window and adds a system tray icon with zero console window flash.
   - **Browser Studio:** Run `trihelix web` (`http://127.0.0.1:8090`).
   - **Terminal Workbench:** Run `trihelix tui`.
2. Open **Model Hub**, pick one of the **8** supported model families, and click **Download**. Or pull from a terminal:
   ```bash
   trihelix pull qwen4-35b-a3b
   ```
3. Open **Model Launcher** and click a preset card to start your model. By default, the Studio Launcher serves an OpenAI-compatible API at `http://127.0.0.1:9999/v1` (probing `9999` down to `9975` if port `9999` is busy).
4. Chat directly inside Studio, compose stereo WAV audio in **Music Studio**, or open **Connect Apps** to point external tools (Hermes, Open WebUI, or OpenAI-compatible CLIs) at `http://127.0.0.1:9999/v1`.

> **Plain-English summary (ELI5):** Think of TriHelix Studio (`8095` for Desktop, `8090` for Web) as your remote control, and port `9999` as the radio channel your active AI model broadcasts on. You can keep external agent tools separate and plug them into `http://127.0.0.1:9999/v1` without installing Python or Docker.

---

## Connect Apps (Bash & PowerShell)

All TriHelix servers bind to `127.0.0.1` (loopback only) by default. Traffic stays on your PC and never leaves your machine.

**Linux / macOS / WSL2 (Bash):**
```bash
export OPENAI_BASE_URL="http://127.0.0.1:9999/v1"
export OPENAI_API_KEY="trihelix-local"
curl -s http://127.0.0.1:9999/v1/models
```

**Windows 11 (PowerShell):**
```powershell
$env:OPENAI_BASE_URL = "http://127.0.0.1:9999/v1"
$env:OPENAI_API_KEY = "trihelix-local"
Invoke-RestMethod http://127.0.0.1:9999/v1/models
```

For **Music Studio** (`serve-music`), open the Studio UI directly or send a `POST /api/generate` request to the Studio port.

---

## How TriHelix Works

Think of TriHelix as a three-lane highway inside your AMD Ryzen AI laptop or mini-PC. Instead of forcing one chip to do everything, it sends each kind of math to the processor built best for it:

- **XDNA 2 NPU (Heavy Matrix Math):** Runs custom AIE2P IRON INT4 kernels ([`kernels/README.md`](kernels/README.md)) for `Dual8` (`Hi4+Lo4`) dense layers, `WHT-128` routed MoE experts, and speculative drafters.
- **Zen 5 AVX-512 VNNI (Precision & Routing):** Runs `Planar Q8_BF16` shared experts, LM heads, `F32` routers, and optional `Q8_32` KV cache compression (`~47%` smaller KV cache). Its futex `ThreadPool` parks idle workers in the kernel so they save power and DDR5 bandwidth during NPU or GPU work.
- **Radeon iGPU (Fast Prompt Prefill, `0%` GPU Decode):** Uses pure-Zig SPIR-V `16x16x16` WMMA flash-attention to read long prompts fast, then releases the GPU completely before token 1 decodes so your graphics card stays free for displays, IDEs, and other apps.
- **4096B-Aligned `.xdna` Runtime Format:** Loads prebuilt `4096B`-aligned `.xdna` checkpoints (`IRON INT4`, `Dual8 Hi4+Lo4`, `WHT-128`, `Planar Q8_BF16`) directly via OS `mmap` with zero load-time repacking and FNV-1a checksum verification.

> **Open-Core Note:** The **TriHelix runtime engine, Desktop app, TUI, WebUI, Model Hub, and custom XDNA 2 IRON kernels** in this repository are open source. The offline calibration and quantization studio (`trihelix-forge`) is currently developed privately while quantization recipes mature. Request new `.xdna` models via GitHub Issues, or reach out for custom conversions and sponsorship.

```mermaid
flowchart LR
  M["Unified System Memory (.xdna v1/v2 mmap)"] --> N["XDNA 2 NPU\nCustom AIE2P IRON INT4"]
  M --> C["Zen 5 CPU\nAVX-512 VNNI Planar Q8 + F32 Router"]
  M --> G["Radeon iGPU\nOptional Vulkan Prefill (0% GPU Decode)"]
  N --> S["OpenAI HTTP/SSE, Music & Decision Server\nGET /health · /v1/models · /v1/chat/completions"]
  C --> S
  G --> S
```

---

## Music Studio Controls (ELI5 Guide)

TriHelix Music Studio turns a text description into a `48 kHz` stereo `.wav` track (`5s–240s`). The main screen stays simple (vibe chips, song description, instrumental toggle, lyrics, length, and quality), while the collapsible **Musical Controls** drawer holds fine-grained dials:

- **1-Click Lyric Tags (`[Verse]`, `[Chorus]`):** Inserts section markers at your cursor so the singer follows song structure. Clicking a chip switches out of Instrumental mode automatically.
- **Vocal Language & Instrumental Sync:** Pick a language (`auto`, `en`, `fi`, `es`, `fr`, `de`, `ja`, `zh`, `ko`) or toggle **Instrumental (`zxx`)**; both controls stay in sync.
- **Time Signature & BPM / Key:** Keep `auto` to let Stage 1 plan the groove, or pin `4/4`, `3/4`, `6/8`, BPM (`40–240`), and key/scale.
- **Sampler (How the sound wave is drawn):**
  - **Fast (`ab3`, default):** 3rd-order solver; fast and clean for daily tracks.
  - **High quality (`midpoint`):** 2nd-order solver; takes longer with richer texture.
  - **Sharp (`euler`, experimental):** 1st-order solver; crisp and direct edges.
- **Seed & Lock Seed:** A seed number is the starting recipe for randomness. Leave **Lock seed** off to get a fresh take every click, or lock it to repeat and tweak the same musical idea.
- **Creativity Slider (`0%–100%`, default `60%`):** Low values (`0%–25%`) stick closely to your prompt; balanced (`60%`) gives natural variety; high values (`76%–100%`) take bigger musical risks.

---

## Supported Models

TriHelix is the single app to install, download, and run all **8 official model families** across chat, reasoning, translation, multimodal embeddings, single-pass decision grading, and music generation. Use `trihelix ui`, `trihelix web`, `trihelix tui`, or `trihelix pull <catalog_id>` — no separate per-model launcher repos are needed. See [`docs/MODELS.md`](docs/MODELS.md) for the full catalog, Hugging Face `.xdna` weight links, and port defaults.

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
3. **First-run SmartScreen notice:** Because release binaries are unsigned, Windows Defender SmartScreen may show *"Windows protected your PC"* the first time you run `trihelix-desktop.exe` or `trihelix.exe`. Click **More info** and then **Run anyway**.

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

This produces two executables in `zig-out/bin/`:
- `trihelix` — Runtime CLI, WebUI (`trihelix web`), Desktop launcher (`trihelix ui`), TUI (`trihelix tui`), Model Hub, OpenAI HTTP/SSE servers, Music Studio, Embeddings, Decision server, and hardware probe.
- `trihelix-desktop` (`trihelix-desktop.exe` on Windows) — Zero-console native Win32 WebView2 Desktop App with system tray controls (and browser-shell launcher on Linux).

---

## Core Commands

- `trihelix ui [port=8095] [--allow-multiple]` *(alias: `desktop`)* — Launch the native Desktop App (Win32 WebView2 + system tray on Windows, browser shell on Linux).
- `trihelix web [port=8090] [host=127.0.0.1] [--no-open]` *(alias: `webui`)* — Launch the embedded browser Studio for model downloads, `.xdna` inspection, server control, chat, and Music Studio.
- `trihelix tui [--demo] [--snapshot <path>] [--color auto|truecolor|256|mono]` — Launch the pure-Zig terminal workbench for catalog downloads, local `.xdna` models, server control, and live logs.
- `trihelix pull <catalog_id|owner/repo|https://...> [--rev <main>] [--out <dir>] [--mode auto|prebuilt|safetensors]` — Download prebuilt `.xdna`/`.gguf` weights or repository files with `Range` resume and SHA-256 verification.
- `trihelix models [--dir <path>] [--json]` — List local `.xdna`, `.gguf`, and Safetensors checkpoints.
- `trihelix info <catalog_id_or_xdna_path> [--json]` — Show official catalog details (`--catalog` lists all 8 families) or verify and inspect a local `.xdna` checkpoint.
- `trihelix probe` — Check `hrx.dll` / `libhrx.so` ABI and detect XDNA 2 NPU devices.
- `trihelix serve <univ_b4_dir> <qwen4.xdna|.gguf> <engram.gguf|none> [port=8080]` — Start the Qwen4 OpenAI HTTP/SSE server.
- `trihelix serve-cascade3 <cascade3.xdna> [port=8085]` — Start the Cascade-3-30B-A3B OpenAI server.
- `trihelix serve-lfm3 <univ_b16_dir|cpu> <lfm3.xdna> <dflash2.xdna|none> [port=8087]` — Start the LFM3-1.7B fast edge chat OpenAI server (auto-probes sibling `b4`/`b16` kernel dirs when present).
- `trihelix serve-inkling2 <univ_b4_dir|cpu> <inkling2.xdna> <dflash2.xdna|none> [port=8080]` — Start the Inkling-2-Mini OpenAI server.
- `trihelix serve-hymt <univ_b4_dir|cpu> <hymt.xdna> [port=8082]` — Start the Hy-MT3-1.8B translation OpenAI server.
- `trihelix serve-embed <embeddinggemma2.xdna> [port=8086]` — Start the multimodal `/v1/embeddings` server.
- `trihelix serve-decision <univ_b16_dir|cpu> <kev_or_clef.xdna> [port=8082] [--head <file.khead|.chead>]` — Start the single-pass `/v1/systemone` decision server.
- `trihelix serve-music <univ_b4_dir|cpu> <lm.xdna> <dspark.xdna|none> <dit.xdna> <vae.xdna> [port=8099]` — Start the warm-loaded offline Music Studio web app (or run `trihelix music ... <out.wav>` once from CLI).

See [`docs/CLI_AND_ENV.md`](docs/CLI_AND_ENV.md) for all runtime commands, HTTP endpoints, and `TRIHELIX_*` variables.

---

## Documentation & Licenses

- **Supported Models & Model Hub:** [`docs/MODELS.md`](docs/MODELS.md)
- **CLI, HTTP API & Environment Variables:** [`docs/CLI_AND_ENV.md`](docs/CLI_AND_ENV.md)
- **WebUI Architecture & Evaluation:** [`docs/WEBUI_EVALUATION.md`](docs/WEBUI_EVALUATION.md)
- **Terminal UI Design Notes:** [`docs/TUI_DESIGN.md`](docs/TUI_DESIGN.md)
- **Custom XDNA 2 Kernels:** [`kernels/README.md`](kernels/README.md)
- **Project Guides:** [`AGENTS.md`](AGENTS.md) · [`CONTRIBUTING.md`](CONTRIBUTING.md) · [`CREDITS.md`](CREDITS.md) · [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) · **MIT License:** [`LICENSE`](LICENSE)
