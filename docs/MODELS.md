# Supported Models and Model Hub

TriHelix is the **single tool to install, download, and run** all **8 official model families**. Think of TriHelix like a game console with a built-in store: install `trihelix` once, pick any model in the built-in Model Hub (or run `trihelix pull <catalog_id>`), and start serving with zero Python setup and no separate launcher repos.

This repository contains **zero** model weights or `.xdna` checkpoints. Prebuilt `.xdna` weights live on Hugging Face under [`hutubros-lab`](https://huggingface.co/hutubros-lab), and `trihelix` downloads and verifies them directly (`trihelix-forge` quantization tooling is currently private).

---

## Quick Start (One Tool for Every Model)

1. Open **TriHelix Studio** (`trihelix ui`, `trihelix web`, or `trihelix tui`) or stay in your terminal.
2. Download a model from the built-in catalog:
   ```bash
   trihelix info --catalog
   trihelix pull qwen4-35b-a3b
   ```
3. Launch it from **Model Launcher** (serves at `http://127.0.0.1:9999/v1`), or run a standalone CLI engine command from the table below.

---

## Port Defaults: Studio Launcher vs. Standalone CLI

> **Plain-English summary (ELI5):** When you launch any model from **Studio** (`trihelix ui`, `trihelix web`, or `trihelix tui`), TriHelix puts that model on **`http://127.0.0.1:9999/v1`** (auto-probing `9999..9975` if busy) so external apps only need one URL. When you launch engines manually from a terminal, each engine uses its own standalone port so you can run several side by side.

| Surface | URL / Default Ports |
| :--- | :--- |
| **Desktop App (`trihelix ui` / `trihelix-desktop`)** | `http://127.0.0.1:8095` |
| **Browser Studio (`trihelix web`)** | `http://127.0.0.1:8090` |
| **Studio Launcher API (`ui` / `web` / `tui`)** | `http://127.0.0.1:9999/v1` *(probes `9999..9975`)* |
| **Standalone CLI (`trihelix serve*`)** | `8080` (`serve`, `serve-inkling2`), `8082` (`serve-hymt`, `serve-decision`), `8085` (`serve-cascade3`), `8086` (`serve-embed`), `8087` (`serve-lfm3`), `8099` (`serve-music`) |

---

## Official Model Catalog (All 8 Families)

| Model Family | Catalog ID | Prebuilt `.xdna` Weights (HF) | CLI Command & Port | Highlights |
| :--- | :--- | :--- | :--- | :--- |
| **`Qwen/Qwen4-35B-A3B`** (`DFlash2` + `Engram`) | `qwen4-35b-a3b` | [`hutubros-lab/Qwen4-35B-A3B-XDNA2`](https://huggingface.co/hutubros-lab/Qwen4-35B-A3B-XDNA2) | `serve` / `run-qwen4` / `run-qwen4-mtp` *(`:8080`)* | Flagship MoE chat & coding (`univ_b4`, `0%`-GPU decode, `0.0276` nats KL vs `Q8_0`, `95.42%` Top-1, `28–44 tok/s` solo with `DFlash2 B=8`) |
| **`nvidia/Nemotron-Labs-Cascade-3-30B-A3B`** | `nemotron-cascade-3-30b-a3b` | *(BF16 source: [`nvidia/Nemotron-Labs-Cascade-3-30B-A3B`](https://huggingface.co/nvidia/Nemotron-Labs-Cascade-3-30B-A3B))* | `serve-cascade3` / `bench-cascade3` *(`:8085`)* | Hybrid Mamba-2 + MoE + NoPE GQA reasoning & chat (`16K` context, `enable_thinking` toggle, `~90 tok/s` prefill / `~28–29 tok/s` Zen 5 decode, optional `DFlash2`) |
| **`LiquidAI/LFM3-1.7B`** | `lfm3-1.7b` | *(BF16 source: [`LiquidAI/LFM3-1.7B`](https://huggingface.co/LiquidAI/LFM3-1.7B))* | `serve-lfm3` / `run-lfm3` / `bench-lfm3` *(`:8087`)* | Hybrid ShortConv + GQA fast edge chat (`~71 tok/s` mean / `88.7 tok/s` peak with `DFlash2` on pure Zen 5 `L1D-4x4`, `0%` NPU, `0%` GPU) |
| **`thinkingmachines/Inkling-2-Mini`** (`DFlash2`) | `inkling-2-mini` | [`hutubros-lab/Inkling-2-Mini-XDNA2`](https://huggingface.co/hutubros-lab/Inkling-2-Mini-XDNA2) | `serve-inkling2` / `run-inkling2` / `run-inkling2-mtp` *(`:8080`)* | Compact looped transformer + `DFlash2` (`univ_b4` NPU or CPU) |
| **`tencent/Hy-MT3-1.8B`** | `hy-mt3-1.8b` | [`hutubros-lab/Hy-MT3-1.8B-XDNA2`](https://huggingface.co/hutubros-lab/Hy-MT3-1.8B-XDNA2) | `serve-hymt` / `run-hymt` *(`:8082`)* | Fast multilingual offline translation (`univ_b4` NPU or CPU); backend for [`trihelix-translate`](https://github.com/Mikehutu/trihelix-translate) |
| **`google/embeddinggemma-2`** | `embeddinggemma-2` | [`hutubros-lab/EmbeddingGemma-2-XDNA2`](https://huggingface.co/hutubros-lab/EmbeddingGemma-2-XDNA2) | `serve-embed` / `embed` / `bench-embed` *(`:8086`)* | Full multimodal (`Text` + `Image` + `Video` + `Audio`, `784.26 MB` or `286.21 MB` text-only) `768`-d Matryoshka (`128..768`) embeddings (`~1,842–1,993 tok/s` text, `0%` GPU, `0%` NPU) |
| **`Clef-Flash` / `Kev-4B`** | `clef-flash` | [`hutubros-lab/Kev-4B-XDNA2`](https://huggingface.co/hutubros-lab/Kev-4B-XDNA2) | `serve-decision` / `extract-clef-features` / `extract-kev-features` *(`:8082`)* | Single-pass structured `/v1/systemone` decision grading (`.chead`/`.khead`, `univ_b16` NPU or CPU) |
| **`ACE-Music/ACE-Music-V1-Flash`** | `ace-music-v1-flash` | [`hutubros-lab/ACE-Music-V1-Flash-XDNA2`](https://huggingface.co/hutubros-lab/ACE-Music-V1-Flash-XDNA2) | `serve-music` / `music` *(`:8099`)* | 4-stage offline prompt-to-music studio (`LM` + `DSpark` + `DiT` + `Audio VAE`, `48 kHz` stereo WAV, `5s–240s`) |

---

## Hardware Notes

- **AMD Ryzen AI 9 HX 370 (Verified, `64–96 GB` DDR5):** All 8 families verified on Windows 11 x64 and Linux x64 (`amdxdna >= 6.14`).
- **AMD Ryzen AI Max+ 395 / Strix Halo (Experimental, `128 GB` UMA):** For `Qwen4-35B-A3B` on Strix Halo, set `TRIHELIX_THREADS=24` and `TRIHELIX_CTX=131072` (`128K` context with `40-CU` Radeon 8060S Vulkan prefill). XDNA 2 NPU decode on Max+ 395 silicon still needs community confirmation — share hardware reports in [Issue #1](https://github.com/Mikehutu/trihelix/issues/1).

---

## Companion Apps (Separate Repositories)

- **[`Mikehutu/trihelix-translate`](https://github.com/Mikehutu/trihelix-translate)** — Open-source, 100% offline Chrome/Edge/Brave MV3 browser translation extension powered by `trihelix serve-hymt`.

---

## Legacy Per-Model Recipe Repositories (Consolidated)

Earlier standalone launcher repositories (`Qwen4-35B-A3B-XDNA2-Ryzen-AI-HX370`, `Qwen4-35B-A3B-XDNA2-Ryzen-AI-Max-395`, `Inkling-2-Mini-XDNA2-Ryzen-AI-HX370`, `ACE-Music-V1-Flash-XDNA2-Ryzen-AI-HX370`, and `EmbeddingGemma-2-XDNA2-Ryzen-AI-HX370`) have been consolidated directly into **`Mikehutu/trihelix`** so you only have to install and update one tool.

---

## Inspecting `.xdna` Checkpoints

Verify checksums, `4096B` page alignment, metadata, and per-tensor metrics on any local `.xdna` file, or list all 8 catalog families:

```bash
trihelix info --catalog
trihelix info <model.xdna>
trihelix info <model.xdna> --json
```
