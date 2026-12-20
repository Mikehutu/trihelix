# Supported Models and Recipe Repositories

TriHelix is an **open-source inference engine (`trihelix`)** with a built-in TUI/WebUI Model Hub. Think of TriHelix like a game console, and each model recipe like a separate game cartridge: the console runs the math fast, while each public recipe repository carries its own model guide, download script, and verified benchmarks.

This repository contains **zero** model weights or `.xdna` checkpoints. Official prebuilt `.xdna` checkpoints are distributed through the TriHelix Model Hub and Hugging Face recipe links below (`trihelix-forge` quantization tooling is currently private).

---

## Official Recipe Repositories

Clone any recipe below and run `.\start.ps1` (Windows) or `./start.sh` (Linux or WSL2). Each script downloads the matching TriHelix release bundle and `.xdna` weights for you, with no Python setup required.

| Model Family | Recipe Repository | Engine Command | Notes |
| :--- | :--- | :--- | :--- |
| **`Qwen/Qwen4-35B-A3B`** (`DFlash2` + `Engram`, HX 370) | [`Qwen4-35B-A3B-XDNA2-Ryzen-AI-HX370`](https://github.com/Mikehutu/Qwen4-35B-A3B-XDNA2-Ryzen-AI-HX370) | `trihelix serve` | MoE chat/coding with `0%`-GPU decode |
| **`Qwen/Qwen4-35B-A3B`** (Strix Halo 128 GB) | [`Qwen4-35B-A3B-XDNA2-Ryzen-AI-Max-395`](https://github.com/Mikehutu/Qwen4-35B-A3B-XDNA2-Ryzen-AI-Max-395) | `trihelix serve` | Experimental large-context Strix Halo setup |
| **`tencent/Hy-MT3-1.8B`** + Browser Extension | [`trihelix-translate`](https://github.com/Mikehutu/trihelix-translate) | `trihelix serve-hymt` | Offline translation server + MV3 Chrome/Edge extension |
| **`thinkingmachines/Inkling-2-Mini`** + `DFlash2` | [`Inkling-2-Mini-XDNA2-Ryzen-AI-HX370`](https://github.com/Mikehutu/Inkling-2-Mini-XDNA2-Ryzen-AI-HX370) | `trihelix serve-inkling2` | Looped transformer with speculative drafting |
| **`ACE-Music/ACE-Music-V1-Flash`** (`DSpark` + DiT + VAE) | [`ACE-Music-V1-Flash-XDNA2-Ryzen-AI-HX370`](https://github.com/Mikehutu/ACE-Music-V1-Flash-XDNA2-Ryzen-AI-HX370) | `trihelix music` / `serve-music` | End-to-end audio/music generation ([`.xdna` weights](https://huggingface.co/hutubros-lab/ACE-Music-V1-Flash-XDNA2)) |
| **`google/embeddinggemma-2`** (`Text` + `Image` + `Video` + `Audio`) | [`EmbeddingGemma-2-XDNA2-Ryzen-AI-HX370`](https://github.com/Mikehutu/EmbeddingGemma-2-XDNA2-Ryzen-AI-HX370) | `trihelix serve-embed` / `embed` | Full multimodal `768`-d Matryoshka embeddings ([`.xdna` weights](https://huggingface.co/hutubros-lab/EmbeddingGemma-2-XDNA2)) |

---

## Built-In Engine Targets

TriHelix includes native runtime support for these model families directly in the `trihelix` binary:

| Model Family | Engine Command (`trihelix`) | Role |
| :--- | :--- | :--- |
| **`nvidia/Nemotron-Labs-Cascade-3-30B-A3B`** | `serve-cascade3` / `bench-cascade3` | Hybrid Mamba-2 + MoE + NoPE GQA OpenAI server (+ `DFlash2`) |
| **`google/embeddinggemma-2`** | `serve-embed` / `embed` / `eval-embed` / `bench-embed` | Full multimodal (`Text` + `Image` + `Video` + `Audio`) `768`-d Matryoshka (`128/256/512/768`) OpenAI `/v1/embeddings` server (`784.26 MB` full Q8 / `286.21 MB` text-only) |
| **`Kev-4B`** | `serve-decision` / `extract-kev-features` | Single-pass structured decision grading (`.khead`) |
| **`Clef-Flash`** | `serve-decision` / `extract-clef-features` | Single-pass structured decision grading (`.chead`) |
| **`Nemotron` Decision** | `eval-nemotron` | Single-pass structured evaluation |

---

## Inspecting `.xdna` Checkpoints

Verify checksums, `4096B` page alignment, metadata, and per-tensor metrics on any local `.xdna` file:

```bash
trihelix info <model.xdna>
trihelix info <model.xdna> --json
```
