# TriHelix CLI and Environment Reference

This document lists the commands, HTTP decision endpoints, and environment variables supported by `trihelix` (`v1.0.0`).

---

## 1. `trihelix` Runtime Commands

Think of `trihelix web`, `trihelix tui`, `trihelix pull`, `trihelix models`, and `trihelix info` as your local workshop dashboard. They work on CPU-only and NPU machines alike so you can fetch verified `.xdna` model files, inspect checkpoints, and start inference servers without installing Python or Docker.

| Command | Arguments | Purpose |
| :--- | :--- | :--- |
| `web` *(alias `webui`)* | `[port=8090] [host=127.0.0.1] [--no-open]` | Launch the embedded TriHelix WebUI studio for model downloads, server management, and chat (`docs/WEBUI_EVALUATION.md`). |
| `tui` | `[--demo] [--snapshot <path>] [--color auto\|truecolor\|256\|mono] [--no-alt-screen] [--url <http://...>]` | Launch the pure-Zig terminal workbench for catalog pull, local `.xdna` inspection, server control, and live logs (`docs/TUI_DESIGN.md`). |
| `pull` | `<catalog_id_or_hf_repo_or_url> [--rev <main>] [--out <dir>] [--mode auto\|prebuilt\|safetensors]` | Download prebuilt `.xdna`/`.gguf` files or selective BF16 Safetensors from Hugging Face or HTTP(S) URLs with `Range` resume and SHA-256 checks. |
| `models` | `[--dir <path>] [--json]` | Scan the models directory and list local `.xdna`, `.gguf`, and Safetensors checkpoints. |
| `info` | `<catalog_id_or_xdna_path> [--json]` | Show official catalog entry metadata or inspect a local `.xdna` file header and tensor summary (`--catalog` lists all 7 official families). |
| `probe` | *(none)* | Check `hrx.dll` / `libhrx.so` ABI, detect XDNA 2 NPU devices, and print Linux `amdxdna` diagnostics if no device is found. |
| `serve` | `<univ_b4_dir> <qwen4.xdna> <engram.gguf\|none> [port=8080] [host=127.0.0.1]` | Start the Qwen4 OpenAI HTTP/SSE server (`GET /health`, `/v1/models`, `POST /v1/chat/completions`). |
| `serve-inkling2` | `<univ_b4_dir\|cpu> <inkling2.xdna> <dflash2.xdna\|none> [port=8080] [host=127.0.0.1]` | Start the Inkling-2-Mini OpenAI server with optional `DFlash2` drafting. |
| `serve-hymt` | `<univ_b4_dir\|cpu> <hymt.xdna> [port=8082] [host=127.0.0.1]` | Start the Hy-MT2/3-1.8B translation OpenAI server (with CORS + Private Network Access headers for browser extensions). |
| `serve-cascade3` | `<cascade3.xdna> [port=8085] [host=127.0.0.1]` | Start the Cascade-3-30B-A3B OpenAI server (streaming SSE and `reasoning_content` split). Set `TRIHELIX_CASCADE3_NPU_DIR` to enable NPU offload. |
| `bench-cascade3` | `<cascade3.xdna> [gen_toks=128] [--pp N] [--reps N] [--prompt realistic\|code\|repeat] [--profile] [--spec-ngram] [--verify-vk] [--verify-npu] [--npu-dir <dir>]` | Benchmark Cascade-3 prefill/decode speed, stage timings, Radeon Vulkan parity, XDNA 2 NPU parity, and bit-exact N-Gram speculative decoding. |
| `serve-decision` | `<univ_b16_dir\|cpu> <kev_or_clef.xdna> [port=8082] [host=127.0.0.1] [--head <file.khead\|.chead>]` | Start the single-pass structured decision server. Pass `cpu` to run on Zen 5 AVX-512 VNNI without an NPU. |
| `serve-embed` | `<embeddinggemma2.xdna> [port=8086] [host=127.0.0.1]` | Start the OpenAI-compatible multimodal `POST /v1/embeddings` server (`Text` + `Image` + `Video` + `Audio`, `768`-d Matryoshka `128..768`, `0%` GPU). |
| `embed` | `<embeddinggemma2.xdna> [text] [--image p] [--audio w] [--video f1,f2] [--prompt-name <name>] [--dim 768] [--json]` | Embed text, images (PNG/JPEG/BMP/PPM), audio (WAV), multi-frame video, or interleaved inputs into one vector. |
| `eval-embed` | `<embeddinggemma2.xdna> <golden.json>` | Verify exact token parity and cosine similarity vs PyTorch BF16 reference embeddings across text and multimodal inputs. |
| `bench-embed` | `<embeddinggemma2.xdna> [seq_len=128] [reps=20] [--image p] [--audio w]` | Benchmark cold load and Zen 5 embedding latency (`ms` and `tok/s`) for text, images, or WAV audio. |
| `music` | `<univ_b4_dir\|cpu> <lm.xdna> <dspark.xdna> <dit.xdna> <vae.xdna> <out.wav> [--caption ...] [--lyrics ...] [--duration 20] [--sampler ab3\|midpoint] [--steps 15] [--seed 2026]` | Run the 4-stage ACE Music pipeline once and write a `48 kHz` stereo `.wav` file. |
| `serve-music` | `<univ_b4_dir\|cpu> <lm.xdna> <dspark.xdna> <dit.xdna> <vae.xdna> [port=8099] [host=127.0.0.1]` | Start the warm-loaded offline Music Studio web app. |
| `extract-kev-features` | `<univ_b16_dir\|cpu> <kev4b.xdna> <dataset.jsonl> <out.kfeat>` | Extract post-norm `2560`-d hidden states into a checksummed `.kfeat` file. |
| `extract-clef-features` | `<univ_b16_dir\|cpu> <clef.xdna> <dataset.jsonl> <out.cfeat>` | Extract Clef-Flash hidden states into a checksummed `.cfeat` file. |
| `eval-kl` | `<univ_b4_dir> <qwen4.gguf\|.xdna> <engram.gguf\|none> <--save-ref\|--compare-ref> <file.klref>` | Measure exact FP32 KL divergence on Qwen4 against a saved `.klref` baseline. |
| `eval-kl-inkling2` | `<inkling2.gguf\|.xdna> <--save-ref\|--compare-ref> <file.klref> [univ_b4_dir\|cpu]` | Measure exact FP32 KL divergence on Inkling-2-Mini. |
| `eval-kl-hymt` | `<hymt.gguf\|.xdna> <--save-ref\|--compare-ref> <file.klref> [univ_b4_dir\|cpu]` | Measure exact FP32 KL divergence on Hy-MT. |
| `bench-vk` / `bench-vk-attn` | *(none)* | Benchmark Radeon Vulkan WMMA GEMM and causal `F16` + `Q8_32` flash-attention kernels with `f64` reference verification. |

---

## 2. Decision Server Endpoints (`serve-decision`)

Think of `serve-decision` as a fast multiple-choice grader instead of a free-form chat writer. In a single forward pass, it reads a JSON `state` and a set of schema `questions` (`choice`, `score`, or `noul`) and returns calibrated probabilities with `usage.output_tokens` always equal to `0`.

- **`GET /health`** — Returns `200 OK` (`"status":"ok"`) when healthy, or `503 Service Unavailable` (`"status":"degraded"`) when consecutive NPU driver errors reach `TRIHELIX_HEALTH_ERROR_THRESHOLD`. Reports `"engine":"trihelix"`, `"version":"1.0.0"`, `"model"`, `"head"`, `"temperature"`, `"requests_served"`, `"gpu_used_pct":0`, `"consecutive_hrx_errors"`, `"total_hrx_errors"`, `"stream_resets"`, and `"last_hrx_error"`.
- **`GET /v1/models`** *(alias `/models`)* — Lists the loaded decision model with `"owned_by":"trihelix"`.
- **`POST /v1/systemone`** *(alias `/systemone`)* — Evaluates `{"state":...,"questions":{...}}` and returns calibrated probabilities (`usage.output_tokens == 0`). Bodies over `16 MiB` return `413 Payload Too Large`; malformed JSON, invalid chunked encoding, or truncated `Content-Length` bodies return `400 Bad Request`.
- **`POST /v1/reload-head`** — Hot-reloads a `.khead` or `.chead` file from `{"path":"..."}` (or reloads the startup `--head` file when the body is empty) after verifying magic bytes, shape, and the FNV-1a checksum. Invalid files return `400 Bad Request` and keep live weights untouched.

---

## 3. Multimodal Embedding Endpoints (`serve-embed`)

Think of `serve-embed` like a universal barcode scanner for content: it turns text, pictures, audio clips, and short video frame sequences into matching `768`-number coordinates (or smaller Matryoshka prefixes such as `128`, `256`, or `512`) so related ideas sit close together regardless of format.

- **`GET /health`** — Reports `"status":"ok"`, `"engine":"trihelix"`, `"version":"1.0.0"`, `"model":"embeddinggemma-2"`, `"embedding_dim":768`, `"vision":true|false`, `"audio":true|false`, and `"gpu_used_pct":0`.
- **`POST /v1/embeddings`** *(alias `/embeddings`)* — Accepts optional `"dimensions"` (`1..768`) and `"prompt_name"` (`query`, `document`, `code retrieval`, etc.). `"input"` accepts:
  - A plain text string (`"input": "search query"`) or array of strings (`["a", "b"]`).
  - A multimodal content object or array of content parts:
    - `{"type":"text","text":"..."}`
    - `{"type":"image_url","image_url":{"url":"data:image/png;base64,..."}}` (PNG, Baseline JPEG, BMP, PPM)
    - `{"type":"input_audio","input_audio":{"data":"<base64 wav>","format":"wav"}}` (PCM 8/16/24/32-bit or IEEE float WAV, auto-resampled to `16 kHz`)
    - `{"type":"video_frames","frames":["data:image/png;base64,...", ...]}` (up to 32 frames, `max_soft_tokens=140` per frame)

---

## 4. Environment Variables

TriHelix reads `TRIHELIX_*` environment variables first and keeps silent fallback support for legacy `ZIG_XDNA_*` names.

| Variable | Default | Purpose |
| :--- | :--- | :--- |
| `HRX_DLL` / `HRX_LIB` | Auto-detected | Explicit path to `hrx.dll` (Windows) or `libhrx.so` (Linux). |
| `TRIHELIX_MODELS_DIR` | `%LOCALAPPDATA%\TriHelix\models` (Windows) / `$XDG_DATA_HOME/trihelix/models` (Linux) | Local directory used by `trihelix web`, `trihelix tui`, `trihelix pull`, and `trihelix models`. |
| `TRIHELIX_KERNELS_DIR` | Auto-detected (`<exe_dir>/kernels`, `./kernels`, `<models_dir>/kernels`) | Directory containing XDNA 2 kernel bundles (`univ_b4`, `univ_b16`). |
| `TRIHELIX_WEB_PORT` | `8090` | Default HTTP port for `trihelix web`. |
| `TRIHELIX_HF_TOKEN` | `""` *(falls back to `HF_TOKEN`)* | Optional Hugging Face bearer token for gated model repositories (stripped automatically on cross-origin CDN redirects). |
| `TRIHELIX_BIN` | Auto-detected (`trihelix` next to executable or on `PATH`) | Explicit path to the `trihelix` binary used by `trihelix web` and `trihelix tui` when launching servers. |
| `TRIHELIX_THREADS` | `8` (Inkling) / `12` (Cascade-3) / `12–16` (Qwen4) | Number of Zen 5 worker threads. |
| `TRIHELIX_SPIN_ITERS` | `2048` | Worker spin iterations before sleeping on kernel futex (`0` parks immediately). |
| `TRIHELIX_KV_QUANT` | `f16` | KV cache format for `Qwen4`, `Inkling2`, and `Hy-MT3`: `f16` keeps baseline KL parity; `q8` enables block-32 `Q8_32` compression (~47% smaller KV cache). |
| `TRIHELIX_CTX` | `65536` | Qwen4 context window size in tokens. |
| `TRIHELIX_DFLASH` | `""` | Path to `DFlash2` `.xdna` speculative drafter. |
| `TRIHELIX_DFLASH_MAX_W` | `3` | Maximum Inkling `DFlash2` draft width (`1..7`). |
| `TRIHELIX_VK_PREFILL` | `1` | Enable Radeon iGPU Vulkan prefill (`0` disables GPU prefill). |
| `TRIHELIX_NO_VK` | `0` | Set `1` to force Zen 5 AVX-512 CPU instead of Radeon Vulkan WMMA (for example in ACE Music). |
| `TRIHELIX_VK_ATTN` / `TRIHELIX_VK_ATTN_PCT` | `1` / `80` | Vulkan flash-attention mode (`0`=off, `1`=auto) and GPU token share (`%`; remainder runs on Zen 5). |
| `TRIHELIX_CASCADE3_NPU_DIR` | `""` | Directory holding `universal_cascade3_b8.xclbin` and transaction binaries for `serve-cascade3` / `bench-cascade3`. |
| `TRIHELIX_NO_NPU` | `0` | Set `1` to disable Cascade-3 NPU initialization even when `--npu-dir` or `TRIHELIX_CASCADE3_NPU_DIR` is set. |
| `TRIHELIX_CASCADE3_LM_Q4_TOPK` | `128` | Cascade-3 two-stage LM head shortlist size (`0` uses full `Q8_BF16`; `16..512` screens in `Q4_BF16` and rescores top-K in exact `Q8_BF16`). |
| `TRIHELIX_CASCADE3_LM_NPU_CHUNKS` | `0` | Opt-in chained XDNA 2 `k2688_m16384` LM head chunks (`0..8`, requires `--npu-dir`). |
| `TRIHELIX_CASCADE3_NPU_DEC_PCT` / `PF_PCT` | `0` | Opt-in Cascade-3 XDNA 2 NPU row share (`%`) for decode / prefill. |
| `TRIHELIX_CASCADE3_NPU_OPS` | `in,out,shup,shdn` | Comma-separated Cascade-3 projections eligible for NPU offload. |
| `TRIHELIX_CASCADE3_VK_PCT` | `0` | Opt-in Cascade-3 Radeon Vulkan row share (`%`) during `N=1` decode. |
| `TRIHELIX_GATHER_EARLY` | `1` | Enable async `PrefetchVirtualMemory` for `Q8_0` Engram. |
| `TRIHELIX_HEALTH_ERROR_THRESHOLD` | `1` | Consecutive HRX NPU errors before `/health` reports `"degraded"` (`503`). |
| `TRIHELIX_MAX_CLIENTS` | `64` | Maximum concurrent client threads in `serve` (excess clients receive `503`). |
| `TRIHELIX_DEBUG_REQUESTS` | `0` | Set `1` to write raw requests and outputs to `./trihelix-debug/req-<N>.*` for tool-call debugging. |

---

## 5. Related Architecture Docs

- [`docs/WEBUI_EVALUATION.md`](WEBUI_EVALUATION.md) — Evaluation of `stencil-hq/tern` and `open-webui/open-webui`, plus the embedded `trihelix web` architecture.
- [`docs/TUI_DESIGN.md`](TUI_DESIGN.md) — Pure-Zig terminal renderer, responsive breakpoints, and keybindings for `trihelix tui`.
