# TriHelix CLI, HTTP API, and Environment Reference

This document lists the commands, HTTP endpoints, and environment variables supported by `trihelix` (`v1.0.0`) and `trihelix-desktop`.

---

## 1. `trihelix` Runtime Commands

Think of `trihelix ui`, `trihelix web`, `trihelix tui`, `trihelix pull`, `trihelix models`, and `trihelix info` as your local workshop dashboard. They run on both CPU-only and NPU machines so you can download verified `.xdna` model files, check file headers, and launch inference servers without Python or Docker.

> **Port Guide (ELI5):**
> - **Studio UI Ports:** `trihelix ui` listens on `8095` and `trihelix web` listens on `8090` (both auto-fallback if busy unless pinned).
> - **Studio Launcher API Port:** When you start any model inside Studio (`ui`, `web`, or `tui` presets), TriHelix launches its API on **`http://127.0.0.1:9999/v1`** (probing `9999..9975` if busy) so external apps always have one predictable URL.
> - **Standalone CLI Ports:** Running `trihelix serve*` directly from a terminal uses per-engine defaults (`8080`, `8082`, `8085`, `8086`, `8087`, `8099`) so you can run multiple standalone daemons side by side.
> - **Loopback Security:** All servers bind to `127.0.0.1` by default so traffic never leaves your PC.

| Command | Arguments | Purpose |
| :--- | :--- | :--- |
| `ui` *(alias `desktop`)* | `[--port N] [port=8095] [--allow-multiple] [--smoke-ms N]` | Launch the native Desktop App (Win32 WebView2 + system tray on Windows; browser shell on Linux). |
| `web` *(alias `webui`)* | `[port=8090] [host=127.0.0.1] [--no-open]` *(also `--port N`, `--host <h>`)* | Launch the embedded TriHelix browser Studio (`docs/WEBUI_EVALUATION.md`). |
| `tui` | `[--demo] [--snapshot <path>] [--color auto\|truecolor\|256\|mono] [--no-alt-screen] [--url <http://...>]` | Launch the pure-Zig terminal workbench for catalog pull, local `.xdna` inspection, server control, and live logs (`docs/TUI_DESIGN.md`). |
| `pull` | `<catalog_id\|owner/repo\|https://...> [--rev <main>] [--out <dir>] [--mode auto\|prebuilt\|safetensors] [--filename <name>] [--sha256 <hex>]` | Download prebuilt `.xdna`/`.gguf` files, BF16 Safetensors, or direct URLs with `Range` resume and SHA-256 checks. |
| `models` | `[--dir <path>] [--json]` | Scan the models directory and list local `.xdna`, `.gguf`, and Safetensors checkpoints. |
| `info` | `<catalog_id_or_xdna_path> [--json]` / `info --catalog [--json]` | Show official catalog entry metadata, list all **8** official families (`--catalog`), or inspect a local `.xdna` header and tensor summary. |
| `probe` | *(none)* | Check `hrx.dll` / `libhrx.so` ABI, detect XDNA 2 NPU devices, and print Linux `amdxdna` diagnostics if no device is found. |
| `serve` | `<univ_b4_dir> <qwen4.xdna\|.gguf> <engram.gguf\|none> [port=8080] [host=127.0.0.1]` | Start the Qwen4 OpenAI HTTP/SSE server (`GET /health`, `/v1/models`, `POST /v1/chat/completions`). |
| `serve-cascade3` | `<cascade3.xdna> [port=8085] [host=127.0.0.1]` | Start the Cascade-3-30B-A3B OpenAI server (streaming SSE and `reasoning_content` split). Set `TRIHELIX_CASCADE3_NPU_DIR` to enable NPU offload. |
| `bench-cascade3` | `<cascade3.xdna> [gen_toks=128] [--pp N] [--reps N] [--prompt realistic\|code\|repeat] [--profile] [--spec-ngram] [--verify-vk] [--verify-npu] [--npu-dir <dir>] [--dflash <path>] [--dflash-k N] [--dflash-npu mode]` | Benchmark Cascade-3 prefill/decode speed, stage timings, Radeon Vulkan parity, XDNA 2 NPU parity, N-Gram speculative decoding, and `DFlash2` drafting. |
| `eval-cascade3-dflash` | `<cascade3.xdna> <dflash.xdna> <deliverables_dir>` | Verify Cascade-3 `DFlash2` speculative parity against deliverables. |
| `serve-lfm3` | `<univ_b16_dir\|cpu> <lfm3.xdna> <dflash2.xdna\|none> [port=8087] [host=127.0.0.1]` | Start the LiquidAI LFM3-1.7B OpenAI chat server with optional `DFlash2` drafting (auto-probes sibling `b4`/`b16` kernel dirs). |
| `run-lfm3` | `<univ_b16_dir\|cpu> <lfm3.xdna> <dflash2.xdna\|none> [prompt] [max_tokens=128]` | Run one LFM3-1.7B prompt on XDNA 2 NPU or Zen 5 CPU (auto-probes sibling `b4`/`b16` kernel dirs). |
| `bench-lfm3` | `<univ_b16_dir\|cpu> <lfm3.xdna> <dflash2.xdna\|none> [gen_tokens=128]` | Benchmark LFM3-1.7B prefill and decode throughput (auto-probes sibling `b4`/`b16` kernel dirs). |
| `eval-lfm3` | `<univ_b16_dir\|cpu> <lfm3.xdna> <dflash2.xdna\|none> <oracle.json>` | Verify LFM3-1.7B token and logit parity against golden oracle data (auto-probes sibling `b4`/`b16` kernel dirs). |
| `serve-inkling2` | `<univ_b4_dir\|cpu> <inkling2.xdna> <dflash2.xdna\|none> [port=8080] [host=127.0.0.1]` | Start the Inkling-2-Mini OpenAI server with optional `DFlash2` drafting. |
| `run-inkling2` | `<inkling2.xdna> [prompt] [max_tokens=96] [univ_b4_dir\|cpu]` | Run one Inkling-2-Mini prompt. |
| `run-inkling2-mtp` | `<univ_b4_dir\|cpu> <inkling2.xdna> <dflash2.xdna\|none> [prompt] [max_tokens=128]` | Run Inkling-2-Mini with `DFlash2` multi-token speculation. |
| `serve-hymt` | `<univ_b4_dir\|cpu> <hymt.xdna> [port=8082] [host=127.0.0.1]` | Start the Hy-MT3-1.8B translation OpenAI server (with CORS + Private Network Access headers for browser extensions). |
| `run-hymt` | `<univ_b4_dir\|cpu> <hymt.xdna> [prompt] [max_tokens=128]` | Run one Hy-MT3 translation prompt. |
| `serve-decision` | `<univ_b16_dir\|cpu> <kev_or_clef.xdna> [port=8082] [host=127.0.0.1] [--head <file.khead\|.chead>]` | Start the single-pass structured decision server. Pass `cpu` to run on Zen 5 AVX-512 VNNI without an NPU. |
| `eval-nemotron` | `<univ_b16_dir\|cpu> <nemotron.xdna> <dataset.jsonl> [max_rows=0]` | Evaluate single-pass Nemotron decision calibration and accuracy over JSONL rows. |
| `serve-embed` | `<embeddinggemma2.xdna> [port=8086] [host=127.0.0.1]` | Start the OpenAI-compatible multimodal `POST /v1/embeddings` server (`Text` + `Image` + `Video` + `Audio`, `768`-d Matryoshka `128..768`, `0%` GPU). |
| `embed` | `<embeddinggemma2.xdna> [text] [--image p] [--audio w] [--video f1,f2] [--prompt-name <name>] [--dim 768] [--json]` | Embed text, images (PNG/JPEG/BMP/PPM), audio (WAV), multi-frame video, or interleaved inputs into one vector. |
| `eval-embed` | `<embeddinggemma2.xdna> <golden.json>` | Verify exact token parity and cosine similarity vs PyTorch BF16 reference embeddings. |
| `bench-embed` | `<embeddinggemma2.xdna> [seq_len=128] [reps=10] [--image p] [--audio w]` | Benchmark cold load and Zen 5 embedding latency (`ms` and `tok/s`) for text, images, or WAV audio. |
| `music` | `<univ_b4_dir\|cpu> <lm.xdna> <dspark.xdna\|none> <dit.xdna> <vae.xdna> <out.wav> [--caption ...] [--lyrics ...] [--instrumental] [--duration 20] [--sampler ab3\|midpoint\|euler] [--steps 15] [--seed 2026] [--bpm auto\|<40..240>] [--keyscale auto\|<key>] [--timesignature auto\|4/4\|3/4\|6/8\|2/4\|5/4\|7/8] [--language auto\|en\|fi\|es\|fr\|de\|ja\|zh\|ko\|zxx] [--creativity 60]` | Run the 4-stage ACE Music pipeline once and write a `48 kHz` stereo `.wav` file (`5s–240s`). |
| `serve-music` | `<univ_b4_dir\|cpu> <lm.xdna> <dspark.xdna\|none> <dit.xdna> <vae.xdna> [port=8099] [host=127.0.0.1]` | Start the warm-loaded offline Music Studio web app and API. |
| `run-ace-lm` | `<univ_dir> <lm.xdna> [<dspark.xdna>\|none] [--max-music 64] [--caption ...] [--lyrics ...] [--duration N] [--seed 42] [--temp 1.0] [--top-k 100] [--top-p 0.95] [--penalty 1.2] [--out-tokens <path>]` | Run ACE Music Stage 1/2 LM (and optional DSpark drafter) to inspect plans or export semantic tokens. |
| `run-ace-dit` | `<dit.xdna> <vae.xdna> <tokens.json> <out.wav> [--caption ...] [--lyrics ...] [--sampler midpoint\|ab3\|euler] [--steps 16] [--seed 42] [--golden <st>] [--out-latent <path>]` | Run ACE Music Stage 3 DiT + Stage 4 VAE from exported tokens JSON or golden tensors. |
| `decode-ace-wav` | `<vae.xdna> <golden.safetensors> <out.wav>` | Decode a saved `dit_latent` tensor directly through Audio VAE to stereo `.wav`. |
| `extract-kev-features` | `<univ_b16_dir\|cpu> <kev4b.xdna> <dataset.jsonl> <out.kfeat>` | Extract post-norm `2560`-d hidden states into a checksummed `.kfeat` file. |
| `extract-clef-features` | `<univ_b16_dir\|cpu> <clef.xdna> <dataset.jsonl> <out.cfeat>` | Extract Clef-Flash hidden states into a checksummed `.cfeat` file. |
| `eval-kl` | `<univ_b4_dir> <qwen4.gguf\|.xdna> <engram.gguf\|none> <--save-ref\|--compare-ref> <file.klref>` | Measure exact FP32 KL divergence on Qwen4 against a saved `.klref` baseline. |
| `eval-kl-inkling2` | `<inkling2.gguf\|.xdna> <--save-ref\|--compare-ref> <file.klref> [univ_b4_dir\|cpu]` | Measure exact FP32 KL divergence on Inkling-2-Mini. |
| `eval-kl-hymt` | `<hymt.gguf\|.xdna> <--save-ref\|--compare-ref> <file.klref> [univ_b4_dir\|cpu]` | Measure exact FP32 KL divergence on Hy-MT. |
| `bench-vk` / `bench-vk-attn` | *(none)* | Benchmark Radeon Vulkan WMMA GEMM and causal `F16` + `Q8_32` flash-attention kernels with `f64` reference verification. |

---

## 2. Music Studio HTTP Endpoints (`serve-music`)

`serve-music` runs a warm-loaded music server so each track skips model reload (`0 ms` reload).

- **`GET /`** *(or `/index.html`)* — Serves the standalone Music Studio HTML app.
- **`GET /health`** — Reports `{"status":"ok","engine":"trihelix-music"}`.
- **`GET /v1/models`** *(alias `/models`)* — Lists the `"trihelix-music"` model entry with capabilities `["music","audio"]`.
- **`GET /api/status`** — Returns JSON telemetry: `status`, `stage_pct`, `stage_detail`, `backend_lm`, `backend_dit`, `backend_vae`, `load_ms`, `music_tokens`, `unique_tokens`, `tok_per_s`, `elapsed_s`, `generation_id`, `plan`, `timesignature`, `language`, `sampler`, `seed`, and `creativity`.
- **`GET /api/history`** — Returns a JSON array of up to 64 session takes (`id`, `caption`, `bpm`, `key`, `timesignature`, `language`, `sampler`, `seed`, `creativity`, `duration`, `tokens`, `elapsed_s`).
- **`POST /api/generate`** — Validates inputs (`caption`, `lyrics`, `instrumental`, `duration` `5..240`, `steps` `4..50`, `seed >= 1`, `sampler` `ab3|midpoint|euler`, `bpm`, `keyscale`, `timesignature`, `language`, `creativity` `0..100`) and starts async 4-stage generation. Returns `200 {"started":true}`, `400` on invalid input, or `409 Conflict` if a track is already generating.
- **`GET /api/audio`** *(optional `?id=<N>`)* — Streams the generated `48 kHz` 16-bit stereo WAV (`audio/wav`) for take `N` (or the latest take).

> Calling `/v1/chat/completions` on `serve-music`, `serve-embed`, or `serve-decision` returns a clear JSON `404` error pointing to the right endpoint for that server.

---

## 3. Decision Server Endpoints (`serve-decision`)

Think of `serve-decision` as a fast multiple-choice grader instead of a free-form chat writer. In a single forward pass, it reads a JSON `state` and a set of schema `questions` (`choice`, `score`, or `noul`) and returns calibrated probabilities with `usage.output_tokens` always equal to `0`.

- **`GET /health`** — Returns `200 OK` (`"status":"ok"`) when healthy, or `503 Service Unavailable` (`"status":"degraded"`) when consecutive NPU driver errors reach `TRIHELIX_HEALTH_ERROR_THRESHOLD`. Reports `"engine":"trihelix"`, `"version":"1.0.0"`, `"model"`, `"head"`, `"temperature"`, `"requests_served"`, `"gpu_used_pct":0`, `"consecutive_hrx_errors"`, `"total_hrx_errors"`, `"stream_resets"`, and `"last_hrx_error"`.
- **`GET /v1/models`** *(alias `/models`)* — Lists the loaded decision model with `"owned_by":"trihelix"`.
- **`POST /v1/systemone`** *(alias `/systemone`)* — Evaluates `{"state":...,"questions":{...}}` and returns calibrated probabilities (`usage.output_tokens == 0`). Bodies over `16 MiB` return `413 Payload Too Large`; malformed JSON, invalid chunked encoding, or truncated `Content-Length` bodies return `400 Bad Request`.
- **`POST /v1/reload-head`** — Hot-reloads a `.khead` or `.chead` file from `{"path":"..."}` (or reloads the startup `--head` file when the body is empty) after verifying magic bytes, shape, and the FNV-1a checksum. Invalid files return `400 Bad Request` and keep live weights untouched.

---

## 4. Multimodal Embedding Endpoints (`serve-embed`)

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

## 5. Environment Variables (Source-Verified)

Most TriHelix variables use `hrx.getEnvCompat`, which checks `TRIHELIX_*` first and silently falls back to legacy `ZIG_XDNA_*` names. Variables marked **No** in the `ZIG_XDNA_*` column are read directly without legacy prefix fallback.

| Variable | `ZIG_XDNA_*` Compat | Default | Effect |
| :--- | :--- | :--- | :--- |
| `HRX_DLL` / `HRX_LIB` | No | Auto-detected | Explicit path to `hrx.dll` (Windows) or `libhrx.so` (Linux). |
| `TRIHELIX_MODELS_DIR` | Yes | `%LOCALAPPDATA%\TriHelix\models` / `$XDG_DATA_HOME/trihelix/models` | Local models directory used by `ui`, `web`, `tui`, `pull`, and `models`. |
| `TRIHELIX_KERNELS_DIR` | Yes | Auto-detected (`<exe_dir>/kernels`, `./kernels`, `<models_dir>/kernels`) | Directory containing XDNA 2 kernel bundles (`univ_b4`, `univ_b16`). |
| `TRIHELIX_UNIV_B16_DIR` | Yes | Sibling `-b16` / `../kernels-b16` | Directory containing `universal_int4_b16.xclbin` for batched prefill (`Qwen4`, `Hy-MT3`, `LFM3`, `decision`). |
| `TRIHELIX_WEB_PORT` | Yes | `8090` (`web`) / `8095` (`ui`) | Default HTTP port for `trihelix web` and `trihelix ui`. |
| `TRIHELIX_BIN` | Yes | Auto-detected (`trihelix` next to exe or on `PATH`) | Explicit path to the `trihelix` binary spawned by Studio (`ui`, `web`, `tui`). |
| `TRIHELIX_HF_ENDPOINT` | Yes *(also `HF_ENDPOINT`)* | `https://huggingface.co` | Custom Hugging Face Hub base URL or mirror used by `pull` and Model Hub. |
| `TRIHELIX_HF_TOKEN` | Yes *(also `HF_TOKEN`)* | `""` | Optional Hugging Face bearer token for gated repos (stripped on cross-origin CDN redirects). |
| `TRIHELIX_THREADS` | Yes | `12` (`Cascade-3`, Win `LFM3`/`Hy-MT3`) / `16` (`Qwen4`, `Clef`, Linux `LFM3`/`Hy-MT3`) | Number of Zen 5 worker threads. |
| `TRIHELIX_SPIN_ITERS` | Yes | `2048` | Worker spin iterations before sleeping on kernel futex (`0` parks immediately). |
| `TRIHELIX_CTX` | Yes | `65536` (`Qwen4`) / `8192` (`LFM3`, `Hy-MT3`) | Context window size in tokens. |
| `TRIHELIX_KV_QUANT` | Yes | `f16` (`q8` on `Cascade-3`) | KV cache format for `Qwen4`, `Cascade-3`, `Inkling2`, and `Hy-MT3` (`f16` full precision vs `q8` `Q8_32` compression). |
| `TRIHELIX_SESSION_DIR` | Yes | `""` | Optional NVMe directory for persistent checksummed `.thkv` prefix/session checkpoints (`serve` Qwen4 & `serve-cascade3`) enabling millisecond cold resume across restarts. |
| `TRIHELIX_SESSION_MAX_GB` | Yes | `20` | Maximum disk budget (GiB) for `TRIHELIX_SESSION_DIR` before oldest `.thkv` checkpoints are LRU-pruned (`0` = unlimited). |
| `TRIHELIX_DCBOX_MIN_CTX` | Yes | `32768` | Context token threshold where Qwen4 decode activates zero-underestimation `DcBox16(256)` sparse KV attention (sink + top-128 cold blocks + 512 hot tail); `0` keeps dense attention at all lengths. |
| `TRIHELIX_KV_F16` | Yes | `0` | LFM3-1.7B KV cache override (`0` uses `Q8_32` by default; set `1` to force `F16` KV). |
| `TRIHELIX_LFM3_FAST_DECODE` | Yes | `1` | Enable Zen 5 AVX-512 fast CPU decode path for LFM3-1.7B (`0` disables). |
| `TRIHELIX_HYMT_FAST_DECODE` | Yes | `1` | Enable Zen 5 AVX-512 fast CPU decode path for Hy-MT3 (`0` disables). |
| `TRIHELIX_DFLASH` | Yes | `""` | Path to `DFlash2` `.xdna` speculative drafter (`Qwen4`). |
| `TRIHELIX_DFLASH_MAX_W` | Yes | `3` | Maximum Inkling-2 `DFlash2` draft width (`1..7`). |
| `TRIHELIX_DFLASH_FIXED_W` / `TAU` / `EDGE_W` | Yes | `-1` / `1.0` / `1.0` | Override `DFlash2` fixed draft width, temperature `tau`, and edge weight. |
| `TRIHELIX_PACK_CACHE` | Yes | `""` | Optional packed-weight cache path for `Qwen4`. |
| `TRIHELIX_GATHER_EARLY` | Yes | `1` | Enable async `PrefetchVirtualMemory` for `Q8_0` Engram (`Qwen4`). |
| `TRIHELIX_VK_PREFILL` | Yes | `1` | Enable Radeon iGPU Vulkan prefill on `Qwen4` (`0` disables GPU prefill). |
| `TRIHELIX_VK_ATTN` / `TRIHELIX_VK_ATTN_PCT` | Yes | `1` / `80` | Vulkan flash-attention mode (`0`=off, `1`=auto) and GPU token share (`%`). |
| `TRIHELIX_NO_VK` / `TRIHELIX_NO_VK_GEMV` | No | `0` | Set `1` to disable Radeon Vulkan WMMA or Vulkan GEMV and run on Zen 5 AVX-512 CPU instead. |
| `TRIHELIX_CASCADE3_NPU_DIR` | Yes | `""` | Directory holding `universal_cascade3_b8.xclbin` and transaction binaries for `Cascade-3`. |
| `TRIHELIX_CASCADE3_DFLASH` | Yes | `""` | Optional `DFlash2` `.xdna` drafter path for `serve-cascade3`. |
| `TRIHELIX_NO_NPU` | Yes | `0` | Set `1` to disable Cascade-3 NPU initialization (and clear `univ_b16` in WebUI launcher). |
| `TRIHELIX_CASCADE3_LM_Q4_TOPK` | Yes | `128` | Cascade-3 two-stage LM head shortlist size (`0` uses full `Q8_BF16`; `16..512` screens in `Q4_BF16`). |
| `TRIHELIX_CASCADE3_LM_NPU_CHUNKS` | Yes | `0` | Opt-in chained XDNA 2 LM head chunks (`0..8`, requires NPU dir). |
| `TRIHELIX_CASCADE3_NPU_DEC_PCT` / `PF_PCT` | Yes | `0` | Opt-in Cascade-3 XDNA 2 NPU row share (`%`) for decode / prefill. |
| `TRIHELIX_CASCADE3_NPU_OPS` | Yes | `in,out,shup,shdn` | Comma-separated Cascade-3 projections eligible for NPU offload. |
| `TRIHELIX_CASCADE3_VK_PCT` | Yes | `0` | Opt-in Cascade-3 Radeon Vulkan row share (`%`) during `N=1` decode. |
| `TRIHELIX_CLEF_CPU_SPLIT` / `NPU_PCT_2K` / `NPU_PCT_4K` / `CACHE_SLOTS` | Yes | `1` / `55` / `35` / `DEFAULT_PREFIX_SLOTS` | Clef-Flash CPU/NPU split, NPU share at 2K/4K context, and prefix cache slot count. |
| `TRIHELIX_MAX_TOKENS` | Yes | `16384` | Default max output tokens when omitted from `/v1/chat/completions`. |
| `TRIHELIX_TEMP` / `TOP_P` / `MIN_P` / `REPEAT_PENALTY` | Yes | `0.6` / `0.95` / `0.05` / `1.05` | Default sampling parameters for `serve` when omitted from request JSON. |
| `TRIHELIX_THINK` / `TRIHELIX_THINK_AS_CONTENT` | Yes | `0` / `0` | Enable `<think>` reasoning generation (`1`) and emit reasoning inside `content` instead of `reasoning_content` (`1`). |
| `TRIHELIX_LIVE_LOG` | Yes | `1` | Print live server request/throughput summary lines (`0` quiets logs). |
| `TRIHELIX_BATCH_WAIT_MS` | Yes | `6` | Batch coalescing wait window in milliseconds (`0..50`) for `serve`. |
| `TRIHELIX_MAX_CLIENTS` | Yes | `64` | Maximum concurrent client threads in `serve` (excess clients receive `503`). |
| `TRIHELIX_HEALTH_ERROR_THRESHOLD` | Yes | `1` | Consecutive HRX NPU errors before `/health` reports `"degraded"` (`503`). |
| `TRIHELIX_DEBUG_REQUESTS` | Yes | `0` | Set `1` to dump raw requests and outputs to `./trihelix-debug/req-<N>.*`. |

---

## 6. Related Architecture Docs

- [`docs/WEBUI_EVALUATION.md`](WEBUI_EVALUATION.md) — Evaluation of `stencil-hq/tern` and `open-webui/open-webui`, plus the embedded `trihelix web` architecture.
- [`docs/TUI_DESIGN.md`](TUI_DESIGN.md) — Pure-Zig terminal renderer, responsive breakpoints, and keybindings for `trihelix tui`.
