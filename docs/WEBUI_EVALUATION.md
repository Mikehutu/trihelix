# TriHelix WebUI & Desktop Architecture Evaluation

This document compares three WebUI options for TriHelix on Windows 11 x64 and Linux x86_64:

1. **Option A:** `stencil-hq/tern` alone (`tern` / `tern-web`)
2. **Option B:** `stencil-hq/tern` paired with `open-webui/open-webui`
3. **Option C (Selected):** Pure-Zig embedded custom-themed `trihelix web` (`8090`) and `trihelix ui` / `trihelix-desktop` (`8095`), using Tern's UI design discipline and preserving OpenAI/`open-webui` client interoperability via `http://127.0.0.1:9999/v1`

Think of TriHelix like a single-box local workshop: a user wants to open one tool, fetch prebuilt `.xdna` model weights, inspect headers, start an inference server, compose music, and chat without installing Python, PyTorch, Docker, or a Rust toolchain first.

---

## 1. What Each Reference Project Is

### 1.1 `https://github.com/stencil-hq/tern` (MIT License, Rust)
- **Actual role:** A GPU-accelerated multiplexing terminal and workspace built on `StencilKit` (custom retained DOM + CSS engine + `wgpu`/Metal/DX11/Vulkan compositor), a session daemon (`tern`), Luau plugins, and the Tern Surface Protocol (TSP).
- **Web client (`app/tern-web`, via `tern web serve`):** Streams a **WebAssembly + WebGPU terminal canvas** over WebSocket to an attached `tern` session daemon. It is a terminal multiplexer in the browser, not a model catalog, weight quantizer, or inference launcher.
- **What transfers well to TriHelix:** Tern's design guide (`docs/src/guides/design.md`) defines strict, clean interface discipline: page layout instead of a pile of cards, 1px hairline dividers, semantic color tokens, tabular numerals (`tabular-nums`) for telemetry, and explicit loading, empty, error, and success states.

### 1.2 `https://github.com/open-webui/open-webui` (Open WebUI License, Python 3.12 + SvelteKit)
- **Actual role:** A full-stack self-hosted AI chat and RAG platform (`pyproject.toml` pulls `fastapi`, `uvicorn`, `sqlalchemy`, `chromadb`, `transformers`, `sentence-transformers`, `accelerate`, `pyarrow`, `pandas`, `pypdf`, and related ML/RAG libraries) built around Ollama and OpenAI-compatible HTTP endpoints.
- **Operational gap:** Open WebUI talks to already-running inference servers. It does not inspect local `.xdna` headers, download prebuilt `.xdna` checkpoints from the TriHelix Model Hub, or manage `trihelix serve*` child processes.
- **License restriction (Open WebUI License, Clause 4):** Prohibits altering, removing, obscuring, or replacing `"Open WebUI"` branding, logos, or identifiers in deployments exceeding 50 end users in any 30-day period without written permission or an enterprise license.

---

## 2. Comparison Matrix

| Criterion | Option A: `tern` alone (`tern` / `tern-web`) | Option B: `tern` + `open-webui` | Option C (Selected): Embedded Pure-Zig `trihelix web` / `trihelix ui` |
| :--- | :--- | :--- | :--- |
| **Runtime & Install Footprint** | Heavy: requires Rust nightly + native Tern install or WebGPU WASM build (`just tern-web`) | Very heavy: requires Python 3.12 + multi-GB ML/RAG packages or Docker Desktop | **Zero extra runtime:** ships inside `trihelix` and `trihelix-desktop` via `@embedFile` |
| **Windows 11 + Linux UX** | Requires installing Tern and a browser with WebGPU enabled | Requires Docker Desktop or Python venv setup on Windows 11 | **1 command or click:** `trihelix-desktop.exe` / `trihelix ui` (`8095`) or `trihelix web` (`8090`) |
| **Download `.xdna` / `.gguf` & BF16 Safetensors** | Not built-in (requires manual shell commands in a terminal pane) | Supports Ollama pull only; no `.xdna` or HF BF16 Safetensors pipeline | **Native:** Built-in **8-model** catalog + custom HF repo/URL downloader with `Range` resume & SHA-256 verification |
| **`.xdna` Inspection** | Raw terminal text only | Not supported without custom backend plugins | **Native:** Built-in `inspect` header, `4096B` alignment, and FNV-1a verification view |
| **Multi-Engine Server Launch (`serve*`)** | Manual shell commands in panes | Connects to external URLs only; cannot spawn or stop `trihelix` | **Native:** Spawns, monitors (`/health`), switches, and stops `serve`, `serve-cascade3`, `serve-lfm3`, `serve-inkling2`, `serve-hymt`, `serve-decision`, `serve-embed`, and `serve-music` |
| **Music Studio** | Not built-in | Not built-in | **Native:** Warm-loaded `5s–240s` composer with collapsible **Musical Controls** drawer (Vocal Language, Time Signature, Sampler, Seed lock/randomize, Creativity slider, `[Verse]`/`[Chorus]` chips) |
| **TriHelix Branding & License** | MIT, but renders a terminal canvas instead of an AI workbench | **Restricted by Open WebUI License Clause 4** (>50 users cannot rebrand) | **100% MIT**, custom TriHelix Obsidian + Cyan/Amber/Violet theme aligned with `assets/trihelix-logo.svg` |
| **External `open-webui` & Agent Interop** | Not applicable | Native | **Preserved automatically:** Launcher binds to `http://127.0.0.1:9999/v1` (probing `9999..9975`) with **Connect Apps** snippets for Bash, PowerShell, Hermes, and Open WebUI |

---

## 3. Selection Decision & Architecture

### Why Option A Was Rejected
`stencil-hq/tern` is a terminal emulator. Asking an end user to install a Rust daemon and interact with raw terminal panes just to download a model, convert Safetensors to `.xdna`, and start a chat server fails the zero-hassle desktop experience goal.

### Why Option B Was Rejected
Pairing `tern` with `open-webui` breaks TriHelix's core **"zero Python, zero PyTorch, zero Docker"** guarantee. On Windows 11 in particular, pulling multi-gigabyte Python RAG dependencies just to run a local 1.7B–35B NPU binary creates severe install friction, leaves `.xdna` Model Hub integration disconnected, and imposes Clause 4 branding restrictions.

### Why Option C Was Selected
**Option C (`trihelix web` + `trihelix ui` / `trihelix-desktop`)** keeps the entire workbench inside pure-Zig binaries while taking the best parts of both references:

1. **Zero-dependency embedded frontend (`@embedFile`):** `src/webui.zig` embeds `index.html`, `app.css`, `app.js`, and `trihelix-logo.svg` directly in the executable (matching the proven pattern of `src/music_studio.zig`). `src/desktop.zig` hosts the same UI inside native Win32 WebView2 with a system tray menu (`trihelix-desktop.exe`) on Windows and a browser shell on Linux.
2. **Shared Zig control plane:** `src/webui.zig` reuses `src/model_hub.zig` (8-model catalog, workspace scanner, `.xdna` inspector, resumable SHA-256 downloader) and `src/process_mgr.zig` (`trihelix serve*` process manager, concurrent log ring, hardware probe).
3. **Tern-inspired visual discipline + TriHelix identity:** The UI applies Tern's hairline borders, clean page hierarchy, tabular numeric alignment, and explicit four-state feedback (loading, empty, error, success) over TriHelix's Obsidian (`#0B1020` / `#111827`) and 3-Strand (`#06B6D4` NPU, `#F59E0B` iGPU, `#8B5CF6` CPU) palette.
4. **Simple-first Music Studio:** Keeps the primary composer uncluttered while placing Vocal Language, Time Signature, Sampler (`ab3`/`midpoint`/`euler`), Seed lock/randomize, Creativity slider (`0%–100%`), BPM, Key/Scale, and 1-click `[Verse]`/`[Chorus]` lyric chips inside the collapsible Musical Controls drawer. `src/webui.zig` proxies up to `64 MiB` WAV takes cleanly for `5s–240s` tracks.
5. **Loopback CSRF protection & Connect Apps:** Control-plane `POST /api/*` routes reject non-loopback `Origin` headers with `403 Forbidden`, preventing malicious webpages from starting processes or writing files while inference servers keep OpenAI CORS enabled on `/v1/*`. Users can copy the live `http://127.0.0.1:9999/v1` URL from the header bar or **Connect Apps**.
