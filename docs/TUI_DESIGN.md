# TriHelix TUI Design Notes

This document explains the design of `trihelix tui`. It maps proven patterns from the TensorFold Zig terminal stack (`docs/control.md`, `zig/src/server/live.zig`, `zig/src/server/log.zig`, `zig/src/cli/pull.zig`, `zig/src/cli/hub.zig`) to TriHelix's pure-Zig implementation in `src/tui_term.zig` and `src/tui.zig`.

> **Plain-English summary (ELI5):** A terminal UI paints text and colors into a grid of character cells, just like a simple spreadsheet. Instead of rewriting the whole screen every second (which causes flicker), TriHelix compares the new grid against the previous grid and only sends the cells that changed.

---

## 1. Terminal Capability and Width Detection

Adopted from `live.zig`, `log.zig`, and `control.md`:

- **TTY and Environment Checks:** At startup, `src/tui_term.zig` checks whether stdin/stdout attach to a terminal (`isatty` / Win32 `GetConsoleMode`), reads `NO_COLOR`, `COLORTERM`, `COLUMNS`, and `LINES`, and applies CLI overrides (`--color auto|truecolor|256|mono`, `--no-alt-screen`, `--snapshot <path>`).
- **Window Size Queries:**
  - **Linux:** Queries `ioctl(TIOCGWINSZ)` on stdout and falls back to `COLUMNS` / `LINES` or `128x36` in non-TTY snapshot mode.
  - **Windows 11:** Queries `GetConsoleScreenBufferInfo` on `STD_OUTPUT_HANDLE` (`dwSize` / `srWindow`) and falls back to `COLUMNS` / `LINES` or `128x36`.
- **Cross-Platform Raw Input Without Mixing APIs:**
  - **Linux:** Uses `tcgetattr` / `tcsetattr` to disable canonical buffering and echo (`ICANON=0`, `ECHO=0`, `VMIN=0`, `VTIME=1`), and parses incoming VT escape sequences.
  - **Windows 11:** Enables `ENABLE_VIRTUAL_TERMINAL_PROCESSING` on stdout, `ENABLE_VIRTUAL_TERMINAL_INPUT` on stdin, and UTF-8 output (`SetConsoleOutputCP(65001)`). Reads raw bytes with `WaitForSingleObject` + `ReadFile` on `STD_INPUT_HANDLE` so both platforms share the same VT escape parser. It never mixes `ReadConsoleInputW` with VT byte reads.
- **Clean Restore on Exit and Signals:** The terminal wrapper saves the original `termios` (Linux) or console input/output modes and codepage (Windows). On normal exit, `SIGINT`, `SIGTERM`, or `CTRL_C_EVENT`, it writes `\x1b[?1049l\x1b[?25h\x1b[0m` (leave alternate screen, show cursor, reset SGR) and restores the saved console state.

---

## 2. Synchronized Diff Rendering and Output Isolation

Adopted from `log.zig` and `live.zig`:

- **Double-Buffered Cell Grid (`CellBuffer`):** `src/tui_term.zig` maintains a `front` and `back` grid of cells (`{ cp: u21, fg: Color, bg: Color, bold: bool, dim: bool }`). Each frame renders into `back`, diffs against `front`, and emits minimal cursor-positioned ANSI updates.
- **Synchronized Output Brackets:** Frame diffs are wrapped in `\x1b[?2026h` (begin synchronized update) and `\x1b[?2026l` (end synchronized update), guarded by a mutex, and written directly to stdout in full chunks without any 4096-byte truncation cap.
- **Child Log Isolation (`LogRing`):** Background `trihelix serve*` processes never write directly to the terminal. `src/process_mgr.zig` drains `stdout` and `stderr` concurrently into a bounded, mutex-protected `LogRing` that strips unsafe control characters (`0x00`–`0x1F` except `\t`, `0x7F`, and ANSI CSI sequences). The TUI renders those clean lines inside View `5 Logs & Probe`.

---

## 3. Branding and Half-Block TrueColor Emblem

Adopted from `control.md` and `assets/trihelix-logo.svg`:

- **24x5 Half-Block TriHelix Emblem:** When TrueColor is active (`COLORTERM=truecolor|24bit` or `--color truecolor`, and `NO_COLOR` is unset) and the sidebar width is `>= 24` columns, `src/tui_term.zig` draws a `24x10` pixel representation of the three intertwined TriHelix strands (`#06B6D4` Cyan for XDNA 2 NPU, `#F59E0B` Amber for Radeon iGPU, `#8B5CF6` Violet for Zen 5 CPU on `#0B1020` Obsidian) into `24x5` terminal cells using upper half-block `▀` (`U+2580`) with 24-bit foreground (top pixel) and 24-bit background (bottom pixel) SGR codes.
- **Graceful Degradation:** Under `256`, `mono`, `NO_COLOR`, or narrow sidebars (`< 24` columns), the renderer automatically replaces the pixel emblem with a crisp text wordmark (`TriHelix // XDNA2 · iGPU · CPU`).

---

## 4. Responsive Layout and Views

Adopted from `control.md`:

- **Minimum Usable Threshold (`72x23`):** Below `72` columns or `23` rows, `src/tui.zig` displays a centered small-terminal guard notice (`Terminal too small — resize to >= 72x23`) instead of garbled wrapped borders.
- **Compact Layout (`72x23` to `125x31`):** Uses a single main pane with a compact top tab bar, active server pill, and footer key legend.
- **Full Master-Detail Layout (`>= 126x32`):**
  - **Left Sidebar (28 cols):** TriHelix half-block emblem (or fallback wordmark), 5-view navigation list, active server status pill, and quick hardware summary.
  - **Top 4-Tile Telemetry Strip:** `1 NPU (XDNA 2)`, `2 iGPU / Kernel`, `3 CPU / Host`, `4 Server / Health`.
  - **Main Workspace (5 Views):**
    1. `1 Overview` — System probe, active download job progress, local model count, and running server summary.
    2. `2 Catalog & Pull` — Official **8-family** TriHelix model catalog (`qwen4-35b-a3b`, `nemotron-cascade-3-30b-a3b`, `inkling-2-mini`, `hy-mt3-1.8b`, `embeddinggemma-2`, `clef-flash`, `ace-music-v1-flash`, `lfm3-1.7b`) with filter (`/`), prebuilt `.xdna` vs. Safetensors pull (`Enter`/`s`), and live download progress.
    3. `3 Local Models` — Scanned local `.xdna`, `.gguf`, and Safetensors directories with `.xdna` inspection details and 1-key server selection (`Enter`/`s`).
    4. `4 Server & Chat` — Launch (`Enter`/`s`), stop (`x`), or restart (`r`) `trihelix serve*` engines (including `serve-lfm3`, `serve-cascade3`, `serve-music`, and `serve`), or monitor a remote `--url` endpoint read-only. Quick chat checks the active engine and shows clear status guidance when a non-chat engine (`serve-music`, `serve-embed`, or `serve-decision`) is running.
    5. `5 Logs & Probe` — Scrollable (`PgUp`/`PgDn`/`End`) and filterable (`f`) child logs from `LogRing` plus HRX hardware probe details.
  - **Footer Dock:** Contextual key legend, status banner, or active inline prompt / target-pinned confirmation strip.

---

## 5. Keybindings, Target-Pinned Confirmations, and Telemetry Honesty

Adopted from `control.md`, `live.zig`, and `pull.zig`:

- **Navigation and Actions:**
  - `j` / `k` or `↑` / `↓`: Move row selection.
  - `1`–`5`, `Tab`, `Shift+Tab`: Switch between the 5 views.
  - `Enter` / `s`: Run the primary action for the current view (pull catalog entry, select local `.xdna`, or start selected server).
  - `x` / `r`: Stop (`x`) or restart (`r`) the active server through a **target-pinned confirmation strip**. The strip records the exact server command, model name, and port when opened, so changing selection before pressing `y` cannot retarget a destructive operation.
  - `/`: Filter catalog or local models by text.
  - `f`: Filter logs using literal case-insensitive substring matching.
  - `PgUp` / `PgDn` / `End`: Scroll logs up/down or jump to the bottom and resume live tailing.
  - `Space`: Pause or resume background telemetry polling (`1000 ms` default; inference keeps running).
  - `?`: Toggle the help overlay.
  - `Esc`: Layered back-out — closes help/confirmation/input first, clears active filter next, or returns to `1 Overview`.
  - `q` / `Ctrl+C`: Cleanly stops any server spawned during the TUI session, restores the terminal, and exits.
- **Telemetry Honesty:** Missing or unavailable numbers render as `—` (em-dash), never as a fake `0`. A real measured `0` renders as `0`. Numbers use comma-grouped thousands and compact middle-dot (`·`) separators. Monitoring polls `GET /health` only and never sends synthetic generation requests.
- **Hub and Pull Discipline:** Catalog and HF pulls validate repo/URL safety, resolve model trees, resume `.incomplete` files with HTTP `Range`, and verify SHA-256 digests before atomic rename via `src/model_hub.zig`.
