# TriHelix Public Release Plan

This document tracks everything required to take `TriHelix` (`trihelix.exe`) from a private engineering monorepo to a clean, honest, zero-surprise public release.

---

## 1. Repository & Distribution Architecture (No Models in Engine Repo)
- **`trihelix` repository:** Pure-Zig runtime (`trihelix.exe` + embedded TUI/WebUI/Model Hub), custom AIE2P IRON kernel sources (`kernels/`), unit tests, docs, and CI. **Zero model weights, `.xdna`, or `.gguf` files are ever committed to `trihelix`.**
- **Offline quantizer (`trihelix-forge`):** Maintained separately while calibration recipes mature. Official `.xdna` checkpoints are distributed through Hugging Face and the TriHelix Model Hub.
- **Recipe repositories (linked from `trihelix/README.md`):**
  - `Qwen4-35B-A3B-XDNA2-Ryzen-AI-HX370` — zero-config `start.sh` / `start.ps1` OpenAI endpoint for `Qwen4-35B-A3B`.
  - `Inkling-2-Mini-XDNA2-Ryzen-AI-HX370` — zero-config `start.sh` / `start.ps1` OpenAI endpoint for `Inkling-2-Mini` + `DFlash2`.
  - Future Strix Halo (`Ryzen AI Max+ 395`) recipes once silicon-verified.
- **Model Checkpoints (Hugging Face):** Host pre-quantized `.xdna` files + `SHA256SUMS.txt` on Hugging Face for one-click Model Hub downloads.

---

## 2. Audit Findings — "Zero Negative Surprises" (Docs vs Code Truth)
Codebase audit on `2026-12-09` identified these exact mismatches to fix before flipping public:
1. **Telemetry & Branding Consistency:**
   - `src/http_server.zig` (`L1241, L1250`) still returns `"engine":"zig-xdna","version":"0.12.2"` and `"owned_by":"zig-xdna"` on Qwen4 `/health` and `/v1/models` (while Inkling returns `"engine":"trihelix"`).
   - `src/vk_gpu.zig` (`L583-584`) sets `pApplicationName`/`pEngineName = "zig-xdna"`.
   - Legacy docstrings in `src/main_engine.zig`, `src/http_server.zig`, `src/sampling.zig`, `src/xdna_format.zig`, `src/vk_gpu.zig`, `src/vk_spv.zig` still say `zig-xdna`.
2. **Environment Variable Unification:**
   - Qwen4 uses `ZIG_XDNA_*` (`ZIG_XDNA_THREADS`, `ZIG_XDNA_CTX`, `ZIG_XDNA_DFLASH`, etc.), while Inkling uses `TRIHELIX_*` (`TRIHELIX_THREADS`, `TRIHELIX_DFLASH_*`).
   - **Fix:** Document `TRIHELIX_*` as the unified public API and keep silent fallback to `ZIG_XDNA_*` for backward compatibility.
3. **README & Recipe Cross-Links:**
   - `trihelix/README.md` needs to document `Inkling-2-Mini` commands (`run-inkling2`, `run-inkling2-mtp`, `serve-inkling2`, `eval-kl-inkling2`, `quantize`, `quantize-inkling-dflash`), `TRIHELIX_*` env vars, and an **Official Model Recipes** table linking to the recipe repos.
   - `Qwen4-35B-A3B-XDNA2-Ryzen-AI-HX370/README.md` still links to `zig-xdna` / `xdna-forge` instead of `trihelix`.
4. **Hardware Claims Honesty:**
   - Clearly separate **Silicon-Verified (AMD Ryzen AI 9 HX 370 / Strix Point, Windows 11)** from **Experimental / Unverified (Ryzen AI Max+ 395 / Strix Halo)**.
   - Explicitly note that `Inkling-2-Mini` runs best on Zen 5 AVX-512 VNNI (`cpu`) today, while `Qwen4-35B-A3B` uses full XDNA 2 NPU + Zen 5 + optional Radeon Vulkan prefill.
5. **Zero Personal Paths:**
   - Audit all recipe scripts (`start.sh`, `start.ps1`, `recipe.conf.example`) to ensure zero `/mnt/c/Users/Mikehutu/...` or `C:\Users\Mikehutu\...` paths remain.
6. **Actionable CLI Errors:**
   - Replace raw Zig error dumps (`error: InvalidCharacter`, `error.FileNotFound`, `error.HrxInitFailed`) with clear user-facing messages (missing `hrx.dll`, missing AMD NPU driver, bad CLI arg order).

---

## 3. Licensing, IP Cleanliness & Credits (`CREDITS.md` + `THIRD_PARTY_NOTICES.md`)
- **SDK License Audit (verified in `fastflow-sdk-windows-x86_64/licenses/`):**
  - `hrx.dll` is **Apache-2.0** (`hrx-LICENSE`) — redistributable in release zips when accompanied by `THIRD_PARTY_NOTICES.md` and `hrx-LICENSE`.
  - `fastflow-sdk` headers/tooling are **MIT** (Copyright (c) 2026 Advanced Micro Devices, Inc.).
  - **IP Boundary:** `FastFlowLM` proprietary NPU kernels (`FastFlowLM-TERMS.md`, patent-pending / $10M revenue cap) are **NOT used, bundled, or depended on** by TriHelix. Our `.xclbin` kernels (`universal_int4_b4.xclbin`, `universal_int4_b16.xclbin`) are custom AIE2P IRON kernels; we should include our kernel sources (`kernels/`) and build instructions in `trihelix` to make this 100% transparent.
- **Clean-Room Originality:** 100% original pure-Zig implementation (`src/*.zig`) written from public specs and papers — zero copied GPL or proprietary code.
- **Credits (`CREDITS.md`):**
  - **AMD** — XDNA 2 (AIE2P) architecture, `mlir-aie` / IRON toolchain, `hrx.dll` (Apache-2.0), `fastflow-sdk` (MIT).
  - **Georgi Gerganov & `ggml` / `llama.cpp` contributors** — GGUF container spec, quantization block conventions (`Q8_0`, `K`-quants), and benchmark baseline.
  - **Qwen Team (Alibaba Cloud)** — `Qwen/Qwen4-35B-A3B` (Apache-2.0) & Engram/MTP architecture.
  - **Thinking Machines Lab** — `thinkingmachines/Inkling-2-Mini` (`inkling2_loop`) architecture & weights.
  - **Inco AI / `z-lab` & RadixArk** — DFlash / DFlash 2 block-diffusion speculative decoding papers & drafter checkpoints (`RadixArk/Qwen4-35B-A3B-Dflash2`, `incoai/Inkling-2-Mini-DFlash2`).
  - **MiaAI-Lab** — inspiration for the zero-config, env-var-driven recipe launcher UX.
  - **Zig Software Foundation** — Zig compiler & standard library.

---

## 4. Packaging, CI & Fresh-Machine Verification
- **GitHub Releases:** Attach `trihelix-win-x64.zip` containing `bin/trihelix.exe`, `bin/hrx.dll`, `kernels/build-univ-b4/universal_int4_b4.xclbin` + `txn_b4_*.bin`, `kernels/build-univ-b16/universal_int4_b16.xclbin` + `txn_b16_*.bin`, `LICENSE`, `THIRD_PARTY_NOTICES.md`, `licenses/hrx-LICENSE`, and `SHA256SUMS.txt`.
- **GitHub Actions CI:** Run `zig build test` + `zig build --release=fast` + automated secret/personal-path leak check on every push/PR.
- **Clean-Room Dry Run:** Download the release zip into a fresh directory, clone each recipe repo, run `./start.sh` & `.\start.ps1`, verify `/health`, `/v1/models`, `/v1/chat/completions` (streaming + non-streaming + tool calls), and `eval-kl` / `eval-kl-inkling2`.

---

## 5. Phased Launch Sequence
1. **Phase 1 — Code & Docs Truth Pass:** Unify `TRIHELIX_*` env vars, fix `/health` & `vk_gpu` version/engine strings, update `README.md`, add `CREDITS.md` & `THIRD_PARTY_NOTICES.md`, improve CLI error messages.
2. **Phase 2 — Kernels & CI:** Add custom IRON kernel sources + build docs under `kernels/`, add `.github/workflows/ci.yml`.
3. **Phase 3 — Weights & Recipe Repos:** Publish `.xdna` checkpoints + `SHA256SUMS` to HF, update `Qwen4-35B-A3B-XDNA2-Ryzen-AI-HX370` & publish `Inkling-2-Mini-XDNA2-Ryzen-AI-HX370` pointing to `trihelix` releases.
4. **Phase 4 — Clean-Room Dry Run:** Fresh-folder test on Windows 11 + WSL2 with zero hardcoded paths.
5. **Phase 5 — Public Release:** Tag release, attach `trihelix-win-x64.zip`, and flip `Mikehutu/trihelix` public only after explicit owner sign-off.
