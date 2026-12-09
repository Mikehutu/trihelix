# AGENTS.md — TriHelix Engineering Guide

This file defines repository conventions and verification gates for AI coding agents working on **TriHelix**.

## Repository Map
- `src/` — Pure-Zig runtime (`trihelix`) and offline `.xdna` quantizer/inspector (`trihelix-forge`).
- `kernels/` — Custom AMD XDNA 2 (AIE2P) IRON kernel sources and build scripts.
- `assets/` — Brand visuals (`trihelix-hero.png`, `trihelix-logo.svg`).
- `licenses/` — Third-party runtime license texts (`hrx-LICENSE`, Apache-2.0).
- `docs/` — Release plan (`RELEASE_PLAN.md`) and checklist (`PUBLIC_RELEASE_CHECKLIST.md`).

## Build and Verification Commands
Run these commands from the Windows build mirror when targeting Windows 11 x64 (`zig.exe` 0.17.0):
```bash
zig.exe build test --summary all < /dev/null
zig.exe build --release=fast -Dcpu=native --summary all < /dev/null
```
- Always pass `< /dev/null` to Windows `.exe` commands invoked from WSL2.
- Always forward environment variables with `WSLENV=VAR1:VAR2`.

## Hard Invariants
1. **No weights or binaries in git:** Never commit `.xdna`, `.gguf`, `.gguf_file`, `.safetensors`, `.xclbin`, `.dll`, or `.exe` files.
2. **No personal paths or proprietary blobs:** Never commit local user paths or copy GPL / proprietary third-party NPU kernels.
3. **Environment variable compatibility:** Use `TRIHELIX_*` as the primary prefix and keep silent `ZIG_XDNA_*` fallback via `hrx.getEnvCompat`.
4. **Scientific qualification:** Verify every quantization or kernel change with `eval-kl` / `eval-kl-inkling2` and bit-exact greedy parity.
5. **Documentation alignment:** Keep `README.md` in 80% ASD-STE100 style and synchronized with actual CLI and HTTP behavior.
