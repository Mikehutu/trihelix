# Contributing to TriHelix

TriHelix `v1` is **actively developed** and currently **silicon-verified on AMD Ryzen AI 9 HX 370 (Windows 11)**. Contributions are very welcome! For large changes (new model architectures, `.xdna` format changes, or major refactors), please open an issue first to align on design.

## High-Impact Areas
1. **Silicon & Hardware Testing:** Running `trihelix probe`, `eval-kl`, and benchmarks on other XDNA 2 APUs (e.g., Ryzen AI Max+ 395 / Strix Halo, HX 365/375, Krackan Point) or Linux `amdxdna` bring-up.
2. **OpenAI API & Client Compatibility (No NPU Required):** Improving SSE streaming, tool calling, and compatibility with Open WebUI, Continue, Cursor, and LiteLLM.
3. **New Models & Catalog Entries:** Adding new architectures (must include an exact FP32 KL check) or built-in Model Hub entries inside `trihelix`.
4. **Kernels & Performance:** AIE2P IRON kernel or Zen 5 AVX-512 VNNI optimizations.

## Pull Request Quality Gates
- **Tests pass:** `zig build test` must pass (`0` failures; runs on host without NPU hardware).
- **Numbers or it didn't happen:** Performance or quantization PRs must include before/after `tok/s`, greedy parity verification, and `eval-kl` / `eval-kl-inkling2` KL divergence.
- **No weights or binaries in git:** Never commit `.xdna`, `.gguf`, `.safetensors`, `.xclbin`, `.dll`, or `.exe` files.
- **Clean-room IP rule:** All contributions are MIT-licensed. Do **not** copy GPL code or proprietary/patent-encumbered NPU kernels (e.g., FastFlowLM proprietary kernels). Only original code or MIT/Apache-2.0 components with notices in `THIRD_PARTY_NOTICES.md` are accepted.
