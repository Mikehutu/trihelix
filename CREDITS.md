# Credits & Acknowledgments

TriHelix is an original, clean-room pure-Zig runtime and `.xdna` quantizer built on top of public hardware specifications, open-weight models, and published research:

- **AMD** — XDNA 2 (AIE2P) NPU architecture, `mlir-aie` / IRON toolchain, `hrx.dll` runtime (Apache-2.0), and `fastflow-sdk` (MIT).
- **Georgi Gerganov & `ggml` / `llama.cpp` contributors** — GGUF container specification, quantization block conventions (`Q8_0`, `K`-quants), and CPU/GPU reference baselines.
- **Qwen Team (Alibaba Cloud)** — `Qwen/Qwen4-35B-A3B` (Apache-2.0) architecture, weights, and Engram/MTP design.
- **Thinking Machines Lab** — `thinkingmachines/Inkling-2-Mini` (`inkling2_loop`) architecture and weights.
- **Inco AI / `z-lab` & RadixArk** — DFlash / DFlash 2 block-diffusion speculative decoding papers and drafter checkpoints (`RadixArk/Qwen4-35B-A3B-Dflash2`, `incoai/Inkling-2-Mini-DFlash2`).
- **MiaAI-Lab** — inspiration for the zero-config, environment-variable-driven recipe launcher UX.
- **Zig Software Foundation** — Zig compiler (`0.17.0`) and standard library.
- **Joshua Warren / NeuralSplice contributors** — pattern source for OECP-1 L0 discovery, `no_drafts`/`return_token_ids` reference flags, ABBA and economic-gate ideas. TriHelix implementation is independent pure Zig (Apache-2.0 reference; no code copied).
