# TriHelix Public Release Checklist

1. [x] **Clean Monorepo & Hygiene:** Zero private trading/medical/Gemma4/FreeHand code or personal paths; `v1` active-development framing & honest HX 370 vs experimental hardware boundaries in `README.md`.
2. [x] **Custom Kernels, Legal & Community Docs:** `kernels/` AIE2P IRON sources, `CREDITS.md`, `THIRD_PARTY_NOTICES.md`, `licenses/hrx-LICENSE` (Apache-2.0), `CONTRIBUTING.md`, `.github/ISSUE_TEMPLATE/*`, and `.github/workflows/ci.yml` added.
3. [ ] **Strix Halo (Ryzen AI Max+ 395) Silicon Verification:** Run on real Max+ 395 hardware to capture measured `256 GB/s` numbers.
4. [ ] **Hugging Face Weights Published:** Upload `.xdna` checkpoints + `SHA256SUMS.txt` for `Qwen4-35B-A3B` and `Inkling-2-Mini` (`+ DFlash2`).
5. [ ] **Prebuilt Windows Release Zip (`v1.0.0`):** Attach `trihelix-win-x64.zip` (`bin/`, `kernels/build-univ-b4/`, `kernels/build-univ-b16/`, `hrx.dll`, notices) to GitHub Releases and verify clean-room dry run before flipping `Mikehutu/trihelix` public.
