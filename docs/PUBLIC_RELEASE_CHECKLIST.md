# TriHelix Public Release Checklist

1. [x] **Clean Monorepo Separation:** Strip all private trading/medical modules (`Clef`, `Kev`, `Gemma4`), unify `v0.13.4` (`TriHelix v2.2`) version strings, and verify `0` private/personal references.
2. [ ] **`hrx.dll` & `.xclbin` Redistribution Audit:** Confirm AMD FastFlow-SDK `hrx.dll` licensing or provide an automated setup script that fetches AMD's official SDK/driver.
3. [ ] **Strix Halo (Ryzen AI Max+ 395) Silicon Verification:** Run `trihelix-halo-beta.zip` on real Max+ 395 hardware to capture measured `256 GB/s` numbers.
4. [ ] **Hugging Face Weights Published (`hutubros-lab/Qwen4-35B-A3B-XDNA2`):** Upload `Qwen4-35B-A3B-v2.xdna`, `Qwen4-DFlash2.xdna`, and `Qwen4-35B-A3B-engram-Q8_0.gguf_file` (+ `Qwen3-1.7B-mse.xdna` smoke-test model).
5. [ ] **Prebuilt Windows Release Zip:** Attach `trihelix-win-x64.zip` to GitHub Releases so recipe users can run `./start.sh` / `.\start.ps1` with zero manual build steps.
