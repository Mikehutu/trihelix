# Third-Party Notices

TriHelix (`LICENSE`: MIT) interacts with or bundles the following third-party components in binary releases:

1. **AMD HRX Runtime (`hrx.dll` on Windows, `libhrx.so` on Linux)**
   - **License:** Apache License 2.0 (see [`licenses/hrx-LICENSE`](licenses/hrx-LICENSE))
   - **Source:** AMD FastFlow-SDK (`fastflow-sdk-runtime` v0.1.0)

2. **AMD FastFlow-SDK Headers & Tooling (`fastflow-sdk`)**
   - **License:** MIT License (Copyright (c) 2026 Advanced Micro Devices, Inc.)

3. **AIE Kernel Utilities (`kernels/aie_kernel_utils.h`)**
   - **License:** Apache License 2.0 (`mlir-aie` / IRON)

4. **Microsoft Visual C++ 2015–2022 Redistributable (x64)**
   - **Runtime Dependency:** `hrx.dll` dynamically links `MSVCP140.dll`, `VCRUNTIME140.dll`, and `VCRUNTIME140_1.dll`. End users on Windows 11 must have the Microsoft Visual C++ 2015–2022 Redistributable (x64) installed.

> **Proprietary Kernel Exclusion:** TriHelix does **not** use, bundle, or depend on FastFlowLM proprietary NPU kernels.

## Trademarks & Non-Affiliation

AMD, Ryzen, Ryzen AI, XDNA, Radeon, Qwen, Microsoft, and Windows are trademarks or registered trademarks of their respective owners. TriHelix is an independent open-source project and is not affiliated with, sponsored by, or endorsed by AMD, Alibaba Cloud, Thinking Machines Lab, Microsoft, or any model provider.
