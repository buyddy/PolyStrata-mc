# Notices

PolyStrata-mc is a fork of PolyStrata (MIT License, `LICENSE`), itself built on the Strata project.

This release also contains:

- **The macuda CUDA shim** from intel-mac-cuda, linked into `bin/strata-poly`: `licenses/LICENSE-intel-mac-cuda`,
  `licenses/LICENSE-macuda`, `licenses/NOTICE-macuda`, and tinygrad's license, `licenses/LICENSE-tinygrad`, for the
  parts derived from tinygrad.
- **LLVM's demangler** (libLLVMDemangle), linked into `bin/strata-poly`: Apache License 2.0 with LLVM Exceptions,
  `licenses/LICENSE-llvm`.
- **CUDA kernels** compiled with NVIDIA's CUDA compiler and embedded in `bin/strata-poly`. No NVIDIA library is
  included.
- **Python packages** in `python/site-packages`: numpy, regex, Jinja2, MarkupSafe, PyYAML, Pillow, psutil, requests,
  urllib3, idna, charset-normalizer, certifi, truststore and tqdm. Each one's license is in its `*.dist-info` folder.
