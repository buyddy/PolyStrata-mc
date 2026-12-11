# PolyStrata-mc: an NVIDIA card in an Intel Mac or Hackintosh

This page is for people with an Intel Mac or a Hackintosh that has an NVIDIA GeForce RTX card. macOS has no NVIDIA
driver, so PolyStrata-mc builds `strata-poly` against a small CUDA replacement (the macuda shim). The shim drives the
card through [intel-mac-cuda](https://github.com/buyddy/intel-mac-cuda)'s kernel extension and firmware server.

If the Mac also has an AMD card, PolyStrata-mc can run the image encoder on it with Metal. Apple Silicon Macs use
[docs/MAC.md](MAC.md) instead.

> **On this page:** [What you need](#what-you-need) · [Build](#build) · [Run](#run) · [Measured](#measured) ·
> [Limits](#limits) · [What changed from PolyStrata](#what-changed-from-polystrata)

**Status:** experimental. It has run on one machine: a Hackintosh with an RTX 3090 (300 W limit), a Radeon RX Vega
64, an Intel Core i9-10850K and 64 GB of RAM, on macOS 15.8.3. The shim is built for Ampere cards (RTX 30 series,
`sm_86`). Other cards are untested.

## What you need

- **intel-mac-cuda's driver kit, installed.** It provides the `TinyGPUCompat` kernel extension and the
  `tinygpu-fw-server` firmware server. Follow its
  [installation guide](https://github.com/buyddy/intel-mac-cuda/blob/main/docs/kext-install.md), then check that
  `tinygpu-fw-server status` shows your card. This repository contains the client side only: a copy of the shim in
  [third_party/intel-mac-cuda](../third_party/intel-mac-cuda/README.md), taken at intel-mac-cuda commit `8e730e5`
  (firmware server 1.5.0; driver kit 0.2.5 or later lets the attention cache grow and shrink with the conversation).
- **LLVM 20.1.7 for Intel macOS**, with `bin/clang`, `bin/clang++` and `lib/libLLVMDemangle.a`. This is the toolchain
  intel-mac-cuda's build guide uses.
- **CMake** 3.24 or newer, and **Python 3**.
- **Docker Desktop.** It compiles the CUDA kernels in the `nvidia/cuda:13.0.3-devel-ubuntu24.04` image, without a
  GPU or network access. It is only needed while building.
- Apple's Command Line Tools: `xcode-select --install`.

## Build

From the PolyStrata-mc folder, with Docker Desktop running:

```sh
# 1. The shim: fetches the CUDA headers out of the Docker image (once), then builds the three libraries for sm_86
tools/build_macuda_shim.sh /path/to/llvm-20.1.7

# 2. The engine
LLVM=/path/to/llvm-20.1.7
cmake -S engine -B engine/build-macuda -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_MACUDA=ON -DSTRATA_BUILD_POLY=ON \
  -DCMAKE_C_COMPILER=$LLVM/bin/clang -DCMAKE_CXX_COMPILER=$LLVM/bin/clang++ -DCMAKE_OBJCXX_COMPILER=$LLVM/bin/clang++
cmake --build engine/build-macuda -j8 --target strata-poly
```

- **Time:** the first engine build compiles about 200 CUDA files in Docker. That took about 6 minutes on the
  i9-10850K.
- **Targets:** build `strata-poly` (and the `poly_*_test` targets you want) by name. The default target `all` also
  holds Linux-only tests, such as `split_convert_parallel_test`, which do not build on macOS.
- **Docker and ~/Documents:** Docker Desktop may not be allowed to mount folders under `~/Documents`. The build works
  around this by copying through `/tmp`.

## Run

`strata-poly` is started by PolyStrata's server from a run configuration (a JSON file). Here is the one measured
below, for Qwen4-35B-A3B with its MTP drafter. Replace the paths with your own:

```json
{
 "exe": "/path/to/PolyStrata-mc/engine/build-macuda/strata-poly",
 "args": ["--model", "/models/Qwen4-35B-A3B-Heretic-IQ4_NL.gguf",
          "--max-context", "262144", "--kv", "q8_0",
          "--expert-profile", "/path/to/run/expert-profile.txt",
          "--draft-model", "/models/mtp-Qwen4-35B-A3B-Heretic-Q4_K_M.gguf",
          "--threads", "8",
          "--no-expert-metal",
          "--vram-reserve-mib", "256"],
 "cwd": "/path/to/PolyStrata-mc/terminal",
 "tokenizer": "/path/to/run/tokenizer",
 "model_name": "qwen4-35b-a3b",
 "arch": "qwen4exp",
 "port": 8095
}
```

Start the server from `terminal/`:

```sh
python -m serve.server --engine strata --config strata-qwen4.json --port 8095
```

- **The tokenizer folder** is read out of the model file:
  `python tools/strata_tokenizer.py --gguf <model.gguf> --out <run folder>` writes `<run folder>/tokenizer/`.
- **`--expert-profile`** names a file where `strata-poly` counts which experts your prompts use. It is created on the
  first run and updated as you go. The engine keeps the most-used experts on the card.
- **`--vram-reserve-mib 256`** keeps the VRAM margin fixed. Without it, the engine holds back 1,024 MiB instead of 758
  MiB whenever free RAM is within 5 GiB of the model files' size. On a 64 GB Mac running Qwen4-35B-A3B (33 GB of
  files) that happens with a few apps open, and it moved 133 experts to the CPU (see Measured).
- **`--no-expert-metal`** keeps the AMD card out of expert work: it was slower than the CPU there (see Measured).
- **The card's power limit** is set with `tinygpu-fw-server` (intel-mac-cuda's README). The numbers below are at
  300 W.

### From ToshLLM

`tools/macuda_release/strata-llama-server-mc` lets ToshLLM run strata as its external engine. Set ToshLLM's
"External llama-server path" to it:

- **What it uses from ToshLLM:** only the model, its draft model, its mmproj, the host and the port.
- **Settings:** it takes them from `tools/macuda_release/profiles.json`, chosen by the model's architecture.
- **Other models:** any model without a profile goes to llama-server-mc, with ToshLLM's settings.

From a checkout it runs `engine/build-macuda/strata-poly` with `terminal/.venv`. The release zip
(`tools/macuda_release/package.sh`) installs it as `~/.local/bin/strata-llama-server-mc`. Its README is
[tools/macuda_release/README.md](../tools/macuda_release/README.md).

## Measured

All on the machine above: Qwen4-35B-A3B Heretic IQ4_NL (32.2 GB, of which 13.1 GB is a per-layer embedding table
that stays memory-mapped in RAM and is only looked up), MTP drafter, Q8 KV cache unless noted, 300 W, 512 new tokens. The prompts
were 8K, 46K and 110K tokens long. Speeds are in tokens per second.

| Context | Experts on the RTX 3090 | Prompt reading | Writing |
|---|---|---|---|
| 64K, default KV (`--vram-reserve-mib 256`) | all 10,496 | 2,718 / 2,554 | 162.5 / 159.7 (8K / 46K prompts) |
| 172K (reserve 758 MiB) | all 10,496 | 2,653 / 2,496 / 2,085 | 155.5 / 155.3 / 140.7 |
| 256K (`--vram-reserve-mib 256`) | 10,153 of 10,496 | 1,270 / 1,267 / 1,166 | 123.2 / 126.6 / 115.5 |

- **Every expert on the card is what keeps it fast.** With every routed expert in VRAM, each answer step runs on the
  card as one recorded CUDA graph (about 820 kernels a launch). With even a few experts in RAM, the engine has to
  stop at every layer to check where a token's experts are (about 8 kernels a launch). That cost 20% of writing
  speed and half of prompt reading at 256K, although only 3% of the experts were in RAM. With Q8 KV, every expert
  fit up to at least 172K.
- **The AMD card as an expert tier** (`--expert-metal`, Radeon RX Vega 64): 91–121 tokens/s against 103–129 for the
  CPU, with 2,236 experts off the RTX 3090 at 262K. It also stopped once with an error and hung once. Each layer hands
  it a few experts and waits for the result, and that round trip costs more than the CPU's work.
- **DFlash2 drafter** (175K context, Q8 KV, 512 new tokens, all experts on the card): RadixArk's stock drafter wrote
  176 / 138 / 210 / 155 tokens/s (code / chat / math / 3K prompt) against MTP's 170 / 153 / 172 / 172; a drafter
  trained further on Heretic output wrote 206 / 153 / 229 / 166. Prompt reading was about 14% slower with either. The
  drafter runs on one stream here (the shim records one stream into a CUDA graph), and its step inputs and outputs
  go through explicit copies (the shim has no host memory the card can read directly).
- **For comparison**, llama.cpp built with the same shim (intel-mac-cuda's `llama-server-mc`, all experts on the
  card, Q8 KV) wrote 85 / 78 / 60 tokens/s with MTP on the 8K / 46K / 110K prompts. It read prompts at
  2,987 / 2,734 / 2,607.

## Limits

- Ampere (`sm_86`) only, one NVIDIA card. RTX 40 and 50 cards would need the shim and the kernels built for `sm_89`
  or `sm_120a`; that is untested.
- Only `strata-poly` and the models it runs. The Strata project's engine for Qwen3.8-Flash-Next (`strata`) does not run
  correctly on this shim yet.
- Not set up by `setup.sh`: build and configure by hand as above.
- The shim talks to the firmware server you installed. A later intel-mac-cuda driver kit could change that protocol;
  then update [third_party/intel-mac-cuda](../third_party/intel-mac-cuda/README.md) to match.

## What changed from PolyStrata

- **Build:** `engine/cmake/backends/macuda.cmake` (`-DSTRATA_ENABLE_MACUDA=ON`), `tools/macuda_nvcc.sh` (CUDA kernels
  compiled in Docker, host code with clang), `tools/build_macuda_shim.sh`, and `engine/src/platform/macuda_compat.c`.
- **The shim:** a copy of intel-mac-cuda's macuda shim in `third_party/intel-mac-cuda`.
- **Engine:** macOS fixes in `strata-poly` (`engine/src/poly/`) and a few CUDA kernels, so they build with clang and
  run on the shim.
- **The AMD card:** an expert tier on Metal (`engine/src/poly/metal_expert_card.*`), off with `--no-expert-metal`,
  and Metal changes to the image encoder (`terminal/tools/vision/own/vit_metal.*`).
