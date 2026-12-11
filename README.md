# PolyStrata-mc
## Run PolyStrata on Intel Macs with NVIDIA CUDA and AMD Metal

**PolyStrata-mc is a fully functioning macOS port of PolyStrata for Intel Macs and Hackintosh systems.** It runs PolyStrata's `strata-poly` inference engine on NVIDIA RTX GPUs through [intel-mac-cuda](https://github.com/buyddy/intel-mac-cuda), and can use an AMD GPU with Metal for image encoding and other supported work.

The port brings the CUDA engine to Intel macOS, where NVIDIA no longer provides a native driver. It includes the macOS engine changes, CUDA compatibility layer, build tools, release packaging, and a launcher for ToshLLM MC. This is a complete, usable port for the supported hardware described below.

> **Platform:** Intel Mac or Hackintosh, macOS 15 or newer, with an NVIDIA RTX 30 series GPU (Ampere, `sm_86`). Apple Silicon is not supported by this port. The current CUDA build has been verified on an RTX 3090.

For setup, build instructions, benchmark details, and the implementation notes, see the [Intel Mac guide](docs/MAC_INTEL_CUDA.md).

## What it does

- Runs PolyStrata's `strata-poly` engine with CUDA on a supported NVIDIA RTX card.
- Uses an AMD GPU through Metal for image encoding when one is available.
- Supports PolyStrata's model features on the ported engine, including long contexts, vision, and speculative decoding where supported by the model and configuration.
- Provides a `strata-llama-server-mc` launcher for using the engine from ToshLLM MC.
- Keeps the upstream PolyStrata server and API, so compatible clients can connect through the OpenAI and Anthropic APIs.

PolyStrata-mc is a standalone port maintained on its own `main` branch. Its upstream project is [PolyStrata](https://github.com/simplexai-labs/PolyStrata); this repository carries the Intel Mac CUDA changes.

## Qwen4 speed compared with llama.cpp

On the same Intel Mac with an RTX 3090, PolyStrata-mc decoded Qwen4-35B-A3B faster than llama.cpp built with the same intel-mac-cuda shim. In the recorded 256K-context runs, decode throughput was **45% to 93% higher** across three prompt lengths:

| Prompt length | llama.cpp | PolyStrata-mc | Improvement |
| ---: | ---: | ---: | ---: |
| 8K tokens | 85 tok/s | 123.2 tok/s | **1.45× (+45%)** |
| 46K tokens | 78 tok/s | 126.6 tok/s | **1.62× (+62%)** |
| 110K tokens | 60 tok/s | 115.5 tok/s | **1.93× (+93%)** |

Both engines used Qwen4-35B-A3B Heretic IQ4_NL, the MTP drafter, Q8 KV cache, and the same RTX 3090 Hackintosh. The PolyStrata-mc run used a 256K context. These are measurements from one machine; results vary with model files, settings, and hardware. The full benchmark conditions are in the [measurement notes](docs/MAC_INTEL_CUDA.md#measured).

PolyStrata-mc reached **204.0 tok/s** generating text with Qwen4-35B-A3B at a **175,000-token context**, with all routed experts in VRAM, and drafting enabled. The test prompt was "write me a quick sort in python".

![ToshLLM MC showing PolyStrata generating at 204.0 tok/s on Qwen4-35B-A3B](assets/polystrata-mc-qwen4-204-0-toks-175k.png)

## Inkling 2 Mini at 256K context

PolyStrata-mc ran **Inkling 2 Mini 26B (Q4_K_M)** at **105.2 tok/s** in ToshLLM MC with a **256K-token context** (test prompt was "write me a quick sort in python"). DSpark Q8_0 drafter is enabled. The full model fits in the RTX 3090's **24 GB of VRAM** at that context length. ToshLLM MC reported **23.5 GB** in use on the RTX 3090.

![ToshLLM MC showing Inkling 2 Mini 26B generating at 105.2 tok/s with a 256K context in PolyStrata](assets/polystrata-mc-inkling-2-mini-256k.png)

## Elastic KV with VMM

PolyStrata-mc now uses elastic KV allocation through virtual memory management (VMM). Set a model's maximum context length without reserving VRAM for its entire KV cache from the start. When context is small, generation speed remains the same as with the full KV cache resident in VRAM. At longer context lengths, VMM lets KV memory be committed as needed instead of reserving VRAM for the full maximum from the start.

These ToshLLM MC server cards show generation speed at a configured **1,024K context** on an RTX 3090 with a Radeon RX Vega 64. PolyStrata generated at **113.8 tok/s** with Inkling 2 Mini 26B (Q4_K_M), using **20.8 GB of 32 GB VRAM**, and **198.7 tok/s** with Qwen4-35B-A3B (IQ4_NL), using **23.9 GB**.

![PolyStrata generating Qwen4-35B-A3B with IQ4_NL at 198.7 tok/s and 1,024K context, using 23.9 GB of 32 GB VRAM](assets/polystrata-mc-elastic-kv-iq4-nl.png)

![PolyStrata generating Inkling 2 Mini 26B with Q4_K_M at 113.8 tok/s and 1,024K context, using 20.8 GB of 32 GB VRAM](assets/polystrata-mc-elastic-kv-q4-k-m.png)


## Requirements

- Intel Mac or Hackintosh running macOS 15 or newer.
- NVIDIA RTX 30 series GPU. Other NVIDIA generations are not supported by the current build.
- [intel-mac-cuda](https://github.com/buyddy/intel-mac-cuda)'s driver kit installed and running. Check that `tinygpu-fw-server status` detects your GPU.
- Python 3.10 or newer.
- For building from source: Apple's Command Line Tools, CMake 3.24 or newer, Docker Desktop, and the Intel macOS LLVM toolchain described in the [build guide](docs/MAC_INTEL_CUDA.md).

An AMD GPU is optional. The current image-encoder Metal path is intended for AMD GPUs. Without one, image encoding can run on the CPU.

## Install the macOS release

Download the latest [PolyStrata-mc Intel Mac release ZIP](https://github.com/buyddy/PolyStrata-mc/releases), unpack it, then run the installer:

```sh
unzip PolyStrata-mc-X86-mac-cuda-<version>.zip
cd PolyStrata-mc-<version>
sh install.sh
```

By default, it installs under `~/.local/polystrata-mc` and creates the `~/.local/bin/strata-llama-server-mc` launcher. For a system-wide install, run `sudo sh install.sh`; it installs under `/usr/local/polystrata-mc`.

To change the engine settings, edit `profiles.json` in the install folder:

- Per-user install: `~/.local/polystrata-mc/profiles.json`
- System-wide install: `/usr/local/polystrata-mc/profiles.json`

The source template is [`tools/macuda_release/profiles.json`](tools/macuda_release/profiles.json). Changes take effect the next time the server starts. See the release's [installation and usage guide](tools/macuda_release/README.md) for how model profiles are selected and configured, ToshLLM MC setup, uninstall instructions, and standalone use.

## Use it with ToshLLM MC

This integration requires the [ToshLLM MC `mc-release` branch](https://github.com/buyddy/toshllm/tree/mc-release).

1. Install the PolyStrata-mc release and the intel-mac-cuda driver kit.
2. In ToshLLM MC, open **Settings → Engine → External**.
3. Set **External llama-server path** to the installed `strata-llama-server-mc` launcher. The installer prints its full path.
4. Select a supported model and start the server.

For model architectures with a PolyStrata-mc profile, the launcher uses `strata-poly` and the profile's settings. Other models can fall back to llama-server. ToshLLM MC's built-in agent tools and web chat are unavailable for models handled by the PolyStrata launcher. The launcher supports chat, client-provided tool calls, images, and the OpenAI and Anthropic APIs. See [the launcher guide](tools/macuda_release/README.md#use-it-from-toshllm) for details.

### What ToshLLM MC passes on

ToshLLM MC starts the model with a llama-server command line. For a model with a PolyStrata-mc profile, the launcher
keeps only these parts of it:

| ToshLLM MC sends | PolyStrata-mc uses it as |
|---|---|
| `-m` | the model; its GGUF architecture picks the profile |
| `-md` | the draft model (when ToshLLM MC sends none, the profile's drafter: a DFlash2 folder or MTP / DSpark file beside the model) |
| `--mmproj` | the vision projector (when ToshLLM MC sends none, one beside the model) |
| `--host`, `--port` | where the server listens |
| `-c` (the context setting, or a `-c` in the model's extra arguments, which comes later and wins) | the context; `0` or none: the profile's `max_ctx`. Past what the card holds with every expert in VRAM (about 168K for Qwen4 with the Q8 KV cache), experts move to the CPU and decode slows |

Everything else is ignored, including GPU layers (`-ngl`), threads (`-t`), flash attention (`-fa`), the KV cache types
(`-ctk` / `-ctv`), the RAM cache (`--cache-ram`), **Concurrent requests** (`--parallel`), the default reply length
(`-n`), and the API key. PolyStrata-mc's own settings come from
`~/Library/Application Support/PolyStrata-mc/profiles.json` instead: each profile's `args`, `threads`, `max_ctx`,
`reasoning_effort` and `drafter`. Since ToshLLM MC's API key is not passed on, keep the server on `127.0.0.1`.

**One request at a time.** The server runs one sequence at a time behind a first-in, first-out queue: other requests
wait until it is done. ToshLLM MC's **Concurrent requests** setting is ignored for now. The engine has batch slots
(`--batch`), but the profiles do not use them and they have not been tried on macOS. The profiles also leave strata's
optional conversation cache (`--conversation-cache-mib`) off, so switching to another conversation reads its prompt
again from where it differs from the one in memory.

**To try several requests at once**, add `--batch` to the model's profile in
`~/Library/Application Support/PolyStrata-mc/profiles.json` and restart the server from ToshLLM MC. For Qwen4:

```json
"qwen4exp": {
  "max_ctx": 131072,
  "args": ["--kv", "q8_0", "--no-expert-metal", "--vram-reserve-mib", "256",
           "--batch", "4", "--conversation-cache-mib", "auto"],
  ...
}
```

- `--batch N` (1 to 16) runs up to N requests together, each in a sequence of its own with its own state and
  attention rows. Each slot takes VRAM, so fewer experts fit on the card: lower `max_ctx` (or ToshLLM MC's `-c`) to
  keep them there.
- The engine runs fewer slots than asked, or none, when they do not fit. The server log then says
  `[strata] parallel requests: 4 asked, the engine runs ...`.
- `--conversation-cache-mib auto` (optional) keeps up to 4 set-aside conversations in RAM (40% of the free RAM, at most
  8 GB), so conversations taking turns are not read again. A number of MiB sets the size instead.
- How batch slots work together with the drafter (DFlash2, MTP, DSpark) has not been checked on macOS. If a batched
  start misbehaves, try `"drafter": "none"` to tell the two apart.

Not measured on macOS yet: results from other cards are welcome.

## Run it without ToshLLM MC

The installed launcher accepts llama-server-style arguments:

```sh
~/.local/bin/strata-llama-server-mc -m /path/to/model.gguf --port 8095
```

The API is available at `http://127.0.0.1:8095/v1`, with the monitor at `http://127.0.0.1:8095/`.

## Build from source

The engine and CUDA shim can be built from this repository. CUDA kernels are compiled in Docker, so Docker is only required for building, not for running the installed release.

Follow the step-by-step [build and run guide](docs/MAC_INTEL_CUDA.md). It covers toolchain setup, building the shim and `strata-poly`, server configuration, measured results, and known limits.

## Tested setup and scope

The models tested so far are **Qwen4-35B-A3B** and **Inkling 2 Mini 26B**. The port has been exercised on a Hackintosh with an Intel Core i9-10850K, 64 GB of RAM, an NVIDIA RTX 3090, and an AMD Radeon RX Vega 64, running macOS 15.8.3. The guide reports Qwen4-35B-A3B runs with long contexts, CUDA inference, optional Metal image encoding, and speculative decoding on that system.

The current CUDA shim is built for Ampere (`sm_86`) and one NVIDIA GPU. RTX 40 and RTX 50 series cards, multiple NVIDIA GPUs, and other Intel Mac configurations need additional builds and hardware verification. The upstream Strata engine used for Qwen3.8-Flash-Next is not supported by this shim. The server handles one request at a time; concurrent requests (the engine's batch slots, see [What ToshLLM MC passes on](#what-toshllm-mc-passes-on)) have not been tried on macOS. See [known limits](docs/MAC_INTEL_CUDA.md#limits) before choosing a model.

## Credits and license

PolyStrata-mc builds on [PolyStrata](https://github.com/simplexai-labs/PolyStrata) and its [Strata](https://github.com/Niko1221/Strata) engine. The CUDA compatibility layer is based on [intel-mac-cuda](https://github.com/buyddy/intel-mac-cuda). See [the implementation notes](docs/MAC_INTEL_CUDA.md#what-changed-from-polystrata) and the [LICENSE](LICENSE) for details.
