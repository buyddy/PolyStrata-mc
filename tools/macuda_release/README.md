# PolyStrata-mc for Intel Macs with an NVIDIA card

This release runs PolyStrata's `strata-poly` engine on an NVIDIA GeForce RTX 30 card in an Intel Mac or Hackintosh,
through [intel-mac-cuda](https://github.com/buyddy/intel-mac-cuda). Everything is built already. It also contains
`strata-llama-server-mc`, a launcher that lets ToshLLM use strata as its external engine.

## What you need

- An Intel Mac or Hackintosh with an RTX 30 series card (Ampere, `sm_86`). Other NVIDIA cards are not supported by
  this build.
- intel-mac-cuda's driver kit, installed and running: `tinygpu-fw-server status` shows your card. Driver kit 0.2.5
  or later (firmware server 1.5.0) lets the context grow with the conversation; with an older one the whole context
  is set aside at start (see `max_ctx` below).
- Python 3.10 or newer, from python.org or Homebrew. With the Python version named in `python/PYTHON-VERSION`, the
  install is offline; with another version, the installer downloads the Python packages from PyPI.
- Optional: an AMD card, which runs the image encoder with Metal. Without one, set `"vision_gpu": false` in
  `profiles.json` to run the encoder on the CPU.

## Install

```sh
unzip PolyStrata-mc-X86-mac-cuda-<version>.zip
cd PolyStrata-mc-<version>
sh install.sh
```

- As your user, it installs to `~/.local/polystrata-mc` and links `~/.local/bin/strata-llama-server-mc`.
- With `sudo`, it installs to `/usr/local/polystrata-mc` and links `/usr/local/bin/strata-llama-server-mc`.
- `IMC_INSTALL_DIR=/some/folder` picks another place. `PYTHON=/path/to/python3` picks the Python.

## Use it from ToshLLM

1. In ToshLLM, open Settings → Engine, choose **External**, and set **External llama-server path** to the launcher
   the installer printed (for example `/Users/<you>/.local/bin/strata-llama-server-mc`).
2. Pick a model and start the server as usual.

What the launcher does:

- **A model it has a profile for runs on strata.** The profile is chosen by the GGUF's architecture. From ToshLLM
  it takes only the model, its draft model (`-md`), its mmproj (`--mmproj`), the host, the port and the context
  (`-c` / `--ctx-size`: a token count, `128K` or `1M` taken too; `0` or none: the profile's `max_ctx`). ToshLLM's
  other settings (KV cache type, GPU layers, devices and so on) are not used; the profile decides them. If ToshLLM
  names no draft model or mmproj, the launcher looks for one beside the model file.
- **Every other model runs on llama-server**, with ToshLLM's settings unchanged. The launcher tries
  `$STRATA_FALLBACK_SERVER`, then `llama-server-mc` (llama-mc), then ToshLLM's bundled `llama-server`.

| Architecture | Model | Settings |
|---|---|---|
| `qwen4exp` | Qwen4-35B-A3B | 1,048,576 context (default), thinking level low, Q8 KV cache, DFlash2 draft if a DFlash2 folder is beside the model (else MTP), image encoder, 256 MiB VRAM margin |
| `inkling2_loop` | Inkling 2 Mini | 1,048,576 context (default), thinking level low, FP8 KV cache, DSpark draft (window 6), image encoder |

The settings were measured on an RTX 3090 (24 GB) with 64 GB of RAM. To change them, edit
`~/Library/Application Support/PolyStrata-mc/profiles.json`; the next server start uses it. The first start copies it
from `profiles.json` in the install folder, which stays the default: delete your copy (or empty it) to go back to it.
Installing a new release does not change your copy.

Two keys of a profile are there to be changed:

- `max_ctx`: the context when ToshLLM sends none (or `-c 0`). With firmware server 1.5.0 the context takes VRAM
  only as a conversation reaches it, and gives it back when the next request is shorter. Up to about 240K tokens
  (Qwen4) or 250K (Inkling 2) every expert stays in VRAM; past that the least-used experts move to the CPU to make
  room, decode slows (Inkling 2 at a 606K-token prompt: 7.7 tok/s), and they come back once the long conversation
  ends. With an older firmware server the whole context is set aside at start, so a `max_ctx` past those numbers
  slows every request: use 168000 for Qwen4 and 230000 for Inkling 2 there.
- `reasoning_effort`: the thinking level of requests that name none; a request's own level (ToshLLM's thinking
  picker) wins. Qwen4: `off`, `low`, `high` or `xhigh` (`medium` is taken as `high`, `max` as `xhigh`). Inkling 2:
  `none`, `minimal`, `low`, `medium`, `high`, `xhigh`, `max`, or a number from 0 to 0.99. `null`: the model's own
  default.

A settings file from v0.1.6 or earlier has the context and the thinking level in `args` (`--max-context`,
`--reasoning-effort`); the launcher still reads them there, and `-c` still wins. Delete the file (or empty it) to get
the new keys.

**DFlash2 for Qwen4.** A folder beside the model whose name matches `dflash2*` and that holds a DFlash2 drafter
(`model.safetensors` and a `config.json` naming `DFlash2DraftModel`, as in `RadixArk/Qwen4-35B-A3B-Dflash2`) is
used as the draft model instead of the MTP file, with `--window 8`. The profile's `"drafter"` picks it:
`"dflash2"` (the default for Qwen4; the MTP file if no such folder is found), `"mtp"` (the MTP file, or for Inkling
its DSpark file) or `"none"` (no drafting). On the RTX 3090 with a Heretic Qwen4 and a
DFlash2 drafter trained on Heretic output, writing was 188.5 tokens/s on average against 166.8 with MTP (code 206
against 170, math 229 against 172, chat the same); prompt reading was about 14% slower. RadixArk's stock drafter
was about level with MTP on that model. To use MTP again, set `"drafter": "mtp"` and restart the
model.

What does not carry over to a strata model: ToshLLM's built-in agent and MCP tools, and its web chat page (port
8080 shows PolyStrata's monitor instead). Chat, tool calls sent by the client, images and the OpenAI and Anthropic
APIs work.

### Files it keeps

- `~/Library/Application Support/PolyStrata-mc/models/<model>/`: the tokenizer (read out of the GGUF on the first
  start, about 2 seconds), the expert profile (which experts your prompts use, so the busiest stay on the card), the
  engine log and the last run config.
- `~/Library/Logs/PolyStrata-mc/toshllm-launch.log`: one line per start, saying which engine and settings it chose.

## Run without ToshLLM

The launcher takes llama-server's way of starting:

```sh
~/.local/bin/strata-llama-server-mc -m /path/to/Qwen4-35B-A3B.gguf --port 8095
```

The API is at `http://127.0.0.1:8095/v1`, and a monitor page at `http://127.0.0.1:8095/`.

To see which engine and settings a model would get, without starting anything:

```sh
POLYSTRATA_MC_DRY_RUN=1 ~/.local/bin/strata-llama-server-mc -m /path/to/model.gguf
```

## Uninstall

```sh
sh ~/.local/polystrata-mc/uninstall.sh
```

Use `sudo sh /usr/local/polystrata-mc/uninstall.sh` for the system-wide install. Stop ToshLLM's server first, and
set ToshLLM's engine back to Bundled or llama-server-mc afterwards. The per-model files in
`~/Library/Application Support/PolyStrata-mc` are kept; delete that folder to remove them too.
