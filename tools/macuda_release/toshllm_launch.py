"""ToshLLM's "External llama-server path" for PolyStrata-mc: run strata for the models it has tuned settings for.

ToshLLM starts its engine as `llama-server -m MODEL --host H --port P ...`. For a model whose GGUF architecture has
a profile in profiles.json, this starts PolyStrata-mc's server (serve.server with strata-poly) instead, with the
profile's settings. From ToshLLM's arguments it takes only the model, its draft model (-md), its mmproj (--mmproj),
--host, --port and the context (-c / --ctx-size: a token count, 128K / 1M taken too; 0 or none: the profile's
max_ctx); every other ToshLLM setting is ignored. The profile's reasoning_effort is the thinking level of requests
that name none. Every other model, and the tool calls ToshLLM makes
(--list-cards, --version, --help), go to a llama-server: STRATA_FALLBACK_SERVER, else llama-server-mc, else ToshLLM's
bundled one.

Per-model files (the tokenizer read out of the GGUF, the expert profile, the engine log and the run config) are kept
in ~/Library/Application Support/PolyStrata-mc/models/<model>/.

The settings are ~/Library/Application Support/PolyStrata-mc/profiles.json. When it is missing or empty, the first run
copies the default there: profiles.json of the installed release (or of tools/macuda_release/ in a checkout).

It runs from the installed release (bin/, lib/, terminal/, venv/, profiles.json) or from a PolyStrata-mc checkout
(tools/macuda_release/ here; the engine from engine/build-macuda, the image encoder from terminal/build-vision).
"""
import glob
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.realpath(__file__))
if os.path.isfile(os.path.join(HERE, "..", "..", "engine", "CMakeLists.txt")):    # a checkout: tools/macuda_release
    REPO = os.path.realpath(os.path.join(HERE, "..", ".."))
    DEFAULT_PROFILES = os.path.join(HERE, "profiles.json")
    TERMINAL = os.path.join(REPO, "terminal")
    STRATA_POLY = os.environ.get("STRATA_POLY", os.path.join(REPO, "engine", "build-macuda", "strata-poly"))
    STRATA_VISION = os.environ.get("STRATA_VISION", os.path.join(TERMINAL, "build-vision", "bin", "strata-vision"))
    WRAPPER = os.path.join(HERE, "strata-llama-server-mc")
else:                                                                               # the release: lib/
    ROOT = os.path.dirname(HERE)
    DEFAULT_PROFILES = os.path.join(ROOT, "profiles.json")
    TERMINAL = os.path.join(ROOT, "terminal")
    STRATA_POLY = os.path.join(ROOT, "bin", "strata-poly")
    STRATA_VISION = os.path.join(ROOT, "bin", "strata-vision")
    WRAPPER = os.path.join(ROOT, "bin", "strata-llama-server-mc")
DATA = os.path.expanduser(os.environ.get("POLYSTRATA_MC_DATA", "~/Library/Application Support/PolyStrata-mc"))
PROFILES = os.path.join(DATA, "profiles.json")
LOG = os.path.expanduser("~/Library/Logs/PolyStrata-mc/toshllm-launch.log")
PASSTHROUGH = {"--version", "--help", "-h", "--list-devices", "--list-cards", "--usage"}
FALLBACKS = [os.path.expanduser("~/.local/bin/llama-server-mc"), "/usr/local/bin/llama-server-mc",
             "/Applications/ToshLLM.app/Contents/Resources/bin/llama-server"]


def log(msg):
    try:
        os.makedirs(os.path.dirname(LOG), exist_ok=True)
        with open(LOG, "a") as f:
            f.write(time.strftime("%Y-%m-%d %H:%M:%S ") + msg + "\n")
    except OSError:
        pass


def fallback(argv, why):
    if os.environ.get("POLYSTRATA_MC_DRY_RUN"):
        print(f"llama-server fallback: {why}")
        sys.exit(0)
    env = os.environ.get("STRATA_FALLBACK_SERVER")
    for exe in ([env] if env else []) + FALLBACKS:
        if exe and os.path.realpath(exe) != WRAPPER and \
                os.access(exe, os.X_OK):
            log(f"{why}: {exe}")
            os.execv(exe, [exe] + argv)
    sys.stderr.write(f"strata-llama-server-mc: {why}, and no llama-server to hand it to "
                     "(set STRATA_FALLBACK_SERVER or install llama-mc)\n")
    sys.exit(1)


def gguf_meta(path, keys=("general.architecture", "general.name")):
    """The string values of `keys` from a GGUF header, or {} if it is not one."""
    sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
    out = {}
    try:
        with open(path, "rb") as f:
            if f.read(4) != b"GGUF":
                return {}
            f.read(4)
            _, n_kv = struct.unpack("<QQ", f.read(16))

            def string():
                n, = struct.unpack("<Q", f.read(8))
                return f.read(n).decode("utf-8", "replace")

            for _ in range(n_kv):
                k = string()
                t, = struct.unpack("<I", f.read(4))
                if t == 8:
                    v = string()
                    if k in keys:
                        out[k] = v
                elif t == 9:
                    et, cnt = struct.unpack("<IQ", f.read(12))
                    if et == 8:
                        for _ in range(cnt):
                            string()
                    else:
                        f.seek(sizes[et] * cnt, 1)
                else:
                    f.seek(sizes[t], 1)
                if len(out) == len(keys):
                    break
    except (OSError, KeyError, struct.error):
        return out
    return out


def parse(argv):
    """ToshLLM's -m, -md, --mmproj, --host, --port and -c (both `--flag value` and `--flag=value`)."""
    names = {"-m": "model", "--model": "model", "-md": "draft", "--model-draft": "draft", "--mmproj": "mmproj",
             "--host": "host", "--port": "port", "-c": "ctx", "--ctx-size": "ctx"}
    got = {"host": "127.0.0.1", "port": "8080"}
    i = 0
    while i < len(argv):
        a = argv[i]
        if a in PASSTHROUGH:
            return None
        k, _, v = a.partition("=")
        if k in names and v:
            got[names[k]] = v
        elif a in names and i + 1 < len(argv):
            got[names[a]] = argv[i + 1]
            i += 1
        i += 1
    return got


def context(v, default):
    """llama.cpp's -c: a token count (128K / 1M are taken too, as QEmac's launcher takes them); 0, missing or
    unreadable: the profile's (None: strata's own default)."""
    s = str(v).strip().upper() if v is not None else "0"
    mult = {"K": 1024, "M": 1024 * 1024}.get(s[-1:], 1)
    try:
        n = int(s[:-1] if mult > 1 else s) * mult
    except ValueError:
        log(f"-c {v!r} is not a token count: using {default}")
        sys.stderr.write(f"strata-llama-server-mc: -c {v!r} is not a token count: using {default}\n")
        n = 0
    return n if n > 0 else default


def lift(args, names):
    """args without the options in names (`--opt value` or `--opt=value`), and the last value they had (None: none)."""
    out, val, i = [], None, 0
    while i < len(args):
        k, eq, v = str(args[i]).partition("=")
        if k in names and eq:
            val = v
        elif args[i] in names and i + 1 < len(args):
            val = args[i + 1]
            i += 1
        else:
            out.append(args[i])
        i += 1
    return out, val


def companion(model, given, patterns, archs):
    """The file ToshLLM named if it is one of `archs`, else the first file beside the model matching `patterns`."""
    cands = [given] if given else []
    d = os.path.dirname(model)
    stem = os.path.basename(model)[:-5] if model.endswith(".gguf") else os.path.basename(model)
    for p in patterns:
        cands += sorted(glob.glob(os.path.join(glob.escape(d), p.replace("{stem}", glob.escape(stem)))))
    for c in cands:
        if c and os.path.isfile(c) and os.path.realpath(c) != os.path.realpath(model):
            if gguf_meta(c, ("general.architecture",)).get("general.architecture") in archs:
                return c
    return None


def dflash2_dir(model, patterns):
    """A DFlash2 block drafter beside the model: the first folder matching `patterns` that holds model.safetensors and a
    config.json naming DFlash2DraftModel (strata-poly's --draft-model takes the folder)."""
    d = os.path.dirname(model)
    for p in patterns:
        for c in sorted(glob.glob(os.path.join(glob.escape(d), p))):
            if not (os.path.isdir(c) and os.path.isfile(os.path.join(c, "model.safetensors"))):
                continue
            try:
                with open(os.path.join(c, "config.json")) as f:
                    if "DFlash2DraftModel" in json.load(f).get("architectures", []):
                        return c
            except (OSError, ValueError):
                continue
    return None


def use_family_template(tok, family):
    """A profile's "chat_template": the model family's stock template from PolyStrata's own copies
    (serve/fixtures/family_templates.json.gz), in place of the one in the GGUF.  Some finetunes ship a template of their
    own that the server's settings do not fit (an Inkling 2 Mini finetune's refuses the numeric reasoning effort the
    server sends).  The GGUF's template is kept beside it as chat_template.gguf.jinja."""
    if not family:
        return
    import gzip
    try:
        with gzip.open(os.path.join(TERMINAL, "serve", "fixtures", "family_templates.json.gz"), "rt",
                       encoding="utf-8") as f:
            stock = json.load(f)[family]["chat_template"]
    except (OSError, KeyError, ValueError) as e:
        log(f"no stock chat template for {family}: {e}")
        return
    dst = os.path.join(tok, "chat_template.jinja")
    cur = open(dst, encoding="utf-8").read() if os.path.isfile(dst) else None
    if cur == stock:
        return
    keep = os.path.join(tok, "chat_template.gguf.jinja")
    if cur is not None and not os.path.exists(keep):
        with open(keep, "w", encoding="utf-8") as f:
            f.write(cur)
    with open(dst, "w", encoding="utf-8") as f:
        f.write(stock)
    log(f"{tok}: the stock {family} chat template in place of the GGUF's (kept as chat_template.gguf.jinja)")


def physical_cores():
    try:
        return int(subprocess.run(["sysctl", "-n", "hw.physicalcpu"], capture_output=True, text=True).stdout)
    except (OSError, ValueError):
        return os.cpu_count() or 4


def profiles_file():
    """The user's settings in DATA; when missing or empty, a copy of the default (the release's or the checkout's)."""
    if not os.path.isfile(PROFILES) or os.path.getsize(PROFILES) == 0:
        os.makedirs(DATA, exist_ok=True)
        shutil.copyfile(DEFAULT_PROFILES, PROFILES)
        log(f"settings: copied {DEFAULT_PROFILES} to {PROFILES}")
    return PROFILES


def main():
    argv = sys.argv[1:]
    got = parse(argv)
    if got is None:
        fallback(argv, "a llama-server tool call")
    model = got.get("model")
    if not model or not os.path.isfile(model):
        fallback(argv, f"no model file ({model})")
    arch = gguf_meta(model).get("general.architecture")
    with open(profiles_file()) as f:
        profiles = json.load(f)["profiles"]
    prof = profiles.get(arch or "")
    if prof is None:
        fallback(argv, f"no PolyStrata-mc profile for {os.path.basename(model)} (architecture {arch})")

    stem = os.path.basename(model)[:-5] if model.endswith(".gguf") else os.path.basename(model)
    slug = re.sub(r"[^a-z0-9._-]+", "-", stem.lower()).strip("-") or "model"
    run = os.path.join(DATA, "models", slug)
    os.makedirs(run, exist_ok=True)

    tok = os.path.join(run, "tokenizer")
    if not os.path.isfile(os.path.join(tok, "tokenizer.json")):
        r = subprocess.run([sys.executable, "-I", os.path.join(TERMINAL, "tools", "strata_tokenizer.py"),
                            "--gguf", model, "--out", run], capture_output=True, text=True)
        if r.returncode != 0 or not os.path.isfile(os.path.join(tok, "tokenizer.json")):
            log(f"tokenizer for {model} failed: {r.stderr.strip()[-500:]}")
            fallback(argv, f"could not read the tokenizer out of {os.path.basename(model)}")

    use_family_template(tok, prof.get("chat_template"))

    # "drafter": "dflash2" (a DFlash2 folder beside the model, else the draft files), "mtp" (the draft files: Qwen4's
    # MTP file, Inkling's DSpark file, or ToshLLM's -md) or "none" (no drafting). Without the key: DFlash2 when the
    # profile has dflash2_dirs and a folder is found, else the draft files.
    drafter = str(prof.get("drafter", "dflash2" if prof.get("dflash2_dirs") else "mtp")).strip().lower()
    if drafter not in ("dflash2", "mtp", "none"):
        log(f"unknown drafter {drafter!r} in the {arch} profile: using mtp")
        drafter = "mtp"
    dflash2 = dflash2_dir(model, prof.get("dflash2_dirs", ["dflash2*"])) if drafter == "dflash2" else None
    if drafter == "dflash2" and not dflash2:
        log(f"drafter dflash2: no DFlash2 folder beside {model}, using the draft files")
    draft = None if drafter == "none" else (
        dflash2 or companion(model, got.get("draft"), prof.get("draft_files", []), prof.get("draft_archs", [])))
    mmproj = companion(model, got.get("mmproj"), prof.get("mmproj_files", []), ["clip"])
    threads = max(1, min(int(prof.get("threads", 8)), physical_cores() - 2))

    # the context and the default thinking level are profile keys (max_ctx, reasoning_effort); a settings file from
    # before them has them in "args" (--max-context / --ctx, --reasoning-effort), taken out and used the same way
    pargs, old_ctx = lift(list(prof.get("args", [])), ("--max-context", "--ctx"))
    pargs, old_effort = lift(pargs, ("--reasoning-effort",))
    default_ctx = prof.get("max_ctx", old_ctx)
    try:
        default_ctx = int(default_ctx) if default_ctx not in (None, "") else None
    except (TypeError, ValueError):
        log(f"max_ctx {default_ctx!r} in the {arch} profile is not a token count: strata's default")
        default_ctx = None
    ctx = context(got.get("ctx"), default_ctx)
    effort = prof.get("reasoning_effort", old_effort)
    args = ["--model", model] + pargs + ["--expert-profile", os.path.join(run, "expert-profile.txt"),
                                         "--threads", str(threads)]
    if ctx:
        args += ["--max-context", str(ctx)]
    if draft:
        args += ["--draft-model", draft]
    if dflash2:
        args += list(prof.get("dflash2_args", []))
    if drafter == "none":
        args += ["--no-draft"]
    cfg = {"exe": STRATA_POLY, "args": args, "cwd": run, "tokenizer": tok,
           "model_name": slug, "display_name": stem, "arch": arch, "log": os.path.join(run, "strata.log"),
           "port": int(got["port"])}
    if effort not in (None, ""):
        cfg["reasoning_effort"] = effort   # the level of requests that name none (serve.server, #1641)
    vexe = STRATA_VISION
    if mmproj and prof.get("vision") and os.access(vexe, os.X_OK):
        cfg["vision"] = {"exe": vexe, "mmproj": mmproj, "model": model, "gpu": bool(prof.get("vision_gpu", True)),
                         "max_tokens": int(prof.get("vision_max_tokens", 1024))}
    cfg_path = os.path.join(run, "config.json")
    with open(cfg_path, "w") as f:
        json.dump(cfg, f, indent=1)

    log(f"strata for {model} ({arch}) on {got['host']}:{got['port']}; context {ctx or 'default'}; "
        f"reasoning effort {effort or 'default'}; draft {draft}; mmproj {mmproj}; {cfg_path}")
    sys.stderr.write(f"strata-llama-server-mc: PolyStrata-mc strata engine, profile {arch}, config {cfg_path} "
                     "(ToshLLM's other settings are not used)\n")
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME")}
    # ToshLLM reads each request's speeds from llama-server's "slot print_timing:" lines in the server's output
    env.setdefault("STRATA_REQUEST_LINES", "llama")
    if prof.get("debug"):   # the engine's running notes and the macuda shim's, in the engine log (run/strata.log)
        env["STRATA_DEBUG"] = env["TINYNV_DEBUG"] = "1"
    cmd = [sys.executable, "-m", "serve.server", "--engine", "strata", "--config", cfg_path,
           "--host", got["host"], "--port", got["port"]]
    if os.environ.get("POLYSTRATA_MC_DRY_RUN"):
        print(json.dumps(cfg, indent=1))
        print(" ".join(cmd))
        return
    os.chdir(TERMINAL)
    os.execve(sys.executable, cmd, env)


if __name__ == "__main__":
    main()
