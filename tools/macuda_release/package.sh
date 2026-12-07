#!/bin/sh
# Make the PolyStrata-mc release zip (Intel Mac, NVIDIA card through intel-mac-cuda): sh package.sh VERSION
# Build first: tools/build_macuda_shim.sh, then strata-poly in engine/build-macuda and strata-vision in
# terminal/build-vision (docs/MAC_INTEL_CUDA.md). The Python packages are copied from PY_SITE (default: the
# site-packages of terminal/.venv), and install offline on the same Python minor version.
# Output: release/artifacts/PolyStrata-mc-X86-mac-cuda-VERSION.zip and its .sha256 (RELEASE_OUT to change).
set -eu
[ "$#" -eq 1 ] || { echo "Usage: sh $0 VERSION" >&2; exit 1; }
version=$1
case "$version" in ''|*[!a-zA-Z0-9_.-]*|*..*) echo "Invalid version" >&2; exit 1;; esac
here=$(CDPATH= cd -- "$(dirname "$0")" && pwd)
root=$(CDPATH= cd -- "$here/../.." && pwd)
out=${RELEASE_OUT:-$root/release/artifacts}
case "$out" in /*) ;; *) echo "RELEASE_OUT must be an absolute path" >&2; exit 1 ;; esac
engine=${STRATA_POLY:-$root/engine/build-macuda/strata-poly}
vision=${STRATA_VISION:-$root/terminal/build-vision/bin/strata-vision}
venv_py=$root/terminal/.venv/bin/python
for f in "$engine" "$vision"; do [ -x "$f" ] || { echo "Missing $f (build it first)" >&2; exit 1; }; done
if [ -z "${PY_SITE:-}" ]; then
    [ -x "$venv_py" ] || { echo "No terminal/.venv: set PY_SITE to a site-packages folder" >&2; exit 1; }
    PY_SITE=$("$venv_py" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')
    PY_TAG=$("$venv_py" -c 'import sys; print("%d.%d" % sys.version_info[:2])')
fi
: "${PY_TAG:?Set PY_TAG to the Python version of PY_SITE, such as 3.10}"
mkdir -p "$out"
name="PolyStrata-mc-X86-mac-cuda-$version.zip"
[ ! -e "$out/$name" ] && [ ! -e "$out/$name.sha256" ] || { echo "Release file already exists" >&2; exit 1; }
stage=$(mktemp -d "$out/.package.XXXXXX")
trap 'rm -rf "$stage"' EXIT
trap 'exit 1' HUP INT TERM
dist="$stage/PolyStrata-mc-$version"
mkdir -p "$dist/bin" "$dist/lib" "$dist/terminal" "$dist/python" "$dist/licenses"

install -m 755 "$engine" "$vision" "$here/strata-llama-server-mc" "$dist/bin/"
# Debug symbols name the build machine's folders; the code is unchanged without them.
strip -S "$dist/bin/strata-poly" "$dist/bin/strata-vision"
install -m 644 "$here/toshllm_launch.py" "$dist/lib/"
install -m 644 "$here/profiles.json" "$here/README.md" "$here/NOTICE.md" "$dist/"
install -m 755 "$here/install.sh" "$here/uninstall.sh" "$dist/"

# The server: what serve.server and the tokenizer reader import, without tests, caches or build folders.
for item in serve tools strata_control strata_cli data polystrata.py strata.py requirements.txt; do
    rsync -a --exclude '__pycache__' --exclude '*.pyc' --exclude 'build*/' --exclude '.venv' --exclude 'tests/' \
        "$root/terminal/$item" "$dist/terminal/"
done

# The Python packages, for an offline install on Python $PY_TAG.
rsync -a --exclude '__pycache__' --exclude '*.pyc' --exclude 'pip' --exclude 'pip-*' --exclude 'setuptools' \
    --exclude 'setuptools-*' --exclude 'pkg_resources' --exclude '_distutils_hack' --exclude 'distutils-precedence.pth' \
    "$PY_SITE/" "$dist/python/site-packages/"
printf '%s\n' "$PY_TAG" > "$dist/python/PYTHON-VERSION"

install -m 644 "$root/LICENSE" "$dist/LICENSE"
install -m 644 "$root/third_party/intel-mac-cuda/LICENSE" "$dist/licenses/LICENSE-intel-mac-cuda"
install -m 644 "$root/third_party/intel-mac-cuda/vendor/macuda/LICENSE" "$dist/licenses/LICENSE-macuda"
install -m 644 "$root/third_party/intel-mac-cuda/vendor/macuda/LICENSE.tinygrad" "$dist/licenses/LICENSE-tinygrad"
install -m 644 "$root/third_party/intel-mac-cuda/vendor/macuda/NOTICE" "$dist/licenses/NOTICE-macuda"
install -m 644 "$here/licenses/LICENSE-llvm" "$dist/licenses/LICENSE-llvm"

commit=$(git -C "$root" rev-parse --short HEAD)
shim_commit=$(grep -m1 -o 'at commit .[0-9a-f]*' "$root/third_party/intel-mac-cuda/README.md" | grep -o '[0-9a-f]*$')
dirty=$(git -C "$root" status --porcelain --untracked-files=no | head -1)
{
    echo "PolyStrata-mc $version"
    echo "source: $(git -C "$root" describe --tags --always) ($commit${dirty:+, with uncommitted changes})"
    echo "macuda shim: third_party/intel-mac-cuda, intel-mac-cuda commit $shim_commit"
    echo "CUDA kernels: sm_86 (RTX 30 series)"
    echo "strata-poly: $(shasum -a 256 "$dist/bin/strata-poly" | awk '{print $1}')"
    echo "strata-vision: $(shasum -a 256 "$dist/bin/strata-vision" | awk '{print $1}')"
    echo "Python packages: for Python $PY_TAG, macOS x86_64"
    echo "built: $(date -u '+%Y-%m-%d %H:%M UTC') on macOS $(sw_vers -productVersion)"
} > "$dist/BUILD-INFO.txt"
printf '%s\n' "$version" > "$dist/RELEASE-VERSION"

# Nothing in the release may name the build machine's home folder.
if leaks=$(grep -r -l -a -F "$HOME" "$dist"); then
    echo "These files contain $HOME; not packaging:" >&2
    echo "$leaks" >&2
    exit 1
fi

ditto -c -k --norsrc --keepParent "$dist" "$stage/$name"
mv "$stage/$name" "$out/$name"
(cd "$out" && shasum -a 256 "$name" > "$name.sha256")
echo "Created $out/$name and $name.sha256"
