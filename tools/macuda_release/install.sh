#!/bin/sh
# Install PolyStrata-mc from this unpacked release: sh install.sh
#   as a user: ~/.local/polystrata-mc, launcher ~/.local/bin/strata-llama-server-mc
#   with sudo: /usr/local/polystrata-mc, launcher /usr/local/bin/strata-llama-server-mc
#   IMC_INSTALL_DIR=/some/dir picks another place (the launcher goes in its parent's bin/).
# Python: a Python 3.10 (python.org or Homebrew) takes the packages that come in this release, offline. With another
# Python 3.10+ the installer asks pip to download them from PyPI instead. PYTHON=/path/to/python3 picks one.
set -eu

fail() { echo "$*" >&2; exit 1; }

[ "$#" -eq 0 ] || fail "Usage: sh install.sh"
[ "$(uname -s)" = Darwin ] && [ "$(uname -m)" = x86_64 ] || fail "Intel macOS required."
source_dir=$(CDPATH= cd -- "$(dirname "$0")" && pwd)
if [ "$(id -u)" -eq 0 ]; then
    default_destination=/usr/local/polystrata-mc
else
    default_destination="$HOME/.local/polystrata-mc"
fi
destination=${IMC_INSTALL_DIR:-$default_destination}
case "$destination" in /*) ;; *) fail "IMC_INSTALL_DIR must be an absolute path." ;; esac
leaf=$(basename "$destination")
case "$leaf" in /|.|..) fail "Invalid install directory." ;; esac
parent=$(dirname "$destination")
mkdir -p "$parent"
parent=$(CDPATH= cd -- "$parent" && pwd -P)
destination="$parent/$leaf"
link="$parent/bin/strata-llama-server-mc"
[ ! -e "$destination" ] && [ ! -L "$destination" ] || fail "Already installed at $destination. Run its uninstall.sh first."

[ -f "$source_dir/RELEASE-VERSION" ] || fail "Run install.sh from the unpacked PolyStrata-mc release."
VERSION=$(cat "$source_dir/RELEASE-VERSION")
for file in bin/strata-poly bin/strata-vision bin/strata-llama-server-mc lib/toshllm_launch.py profiles.json \
    uninstall.sh terminal/serve/server.py terminal/tools/strata_tokenizer.py terminal/requirements.txt; do
    [ -f "$source_dir/$file" ] || fail "Missing $file."
done
[ -x "$source_dir/bin/strata-poly" ] && [ -x "$source_dir/bin/strata-llama-server-mc" ] || fail "Missing executable permissions."

# The Python the server runs on.
py_version() { "$1" -c 'import sys; print("%d.%d" % sys.version_info[:2])' 2>/dev/null; }
python=
offline=0
bundled_tag=$(cat "$source_dir/python/PYTHON-VERSION" 2>/dev/null || true)
if [ -n "${PYTHON:-}" ]; then
    command -v "$PYTHON" >/dev/null 2>&1 || fail "PYTHON=$PYTHON not found."
    python=$(command -v "$PYTHON")
else
    for c in "python$bundled_tag" "/Library/Frameworks/Python.framework/Versions/$bundled_tag/bin/python$bundled_tag" \
        "/usr/local/bin/python$bundled_tag" "/usr/local/opt/python@$bundled_tag/bin/python$bundled_tag" \
        python3.13 python3.12 python3.11 python3.10 python3; do
        p=$(command -v "$c" 2>/dev/null) || continue
        v=$(py_version "$p") || continue
        case "$v" in 3.1[0-9]) python=$p; break ;; esac
    done
fi
[ -n "$python" ] || fail "Python 3.10 or newer is needed (python.org or Homebrew). Python $bundled_tag installs offline."
pyv=$(py_version "$python")
case "$pyv" in 3.1[0-9]) ;; *) fail "$python is Python $pyv; 3.10 or newer is needed." ;; esac
if [ -n "$bundled_tag" ] && [ "$pyv" = "$bundled_tag" ] && [ -d "$source_dir/python/site-packages" ]; then
    offline=1
fi

if [ ! -x /usr/local/bin/tinygpu-fw-server ]; then
    echo "Note: intel-mac-cuda's driver kit (tinygpu-fw-server) is not installed; strata-poly needs it to reach the card."
fi

publish=
lock="$destination.install-lock"
locked=0
installed=0
cleanup() {
    if [ -n "$publish" ]; then rm -rf "$publish"; fi
    if [ "$installed" -eq 1 ]; then rm -rf "$destination"; fi
    if [ "$locked" -eq 1 ]; then rmdir "$lock"; fi
}
trap cleanup EXIT
trap 'exit 1' HUP INT TERM

mkdir "$lock" || fail "Installation is locked: $lock"
locked=1
[ ! -e "$destination" ] && [ ! -L "$destination" ] || fail "Already installed at $destination."
mkdir -p "$(dirname "$link")"
[ ! -e "$link" ] && [ ! -L "$link" ] || fail "Launcher path already exists: $link"
publish=$(mktemp -d "$parent/.polystrata-mc.XXXXXX")
for item in RELEASE-VERSION BUILD-INFO.txt README.md LICENSE NOTICE.md licenses bin lib terminal profiles.json \
    install.sh uninstall.sh; do
    if [ -e "$source_dir/$item" ]; then cp -RP "$source_dir/$item" "$publish/"; fi
done
chmod 755 "$publish"
mv "$publish" "$destination"
publish=
installed=1

# The server's Python environment, made where it stays (a venv records its own path).
if [ "$offline" -eq 1 ]; then
    "$python" -m venv --without-pip "$destination/venv"
    site=$("$destination/venv/bin/python" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')
    cp -RP "$source_dir/python/site-packages/." "$site/"
    echo "Python $pyv: installed the packages that come with this release."
else
    echo "Python $pyv: the packages in this release are for Python $bundled_tag; downloading them from PyPI with pip."
    "$python" -m venv "$destination/venv"
    "$destination/venv/bin/python" -m pip install --disable-pip-version-check -q -r "$destination/terminal/requirements.txt"
fi
"$destination/venv/bin/python" -I -c 'import numpy, regex, jinja2, yaml, PIL, psutil, requests' ||
    fail "The Python packages did not install."

xattr -dr com.apple.quarantine "$destination" 2>/dev/null || true
ln -sh "$destination/bin/strata-llama-server-mc" "$link"
installed=0
echo "Installed PolyStrata-mc $VERSION at $destination"
echo "Launcher linked at $link"
echo
echo "ToshLLM: Settings > Engine > External, \"External llama-server path\" = $link"
echo "Settings: ~/Library/Application Support/PolyStrata-mc/profiles.json (the first start copies $destination/profiles.json there)."
echo "Models with a profile there run on strata; every other model on llama-server-mc."
