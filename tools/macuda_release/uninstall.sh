#!/bin/sh
# Remove PolyStrata-mc: sh ~/.local/polystrata-mc/uninstall.sh (sudo sh /usr/local/polystrata-mc/uninstall.sh for
# the system-wide install). The per-model files in ~/Library/Application Support/PolyStrata-mc are kept.
set -eu

[ "$#" -eq 0 ] || { echo "Usage: sh uninstall.sh" >&2; exit 1; }
uid=$(id -u)
if [ "$uid" -eq 0 ]; then
    default_destination=/usr/local/polystrata-mc
else
    default_destination="$HOME/.local/polystrata-mc"
fi
script_dir=$(CDPATH= cd -- "$(dirname "$0")" && pwd -P)
if [ "$uid" -ne 0 ] && [ "$script_dir" = /usr/local/polystrata-mc ]; then
    echo "Run sudo sh /usr/local/polystrata-mc/uninstall.sh for the system-wide install." >&2
    exit 1
fi
destination=${IMC_INSTALL_DIR:-$default_destination}
case "$destination" in /|''|[!/]*) echo "Invalid install directory." >&2; exit 1;; esac
leaf=$(basename "$destination")
case "$leaf" in /|.|..) echo "Invalid install directory." >&2; exit 1;; esac
parent=$(CDPATH= cd -- "$(dirname "$destination")" && pwd -P)
destination="$parent/$leaf"
link="$parent/bin/strata-llama-server-mc"
[ -d "$destination" ] && [ ! -L "$destination" ] &&
    [ -f "$destination/RELEASE-VERSION" ] && [ -x "$destination/bin/strata-poly" ] ||
    { echo "No PolyStrata-mc installation at $destination" >&2; exit 1; }
lock="$destination.install-lock"
mkdir "$lock" || { echo "Installation is locked: $lock" >&2; exit 1; }
trap 'rmdir "$lock"' EXIT
trap 'exit 1' HUP INT TERM
if ps -axo comm= | grep -Fxq -e "$destination/bin/strata-poly" -e "$destination/bin/strata-vision"; then
    echo "Stop the running PolyStrata-mc server (quit ToshLLM's server) before uninstalling." >&2
    exit 1
fi
rm -rf "$destination"
if [ -L "$link" ] && [ "$(readlink "$link")" = "$destination/bin/strata-llama-server-mc" ]; then
    rm "$link"
fi
echo "Removed $destination"
echo "If ToshLLM's external engine points at $link, set it back to Bundled or to llama-server-mc."
echo "Your settings (profiles.json) and the per-model files (tokenizers, expert profiles, logs) are kept in ~/Library/Application Support/PolyStrata-mc."
