#!/bin/bash
# Installs Ordinate from this source folder for the current user, on Linux or macOS. Needs uv: https://docs.astral.sh/uv/
set -euo pipefail
src="$(cd "$(dirname "$0")" && pwd)"
export PATH="$HOME/.local/bin:$PATH"
if ! command -v uv >/dev/null; then
  echo "Ordinate needs uv. Install it with the command below, then run ./install.sh again:"
  echo "    curl -LsSf https://astral.sh/uv/install.sh | sh"
  exit 1
fi
uv tool install --reinstall --python 3.12 "$src"
bin="$(uv tool dir --bin)/ordinate"
if [ "$(uname)" = Linux ]; then
  share="$HOME/.local/share"
  mkdir -p "$share/applications" "$share/icons"
  cp "$src/packaging/ordinate.png" "$share/icons/ordinate.png"
  sed "s|^Exec=.*|Exec=\"$bin\" %f|; s|^Icon=.*|Icon=$share/icons/ordinate.png|" "$src/packaging/ordinate.desktop" > "$share/applications/ordinate.desktop"
  if ! ldconfig -p 2>/dev/null | grep -q libxcb-cursor || ! ldconfig -p | grep -q libEGL; then
    echo "If Ordinate does not start, install what Qt needs:  sudo apt install libxcb-cursor0 libegl1"
  fi
  echo "Installed. Start Ordinate from the application menu or run: $bin"
else
  echo "Installed. Start it with: $bin"
fi
