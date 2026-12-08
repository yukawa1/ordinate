#!/bin/bash
# Installs for the current user: ~/.local/opt/ordinate, a launcher and a menu entry.
set -euo pipefail
src="$(cd "$(dirname "$0")" && pwd)"
opt="$HOME/.local/opt/ordinate"
mkdir -p "$opt" "$HOME/.local/bin" "$HOME/.local/share/applications" "$HOME/.local/share/icons"
cp -R "$src/." "$opt/"
ln -sf "$opt/ordinate" "$HOME/.local/bin/ordinate"
cp "$src/ordinate.png" "$HOME/.local/share/icons/ordinate.png"
sed "s|^Exec=.*|Exec=\"$opt/ordinate\" %f|; s|^Icon=.*|Icon=$HOME/.local/share/icons/ordinate.png|" \
  "$src/ordinate.desktop" > "$HOME/.local/share/applications/ordinate.desktop"
echo "Installed. Start Ordinate from the application menu or run: ordinate"
