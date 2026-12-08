#!/bin/bash
# Builds dist/Ordinate.app and a .dmg for this Mac's architecture.
set -euo pipefail
cd "$(dirname "$0")/.."
uv run pyinstaller --noconfirm --clean packaging/ordinate.spec
dist/Ordinate.app/Contents/MacOS/Ordinate --smoke-test
stage=$(mktemp -d)
cp -R dist/Ordinate.app "$stage/"
cp LICENSE build/THIRD-PARTY-LICENSES.txt "$stage/"
ln -s /Applications "$stage/Applications"
hdiutil create -quiet -ov -volname Ordinate -srcfolder "$stage" -format UDZO "dist/Ordinate-macos-$(uname -m).dmg"
ls -lh dist/*.dmg
