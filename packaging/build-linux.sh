#!/bin/bash
# Builds dist/ordinate-linux-<arch>.tar.gz. Run on the oldest Linux you want to support.
set -euo pipefail
cd "$(dirname "$0")/.."
uv run pyinstaller --noconfirm --clean packaging/ordinate.spec
QT_QPA_PLATFORM=offscreen dist/ordinate/ordinate --smoke-test
cp packaging/ordinate.desktop packaging/ordinate.png packaging/install-linux.sh LICENSE build/THIRD-PARTY-LICENSES.txt dist/ordinate/
mv dist/ordinate/install-linux.sh dist/ordinate/install.sh
tar -C dist -czf "dist/ordinate-linux-$(uname -m).tar.gz" ordinate
packaging/build-deb.sh
ls -lh dist/*.tar.gz dist/*.deb
