#!/bin/bash
# Builds dist/ordinate_<version>_<arch>.deb from dist/ordinate. Called by build-linux.sh.
set -euo pipefail
cd "$(dirname "$0")/.."
version=$(sed -n 's/^__version__ = "\(.*\)"/\1/p' src/ordinate/__init__.py)
arch=$(dpkg --print-architecture)
glibc=$(ldd --version | sed -n '1s/.* //p')
root=$(mktemp -d)
mkdir -p "$root"/{DEBIAN,opt,usr/bin,usr/share/{applications,mime/packages,icons/hicolor/256x256/apps,doc/ordinate}}
cp -R dist/ordinate "$root/opt/ordinate"
rm -f "$root"/opt/ordinate/{install.sh,ordinate.desktop,ordinate.png}
ln -s /opt/ordinate/ordinate "$root/usr/bin/ordinate"
sed 's|^Exec=.*|Exec=/opt/ordinate/ordinate %f|' packaging/ordinate.desktop > "$root/usr/share/applications/ordinate.desktop"
echo "MimeType=application/x-ordinate;" >> "$root/usr/share/applications/ordinate.desktop"
cp packaging/ordinate-mime.xml "$root/usr/share/mime/packages/ordinate.xml"
cp packaging/ordinate.png "$root/usr/share/icons/hicolor/256x256/apps/ordinate.png"
cat LICENSE build/THIRD-PARTY-LICENSES.txt > "$root/usr/share/doc/ordinate/copyright"
cat > "$root/DEBIAN/control" <<END
Package: ordinate
Version: $version
Architecture: $arch
Maintainer: The Ordinate contributors <22560287+yukawa1@users.noreply.github.com>
Installed-Size: $(du -sk "$root/opt" | cut -f1)
Depends: libc6 (>= $glibc), libgl1, libegl1, libfontconfig1, libx11-6, libxcb1, libxkbcommon0, libdbus-1-3
Recommends: fonts-dejavu-core
Section: science
Priority: optional
Homepage: https://github.com/yukawa1/ordinate
Description: Scientific graphing and data analysis
 Worksheets, publication-quality graphs, curve fitting, peak analysis and
 statistics in one desktop application.
END
chmod -R u=rwX,go=rX "$root"
dpkg-deb --root-owner-group -Zxz --build "$root" "dist/ordinate_${version}_${arch}.deb"
rm -rf "$root"
