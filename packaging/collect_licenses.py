"""Gathers the licenses of everything inside the packaged app into one file. Called by ordinate.spec."""
import os
import re
import subprocess
import sys
import sysconfig
from importlib import metadata
from pathlib import Path

HERE = Path(__file__).parent
RULE = "=" * 78
QT = """Ordinate uses Qt and Qt for Python (PySide6, Shiboken6), version {v}, under the GNU Lesser General
Public License version 3, whose text is below together with the GNU General Public License
version 3 that it refers to. Qt is Copyright (C) The Qt Company Ltd. and other contributors.

Ordinate does not change Qt. The libraries are separate files inside the application folder, so you
can replace them with your own compatible versions. Ordinate's license allows you to modify it and to
reverse engineer it for debugging such changes. After a change on a Mac, sign the app again:
    codesign --force --deep --sign - Ordinate.app

Source code of Qt:             https://download.qt.io/official_releases/qt/
Source code of Qt for Python:  https://download.qt.io/official_releases/QtForPython/
Third-party code in Qt:        https://doc.qt.io/qt-6/licenses-used-in-qt.html
Source code of Ordinate:       https://github.com/yukawa1/ordinate
"""


def _packages() -> list:
    """Ordinate's dependencies and theirs, plus PyInstaller, whose start program is in the app."""
    seen, todo = {}, ["ordinate", "pyinstaller"]
    while todo:
        name = re.sub(r"[-_.]+", "-", todo.pop()).lower()
        if name in seen:
            continue
        try:
            d = metadata.distribution(name)
        except metadata.PackageNotFoundError:   # for another system
            continue
        seen[name] = d
        if name != "pyinstaller":
            todo += [re.match(r"[\w.-]+", r)[0] for r in d.requires or [] if "extra ==" not in r]
    seen.pop("ordinate", None)
    return [seen[k] for k in sorted(seen)]


def _texts(d) -> list[str]:
    out = []
    for f in d.files or []:
        if ".dist-info" in f.parts[0] and re.match(r"(licen[sc]e|copying|notice|authors)", f.name, re.I) or "licenses" in f.parts[1:-1] and ".dist-info" in f.parts[0]:
            out.append(Path(d.locate_file(f)).read_text("utf-8", "replace").strip())
    return list(dict.fromkeys(out))


def _system(paths) -> dict[str, str]:
    """Linux: {package: license} of the system libraries that PyInstaller copies into the app."""
    out = {}
    for p in sorted({os.path.realpath(p) for p in paths}):
        if not p.startswith(("/usr/lib", "/lib")):
            continue
        # Packages may be registered under /lib although the file is in /usr/lib.
        for q in (p, p.removeprefix("/usr")):
            r = subprocess.run(["dpkg", "-S", q], capture_output=True, text=True)
            if r.returncode == 0:
                break
        else:
            raise SystemExit(f"No license found for {p}")
        name = r.stdout.split(":")[0]
        if name not in out:
            out[name] = Path(f"/usr/share/doc/{name}/copyright").read_text("utf-8", "replace").strip()
    return out


def collect(target: Path, binaries=()) -> None:
    qt = metadata.version("PySide6_Essentials")
    parts = [f"Licenses of the software inside the Ordinate application\n\nOrdinate itself is under the MIT license, see LICENSE.",
             "Qt and Qt for Python\n\n" + QT.format(v=qt)]
    for key in ("LGPL-3", "GPL-3"):
        parts.append((HERE / "licenses" / f"{key}.txt").read_text())
    lib = Path(sysconfig.get_path("stdlib"))
    for f in (lib / "LICENSE.txt", Path(sys.base_prefix) / "LICENSE"):
        if f.exists():
            parts.append(f"Python {sys.version.split()[0]}\n\n" + f.read_text("utf-8", "replace"))
            break
    else:
        raise SystemExit("Python's license was not found")
    for d in _packages():
        name = d.metadata["Name"]
        if re.match("pyside6|shiboken6", name, re.I):
            continue
        texts = _texts(d)
        if not texts:
            raise SystemExit(f"No license found for {name}")
        parts.append(f"{name} {d.version}\n\n" + "\n\n".join(texts))
    if sys.platform.startswith("linux"):
        found = _system(binaries)
        for name, text in found.items():
            parts.append(f"{name} (system library)\n\n{text}")
        for key in ("LGPL-2", "LGPL-2.1", "GPL-2"):
            parts.append((HERE / "licenses" / f"{key}.txt").read_text())
        print("system libraries:", " ".join(found))
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(f"\n\n{RULE}\n".join(p.strip() for p in parts) + "\n", "utf-8")
