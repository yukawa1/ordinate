import sys
from pathlib import Path

root = Path(SPECPATH).parent
a = Analysis([str(root / "packaging/launch.py")], pathex=[str(root / "src")],
             hiddenimports=["matplotlib.backends.backend_pdf", "matplotlib.backends.backend_svg"],
             datas=[(str(root / "LICENSE"), ".")],
             excludes=["tkinter", "PyQt5", "PyQt6", "IPython", "pytest", "PySide6.QtQml", "PySide6.QtQuick"])
exe = EXE(PYZ(a.pure), a.scripts, exclude_binaries=True, name="Ordinate" if sys.platform == "darwin" else "ordinate", console=False)
coll = COLLECT(exe, a.binaries, a.datas, name="ordinate")
if sys.platform == "darwin":
    app = BUNDLE(coll, name="Ordinate.app", icon=str(root / "packaging/ordinate.icns"), bundle_identifier="org.ordinate.Ordinate",
                 version="0.1.0", info_plist={"NSHighResolutionCapable": True, "CFBundleDocumentTypes": [
                     {"CFBundleTypeName": "Ordinate project", "CFBundleTypeExtensions": ["ordx"], "CFBundleTypeRole": "Editor"}]})
