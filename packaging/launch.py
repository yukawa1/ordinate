import os
import sys

# PyInstaller points matplotlib at a temporary folder, which rebuilds the font cache on every start.
base = os.path.expanduser("~/Library/Caches") if sys.platform == "darwin" else os.environ.get("XDG_CACHE_HOME") or os.path.expanduser("~/.cache")
try:
    os.makedirs(os.path.join(base, "ordinate"), exist_ok=True)
    os.environ["MPLCONFIGDIR"] = os.path.join(base, "ordinate")
except OSError:
    pass

from ordinate.__main__ import main

main()
