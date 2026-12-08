"""Draw the app icon: packaging/ordinate.png (and .icns on macOS)."""
import os, subprocess, sys, tempfile
import numpy as np
from matplotlib.figure import Figure
from matplotlib.patches import FancyBboxPatch

here = os.path.dirname(os.path.abspath(__file__))
fig = Figure(figsize=(10.24, 10.24), dpi=100)
ax = fig.add_axes([0, 0, 1, 1]); ax.axis("off"); ax.set(xlim=(0, 1), ylim=(0, 1))
ax.add_patch(FancyBboxPatch((.14, .14), .72, .72, boxstyle="round,pad=.04,rounding_size=.17", fc="#12344D", ec="none"))
ax.plot([.25, .25, .77], [.77, .25, .25], color="white", lw=20, solid_capstyle="round", solid_joinstyle="round")
x = np.linspace(.3, .76, 200)
y = .31 + .4 * np.exp(-((x - .53) / .085) ** 2)
ax.plot(x, y, color="#E69F00", lw=24, solid_capstyle="round")
png = f"{here}/ordinate.png"
fig.savefig(png, transparent=True)
if sys.platform == "darwin":
    d = os.path.join(tempfile.mkdtemp(), "i.iconset"); os.mkdir(d)
    for s in (16, 32, 128, 256, 512):
        for k, n in ((1, f"{s}x{s}"), (2, f"{s}x{s}@2x")):
            subprocess.run(["sips", "-z", str(s*k), str(s*k), png, "--out", f"{d}/icon_{n}.png"], check=True, stdout=subprocess.DEVNULL)
    subprocess.run(["iconutil", "-c", "icns", d, "-o", f"{here}/ordinate.icns"], check=True)
