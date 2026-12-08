"""Write the example data: a synthetic two-line spectrum with noise."""
import numpy as np
rng = np.random.default_rng(7)
x = np.linspace(4800, 5060, 260)
g = lambda c, w, h: h * np.exp(-4 * np.log(2) * ((x - c) / w) ** 2)
y = 2 + g(4861, 45, 6) + g(4959, 12, 4) + g(5007, 12, 12)
e = np.full_like(x, .25)
np.savetxt("examples/spectrum.csv", np.c_[x, y + rng.normal(0, e), e], fmt="%.4f", delimiter=",", comments="",
           header="Wavelength,Flux,Flux error\nAngstrom,arb. units,arb. units")
