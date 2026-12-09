# inverse_common.py
# Shared sensor and noise generation for the inverse-problem experiments.
# The PINN script and the classical estimator both call make_sensors(), so for the same
# (problem, n_sensors, noise, seed) they are fitted to exactly the same noisy data.
#
# Truth:  heat    u_t = alpha u_xx,           alpha = 0.4,            exact solution known
#         burgers u_t + u u_x = nu u_xx,      nu = 0.01/pi,           reference data (03_burgers/burgers_shock.mat)
#
# Sensors are random interior points drawn without replacement from the grid nodes
# (heat: nodes of the 160 x 160 Crank-Nicolson grid used by the classical solver;
#  Burgers: nodes of the 256 x 100 reference grid), so no interpolation is needed anywhere.
# Noise is Gaussian, with sigma = noise * rms(clean sensor values).

from pathlib import Path

import numpy as np
import scipy.io

ALPHA_TRUE = 0.4
NU_TRUE = 0.01 / np.pi
NX_HEAT = 161                       # heat grid: x_i = i/160, t_k = k/160
REPO = Path(__file__).resolve().parents[1]
BURGERS_MAT = REPO / "03_burgers" / "burgers_shock.mat"


def heat_truth(x, t):
    return np.exp(-ALPHA_TRUE * np.pi**2 * t) * np.sin(np.pi * x)


def make_sensors(problem, n_sensors, noise, seed):
    rng = np.random.default_rng(seed)
    if problem == "heat":
        n = NX_HEAT - 1
        ii, kk = np.meshgrid(np.arange(1, n), np.arange(1, n + 1), indexing="ij")   # interior x, t > 0
        flat = rng.choice(ii.size, size=n_sensors, replace=False)
        i, k = ii.ravel()[flat], kk.ravel()[flat]
        x, t = i / n, k / n
        clean = heat_truth(x, t)
    elif problem == "burgers":
        d = scipy.io.loadmat(BURGERS_MAT)
        xr, tr, U = d["x"].ravel(), d["t"].ravel(), np.real(d["usol"])
        ii, kk = np.meshgrid(np.arange(1, len(xr) - 1), np.arange(1, len(tr)), indexing="ij")
        flat = rng.choice(ii.size, size=n_sensors, replace=False)
        i, k = ii.ravel()[flat], kk.ravel()[flat]
        x, t, clean = xr[i], tr[k], U[i, k]
    else:
        raise ValueError(problem)
    sigma = noise * float(np.sqrt(np.mean(clean**2)))
    noisy = clean + sigma * rng.standard_normal(n_sensors)
    return dict(i=i, k=k, x=x, t=t, clean=clean, noisy=noisy, sigma=sigma)
