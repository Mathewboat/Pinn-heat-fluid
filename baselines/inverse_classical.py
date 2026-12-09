# inverse_classical.py
# Classical baseline for the inverse problems: recover a PDE parameter from sparse noisy sensors by
# nonlinear least squares driven by a fast forward solver, plus the statistical lower bound (Cramer-Rao).
#
#   heat    : recover alpha in u_t = alpha u_xx (true 0.4); forward model = Crank-Nicolson, 161 nodes, dt = dx
#   burgers : recover nu in u_t + u u_x = nu u_xx (true 0.01/pi); forward model = central FD + BDF, 1,021 points
#
# The initial and boundary conditions are known (as for the PINN runs). Both methods start from the same
# initial guess (alpha 0.1, nu 0.01) and see exactly the same sensors and noise (inverse_common.make_sensors).
# The parameter is estimated in log form so it stays positive.
#
# CRAMER-RAO: for unbiased estimators with Gaussian noise of standard deviation sigma, the standard deviation
# of the estimate cannot be below 1/sqrt(I), with Fisher information I = sum_i (du_i/dp)^2 / sigma^2.
# It is reported as a relative number (divided by the true parameter): a floor for ANY method, PINN included.
#
# Put in baselines/ and run from anywhere, e.g.
#     python baselines/inverse_classical.py --problem heat
#     python baselines/inverse_classical.py --problem burgers --seeds 0 1 2
# Writes results/inverse/classical_<problem>.json and prints a summary. Needs numpy and scipy only.

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import scipy.io
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.integrate import solve_ivp
from scipy.optimize import least_squares

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
import inverse_common as ic  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--problem", choices=["heat", "burgers"], required=True)
ap.add_argument("--noise", type=float, nargs="+", default=[0.0, 0.01, 0.05])
ap.add_argument("--n-sensors", type=int, nargs="+", default=[50, 500])
ap.add_argument("--seeds", type=int, nargs="+", default=list(range(10)))
args = ap.parse_args()

TRUE = ic.ALPHA_TRUE if args.problem == "heat" else ic.NU_TRUE
INIT = 0.1 if args.problem == "heat" else 0.01
BOUNDS = (0.02, 2.0) if args.problem == "heat" else (1e-3, 3e-2)


# ----------------------------------------------------------------------------
# forward models
# ----------------------------------------------------------------------------
def heat_forward(alpha):
    """Crank-Nicolson on 161 nodes, dt = dx. Returns U[k, i] for all time levels k and nodes i."""
    nx = ic.NX_HEAT
    nt = nx - 1
    dx = dt = 1.0 / nt
    m = nx - 2
    r = alpha * dt / dx**2
    L = sp.diags([1.0, -2.0, 1.0], [-1, 0, 1], shape=(m, m))
    lu = spla.splu((sp.identity(m) - 0.5 * r * L).tocsc())
    B = (sp.identity(m) + 0.5 * r * L).tocsr()
    u = np.sin(np.pi * np.linspace(0, 1, nx))[1:-1]
    out = np.zeros((nt + 1, nx))
    out[0, 1:-1] = u
    for k in range(1, nt + 1):
        u = lu.solve(B @ u)
        out[k, 1:-1] = u
    return out


if args.problem == "burgers":
    _d = scipy.io.loadmat(ic.BURGERS_MAT)
    T_REF = _d["t"].ravel()
    M_REFINE = 4                                  # 255*4 intervals = 1,021 points; reference nodes are every 4th


def burgers_forward(nu, t_eval):
    """Central FD (conservative) + BDF. Returns the solution on the 1,021-point grid at times t_eval."""
    N = 255 * M_REFINE
    h = 2.0 / N
    xs = -1 + h * np.arange(N + 1)
    n = N - 1

    def rhs(_, u):
        up = np.zeros(n + 2)
        up[1:-1] = u
        return -(up[2:] ** 2 - up[:-2] ** 2) / (4 * h) + nu * (up[2:] - 2 * up[1:-1] + up[:-2]) / h**2

    S = sp.diags([1.0, 1.0, 1.0], [-1, 0, 1], shape=(n, n)).tocsr()
    sol = solve_ivp(rhs, (0, float(t_eval[-1])), -np.sin(np.pi * xs[1:-1]), method="BDF", t_eval=t_eval,
                    rtol=1e-8, atol=1e-10, jac_sparsity=S)
    full = np.zeros((N + 1, len(t_eval)))
    full[1:-1] = sol.y
    return full


def model_at_sensors(param, sens, cache):
    if args.problem == "heat":
        U = heat_forward(param)
        return U[sens["k"], sens["i"]]
    full = burgers_forward(param, cache["t_unique"])
    return full[M_REFINE * sens["i"], cache["t_index"]]


def sensitivity(sens, cache):
    """d u_i / d param at the true parameter (analytic for heat, central difference for Burgers)."""
    if args.problem == "heat":
        return -np.pi**2 * sens["t"] * sens["clean"]
    d = 0.01
    up, um = model_at_sensors(TRUE * (1 + d), sens, cache), model_at_sensors(TRUE * (1 - d), sens, cache)
    return (up - um) / (2 * TRUE * d)


# ----------------------------------------------------------------------------
rows = []
for noise in args.noise:
    for n_s in args.n_sensors:
        for seed in args.seeds:
            sens = ic.make_sensors(args.problem, n_s, noise, seed)
            cache = {}
            if args.problem == "burgers":
                cache["t_unique"], cache["t_index"] = np.unique(sens["t"], return_inverse=True)
            t0 = time.perf_counter()
            res = least_squares(lambda p: model_at_sensors(np.exp(p[0]), sens, cache) - sens["noisy"],
                                x0=[np.log(INIT)], bounds=([np.log(BOUNDS[0])], [np.log(BOUNDS[1])]),
                                diff_step=1e-3, xtol=1e-10, ftol=1e-12)
            seconds = time.perf_counter() - t0
            est = float(np.exp(res.x[0]))
            s = sensitivity(sens, cache)
            crlb = (sens["sigma"] / np.sqrt(np.sum(s**2)) / TRUE) if sens["sigma"] > 0 else 0.0
            rows.append(dict(problem=args.problem, noise=noise, n_sensors=n_s, seed=seed, estimate=est,
                             rel_error=abs(est - TRUE) / TRUE, crlb_rel_std=float(crlb),
                             seconds=seconds, nfev=int(res.nfev), sigma=sens["sigma"]))
        print(f"  done noise={noise} n_sensors={n_s}", flush=True)

out = ROOT / "results" / "inverse"
out.mkdir(parents=True, exist_ok=True)
(out / f"classical_{args.problem}.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")

print(f"\nClassical least squares, {args.problem}: true parameter = {TRUE:.5g}, initial guess = {INIT:g}\n")
print(f"{'noise':>6} {'sensors':>8} {'runs':>5} | {'median rel.err':>14} {'[min, max]':>22} | {'RMS rel.err':>11} "
      f"{'CRLB rel.std':>12} {'RMS/CRLB':>9} | {'median s':>8}")
for noise in args.noise:
    for n_s in args.n_sensors:
        r = [x for x in rows if x["noise"] == noise and x["n_sensors"] == n_s]
        e = np.array([x["rel_error"] for x in r])
        rms = float(np.sqrt(np.mean(e**2)))
        crlb = float(np.median([x["crlb_rel_std"] for x in r]))
        eff = f"{rms / crlb:9.2f}" if crlb > 0 else f"{'n/a':>9}"
        print(f"{noise:>6.2f} {n_s:>8d} {len(r):>5d} | {np.median(e):14.2e} [{e.min():.2e}, {e.max():.2e}] | {rms:11.2e} "
              f"{crlb:12.2e} {eff} | {np.median([x['seconds'] for x in r]):8.2f}")
print(f"\nSaved {out / ('classical_' + args.problem + '.json')}")
