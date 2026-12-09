# 04_inverse_recipe.py
# PINN inverse problem: recover a PDE parameter from sparse, noisy sensor data. One run = one JSON file.
#
#   heat    : u_t = alpha u_xx          (true alpha = 0.4;   start from 0.1)
#   burgers : u_t + u u_x = nu u_xx     (true nu = 0.01/pi;  start from 0.01)
#
# The initial and boundary conditions are known and enforced exactly (hard constraints, as in the forward
# experiments); the network is trained on the PDE residual at collocation points plus the misfit to the noisy
# sensor data. The unknown parameter is trainable (stored as its logarithm, so it stays positive) and is
# optimised together with the network by Adam and then L-BFGS.
#
# The sensors and the noise come from inverse_common.make_sensors, the same function the classical
# least-squares baseline (baselines/inverse_classical.py) uses, so both methods see identical data.
#
#   python experiments/04_inverse_recipe.py --problem burgers --noise 0.01 --n-sensors 500 --seed 0
# Writes <outdir>/<name>.json (and <name>.partial after the Adam stage)

import argparse
import json
import os
import time
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--problem", choices=["heat", "burgers"], required=True)
ap.add_argument("--noise", type=float, default=0.01, help="noise sigma as a fraction of the rms of the clean sensor values")
ap.add_argument("--n-sensors", type=int, default=100)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--precision", default="float32", choices=["float32", "float64"])
ap.add_argument("--depth", type=int, default=None, help="hidden layers (default: heat 4, burgers 8)")
ap.add_argument("--width", type=int, default=None, help="neurons per layer (default: heat 64, burgers 20)")
ap.add_argument("--n-domain", type=int, default=None, help="collocation points (default: heat 2500, burgers 10000)")
ap.add_argument("--adam-iters", type=int, default=20000)
ap.add_argument("--lr", type=float, default=1e-3)
ap.add_argument("--lbfgs-maxiter", type=int, default=1000)
ap.add_argument("--data-weight", type=float, default=1.0, help="weight on the sensor-misfit loss term")
ap.add_argument("--device", default="gpu", choices=["gpu", "cpu"])
ap.add_argument("--xla", default="off", choices=["off", "on"])
ap.add_argument("--name", default=None)
ap.add_argument("--outdir", default=str(Path(__file__).resolve().parent / "results"))
args = ap.parse_args()

os.environ["DDE_BACKEND"] = "tensorflow"
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_FORCE_GPU_ALLOW_GROWTH", "true")
if args.device == "cpu":
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
import scipy.io
import tensorflow as tf
import deepxde as dde

import inverse_common as ic


class SeededGlorotUniform:
    """Glorot-uniform initializer driven by a numpy Generator (reproducible per seed, different per layer).
    DeepXDE's string initializer is not controlled by dde.config.set_random_seed with TF 2 / Keras 3."""

    def __init__(self, seed):
        self.rng = np.random.default_rng(seed)

    def __call__(self, shape, dtype=None, **kwargs):
        limit = np.sqrt(6.0 / (shape[0] + shape[1]))
        return tf.constant(self.rng.uniform(-limit, limit, size=tuple(shape)),
                           dtype=dtype if dtype is not None else tf.keras.backend.floatx())


dde.config.set_default_float(args.precision)
dde.config.set_random_seed(args.seed)
dde.optimizers.set_LBFGS_options(maxiter=args.lbfgs_maxiter)
dde.config.enable_xla_jit(args.xla == "on")

heat = args.problem == "heat"
TRUE = ic.ALPHA_TRUE if heat else ic.NU_TRUE
INIT = 0.1 if heat else 0.01
depth = args.depth or (4 if heat else 8)
width = args.width or (64 if heat else 20)
n_domain = args.n_domain or (2500 if heat else 10000)
LAYERS = [2] + [width] * depth + [1]

sens = ic.make_sensors(args.problem, args.n_sensors, args.noise, args.seed)
points = np.column_stack([sens["x"], sens["t"]])
values = sens["noisy"].reshape(-1, 1)

logp = dde.Variable(float(np.log(INIT)))            # the unknown parameter, in log form


def pde(x, u):
    u_t = dde.grad.jacobian(u, x, i=0, j=1)
    u_xx = dde.grad.hessian(u, x, i=0, j=0)
    p = dde.backend.exp(logp)
    if heat:
        return u_t - p * u_xx
    u_x = dde.grad.jacobian(u, x, i=0, j=0)
    return u_t + u * u_x - p * u_xx


geomtime = dde.geometry.GeometryXTime(
    dde.geometry.Interval(0, 1) if heat else dde.geometry.Interval(-1, 1),
    dde.geometry.TimeDomain(0, 1.0 if heat else 0.99))
observe = dde.icbc.PointSetBC(points, values, component=0)
data = dde.data.TimePDE(geomtime, pde, [observe], num_domain=n_domain, num_boundary=0, num_initial=0,
                        anchors=points)
net = dde.nn.FNN(LAYERS, "tanh", SeededGlorotUniform(args.seed))
if heat:
    net.apply_output_transform(
        lambda x, y: dde.backend.sin(np.pi * x[:, 0:1]) + x[:, 0:1] * (1 - x[:, 0:1]) * x[:, 1:2] * y)
else:
    net.apply_output_transform(
        lambda x, y: -dde.backend.sin(np.pi * x[:, 0:1]) + x[:, 1:2] * (1 - x[:, 0:1] ** 2) * y)
model = dde.Model(data, net)

# ---- field error against the truth (the truth is the exact solution for heat, the reference data for Burgers)
if heat:
    gx, gt = np.meshgrid(np.linspace(0, 1, 200), np.linspace(0, 1, 200))
    X_eval = np.column_stack([gx.ravel(), gt.ravel()])
    y_eval = ic.heat_truth(X_eval[:, 0:1], X_eval[:, 1:2])
    near = None
else:
    d = scipy.io.loadmat(ic.BURGERS_MAT)
    t_ref, x_ref, U = d["t"].ravel(), d["x"].ravel(), np.real(d["usol"])
    xx, tt = np.meshgrid(x_ref, t_ref)
    X_eval = np.column_stack([xx.ravel(), tt.ravel()])
    y_eval = U.T.reshape(-1, 1)
    near = (np.abs(X_eval[:, 0]) <= 0.15) & (X_eval[:, 1] >= 0.35)


def evaluate():
    est = float(np.exp(logp.numpy()))
    err = np.asarray(model.predict(X_eval)).reshape(-1, 1) - y_eval
    m = dict(estimate=est, rel_error=abs(est - TRUE) / TRUE,
             field_l2=float(np.linalg.norm(err) / np.linalg.norm(y_eval)))
    if near is not None:
        m["field_l2_near_shock"] = float(np.linalg.norm(err[near]) / np.linalg.norm(y_eval[near]))
    return m


name = args.name or f"inv_{args.problem}_n{args.n_sensors}_noise{args.noise:g}_s{args.seed}"
out = Path(args.outdir)
out.mkdir(parents=True, exist_ok=True)
lw = [1.0, args.data_weight]                       # [PDE residual, sensor misfit]

model.compile("adam", lr=args.lr, loss_weights=lw, external_trainable_variables=[logp])
t0 = time.perf_counter()
_, ts = model.train(iterations=args.adam_iters, display_every=max(1, args.adam_iters // 4))
t_adam = time.perf_counter() - t0
m_adam = evaluate()
(out / f"{name}.partial").write_text(json.dumps(dict(name=name, stage="after_adam", after_adam=m_adam,
                                                     seconds_adam=round(t_adam, 1))), encoding="utf-8")
print(f"{name}: Adam stage done, estimate {m_adam['estimate']:.5g} (rel. error {m_adam['rel_error']:.2e}, "
      f"{t_adam:.0f}s); starting L-BFGS", flush=True)

model.compile("L-BFGS", loss_weights=lw, external_trainable_variables=[logp])
step0 = ts.step
t0 = time.perf_counter()
lh, ts = model.train()
t_lbfgs = time.perf_counter() - t0
lbfgs_iters = int(ts.step - step0)
m_final = evaluate()

result = dict(name=name, problem=args.problem, noise=args.noise, n_sensors=args.n_sensors, seed=args.seed,
              sigma=sens["sigma"], true_param=TRUE, init_param=INIT, precision=args.precision,
              init="seeded_glorot_uniform", xla=args.xla, layers=LAYERS, n_domain=n_domain,
              data_weight=args.data_weight, adam_iters=args.adam_iters, lr=args.lr,
              lbfgs_maxiter=args.lbfgs_maxiter, lbfgs_iters_run=lbfgs_iters,
              lbfgs_stopped_early=bool(lbfgs_iters < args.lbfgs_maxiter),
              final_train_loss_terms=[float(v) for v in np.atleast_1d(lh.loss_train[-1])],
              after_adam=m_adam, final=m_final,
              seconds_adam=round(t_adam, 1), seconds_lbfgs=round(t_lbfgs, 1),
              deepxde=dde.__version__, tensorflow=tf.__version__)
(out / f"{name}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
print(f"{name}: after Adam estimate {m_adam['estimate']:.5g} | final estimate {m_final['estimate']:.5g} "
      f"(true {TRUE:.5g}, rel. error {m_final['rel_error']:.2e}) | field L2 {m_final['field_l2']:.2e} | "
      f"L-BFGS {lbfgs_iters} its | {t_adam:.0f}s + {t_lbfgs:.0f}s")
