"""Transfer an offline example across the net, then refit on the other G1.

Symmetry supplies a warm start for re-optimization only. The right and left
MJCF trees, racket inertias and individual contacts need not be symmetric.
Always evaluate the refit on the receiving side before distilling.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np

from .g1_cycle import intent
from .g1_cycle_balance import plant
from .g1_cycle_polish import refit
from .g1_skills import equilibrium


def operators():
    """Joint signs, world polar displacement and body axial displacement."""
    leg = np.array([1.0, -1.0, -1.0, 1.0, 1.0, -1.0])
    arm = np.array([1.0, -1.0, -1.0, 1.0, -1.0, 1.0, -1.0])
    idx = np.r_[6:12, 0:6, 12:15, 22:29, 15:22]
    J = np.eye(29)[idx] * np.r_[leg, leg, -1.0, -1.0, 1.0, arm, arm][:, None]
    V = np.diag(np.r_[-1.0, 1.0, 1.0, -1.0, 1.0, -1.0, np.ones(29)])
    V[6:, 6:] = J
    D = np.kron(np.eye(2), V)
    return J, V, D


def configuration(q, J):
    y = q.copy()
    y[..., 0] *= -1.0
    y[..., 3:7] = q[..., [6, 5, 4, 3]] * [1.0, -1.0, -1.0, 1.0]
    y[..., 7:] = q[..., 7:] @ J.T
    return y


def transfer(b, source, sim, d, w):
    j, v, x = operators()
    doc = intent(source)
    doc["hand"] = "right" if source["hand"] == "left" else "left"
    doc["side"] = "far" if doc["hand"] == "right" else "near"
    doc["training"] = source.get("training")
    for k in ("point", "outgoing", "incoming", "home", "finish_home"):
        y = list(doc[k])
        y[0] *= -1.0
        doc[k] = y
    out = dict(
        q=configuration(b["q"], j),
        K=j @ b["K"] @ x.T,
        v=b["v"] @ v.T,
        ctrl=b["ctrl"] @ j.T,
        recoil=b["recoil"] @ v.T,
        hits=b["hits"].copy(),
        warm=b["warm"] @ v.T,
        rest_gain=j @ b["rest_gain"] @ x.T,
        steps=b["steps"].copy(),
        t=b["t"].copy(),
    )
    q0, _ = equilibrium(sim.m, w, doc["hand"], doc["home"])
    _, out["standing"] = equilibrium(sim.m, w, doc["hand"], doc["finish_home"])
    if out["q"][0, 3:7] @ q0[3:7] < 0.0:
        out["q"][:, 3:7] *= -1.0
    out["q"][0] = q0
    out["v"][0] = 0.0
    out["warm"][0] = 0.0
    k = doc["lead"]
    hit = out["hits"][k]
    hit[[1, 4]] *= -1.0
    d.qpos[:] = out["q"][k]
    mujoco.mj_fwdPosition(sim.m, d)
    axis = d.site_xmat[sim.site].reshape(3, 3)[:, 2]
    hit[0] = np.sign(axis @ hit[4:7])
    gap = np.linalg.norm(d.site_xpos[sim.site] - hit[1:4])
    if gap > 0.17 or abs(axis @ hit[4:7]) < 0.92:
        raise ValueError(f"Incompatible grip, center error {gap}, normal {axis}")
    doc["transfer_gap"] = float(gap)
    return out, doc


def run(args):
    doc = json.loads((args.source / "metrics.json").read_text())
    b = dict(np.load(args.source / "control.npz"))
    sim, d, w = plant("right" if doc["hand"] == "left" else "left", args.threads)
    out, doc = transfer(b, doc, sim, d, w)
    doc["transfer_from"] = str(args.source)
    seed = args.out / "init" / args.name
    seed.mkdir(exist_ok=False, parents=True)
    (args.out / "config.json").write_text(json.dumps(vars(args), default=str, indent=2))
    np.savez(seed / "control.npz", **out)
    (seed / "metrics.json").write_text(json.dumps(doc, indent=2, allow_nan=False))
    print("initial gap", doc["transfer_gap"], flush=True)
    refit(seed, args.out / args.name, args)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--threads", type=int, default=10)
    p.add_argument("--loops", type=int, default=14)
    p.add_argument("--pieces", type=int, default=2)
    p.add_argument("--capture", type=float, default=215.0)
    p.add_argument("--effort", type=float, default=0.24)
    p.add_argument("--racket", type=float, default=4.0)
    p.add_argument("--joint", type=float, default=3.6)
    p.add_argument("--ground", type=float, default=2.3)
    p.add_argument("--self-contact", type=float, default=2.5)
    p.add_argument("--slip", type=float, default=0.85)
    p.add_argument("--drift", type=float, default=12.0)
    p.add_argument("--pose", type=float, default=1.0)
    p.add_argument("--rate", type=float, default=0.77)
    p.add_argument("--seed", type=int, default=148051)
    p.set_defaults(start=-10000)
    run(p.parse_args())
