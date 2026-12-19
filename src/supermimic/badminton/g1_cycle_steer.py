"""Train a local running response to intercept offsets using control derivatives.

Offline, solve two linearized tracking problems per task. Eliminate nominal
state changes from the feedback controller to export only command gains
(in radians per metre). At runtime the initial flight displacement influences
the first step, speed, jump and landing through motor commands only.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .g1_approach import profile, response
from .g1_cycle_balance import plant
from .g1_ddp import refine_prior


def stride(plan, doc, dynamics, model):
    n = len(plan["ctrl"])
    k = doc["lead"]
    wave, radius = profile(plan["q"][:-1, 2], k, 0)
    if radius == 0.0:
        return None
    obj = refine_prior(model, plan, 0.23, 34.0, 3.1, 1.15, 1.15)
    H, _ = obj.quadratic(0, obj.X, obj.U, 0.3)
    H[-14:, :70, :70] += np.diag(4.0 * obj.Q)
    target = np.zeros((n + 1, 99, 2))
    target[:-1, :2] = wave[:, 0, None, None] * np.eye(2)
    target[:-1, 35:37] = wave[:, 1, None, None] * np.eye(2)
    dx, du = response(dynamics, H, target)
    # For a fixed feedback law K, u+du+K(e-dx) = u+Ke+(du-Kdx).
    # Keeping the reference fixed also lets the terminal arm controller
    # observe the full effect of the running adjustment in the actual body.
    control = du - plan["K"] @ dx[:-1]
    trust = np.minimum(radius, 0.28 / np.abs(control / model.span[None, :, None]).max(axis=(0, 1)))
    return control, trust, dx[k, :2]


def choose(gain, radius, delta):
    if np.any(radius <= 0.0):
        raise ValueError("Nonpositive running range")
    request = gain @ delta
    return request / max(1.0, np.linalg.norm(request / radius))


def compile_stride(args):
    config = json.loads((args.model.parent / "config.json").read_text())
    output = {}
    for src in map(Path, config["skills"]):
        key = src.name
        if args.keys and key not in args.keys:
            continue
        doc = json.loads((src / "metrics.json").read_text())
        model = plant(doc["hand"])[0]
        b = dict(np.load(src / "control.npz"))
        model_dyn = np.load(args.cache / (key + ".npy"))
        result = stride(b, doc, model_dyn, model)
        if result is not None:
            coef, radius, offset = result
            output[key + "_steer"] = coef
            output[key + "_radius"] = radius
            output[key + "_gain"] = np.eye(2) * args.gain
            print(key, radius.round(3), offset.round(2).ravel(), flush=True)
    np.savez_compressed(args.out, **output)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--keys", nargs="+")
    p.add_argument("--gain", type=float, default=0.5)
    compile_stride(p.parse_args())
