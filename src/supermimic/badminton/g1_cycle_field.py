"""Continuous spatial generalization of the leg, torso and swing policy.

Fit a quadratic residual over all motor and tracking outputs from adjacent
optimal control examples. A zero displacement recovers the exact unmodified
student. The deployment file has weights and radii only. The simulator is
never translated by this predictor.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def polynomial(delta):
    x, y = np.asarray(delta).T
    return np.stack([x, y, x * x, 2.0 * x * y, y * y], axis=-1)


def fit(design, y, penalty):
    h = design.T @ design
    h.flat[:: len(h) + 1] += penalty
    if not np.isfinite(y).all():
        raise FloatingPointError("Nonfinite responses")
    return np.linalg.solve(h, design.T) @ y


def labels(plan, nom, doc, sim, d):
    from .g1_cycle_reach import endpoints

    pose = plan["q"][:-1].copy()
    pose[:, 3:7] *= np.where((pose[:, 3:7] * nom["q"][:-1, 3:7]).sum(1) < 0.0, -1.0, 1.0)[:, None]
    dx = np.column_stack([pose - nom["q"][:-1], plan["v"][:-1] - nom["v"][:-1], plan["ctrl"] - nom["ctrl"]])
    endpoint = endpoints(sim, d, plan, doc["lead"])[0]
    return np.r_[dx.ravel(), endpoint]


def train(args):
    from .g1_cycle_balance import plant

    groups = defaultdict(list)
    for root in args.paths:
        for path in sorted(root.glob("*/metrics.json")):
            doc = json.loads(path.read_text())
            source = Path(doc["path"]["source"])
            if args.keys and source.name not in args.keys:
                continue
            groups[source].append((path.parent, doc))
    if not groups:
        raise ValueError("No neighboring controls")
    params = {}
    report = {}
    for folder, rows in groups.items():
        key = folder.name
        base = dict(np.load(folder / "control.npz"))
        spec = json.loads((folder / "metrics.json").read_text())
        sim, d, _ = plant(spec["hand"])
        baseline = labels(base, base, spec, sim, d)
        offsets = np.stack([r["path"]["delta"] for _, r in rows])
        length = np.linalg.norm(offsets, axis=1).max()
        design = polynomial(offsets / length)
        if np.linalg.matrix_rank(design) < 4:
            raise ValueError("The training offsets do not span the pitch")
        y = []
        feedback = []
        for path, doc in rows:
            plan = dict(np.load(path / "control.npz"))
            if doc["home"] != spec["home"] or doc["lead"] != spec["lead"]:
                raise ValueError("Training example changes the initial stance or timing")
            y.append(labels(plan, base, doc, sim, d) - baseline)
            if args.feedback:
                feedback.append((plan["K"] - base["K"]).ravel().astype("f"))
        y = np.stack(y)
        weights = fit(design, y, args.ridge)
        params[key + "_size"] = length
        params[key + "_weights"] = weights.astype("f")
        if args.feedback:
            params[key + "_gains"] = fit(design, np.stack(feedback), args.ridge).astype("f")
        err = (y - design @ weights)[:, :-8].reshape(len(y), -1, 100)
        root = np.linalg.norm(err[:, :, :3], axis=2)
        disp = (y[:, :-8].reshape(len(y), -1, 100)[:, spec["lead"], :2] * offsets).sum(1)
        gain = disp / np.square(offsets).sum(1)
        report[key] = dict(
            n=len(rows),
            root_rmse=float(np.sqrt((root**2).mean())),
            max_error=float(root.max()),
            gain=gain.tolist(),
        )
        print(key, len(rows), round(report[key]["root_rmse"], 4), gain.round(2), flush=True)
    np.savez(args.out, **params)
    args.out.with_suffix(".json").write_text(
        json.dumps(dict(config=vars(args), metrics=report), indent=2, default=str, allow_nan=False)
    )


class SupportBlend:
    """Interpolate compatible student control laws, not live body states.

    Only strokes with identical support goals and timing are candidates.
    Changing the terminal stance after a route was scheduled would break the
    next receive decision. Extrapolation is deliberately not supported.
    """

    def __init__(self, law, strength):
        if not 0.0 <= strength <= 1.0:
            raise ValueError("Expected a blending fraction in [0,1]")
        self.strength = strength
        self.law = law
        self.candidates = {}

    def nearby(self, p, i):
        key = p.names[i]
        if key not in self.candidates:
            parent = str(self.law.get(key + "_parent", key))
            doc = p.docs[i]
            compatible = ["hand", "home", "finish_home", "lead", "follow"]
            neighbours = []
            for j, name in enumerate(p.names):
                if i == j or str(self.law.get(name + "_parent", name)) != parent:
                    continue
                if any(doc[k] != p.docs[j][k] for k in compatible):
                    continue
                displacement = p.points[j] - p.points[i]
                if 0.04 <= np.linalg.norm(displacement) <= 0.235:
                    neighbours.append((name, displacement))
            self.candidates[key] = neighbours
        return self.candidates[key]

    def apply(self, p, i, begin, delta):
        if self.strength == 0.0 or np.linalg.norm(delta) < 0.025:
            return None
        partner, weight, score = None, 0.0, 0.0
        for name, step in self.nearby(p, i):
            fraction = self.strength * np.clip((step @ delta) / (step @ step), 0.0, 0.5)
            change = step * fraction
            gain = float(2.0 * (delta @ change) - change @ change)
            if gain > score:
                partner, weight, score = name, fraction, gain
        if partner is None:
            return None
        a, b = p.book[i], p.book[p.names.index(partner)]
        end = begin + len(a["ctrl"])
        if end > len(p.u) or begin < p.step:
            raise ValueError("Interpolation must concern a future control segment")
        # Reject a large change of contact mode or arm configuration.
        if (
            np.max(np.abs(a["q"][:, 7:] - b["q"][:, 7:])) > 0.60
            or np.max(np.abs(a["q"][:, 2] - b["q"][:, 2])) > 0.11
        ):
            return None
        q = b["q"][:-1].copy()
        q[:, 3:7] *= np.where((q[:, 3:7] * a["q"][:-1, 3:7]).sum(1) < 0.0, -1.0, 1.0)[:, None]
        segment = slice(begin, end)
        target = p.nom[segment]
        target += weight * (q - a["q"][:-1])
        target[:, 3:7] /= np.linalg.norm(target[:, 3:7], axis=1, keepdims=True)
        p.speed[segment] += weight * (b["v"][:-1] - a["v"][:-1])
        p.u[segment] += weight * (b["ctrl"] - a["ctrl"])
        p.K[segment] += weight * (b["K"] - a["K"])
        base = self.law[p.names[i] + "_endpoint"]
        endpoint = base + weight * (self.law[partner + "_endpoint"] - base)
        endpoint[3:6] /= np.linalg.norm(endpoint[3:6])
        return partner, float(weight), endpoint - base


class Field:
    def __init__(self, path, scale=1.0, feedback=0.0, deadzone=0.0):
        with np.load(path) as archive:
            self.weights = {k: archive[k] for k in archive if feedback or not k.endswith("_gains")}
        self.scale = scale
        self.feedback = feedback
        self.deadzone = deadzone

    def apply(self, p, i, begin, offset):
        name = p.names[i]
        size = self.weights.get(name + "_size")
        if size is None:
            return np.zeros(8)
        mag = np.linalg.norm(offset)
        if mag <= self.deadzone:
            return np.zeros(8)
        x = offset / mag * min(1.0, self.scale * (mag - self.deadzone) / size)
        z = polynomial(x).astype("f")
        v = z @ self.weights[name + "_weights"]
        path = v[:-8].reshape(-1, 100)
        if len(path) != len(p.book[i]["ctrl"]):
            raise ValueError("Incompatible movement duration")
        segment = slice(begin, begin + len(path))
        pose = p.nom[segment]
        pose += path[:, :36]
        pose[:, 3:7] /= np.linalg.norm(pose[:, 3:7], axis=1, keepdims=True)
        p.speed[segment] += path[:, 36:71]
        p.u[segment] += path[:, 71:]
        if self.feedback:
            target = p.K[segment]
            target += (z @ self.weights[name + "_gains"]).reshape(target.shape) * self.feedback
        return v[-8:]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--paths", nargs="+", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--feedback", action="store_true")
    p.add_argument("--ridge", type=float, default=0.008)
    p.add_argument("--keys", nargs="+")
    train(p.parse_args())
