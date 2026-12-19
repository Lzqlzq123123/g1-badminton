"""Residual servo targets for a material inferred at launch.

Goal-specific kernel heads are fitted to an offline contact teacher. Their
centres come from the original phase student. A head changes only the 29
actuator targets. Position, velocity and the live feedback gain are untouched.
There is no access to the material of the evaluation plant at inference.
"""

from __future__ import annotations

from hashlib import sha256

import numpy as np


def signature(b):
    """Detect an incompatible student without embedding the original model."""
    h = sha256()
    for k in ("q", "v", "ctrl", "K"):
        # The same CPU forward call can use a different reduction order.
        h.update(np.asarray(b[k].shape, dtype="<i8").tobytes())
        h.update(np.rint(np.asarray(b[k]) * 1000).astype("<i8").tobytes())
    return h.hexdigest()


def gram(b):
    # The physical phase and local pose distinguish home / launch / landing
    # even between otherwise similar long resting postures.
    n = len(b["ctrl"])
    if b["q"].shape != (n + 1, 36) or b["v"].shape != (n + 1, 35) or b["ctrl"].shape != (n, 29) or n < 1:
        raise ValueError("Unexpected student dimensions")
    x = np.column_stack((np.arange(n) / 1.35, b["q"][:-1, 2:] * 1.5, b["v"][:-1] * 0.06))
    # Form squared distances from differences in phase separately to avoid
    # cancellation on long horizons.
    phase = x[:, 0]
    r = x[:, 1:] - x[0, 1:]
    lengths = (r * r).sum(1)
    d = (phase[:, None] - phase) ** 2 + lengths[:, None] + lengths - 2.0 * (r @ r.T)
    return np.exp(-0.5 * np.maximum(0.0, d))


def fit(b, correction, ridge=1.0e-6):
    correction = np.asarray(correction, dtype=np.float64)
    if correction.shape != b["ctrl"].shape or not np.isfinite(correction).all() or not 0 < ridge < 1:
        raise ValueError("Invalid calibration target")
    g = gram(b)
    g.flat[:: len(g) + 1] += ridge
    return np.linalg.solve(g, correction).astype(np.float32)


def adapt(b, weights, strength=1.0):
    if weights.shape != b["ctrl"].shape or not np.isfinite(weights).all() or not 0 <= strength <= 1:
        raise ValueError("Invalid material head")
    if not strength:
        return b
    command = b["ctrl"] + strength * (gram(b) @ weights)
    if not np.isfinite(command).all():
        raise ValueError("Non-finite residual targets")
    return dict(b, ctrl=command)


def transfer(model, b, X, U):
    """Pull a nonlinear teacher back to the fixed, measured feedback law."""
    ref = np.column_stack((b["q"], b["v"]))
    displacement = model.diff(ref[:-1], X[:-1])
    extra = np.einsum("nij,nj->ni", b["K"], displacement)
    return U - b["ctrl"] - np.clip(extra, -0.6 * model.span, 0.6 * model.span)


def confidence(result, trials):
    """Empirical movement quality with small-sample shrinkage."""
    n = result["success"]
    stand = result["stand"]
    drift = result["drift"]
    joint = result["joint"]
    if not (
        1 <= trials <= 32
        and 0 <= n <= trials
        and 0 <= stand <= trials
        and np.isfinite([drift, joint]).all()
        and drift >= 0
        and joint >= 0
    ):
        raise ValueError("Bad foot-contact trial results")
    quality = (0.64 * stand + 0.36 * n + 0.25) / (trials + 0.5)
    return float(quality * (0.72 + 0.16 / (1.0 + (drift / 0.14) ** 2) + 0.12 / (1.0 + (joint / 0.13) ** 2)))


def route_margin(p, ii, js, steps):
    """Rank steps and strokes using prior calibration on the inferred floor."""
    coefficient = getattr(p, "tread_risk", 0.0)
    if not coefficient:
        return 0.0
    table = p.tread_reliability.get(p.book.selected)
    if not table:
        return 0.0
    approach = np.asarray([1.0 if s is None else table.get(s.name, 0.66) for s in steps])
    release = np.asarray([table.get(n, 0.66) for n in p.names])
    return coefficient * (1.0 - approach[js] * release[ii])


def install(players, paths, strength=1.0, *, risk=0.0):
    """Bind optional affine readouts to the existing inferred contact index."""
    import torch

    from .g1_cycle_material import material_pair

    if not players or not all(hasattr(p, "surface_observer") for p in players):
        raise ValueError("Material readouts require the proprioceptive contact bank")
    slots = {p.hand: p for p in players}
    if len(slots) != len(players):
        raise ValueError("Expected one motor per handedness")
    pending = []
    used = set()
    if not 0.0 <= risk <= 4.0:
        raise ValueError("Invalid calibration cost")
    reliability = {p.hand: {} for p in players}
    for path in paths:
        data = torch.load(path, map_location="cpu", weights_only=True)
        if data.get("version") != "g1_tread_v1" or not data.get("heads"):
            raise ValueError("Invalid material readout")
        profile = material_pair(data["calibration"])
        if risk:
            scores = data.get("reliability", {})
            if not scores or any(not 0.0 <= c <= 1.0 for c in scores.values()):
                raise ValueError("Need valid calibration scores for risk-aware selection")
            for p in players:
                slot = p.surface_observer.profiles.index(profile)
                table = reliability[p.hand].setdefault(slot, {})
                if table.keys() & scores.keys():
                    raise ValueError("Duplicate calibration score")
                table.update(scores)
        for key, head in data["heads"].items():
            p = slots[head["hand"]]
            layers = p.surface_observer.profiles
            if profile not in layers[1:] or (key, profile) in used:
                raise ValueError("Missing or duplicate material profile for " + key)
            used.add((key, profile))
            index = layers.index(profile)
            if head["step"]:
                entry = next((s for s in p.steps if s.name == key), None)
                if entry is None:
                    raise ValueError("Missing approach " + key)
                base = entry.commands
                dest = (index, key)
            else:
                dest = p.names.index(key)
                if dest in p.book.layers[index]:
                    raise ValueError("A trained feedback layer already covers " + key)
                base = p.book.nominal[dest]
            if signature(base) != head["signature"]:
                raise ValueError("Incompatible frozen student " + key)
            residual = adapt(base, head["weights"].numpy(), strength)
            pending.append((p, index, dest, residual))
    for p in players:
        p.tread_steps = {}
        p.tread_reliability = reliability[p.hand]
        p.tread_risk = risk
    for p, index, dest, b in pending:
        if isinstance(dest, tuple):
            p.tread_steps[dest] = b
        else:
            p.book.layers[index][dest] = b


def approach(p, step):
    """Leave the approach identity, translation and time to contact intact."""
    if not getattr(p, "tread_steps", None):
        return step.commands
    return p.tread_steps.get((p.book.selected, step.name), step.commands)
