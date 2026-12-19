"""Distill contact-specific feedback changes into a compact phase network.

The calibrated policy is chosen before the episode. No friction, solver
parameter, future ball sample or privileged identity is read at runtime.
The base locomotion network and the swing and landing loops remain active.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .g1_cycle import Cycle, decode, features, intent, labels


def fit(x, y, width, seed, ridge):
    """Fit a multi-output ridge readout of the same 3-layer phase network."""
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        net = Cycle(width).double().eval()
    a, b = (torch.as_tensor(v, dtype=torch.float64) for v in (x, y))
    net.fit_scale(a, b)
    net.project(a, b, ridge)
    # Verify exactly the compact float parameters used during deployment.
    net = net.float().double()
    with torch.inference_mode():
        error = (net(a) - b).abs()
    if not torch.isfinite(error).all():
        raise ArithmeticError("Nonfinite contact policy")
    return net, dict(
        rows=len(x),
        parameters=sum(p.numel() for p in net.parameters()),
        position=float(error[:, :3].max()),
        joint=float(error[:, 7:36].max()),
        action=float(error[:, 71:100].max()),
        gain_rms=float(error[:, 100:].square().mean().sqrt()),
    )


def adapt(net, base, doc, strength=1.0):
    """Synthesize corrected references, never writing to a live physics object."""
    if not 0 <= strength <= 1:
        raise ValueError("Unsupported ground adaptation strength")
    nominal = labels(base, doc)
    x = features(doc, np.arange(len(nominal)))
    with torch.inference_mode():
        correction = net(torch.as_tensor(x, dtype=torch.float64)).numpy()
    if not np.isfinite(correction).all():
        raise ValueError("Nonfinite correction")
    return dict(base, **decode(nominal + strength * correction, doc))


def load_policy(checkpoint):
    data = torch.load(checkpoint, weights_only=True, map_location="cpu")
    if data["version"] != "g1_ground_v1":
        raise ValueError("Unsupported ground model")
    with torch.device("meta"):
        net = Cycle(data["width"])
    net.load_state_dict(data["model"], assign=True)
    net = net.eval().double()
    return net, data["goals"], data.get("calibration")


def install(players, checkpoint, strength=1.0):
    net, goals, _ = load_policy(checkpoint)
    changed = []
    for p in players:
        for i, key in enumerate(p.names):
            if key not in goals:
                continue
            doc = p.docs[i]
            if intent(doc) != goals[key]:
                raise ValueError("Changed ground motion " + key)
            revised = adapt(net, p.book[i], doc, strength)
            changed.append((p.book, i, revised))
    if not changed:
        raise ValueError("No motions matching the contact model")
    for book, i, revised in changed:
        if isinstance(book, list):
            book[i] = revised
        else:
            book.cache[i] = revised


def training_rows(path, sources, feedback=None, mix=1.0, base_controls=False):
    model, docs = Cycle.load(path)
    if feedback is not None and len(feedback) != len(sources):
        raise ValueError("One feedback fit per teacher motion is required")
    if not 0 <= mix <= 1.0:
        raise ValueError("Use feedback blend in [0,1]")
    xs, ys, goals = [], [], {}
    domain = None
    for i, folder in enumerate(sources):
        cfg = json.loads((folder / "metrics.json").read_text())
        key = cfg["key"]
        if key in goals:
            raise ValueError("Duplicate teacher " + key)
        if domain is None:
            domain = cfg["tau"], cfg["mu"]
        if (cfg["tau"], cfg["mu"]) != domain:
            raise ValueError("One calibration per network")
        doc = docs[key]
        goals[key] = intent(doc)
        orig = model.generate(doc)
        with np.load(folder / "teacher.npz", allow_pickle=False) as z:
            adapted = dict(z)
        if feedback is not None:
            ref = feedback[i]
            info = json.loads((ref / "metrics.json").read_text())
            if (info["tau"], info["mu"], info["key"]) != (*domain, key):
                raise ValueError("Wrong feedback calibration or motion")
            with np.load(ref / "feedback.npz", allow_pickle=False) as z:
                adapted["K"] = z["K"].astype(float)
        if adapted["K"].shape != orig["K"].shape:
            raise ValueError("Incomplete feedback teacher")
        if base_controls:
            adapted["K"] = orig["K"]
        else:
            adapted["K"] = mix * adapted["K"] + (1.0 - mix) * orig["K"]
        for name in ("standing", "rest_gain"):
            adapted[name] = orig[name]
        y = labels(adapted, doc) - labels(orig, doc)
        xs.append(features(doc, np.arange(len(y))))
        ys.append(y)
    return np.vstack(xs), np.vstack(ys), goals, domain


def train(args):
    torch.set_num_threads(1)
    x, y, goals, domain = training_rows(
        args.model, args.teachers, args.feedback, args.mix, args.base_controls
    )
    net, report = fit(x, y, args.width, args.seed, args.ridge)
    args.out.mkdir(parents=True, exist_ok=False)
    torch.save(
        dict(
            version="g1_ground_v1",
            model=net.float().state_dict(),
            goals=goals,
            width=args.width,
            calibration=domain,
        ),
        args.out / "actor.pt",
    )
    (args.out / "metrics.json").write_text(
        json.dumps(
            dict(report, config=vars(args), calibration=domain, motions=list(goals)),
            indent=2,
            default=str,
            allow_nan=False,
        )
    )
    print(report, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--teachers", type=Path, nargs="+", required=True)
    p.add_argument("--feedback", type=Path, nargs="+")
    p.add_argument("--mix", type=float, default=1.0)
    p.add_argument("--base-controls", action="store_true")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--width", type=int, default=300)
    p.add_argument("--seed", type=int, default=1307162)
    p.add_argument("--ridge", type=float, default=2e-9)
    train(p.parse_args())
