"""Learn a small pre-impact correction from realized student returns.

Training labels are measured outgoing velocities, including misses of the
requested target. At inference we may change the motor request only. Neither
the opponent nor the rigid body collision solver sees a corrected ball.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .g1_cycle import Cycle
from .g1_cycle_frame import Stance


def observation(doc, forecast, request, rotation, translation):
    """Local position error, arrival and desired velocity at decision time."""
    position = ((forecast[:3] - translation) @ rotation) - doc["point"]
    arrival = forecast[3:] @ rotation - doc["incoming"]
    velocity = request @ rotation - doc["outgoing"]
    return np.r_[position, arrival, velocity]


def examples(paths, docs):
    home = {}
    for goal in docs.values():
        home.setdefault(int(goal["hand"] == "right"), goal["home"])
    samples = defaultdict(list)
    for path in paths:
        with path.open() as records:
            for line in records:
                row = json.loads(line)
                key = docs[row["key"]]
                homes = dict(home)
                homes[int(key["hand"] == "right")] = key["home"]
                for i, actual in enumerate(row["cycles"]):
                    if not actual.get("planned") or not actual.get("shot"):
                        continue
                    side, shot = actual["side"], actual["shot"]
                    decision = row["decisions"][i]
                    if (
                        decision["side"] != side
                        or decision["shot"] != shot
                        or "nominal_request" in decision
                        or "displacement" in decision
                    ):
                        raise ValueError("Use uncorrected, untranslated training visits")
                    if decision.get("aim") is None:
                        continue
                    if row.get("stances"):
                        z = row["stances"][side]
                        frame = Stance(homes[side], np.subtract(z["start"], homes[side]), z["yaw"])
                        rot, t = frame.R, frame.t
                    else:
                        rot, t = np.eye(3), np.zeros(3)
                    desired = np.array(decision["requested"])
                    x = observation(docs[shot], np.array(decision["predicted"]), desired, rot, t)
                    error = (np.array(row["velocities"][i]) - desired) @ rot
                    samples[shot].append((row["seed"], x, error))
    return samples


def network(width):
    return nn.Sequential(
        nn.Linear(9, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 3)
    )


def fit(data, width, iterations, minimum):
    seeds, x, y = zip(*data, strict=True)
    # Split before taking statistics. Repeated shots and both robots in
    # a point always belong to the same partition.
    train = torch.tensor([s % 7 != 0 for s in seeds])
    size = int(train.sum())
    if size < minimum or int((~train).sum()) < 6:
        return None
    x = torch.tensor(np.array(x), dtype=torch.float32)
    y = torch.tensor(np.array(y), dtype=torch.float32)
    if not torch.isfinite(x).all() or not torch.isfinite(y).all():
        raise ValueError("Non-finite training observations")
    mu = x[train].mean(0)
    scale = x[train].std(0).clamp(min=x.new_tensor([0.014] * 3 + [0.07] * 3 + [0.1] * 3))
    x = ((x - mu) / scale).clamp(-4.0, 4.0)
    norm = y[train].abs().median(0).values.clamp(0.09, 3.0)
    model = network(width)
    opt = torch.optim.AdamW(model.parameters(), lr=0.006, weight_decay=0.01)
    best = None
    for i in range(iterations):
        idx = torch.randint(size, (96,))
        features, label = x[train][idx], y[train][idx] / norm
        out = model(features + torch.randn_like(features) * 0.07)
        loss = nn.functional.smooth_l1_loss(out, label)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if i % 10 == 9:
            with torch.no_grad():
                z = y[~train]
                pred = model(x[~train]) * norm
                mae = (pred - z).abs().mean(0)
                cost = float((mae / norm).mean())
                if best is None or best["cost"] > cost:
                    ratio = mae / z.abs().mean(0).clamp_min(0.03)
                    factor = (1.5 - 1.5 * ratio + 0.28).clamp(0.0, 1.0)
                    best = dict(
                        cost=cost,
                        step=i + 1,
                        state=deepcopy(model.state_dict()),
                        mean=mu,
                        scale=scale,
                        norm=norm,
                        width=width,
                        factor=factor,
                        train=size,
                        valid=len(data) - size,
                        initial=z.abs().mean(0),
                        mae=mae,
                    )
    return best


def main(args):
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    _, docs = Cycle.load(args.model)
    result = {}
    for key, data in sorted(examples(args.samples, docs).items()):
        d = fit(data, args.width, args.iterations, args.minimum)
        if d:
            result[key] = d
            print(
                key,
                d["train"],
                d["valid"],
                d["step"],
                *[np.round(d[k].numpy(), 3) for k in ("initial", "mae", "factor")],
                flush=True,
            )
    if not result:
        raise ValueError("Insufficient points for calibration")
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "config.json").write_text(json.dumps(vars(args), default=str, indent=2))
    torch.save(dict(version=1, actors=result), args.out / "model.pt")


class Calibration:
    def __init__(self, path, gain, keys=None):
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        if ckpt["version"] != 1 or not 0.0 <= gain <= 2.0:
            raise ValueError("Invalid outbound calibration")
        self.gain = gain
        self.actors = {}
        for name, d in ckpt["actors"].items():
            if keys and name not in keys:
                continue
            model = network(d["width"])
            model.load_state_dict(d["state"])
            self.actors[name] = (d, model.eval())

    @torch.no_grad()
    def refine(self, p, i, forecast, request):
        name = p.names[i]
        if name not in self.actors:
            return request
        d, model = self.actors[name]
        r, t = (p.frame.R, p.frame.t) if p.frame else (np.eye(3), np.zeros(3))
        t = t + np.r_[p.translation, 0.0] @ r.T
        x = torch.as_tensor(observation(p.docs[i], forecast, request, r, t), dtype=torch.float32)
        x = (x - d["mean"]) / d["scale"]
        # Confidence decreases with distance outside the fitted domain.
        gain = self.gain * min(1.0, 4.0 / max(1.0, float(x.abs().max())))
        error = (model(x.clamp(-4.0, 4.0)) * d["norm"] * d["factor"]).numpy() @ r.T
        cap = 2.4 if np.linalg.norm(request) > 34.0 else 0.94
        return request - error * min(gain, cap / max(1.0e-8, np.linalg.norm(error)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--samples", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=362729)
    parser.add_argument("--minimum", type=int, default=64)
    parser.add_argument("--width", type=int, default=48)
    parser.add_argument("--iterations", type=int, default=500)
    main(parser.parse_args())
