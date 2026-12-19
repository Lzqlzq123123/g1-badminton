"""Predict shot and recovery outcomes before committing to a running route.

Inputs are available at decision time. Observed contact, fall, landing and
dual-foot propulsion are supervision only. The chosen motion must still
execute and hit the physical shuttle. A high score cannot produce a return.
"""

from __future__ import annotations

import argparse
import json
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .g1_cycle import Cycle

LABELS = ("contact", "return_stable", "bilateral_cycle", "fall", "deep_contact")


def describe(docs):
    return np.asarray(
        [
            np.r_[
                1.0 if d["hand"] == "left" else -1.0,
                d["lead"] * 0.01,
                d["follow"] * 0.01,
                np.subtract(d["point"][:2], d["home"]),
                d["point"][2],
                np.subtract(d["finish_home"], d["home"]),
                d["incoming"],
                d["outgoing"],
            ]
            for d in docs
        ]
    )


def features(goal, displacement, velocity, step):
    """Use positions relative to the candidate, never a simulator landing label."""
    gap = np.linalg.norm(displacement, axis=1)
    deviation = velocity - goal[:, 8:11]
    return np.column_stack(
        [
            goal,
            displacement,
            np.abs(displacement),
            gap,
            gap**2,
            velocity,
            deviation,
            np.linalg.norm(deviation, axis=1),
            step,
            np.linalg.norm(step, axis=1),
        ]
    )


def decide(metadata, p, ii, js, flights, centres, steps, frame, *, extended=True):
    """Encode just what the route selector knows before it takes a step.

    Translating a reference frame need not move the body. Separate its
    offset from the physical step. The latter consumes time and affects
    takeoff, and the former changes available court depth after a return.
    """
    dp = flights[:, :3] - centres
    v = flights[:, 3:]
    local = centres
    if frame is not None:
        dp = dp @ frame.R
        v = v @ frame.R
        local = (centres - frame.t) @ frame.R
    shifts = np.array([s.offset if s is not None else [0.0, 0.0] for s in steps])[js]
    base = features(metadata[ii], dp, v, shifts)
    if not extended:
        return base
    clocks = np.array([s.ticks if s is not None else 0 for s in steps])[js]
    offset = local[:, :2] - p.points[ii, :2] - shifts
    yaw = 0.0 if frame is None else frame.yaw
    return np.column_stack([base, centres[:, :2], np.full(len(ii), yaw), offset, 0.01 * clocks])


class Predict(nn.Module):
    def __init__(self, width, count, hidden):
        super().__init__()
        self.hidden = hidden
        self.width = width
        self.register_buffer("mean", torch.zeros(width))
        self.register_buffer("scale", torch.ones(width))
        self.bias = nn.Embedding(count + 1, len(LABELS), padding_idx=count)
        nn.init.zeros_(self.bias.weight)
        self.network = nn.Sequential(
            nn.Linear(width, hidden),
            nn.SiLU(),
            nn.Dropout(0.10),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Dropout(0.12),
            nn.Linear(hidden, len(LABELS)),
        )

    def forward(self, x, i):
        z = ((x - self.mean) / self.scale).clamp(-5.0, 5.0)
        return self.network(z) + self.bias(i)


def read(samples, docs):
    names = list(docs)
    metadata = describe(docs.values())
    index = {k: i for i, k in enumerate(names)}
    rows = []
    contexts = []
    for root in samples:
        for path in sorted(root.glob("outcomes_*.jsonl")):
            with path.open() as f:
                for line in f:
                    r = json.loads(line)
                    if not r.get("chosen") or r["chosen"] not in index:
                        continue
                    k = r["chosen"]
                    if "decision_x" in r:
                        contexts.append(r["decision_x"])
                    s = np.asarray(r.get("displacement", [0.0, 0.0]))
                    x = np.asarray(r["forecast"])
                    y = [float(r[j]) for j in LABELS[:-1]] + [float(r["self_penetration_m"] > 0.028)]
                    rows.append((index[k], x[:3] - docs[k]["point"] - np.r_[s, 0.0], x[3:], s, y, r["seed"]))
    if not rows:
        raise ValueError("No measured candidate outcomes")
    ids, dp, v, step, y, seed = map(np.stack, zip(*rows, strict=True))
    if contexts and len(contexts) != len(rows):
        raise ValueError("Do not mix planned and executed route features")
    x = np.asarray(contexts) if contexts else features(metadata[ids], dp, v, step)
    if not np.isfinite(x).all():
        raise ValueError("Invalid decision features")
    val = (seed * 421 + 347) % 7 == 0
    if val.sum() < 16 or (~val).sum() < 80:
        raise ValueError("Too few independent launch seeds")
    return (
        names,
        torch.Tensor(x),
        torch.as_tensor(ids, dtype=torch.long),
        torch.Tensor(y),
        torch.as_tensor(val),
    )


def fit(x, indices, outcomes, valid, count, args, seed):
    torch.manual_seed(seed)
    model = Predict(x.shape[1], count, args.hidden)
    train = torch.where(~valid)[0]
    model.mean.copy_(x[train].mean(0))
    model.scale.copy_(x[train].std(0).clamp_min(0.003))
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.004, weight_decay=0.018)
    loss = nn.BCEWithLogitsLoss()
    best = None
    for epoch in range(args.epochs + 1):
        model.eval()
        with torch.no_grad():
            v = model(x[valid], indices[valid])
            score = float(loss(v, outcomes[valid]))
            if best is None or score < best[0]:
                best = (score, epoch, deepcopy(model.state_dict()))
        if epoch == args.epochs:
            break
        model.train()
        for batch in train[torch.randperm(len(train))].split(256):
            i = indices[batch]
            # Simulate newly trained motor goals without a learned intercept.
            i = torch.where(torch.rand(len(i)) < 0.12, count, i)
            pred = model(x[batch], i)
            objective = loss(pred, outcomes[batch]) + 0.012 * model.bias(i).square().mean()
            optimizer.zero_grad(set_to_none=True)
            objective.backward()
            optimizer.step()
    return best


def train(args):
    torch.set_num_threads(1)
    _, docs = Cycle.load(args.model)
    names, x, ids, y, valid = read(args.samples, docs)
    args.out.mkdir(exist_ok=False, parents=True)
    record = dict(config=vars(args), rows=len(x), validation=int(valid.sum()), validation_scores=[])
    weights = []
    for j in range(args.ensemble):
        score, epoch, state = fit(x, ids, y, valid, len(names), args, args.seed + j)
        record["validation_scores"].append(dict(loss=score, epoch=epoch))
        weights.append(state)
        print(
            "outcomes",
            len(x),
            int(valid.sum()),
            "model",
            j,
            "epoch",
            epoch,
            "loss",
            round(score, 4),
            flush=True,
        )
        tmp = args.out / "latest.tmp"
        torch.save(
            dict(
                version=1, width=x.shape[1], names=names, weights=weights, hidden=args.hidden, labels=LABELS
            ),
            tmp,
        )
        tmp.replace(args.out / "picker.pt")
        (args.out / "metrics.json").write_text(json.dumps(record, default=str, indent=2, allow_nan=False))


def rank_cost(pred, cost, gain, risk=0.82, floor=None, *, jump=0.65):
    """Reject predicted risky attempts before the first step.

    The evaluator counts an unplayed shuttle as a miss. The separate
    safety margin does not depend on names, actual or target landing,
    shot labels, or final contact. All five columns are model predictions.
    """
    if not np.isfinite(risk) or risk < 0 or (floor is not None and not -1.0 <= floor <= 1.0):
        raise ValueError("Invalid route risk or minimum predicted margin")
    if not 0.0 <= jump <= 8.0:
        raise ValueError("Expected nonnegative jump priority up to 8")
    value = pred @ np.array([0.12, 1.0, jump, -risk, -0.23])
    score = cost - gain * value
    if floor is not None:
        score[pred[:, 1] - 0.72 * pred[:, 3] < floor] = np.inf
    return score


class Picker:
    def __init__(self, path, p, gain, risk=0.82, floor=None, jump=0.65):
        cfg = torch.load(path, map_location="cpu", weights_only=True)
        if cfg["version"] != 1 or tuple(cfg["labels"]) != LABELS or not np.isfinite(gain) or gain < 0.0:
            raise ValueError("Invalid outcome model")
        names = cfg["names"]
        ids = {k: i for i, k in enumerate(names)}
        self.index = np.array([ids.get(k, len(ids)) for k in p.names], dtype=np.int64)
        self.docs = describe(p.docs)
        self.gain = gain
        self.risk, self.floor = risk, floor
        self.preference = None
        self.minimum_height = 0.0
        self.route = None
        self.route_gain = 1.0
        self.jump = jump
        self.models = []
        for state in cfg["weights"]:
            net = Predict(cfg["width"], len(ids), cfg["hidden"])
            net.load_state_dict(state)
            self.models.append(net.eval())

    def load_route(self, path, gain=1.0):
        from .g1_cycle_options import RouteActor

        table = torch.load(path, map_location="cpu", weights_only=True).get("route")
        if not table or table["version"] != 1 or self.models[0].width != 38:
            raise ValueError("Expected a jointly trained step and swing policy")
        if not 0.0 <= gain <= 4.0:
            raise ValueError("Invalid route residual gain")
        self.route = RouteActor().eval()
        self.route.load_state_dict(table["model"])
        self.route_gain = gain * table["temperature"]

    @torch.inference_mode()
    def __call__(self, p, ii, js, gap, flights, centres, steps, cost, frame):
        x = decide(self.docs, p, ii, js, flights, centres, steps, frame, extended=self.models[0].width == 38)
        x = torch.as_tensor(x, dtype=torch.float32)
        ids = torch.as_tensor(self.index[ii])
        members = torch.stack([net(x, ids).sigmoid() for net in self.models])
        pred = members.mean(0).numpy()
        if self.preference is not None:
            from .g1_cycle_rank import eligible

            if eligible(flights, self.minimum_height):
                pred, limit = self.preference.apply(pred, x, ii)
                cost = cost + self.gain * limit
        scores = rank_cost(pred, cost, self.gain, self.risk, self.floor, jump=self.jump)
        if self.route is not None:
            from .g1_cycle_options import encode

            inputs = encode(x, members, self.models[0].mean, self.models[0].scale)
            delta, _ = self.route(inputs)
            scores -= self.route_gain * delta.numpy()
        return scores


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--samples", nargs="+", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--hidden", type=int, default=80)
    parser.add_argument("--epochs", type=int, default=128)
    parser.add_argument("--ensemble", type=int, default=4)
    parser.add_argument("--seed", type=int, default=6617463)
    train(parser.parse_args())
