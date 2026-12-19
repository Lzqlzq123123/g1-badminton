"""Learn which requests allow a real opponent to complete subsequent shots.

A small action-value model is trained on consecutive unmodified court
points, including the last failed attempt. At decision time it sees only
task descriptors, the current forecast and possible racket requests.
Training labels and simulated future flights never enter the live score.
"""

from __future__ import annotations

import argparse
import json
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from torch import nn

LABELS = ("current", "next", "third", "fifth", "bilateral", "unstable")


def describe(doc):
    """Use shared motion geometry to transfer between neighboring approaches."""
    side = 1 if doc["hand"] == "left" else -1
    dx, dy = np.subtract(doc["point"][:2], doc["home"])
    mirror = np.array([side, 1.0, 1.0])
    return np.r_[
        side,
        doc["lead"] * 0.01,
        doc["follow"] * 0.01,
        dx * side,
        dy,
        doc["point"][2],
        np.asarray(doc["incoming"]) * mirror,
        np.asarray(doc["outgoing"]) * mirror,
    ]


def features(actor, receivers, forecast, requests, durations, busy):
    """Only information known before the current player moves."""
    t = np.asarray(durations, dtype=float)
    a = np.broadcast_to(np.asarray(actor), (len(t), 12))
    mirror = np.array([a[0, 0], 1.0, 1.0])
    predicted = np.broadcast_to(np.asarray(forecast), (len(t), 6)) * np.tile(mirror, 2)
    requests = np.asarray(requests) * mirror
    change = requests - a[:, 9:12]
    available = t - receivers[:, 1] - busy
    return np.column_stack(
        [
            a,
            receivers,
            predicted,
            requests,
            change,
            np.abs(change),
            np.linalg.norm(change, axis=1),
            np.linalg.norm(requests, axis=1),
            t,
            available,
            t - a[:, 2],
            np.full(len(t), busy),
        ]
    )


def examples(row, meta):
    free = [0.0, 0.0]
    for i, event in enumerate(row["decisions"]):
        side = event["side"]
        shot = event.get("shot")
        if not shot:
            continue
        free[side] = float(event["free"])
        action = event.get("aim")
        if not action or shot not in meta or action.get("receiver") not in meta:
            continue
        requested = event.get("nominal_request", event["requested"])
        x = features(
            meta[shot],
            np.array([meta[action["receiver"]]]),
            event["predicted"],
            [requested],
            [action["flight"]],
            max(0.0, free[1 - side] - event["impact"]),
        )[0]
        count = row["nets"] - i
        jump = any(s.get("bilateral_cycle") for s in row.get("cycles", [])[i : i + 3])
        y = np.array(
            [count >= 1, count >= 2, count >= 3, count >= 5, jump, not row["stable"]], dtype=np.float32
        )
        yield row["seed"], x, y


def read(paths, docs, example_fn=examples, *, dataset=None, labels=LABELS):
    meta = {name: describe(d) for name, d in docs.items()}
    records = []
    points = 0
    for path in paths:
        with path.open() as source:
            for line in source:
                row = json.loads(line)
                records.extend(example_fn(row, meta))
                points += 1
    if not records:
        raise ValueError("No requested transitions")
    seeds, x, y = map(np.stack, zip(*records, strict=True))
    values = split_groups(seeds, x, y, points)
    if dataset is not None:
        with Path(dataset).open("xb") as file:
            np.savez_compressed(
                file,
                inputs=values[0].numpy(),
                targets=values[1].numpy(),
                seed=seeds,
                points=points,
                valid=values[2].numpy(),
                labels=np.asarray(labels),
            )
    return values


def load_dataset(path, labels):
    with np.load(path, allow_pickle=False) as src:
        if tuple(src["labels"]) != tuple(labels):
            raise ValueError("Different training labels")
        values = split_groups(src["seed"], src["inputs"], src["targets"], int(src["points"]))
        if not np.array_equal(src["valid"], values[2].numpy()):
            raise ValueError("Changed validation groups")
        return values


def split_groups(seeds, x, y, points):
    if (
        seeds.ndim != 1
        or seeds.dtype.kind not in "iu"
        or x.ndim != 2
        or len(x) != len(seeds)
        or y.shape != (len(seeds), len(LABELS))
        or not np.isfinite(x).all()
        or not np.isfinite(y).all()
        or not np.isin(y, [0.0, 1.0]).all()
    ):
        raise ValueError("Invalid training rows")
    # Keep the entire rally and repeated runs of a seed together.
    held = (seeds * 191 + 423) % 7 == 0
    if len(np.unique(seeds[held])) < 12 or (~held).sum() < 200:
        raise ValueError("Insufficient independent points")
    return (
        torch.tensor(x, dtype=torch.float32),
        torch.tensor(y),
        torch.tensor(held),
        dict(points=points, seeds=len(np.unique(seeds)), train=int((~held).sum()), held=int(held.sum())),
    )


class Value(nn.Module):
    def __init__(self, inputs, width):
        super().__init__()
        self.register_buffer("mean", torch.zeros(inputs))
        self.register_buffer("scale", torch.ones(inputs))
        self.net = nn.Sequential(
            nn.Linear(inputs, width),
            nn.SiLU(),
            nn.Dropout(0.12),
            nn.Linear(width, width),
            nn.SiLU(),
            nn.Dropout(0.10),
            nn.Linear(width, len(LABELS)),
        )

    def forward(self, x):
        return self.net(((x - self.mean) / self.scale).clamp(-4.0, 4.0))


def learn(x, y, held, width, epochs, seed):
    torch.manual_seed(seed)
    ids = torch.where(~held)[0]
    model = Value(x.shape[1], width)
    model.mean.copy_(x[ids].mean(0))
    model.scale.copy_(x[ids].std(0).clamp_min(0.045))
    opt = torch.optim.AdamW(model.parameters(), lr=0.0035, weight_decay=0.012)
    loss = nn.BCEWithLogitsLoss()
    best = None
    for epoch in range(epochs + 1):
        with torch.no_grad():
            metric = float(loss(model.eval()(x[held]), y[held]))
            if best is None or metric < best[0]:
                best = metric, epoch, deepcopy(model.state_dict())
        if epoch == epochs or epoch - best[1] >= 18:
            break
        model.train()
        for i in ids[torch.randperm(len(ids))].split(384):
            opt.zero_grad(set_to_none=True)
            err = loss(model(x[i]), y[i])
            err.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.5)
            opt.step()
    return best


def train(args, *, example_fn=examples, labels=LABELS):
    from .g1_cycle import Cycle

    torch.set_num_threads(1)
    if getattr(args, "dataset", None):
        if args.model or args.samples or getattr(args, "record", None):
            raise ValueError("Choose a dataset or raw rollouts")
        x, y, held, report = load_dataset(args.dataset, labels)
    else:
        if not args.model or not args.samples:
            raise ValueError("Provide --dataset or both --model and --samples")
        net, docs = Cycle.load(args.model)
        del net
        x, y, held, report = read(
            args.samples, docs, example_fn, dataset=getattr(args, "record", None), labels=labels
        )
    if y.shape[1] != len(labels) or len(labels) != len(LABELS):
        raise ValueError("Mismatched output labels")
    weights = []
    report["members"] = []
    report["prior_brier"] = (y[held] - y[~held].mean(0)).square().mean(0).tolist()
    pred = []
    for j in range(args.ensemble):
        error, epoch, w = learn(x, y, held, args.width, args.epochs, args.seed + j * 3781)
        weights.append(w)
        report["members"].append(dict(epoch=epoch, error=error))
        model = Value(x.shape[-1], args.width)
        model.load_state_dict(w)
        with torch.no_grad():
            pred.append(model.eval()(x[held]).sigmoid())
        print(j, epoch, round(error, 5), flush=True)
    report["brier"] = (torch.stack(pred).mean(0) - y[held]).square().mean(0).tolist()
    args.out.mkdir(exist_ok=False, parents=True)
    torch.save(
        dict(version=1, labels=labels, inputs=x.shape[1], width=args.width, weights=weights),
        args.out / "value.pt",
    )
    (args.out / "metrics.json").write_text(
        json.dumps(dict(config=vars(args), report=report), indent=2, allow_nan=False, default=str)
    )
    print(report, flush=True)


def utility(predicted):
    """Prefer a stable exchange, strong takeoffs and playable replies."""
    return predicted @ np.array([0.20, 0.50, 0.30, 0.22, 0.16, -0.42])


class Continuation:
    def __init__(self, path, docs, gain, *, labels=LABELS):
        cfg = torch.load(path, weights_only=True, map_location="cpu")
        if cfg["version"] != 1 or tuple(cfg["labels"]) != labels or not 0.0 <= gain <= 20.0:
            raise ValueError("Invalid placement model or strength")
        self.gain = gain
        self.meta = {k: describe(d) for k, d in docs.items()}
        self.models = []
        for state in cfg["weights"]:
            net = Value(cfg["inputs"], cfg["width"])
            net.load_state_dict(state)
            self.models.append(net.eval())

    @torch.inference_mode()
    def values(self, shot, names, forecast, requests, times, busy):
        x = features(
            self.meta[shot], np.stack([self.meta[name] for name in names]), forecast, requests, times, busy
        )
        data = torch.as_tensor(x, dtype=torch.float32)
        votes = utility(torch.stack([m(data).sigmoid() for m in self.models]).numpy())
        return votes.mean(0) - 0.33 * votes.std(0)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--samples", nargs="+", type=Path, required=True)
    p.add_argument("--epochs", type=int, default=96)
    p.add_argument("--ensemble", type=int, default=4)
    p.add_argument("--width", type=int, default=80)
    p.add_argument("--seed", type=int, default=41991)
    p.add_argument("--out", type=Path, required=True)
    train(p.parse_args())
