"""Predict whether a low-delay run can become a clean forward jump smash.

The dynamics and outcome labels are used only while fitting. At selection
time the ensemble reads the same 38 causal inputs as the motion picker and
a frozen catalogue of distances, support, speeds and nominal foot clearance.
"""
from __future__ import annotations

import argparse
import copy
import gzip
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .g1_cycle_rank import RankNet, geometry
from .g1_cycle_stride import inputs as stride_inputs

VERSION = "g1_forward_1"
LABELS = ("contact", "legal", "fall", "within", "progress", "bilateral", "forward", "clean")


def label(row):
    side = 1. if row["chosen"].endswith("_left") else -1.
    if not row["chosen"].endswith(("_left", "_right")):
        raise ValueError("Unknown striking arm")
    start, takeoff = row["initial_xy"], row["takeoff_xy"]
    ahead = takeoff is not None and (takeoff[0] - start[0]) * side >= .45
    within = (row["max_joint_excess_rad"] <= .10 and row["self_penetration_m"] <= .02
              and row["max_sole_penetration_m"] <= .04)
    jump = row["bilateral_cycle"]
    if jump and not (row["contact"] and row["return_stable"] and not row["fall"]):
        raise ValueError("Inconsistent jump label")
    return np.asarray([row["contact"], row["return_stable"], row["fall"], within,
                       ahead, jump, ahead and jump, ahead and jump and within], dtype=np.float32)


def read(folders, limit=0):
    """A branch may fail or miss. Filter only by the requested attacking shot."""
    data, seen = [], set()
    for folder in folders:
        files = sorted(folder.glob("outcomes_*.jsonl.gz"))
        if not files or (limit and len(files) < limit):
            raise ValueError("Not enough completed chunks")
        for f in files[:limit or None]:
            with gzip.open(f, "rt") as stream:
                for r in map(json.loads, stream):
                    x = np.asarray(r["decision_x"], np.float32)
                    if x.shape != (38,) or not np.isfinite(x).all():
                        raise ValueError("Expected 38 pre-action measurements")
                    if abs(x[11]) <= 32. or x[13] >= 0.:
                        continue
                    key = (r["seed"], r["rank"])
                    if key in seen:
                        raise ValueError("Repeated candidate")
                    seen.add(key)
                    data.append((r["seed"], r["chosen"], x, label(r)))
    if not data:
        raise ValueError("No attack examples")
    return tuple(map(np.stack, zip(*data, strict=True)))


def inputs(x, ids, table):
    """Rotate takeoff advance into the net direction, allowing a preceding step."""
    stride = stride_inputs(x, ids, table)
    delta = stride[:, 9:11] + x[:, 29:31]
    advance = x[:, 0] * (x[:, 34].cos() * delta[:, 0] - x[:, 34].sin() * delta[:, 1])
    gate = ((advance - .45) / .08).sigmoid()
    pressure = stride[:, -14:]
    # A missing contact probe means unknown. Its first indicator is zero.
    extra = torch.stack([advance, gate, gate * stride[:, 7], gate * pressure[:, 3]], 1)
    return torch.cat([geometry(x), stride, extra], 1)


def split(seeds):
    h = ((np.asarray(seeds, np.int64) * 421 + 347) % 19)
    return (h >= 6, (h >= 3) & (h < 6), h < 3)


def loss(z, y):
    if z.shape != y.shape or z.ndim != 2 or z.shape[-1] != len(LABELS):
        raise ValueError("Malformed attack forecasts")
    weights = z.new_tensor([.55, 1., .80, .95, .40, 1.1, 1.4, 1.7])
    # Use proper log scores with separate head weights so the rare joint
    # outcome is still fitted on its natural prevalence, including misses.
    return (F.binary_cross_entropy_with_logits(z, y, reduction="none") * weights).mean()


def evaluate(y, prob):
    if not len(y) or y.shape != prob.shape:
        raise ValueError("Missing calibration set")
    brier = (prob - y).square().mean(0)
    result = dict(count=len(y), positives=y.sum(0).int().tolist(),
                  probabilities=prob.mean(0).tolist(), brier=brier.tolist(), top={})
    order = prob[:, -1].argsort(descending=True)
    for fraction in (.05, .15, .30):
        idx = order[:max(1, round(fraction * len(order)))]
        result["top"][str(fraction)] = dict(count=len(idx), actual=y[idx].mean(0).tolist(),
                                           expected=prob[idx].mean(0).tolist())
    return result


def decisions(p, selected):
    """Rebuild the picker input before reserving a movement, including step clocks."""
    from .g1_cycle_picker import decide
    from .g1_cycle_route import offsets

    ii = np.array([s[2] for s in selected])
    flight = np.stack([s[3] for s in selected])
    steps = [s[4] for s in selected]
    centres = p.points[ii].copy()
    centres[:, :2] += offsets(p)[ii]
    centres[:, :2] += np.asarray([s.offset if s else [0., 0.] for s in steps])
    if p.frame is not None:
        centres = p.frame.global_position(centres)
    x = decide(p.router.docs, p, ii, np.arange(len(ii)), flight, centres, steps, p.frame)
    gaps = np.asarray([s[0] for s in selected])
    if not np.allclose(gaps, x[:, 20], rtol=1.e-6, atol=1.e-6):
        raise ValueError("Motion origin changed before attack prediction")
    return torch.as_tensor(x, dtype=torch.float32), ii


def advantage(pred):
    """Charge for falling and control limits even on a winning shot."""
    if (pred.ndim != 3 or pred.shape[2] != len(LABELS)
            or not np.isfinite(pred).all() or not ((pred >= 0.) & (pred <= 1.)).all()):
        raise ValueError("Malformed launch probabilities")
    value = pred @ np.array([.0, .12, -.50, .12, 0., 0., .42, .85])
    safe = value.mean(0) - .38 * value.std(0) - .12
    return np.clip(safe, 0., .90)


class Policy:
    """A bounded change to the actor's prior. Never force an action."""

    def __init__(self, path, names):
        data = torch.load(path, map_location="cpu", weights_only=True)
        if (data["version"] != VERSION or tuple(data["labels"]) != LABELS or not data["states"]
                or "pressure" not in data["stride"]):
            raise ValueError("Expected a measured forward attack model")
        ids = {key: i for i, key in enumerate(data["names"])}
        self.index = torch.tensor([ids.get(key, len(ids)) for key in names])
        self.table = data["stride"]
        self.nets = []
        for state in data["states"]:
            net = RankNet(len(ids), data["width"], data["hidden"])
            net.load_state_dict(state)
            self.nets.append(net.eval())

    @torch.inference_mode()
    def score(self, p, selected, x):
        from .g1_cycle_attack import eligible
        from .g1_cycle_duel import DIRECTIONS

        keep = eligible(x)
        group = np.arange(len(x)) // len(DIRECTIONS)
        if len(x) != len(selected) * len(DIRECTIONS):
            raise ValueError("Inconsistent action groups")
        value = np.zeros(len(selected), dtype=np.float32)
        estimates = np.zeros((len(selected), len(LABELS)), dtype=np.float32)
        active = np.unique(group[keep])
        if len(active):
            raw, ii = decisions(p, [selected[i] for i in active])
            ids = self.index[ii]
            z = inputs(raw, ids, self.table)
            pred = torch.stack([net(z, ids).sigmoid() for net in self.nets]).numpy()
            natural = (raw[:, 11].abs() > 32.) & (raw[:, 13] < 0.)
            value[active] = advantage(pred) * natural.numpy()
            estimates[active] = pred.mean(0)
        return value[group] * keep, estimates


def configure(players, args):
    gain = getattr(args, "forward_gain", 0.)
    if not 0. <= gain <= 32. or (gain and (
        not getattr(args, "forward_policy", None) or not getattr(args, "attack_offers", False)
        or not args.relative_starts or args.play != "duel" or not getattr(args, "picker", None)
    )):
        raise ValueError("Expected a measured relative-start duel with attack proposals")
    for p in players:
        p.forward_model = Policy(args.forward_policy, p.names) if gain else None
        p.forward_gain = gain


def train(args):
    torch.set_num_threads(1)
    if min(args.members, args.epochs, args.batch) < 1 or args.chunks < 0:
        raise ValueError("Invalid fitting parameters")
    seeds, names, raw, targets = read(args.source, args.chunks)
    catalogue = torch.load(args.catalogue, weights_only=True, map_location="cpu")
    table = catalogue["stride"]
    if "pressure" not in table:
        raise ValueError("Include measured no-ball probes")
    vocab = list(catalogue["names"])
    lookup = {n: i for i, n in enumerate(vocab)}
    ids = torch.tensor([lookup.get(name, len(vocab)) for name in names])
    a = torch.from_numpy(raw)
    x = torch.cat([inputs(xx, ii, table) for xx, ii in zip(a.split(1024), ids.split(1024), strict=True)])
    y = torch.from_numpy(targets)
    fit, valid, test = [torch.from_numpy(np.flatnonzero(m)) for m in split(seeds)]
    if not torch.isfinite(x).all() or min(len(fit), len(valid), len(test)) < 16 or not y[fit, -1].any():
        raise ValueError("Need finite, nonempty disjoint attack groups")
    args.out.mkdir(parents=True, exist_ok=False)
    report = dict(config=vars(args), labels=LABELS, groups=[dict(
        count=len(idx), seeds=len(np.unique(seeds[idx.numpy()])), positives=y[idx].sum(0).int().tolist()
    ) for idx in (fit, valid, test)])
    print(report["groups"], flush=True)
    nets, history = [], []
    for m in range(args.members):
        torch.manual_seed(args.seed + m)
        net = RankNet(len(vocab), x.shape[1], args.hidden)
        net.mean.copy_(x[fit].mean(0))
        net.scale.copy_(x[fit].std(0).clamp_min(.001))
        opt = torch.optim.AdamW(net.parameters(), lr=.002, weight_decay=.013)
        best = float("inf")
        for epoch in range(1, args.epochs + 1):
            net.train()
            for i in fit[torch.randperm(len(fit))].split(args.batch):
                opt.zero_grad(set_to_none=True)
                z = loss(net(x[i], ids[i]), y[i])
                z.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 2.)
                opt.step()
            with torch.no_grad():
                value = float(loss(net.eval()(x[valid], ids[valid]), y[valid]))
            if not np.isfinite(value):
                raise ArithmeticError("Nonfinite validation score")
            if value < best:
                best, state, chosen = value, copy.deepcopy(net.state_dict()), epoch
            if epoch - chosen >= 9:
                break
        net.load_state_dict(state)
        history.append(dict(member=m, loss=best, epoch=chosen))
        nets.append(net.eval())
        print(history[-1], flush=True)
    report["history"] = history
    with torch.inference_mode():
        for key, idx in (("validation", valid), ("test", test)):
            prob = torch.stack([net(x[idx], ids[idx]).sigmoid() for net in nets]).mean(0)
            report[key] = evaluate(y[idx], prob)
    torch.save(dict(version=VERSION, labels=LABELS, states=[n.state_dict() for n in nets],
                    names=vocab, stride=table, width=x.shape[1], hidden=args.hidden), args.out/"forward.pt")
    (args.out/"metrics.json").write_text(json.dumps(report, default=str, indent=2, allow_nan=False))
    print(report["test"]["top"]["0.15"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", nargs="+", type=Path, required=True)
    parser.add_argument("--catalogue", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--chunks", type=int, default=0)
    parser.add_argument("--members", type=int, default=5)
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch", type=int, default=384)
    parser.add_argument("--seed", type=int, default=173139)
    train(parser.parse_args())
