"""Counterfactual choice of a fast attack over a controllable return.

Each training row compares two simulated continuations from the same prefix.
The inputs stop before a decision. Even an attempted strike without physical
contact contributes a label. Held-out games are grouped by the original seed.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .g1_cycle_attack import eligible
from .g1_cycle_duel import WIDTH
from .g1_cycle_rerank import LABELS as BASE

LABELS = (*BASE, "forward", "valid", "clean", "contact")
VERSION = "g1_attack_pairs_v1"
SUPPORT = 58


def read(folders, limit=0):
    data = []
    for folder in folders:
        files = sorted(folder.glob("pair_*.npz"))
        if not files or (limit and len(files) < limit):
            raise ValueError("No complete attack pairs")
        for path in files[:limit or None]:
            with np.load(path, allow_pickle=False) as p:
                x, y = p["x"], np.concatenate((p["y"], p["movement"]), -1)
                seed, gap, shot = p["seed"], p["gap"], p["shot"]
                n = len(seed)
                option = x[..., SUPPORT:-2]
                if (x.shape != (n, 2, SUPPORT + WIDTH + 2) or y.shape != (n, 2, len(LABELS))
                        or gap.shape != (n,) or shot.shape != (n, 2)
                        or not np.isfinite(x).all() or not np.isfinite(gap).all() or (gap < 0.).any()
                        or not ((y == -1.) | ((y >= 0.) & (y <= 1.))).all()
                        or not np.array_equal(option, p["option"])):
                    raise ValueError("Invalid paired inputs or labels")
                active = eligible(option.reshape(-1, WIDTH)).reshape(n, 2)
                if (active.sum(-1) != 1).any():
                    raise ValueError("A pair must have a fast attack and an alternative")
                data.append(dict(x=x, y=y, seed=seed, shot=shot, gap=gap, active=active))
    if not data:
        raise ValueError("Missing attack folders")
    out = {k: np.concatenate([d[k] for d in data]) for k in data[0]}
    if len(np.unique(out["seed"])) != len(out["seed"]):
        raise ValueError("Repeated decision seed")
    return out


def features(x, names, table):
    """Stance, route, estimated flight, motor option and pre-decision logit.

    The two displacement columns from readiness.inputs use court depth
    normalized by striking side. Local nominal displacements in the motor
    catalogue are measured with that motion's *own* facing direction.
    """
    x, names = np.asarray(x), np.asarray(names)
    if x.shape != (*names.shape, SUPPORT + WIDTH + 2) or not np.isfinite(x).all():
        raise ValueError("Expected finite pre-action measurements")
    v = x.reshape(-1, x.shape[-1])
    offer = v[:, SUPPORT:-2]
    flag = eligible(offer)
    body = np.asarray([table.get(k, (0., 0., 0.)) for k in names.ravel()], "f")
    sign = offer[:, 0]
    steps = v[:, 41:43]
    advance = sign * body[:, 0] + steps[:, 0]
    width = body[:, 1] + steps[:, 1]
    prior = np.column_stack((
        flag, body[:, 2], steps[:, 0], steps[:, 1], np.abs(v[:, 50:53]),
        np.linalg.norm(v[:, 50:53], axis=1), np.abs(offer[:, 6]),
        np.abs(offer[:, 23]), np.abs(offer[:, 13]), offer[:, 25] - .77,
        advance, width, np.hypot(advance, width), np.clip((advance - .45) / .10, -3., 3.)
    ))
    out = np.column_stack((v, prior)).astype("f")
    if not np.isfinite(out).all():
        raise ValueError("Invalid nominal movement")
    return out.reshape(*names.shape, out.shape[-1])


def loss(z, y):
    """Both heads of the pair share weights. Never turn unknowns into misses."""
    if z.shape != y.shape or z.ndim != 3 or z.shape[1:] != (2, len(LABELS)):
        raise ValueError("Expected one forecast per alternative")
    valid = y >= 0.
    w = z.new_tensor([1., .86, 1.5, .8, .6, .65, .6, 1.1, .55, .9, .7, 1., 1., 1.6, .7])
    marginal = F.binary_cross_entropy_with_logits(z, y.clamp_min(0), reduction="none")
    delta = y[:, 0] - y[:, 1]
    vote = F.binary_cross_entropy_with_logits(z[:, 0] - z[:, 1], (delta > 0.).float(), reduction="none")
    vote_w = valid.all(1) * delta.abs() * w
    return ((marginal * valid * w).sum() / (valid * w).sum().clamp_min(1.)
            + .36 * (vote * vote_w).sum() / vote_w.sum().clamp_min(1.))


def advantage(p):
    """Predict each choice's value under an explicit preference for clean motion."""
    if (p.ndim < 3 or not len(p) or p.shape[-1] != len(LABELS)
            or not torch.isfinite(p).all() or not ((p >= 0.) & (p <= 1.)).all()):
        raise ValueError("Invalid decision probabilities")
    gain = p @ p.new_tensor([-1.2, -.6, 1.1, .15, .05, .08, .16, 1.05, .08, .26, .14,
                             .08, .45, 2.55, .10])
    return gain.mean(0) - .5 * gain.std(0, unbiased=False)


def make(width):
    return nn.Sequential(nn.Linear(width, 80), nn.SiLU(), nn.Dropout(.12),
                         nn.Linear(80, 48), nn.SiLU(), nn.Linear(48, len(LABELS)))


def evaluate(p, y, active, gap):
    brier = ((p.mean(0) - y).square() * (y >= 0.)).sum((0, 1)) / (y >= 0.).sum((0, 1)).clamp_min(1)
    idx = torch.arange(len(y))
    scores = advantage(p)
    attack = active.long().argmax(1)
    report = dict(count=len(y), brier=brier.tolist(), choices={})
    for name, chosen in (("actor", torch.zeros(len(y), dtype=torch.long)),
                         ("constant_attack", attack), ("constant_control", 1 - attack),
                         ("predicted", scores.argmax(1))):
        value = y[idx, chosen]
        report["choices"][name] = dict(attack_count=int((chosen == attack).sum()),
                                        positives=value.clamp_min(0.).sum(0).tolist(),
                                        samples=(value >= 0.).sum(0).tolist())
    z = p.mean(0)[idx, attack]
    order = torch.argsort(z[:, -2], descending=True)[:max(1, round(.15 * len(z)))]
    report["top"] = dict(count=len(order), positives=y[idx, attack][order].clamp_min(0.).sum(0).tolist(),
                         gap=float(gap[order].median()), probabilities=z[order].mean(0).tolist())
    return report


def shortlist(options, logits):
    """Actor choice and best opposing class under the same actor."""
    active = eligible(options)
    if not len(active) or logits.shape != active.shape or not np.isfinite(logits).all():
        raise ValueError("Invalid paired ranking request")
    first = int(logits.argmax())
    choices = np.flatnonzero(active != active[first])
    if len(choices):
        return [first, int(choices[logits[choices].argmax()])]
    return [first]


class PairChoice:
    """Compare one executable attack to one regular stroke with shared weights."""

    def __init__(self, path, threshold=0.):
        data = torch.load(path, map_location="cpu", weights_only=True)
        if (data["version"] != VERSION or tuple(data["labels"]) != LABELS
                or not data["states"] or not 0. <= threshold <= 5.):
            raise ValueError("Incompatible paired attack policy")
        self.threshold = threshold
        self.table = data["table"]
        self.mean, self.scale = data["mean"], data["scale"]
        if (self.mean.shape != (SUPPORT + WIDTH + 2 + 16,) or self.scale.shape != self.mean.shape
                or not self.mean.isfinite().all() or not self.scale.isfinite().all()
                or not (self.scale > 0.).all()):
            raise ValueError("Invalid attack normalizer")
        self.models = []
        for state in data["states"]:
            net = make(len(self.mean))
            net.load_state_dict(state)
            self.models.append(net.eval())

    @torch.inference_mode()
    def choose(self, support, logits, prior, names):
        from .g1_cycle_contrast import observations

        if (support.shape != (len(logits), SUPPORT + WIDTH) or prior.shape != logits.shape
                or len(names) != len(logits) or not np.isfinite(support).all()
                or not np.isfinite(prior).all()):
            raise ValueError("Inconsistent paired offers")
        ids = shortlist(support[:, SUPPORT:], logits)
        if len(ids) == 1:
            return ids[0], dict(offense_pair=False)
        # Normalize against all options, as in the counterfactual collector.
        raw = observations(support, logits, prior)[ids]
        z = torch.from_numpy(features(raw, np.asarray(names)[ids], self.table))
        z = ((z - self.mean) / self.scale).clamp(-4., 4.)
        scores = advantage(torch.stack([net(z).sigmoid() for net in self.models]))
        delta = float(scores[1] - scores[0])
        switch = delta > self.threshold
        return ids[int(switch)], dict(offense_pair=True, offense_switch=switch, offense_delta=delta)


def configure(players, args):
    path = getattr(args, "offense_policy", None)
    threshold = getattr(args, "offense_min", 0.)
    if not path or (args.play != "duel" or not args.relative_starts or not args.attack_offers
                    or getattr(args, "duel_temperature", 0.) or getattr(args, "decision_scale", 0.)):
        raise ValueError("Paired offense requires deterministic relative-start attack offers")
    policy = PairChoice(path, threshold)
    for p in players:
        p.offense_model = policy


def train(a):
    torch.set_num_threads(1)
    if min(a.epochs, a.members) <= 0 or a.chunks < 0:
        raise ValueError("Invalid paired training parameters")
    a.out.mkdir(exist_ok=False, parents=True)
    rows = read(a.data, a.chunks)
    bank = torch.load(a.catalogue, weights_only=True, map_location="cpu")
    table = {name: m[:3].tolist() for name, m in zip(bank["names"], bank["stride"]["body"])}
    x = torch.from_numpy(features(rows["x"], rows["shot"], table))
    y = torch.as_tensor(rows["y"], dtype=torch.float32)
    code = torch.as_tensor((rows["seed"] * 89 + 3) % 19)
    fit, val, test = [torch.where(mask)[0] for mask in (code >= 6, (code >= 3) & (code < 6), code < 3)]
    if min(len(fit), len(val), len(test)) < 25 or not y[fit, :, -2].any():
        raise ValueError("Need disjoint fit, validation and test games with successful attacks")
    mean, scale = x[fit].mean((0, 1)), x[fit].std((0, 1)).clamp_min(.004)
    x = ((x - mean) / scale).clamp(-4., 4.)
    summary = dict(parameters=vars(a), labels=LABELS, groups=[len(fit), len(val), len(test)], history=[])
    print("groups", summary["groups"], flush=True)
    states, predictions = [], []
    for k in range(a.members):
        torch.manual_seed(a.seed + k)
        net = make(x.shape[-1])
        opt = torch.optim.AdamW(net.parameters(), lr=.0026, weight_decay=.018)
        best = float("inf")
        sample = fit[torch.randint(len(fit), (len(fit),))]
        for epoch in range(a.epochs):
            net.train()
            for j in sample[torch.randperm(len(sample))].split(80):
                cost = loss(net(x[j]), y[j])
                opt.zero_grad(set_to_none=True)
                cost.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 2.)
                opt.step()
            net.eval()
            with torch.no_grad():
                current = float(loss(net(x[val]), y[val]))
                if current < best:
                    best, best_epoch, chosen = current, epoch + 1, deepcopy(net.state_dict())
        net.load_state_dict(chosen)
        summary["history"].append(dict(epoch=best_epoch, validation=best))
        states.append(chosen)
        with torch.no_grad():
            predictions.append(net(x[test]).sigmoid())
    summary["test"] = evaluate(torch.stack(predictions), y[test], torch.from_numpy(rows["active"])[test],
                               torch.from_numpy(rows["gap"])[test])
    torch.save(dict(version=VERSION, states=states, labels=LABELS, table=table, mean=mean, scale=scale),
               a.out / "offense.pt")
    (a.out / "metrics.json").write_text(json.dumps(summary, default=str, indent=2, allow_nan=False))
    print(summary["test"]["choices"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, nargs="+", required=True)
    p.add_argument("--catalogue", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--epochs", type=int, default=70)
    p.add_argument("--members", type=int, default=7)
    p.add_argument("--chunks", type=int, default=0)
    p.add_argument("--seed", type=int, default=950416)
    train(p.parse_args())
