"""Learn from decisions split into two matched physical rollouts.

Only candidate descriptors available when choosing are used for prediction.
The two original futures, winner and foot stability are supervision only.
Shifts in actor logits have no effect, and gains are bounded outside the
support of the near-competitor sampler.
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .g1_cycle_contrast import observations
from .g1_cycle_readiness import TASKS

LABELS = (*TASKS, "won", "crossings", "side_stable", "sustained")
# Bounded outcome weights. The win head and stability heads are kept
# distinct: a stumble after a winner is still a failed recovery.
WEIGHTS = (-1.15, -0.45, 0.63, 0.6, 0.26, 0.23, 0.63, 0.41, 0.68, 0.62, 0.85)
VERSION = "g1_matched_decisions_1"


def net(width):
    return nn.Sequential(
        nn.Linear(width, 96),
        nn.SiLU(),
        nn.Linear(96, 64),
        nn.SiLU(),
        nn.Linear(64, len(LABELS)),
    )


def objectives(z, y):
    """Marginal and within-pair loss. Omit censored labels in each term."""
    if z.shape != y.shape or z.ndim != 3 or z.size(1) != 2 or z.size(2) != len(LABELS):
        raise ValueError("Require one outcome per candidate in a pair")
    valid = y >= 0
    bce = F.binary_cross_entropy_with_logits(z, y.clamp_min(0), reduction="none")
    marginal = (bce * valid).sum() / valid.sum().clamp_min(1)
    changes = y[:, 0] - y[:, 1]
    # Discordant pairs reveal the effect of a different decision, while
    # shared failures contribute to learning the absolute risks above.
    pair_mask = changes.abs() * valid.all(1)
    order = F.binary_cross_entropy_with_logits(z[:, 0] - z[:, 1], (changes > 0).float(), reduction="none")
    preference = (order * pair_mask).sum() / pair_mask.sum().clamp_min(1)
    return marginal, preference


def load_pairs(folders, limit=0):
    data = []
    for d in folders:
        for file in sorted(d.glob("pair_*.npz")):
            if limit and len(data) >= limit:
                break
            with np.load(file, allow_pickle=False) as p:
                data.append((p["x"], p["y"], p["seed"], p["index"], p["changed"]))
    if not data:
        raise ValueError("No matched games")
    x, y, seeds, index, moved = [np.concatenate(a) for a in zip(*data, strict=True)]
    if (
        x.ndim != 3
        or x.shape[:2] != (len(seeds), 2)
        or y.shape != (len(seeds), 2, len(LABELS))
        or not np.isfinite(x).all()
        or not np.isfinite(y).all()
        or not (((0 <= y) & (y <= 1)) | (y == -1)).all()
        or len(set(seeds.tolist())) != len(seeds)
        or np.any(index < 0)
    ):
        raise ValueError("Invalid or duplicated matched games")
    return torch.Tensor(x), torch.Tensor(y), seeds, index, moved, len(data)


def value(prob):
    return prob @ prob.new_tensor(WEIGHTS)


def metrics(z, y):
    diff = y[:, 0] - y[:, 1]
    usable = (y >= 0).all(1)
    realized = value(diff * usable)
    predicted = value((z[:, 0] - z[:, 1]) * usable)
    active = realized.abs() > 0.01
    hits = (predicted * realized > 0) & active
    return dict(
        pairs=len(y),
        changed_score=int(active.sum()),
        correct=int(hits.sum()),
        improved=int((realized < -0.01).sum()),
        swap=int((predicted < -0.01).sum()),
        swap_gain=float((-realized * (predicted < -0.01)).mean()),
        brier=float((((z - y).square()) * (y >= 0)).sum() / (y >= 0).sum().clamp_min(1)),
    )


def warm_examples(folders, matched, mean, std, seed):
    """Use only the training subset of the prior recovery experiment."""
    from .g1_cycle_forecast import partition
    from .g1_cycle_readiness import load_batches

    x, y, ids = load_batches(folders, 0)
    if x.shape[1] + 2 != len(mean):
        raise ValueError("Mismatched support feature columns")
    if np.intersect1d(matched, ids).size:
        raise ValueError("Matched and auxiliary seeds overlap")
    use = partition(ids, seed) == 0
    # The single-outcome log has no actor margins. Neutral standardized
    # inputs leave these weights to be learned only from matched outcomes.
    z = ((x[use] - mean[:-2]) / std[:-2]).clamp(-5, 5)
    return F.pad(z, (0, 2)), y[use]


def pretrain(model, x, y, epochs):
    from .g1_cycle_forecast import masked_loss

    opt = torch.optim.AdamW(model.parameters(), lr=0.0021, weight_decay=0.023)
    for _ in range(epochs):
        for indices in torch.randperm(len(x)).split(256):
            z = model(x[indices])[:, : len(TASKS)]
            loss = masked_loss(z, y[indices])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.5)
            opt.step()


def train(args):
    torch.set_num_threads(1)
    if args.members < 1 or args.epochs < 1 or args.limit < 0:
        raise ValueError("Invalid pair training parameters")
    x, y, seeds, index, moved, chunks = load_pairs(args.data, args.limit)
    test = torch.tensor(seeds % 7 == 0)
    if int(test.sum()) < 8 or int((~test).sum()) < 64:
        raise ValueError("Need at least 64 training and 8 validation games")
    cfg = vars(args)
    args.out.mkdir(parents=True, exist_ok=False)
    mean = x[~test].mean((0, 1))
    std = x[~test].std((0, 1)).clamp_min(0.01)
    x = ((x - mean) / std).clamp(-5, 5)
    xt, yt = x[~test], y[~test]
    warm = None
    if getattr(args, "recovery_data", None):
        if args.recovery_epochs <= 0:
            raise ValueError("Expected positive pretraining duration")
        warm = warm_examples(args.recovery_data, seeds, mean, std, args.recovery_seed)
    members, stats, results = [], [], []
    for j in range(args.members):
        torch.manual_seed(args.seed + j * 131071)
        model = net(x.size(-1))
        if warm is not None:
            pretrain(model, *warm, args.recovery_epochs)
            with torch.no_grad():
                # These labels were never observed in the initial logs.
                model[-1].weight[len(TASKS) :].zero_()
                model[-1].bias[len(TASKS) :].zero_()
        opt = torch.optim.AdamW(model.parameters(), lr=0.0028 if warm is None else 0.0014, weight_decay=0.018)
        best = float("inf")
        # The two futures are never split or independently resampled.
        sample = torch.randint(len(xt), (len(xt),))
        for epoch in range(args.epochs):
            for batch in sample[torch.randperm(len(sample))].split(96):
                a, b = objectives(model(xt[batch]), yt[batch])
                loss = a + 0.46 * b
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.5)
                opt.step()
            with torch.no_grad():
                z = model(x[test])
                a, b = objectives(z, y[test])
                if (current := float(a + 0.46 * b)) < best:
                    state = copy.deepcopy(model.state_dict())
                    report = dict(epoch=epoch + 1, marginal=float(a), preference=float(b))
                    val = z.sigmoid()
                    best = current
        if not np.isfinite(best):
            raise ValueError("Training failed to produce a finite model")
        members.append(state)
        stats.append(report)
        results.append(val)
    held = torch.stack(results).mean(0)
    idx, alt = index[test.numpy()], moved[test.numpy()]
    info = dict(
        settings=cfg,
        batches=chunks,
        train=len(xt),
        recovery_examples=0 if warm is None else len(warm[0]),
        seed_range=[int(seeds.min()), int(seeds.max())],
        validation=metrics(held, y[test]),
        members=stats,
        groups={},
    )
    for k, m in (
        ("footwork", alt),
        ("aim", ~alt),
        ("later", idx >= 2),
        ("first", idx < 2),
    ):
        if m.any():
            info["groups"][k] = metrics(held[m], y[test][m])
    torch.save(
        dict(version=VERSION, labels=LABELS, members=members, mean=mean, std=std),
        args.out / "policy.pt",
    )
    (args.out / "metrics.json").write_text(json.dumps(info, indent=2, default=str))
    print("train", len(xt), info["validation"], flush=True)


class Rerank:
    def __init__(self, path):
        pack = torch.load(path, weights_only=True, map_location="cpu")
        if pack["version"] != VERSION or tuple(pack["labels"]) != LABELS or not pack["members"]:
            raise ValueError("Incompatible matched decision policy")
        self.mean, self.std = pack["mean"], pack["std"]
        if (
            self.mean.ndim != 1
            or self.mean.shape != self.std.shape
            or not self.mean.isfinite().all()
            or not self.std.isfinite().all()
            or not (self.std > 0).all()
        ):
            raise ValueError("Invalid policy statistics")
        self.nets = []
        for state in pack["members"]:
            model = net(len(self.mean))
            model.load_state_dict(state)
            self.nets.append(model.eval())

    @torch.inference_mode()
    def score(self, support, logits, prior, scale):
        features = observations(support, logits.numpy(), prior)
        if features.shape != (len(logits), len(self.mean)) or not np.isfinite(features).all():
            raise ValueError("Invalid matched decision features")
        z = ((torch.from_numpy(features) - self.mean) / self.std).clamp(-5, 5)
        values = torch.stack([value(m(z).sigmoid()) for m in self.nets])
        delta = values - values[:, logits.argmax()].unsqueeze(-1)
        score = delta.mean(0) - 0.30 * delta.std(0, unbiased=False)
        change = (score * scale).clamp(-2.8, 2.8)
        return logits + change, score


def configure(players, args):
    path = getattr(args, "decision_policy", None)
    gain = getattr(args, "decision_scale", 0.0)
    recovery = getattr(args, "decision_recovery", False)
    if not 0.0 <= gain <= 10.0 or (gain and (not path or args.play != "duel" or not args.relative_starts)):
        raise ValueError("Matched decision ranking needs a relative-start duel and a trained policy")
    ranker = Rerank(path) if gain else None
    for p in players:
        p.decision_model = ranker
        p.decision_scale = gain
        p.decision_recovery = recovery


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=775601)
    parser.add_argument("--limit", type=int, default=0, help="Use an explicit prefix of complete batches")
    parser.add_argument("--epochs", type=int, default=38)
    parser.add_argument("--members", type=int, default=6)
    parser.add_argument("--recovery-data", type=Path, nargs="+")
    parser.add_argument("--recovery-epochs", type=int, default=16)
    parser.add_argument("--recovery-seed", type=int, default=6021103)
    train(parser.parse_args())
