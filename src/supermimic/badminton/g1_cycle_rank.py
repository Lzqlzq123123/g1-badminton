"""Learn which of two approaches to the same shuttle is worth taking.

The student gets the 38 numbers available to the shot picker. Seed groups,
other attempts, measured flight and joint excursions are training labels.
There is no candidate simulation at inference.
"""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

TARGETS = (
    "contact",
    "return_stable",
    "bilateral_cycle",
    "fall",
    "deep_contact",
    "joint_01",
    "joint_02",
    "clean_cycle",
)
FORMAT = "g1_preference_1"


def held_out(seed):
    return (seed * 421 + 347) % 7 == 0


def pairs(seed):
    """Return each unordered comparison within a point exactly once."""
    order = np.argsort(seed, kind="stable")
    groups = np.split(order, np.flatnonzero(np.diff(seed[order])) + 1)
    rows = [group[np.asarray(np.triu_indices(len(group), 1))] for group in groups if len(group) > 1]
    return np.concatenate(rows, axis=1) if rows else np.empty((2, 0), dtype=np.int64)


def encode_row(row):
    excess = row["max_joint_excess_rad"]
    if not np.isfinite(excess):
        raise ValueError("Nonfinite joint excursion")
    x = np.asarray(row["decision_x"], dtype=np.float32)
    y = [row[k] for k in TARGETS[:4]] + [
        row["self_penetration_m"] > 0.028,
        excess > 0.10,
        excess > 0.20,
        row["bilateral_cycle"] and excess <= 0.10,
    ]
    return row["seed"], row["chosen"], x, np.asarray(y, dtype=np.float32)


def geometry(x):
    """Residual relative to the approximate face normal of the proposed shot."""
    if x.ndim != 2 or x.shape[1] != 38:
        raise ValueError("Expected 38 pre-action features")
    nominal, outgoing = x[:, 8:11], x[:, 11:14]
    delta, vel = x[:, 14:17], x[:, 22:25]

    def dot(a, b):
        return (a * b).sum(1, keepdim=True)

    def norm(a):
        return a.norm(dim=1, keepdim=True)

    n = F.normalize(outgoing - nominal, dim=1)
    left = F.normalize(torch.cat((-n[:, 1:2], n[:, :1], torch.zeros_like(n[:, :1])), 1), dim=1)
    up = torch.linalg.cross(n, left)
    axes = torch.stack([n, left, up], 1)
    projected = (axes @ delta.unsqueeze(2)).squeeze(-1)
    # Use only requested shot and approaching velocity; never actual exit speed.
    normal_speed = dot(outgoing - vel, n) / 1.72
    dt = (projected[:, :1] / normal_speed.clamp_min(1.0)).clamp(-0.15, 0.15)
    plane = projected[:, 1:]
    transverse = (axes[:, 1:] @ vel.unsqueeze(2)).squeeze(-1)
    corrected = plane + dt * transverse
    return torch.cat(
        (
            x,
            projected,
            projected.abs(),
            norm(plane),
            dt,
            normal_speed,
            corrected,
            norm(corrected),
            (axes @ (vel - nominal).unsqueeze(2)).squeeze(-1),
            norm(outgoing),
            norm(x[:, 3:5]),
            norm(x[:, 6:8]),
            norm(x[:, 3:5] - x[:, 6:8]),
        ),
        1,
    )


def eligible(flights, height):
    """Enable the same scorer for the entire set when an overhead is feasible."""
    if not 0.0 <= height <= 5.0:
        raise ValueError("Invalid minimum height")
    return bool(np.any(flights[:, 2] >= height))


def blend(prior, pred, share, limit):
    if not 0.0 <= share <= 1.0 or not 0.0 <= limit <= 5.0:
        raise ValueError("Invalid preference mixture or joint cost")
    # The first five predictions are on the same scale as Picker. Keep
    # the continuous distance cost, floor, and joint risks separate.
    posterior = prior * (1.0 - share) + share * pred[:, :5]
    penalty = limit * (0.5 * pred[:, 5] + pred[:, 6] + 0.6 * np.maximum(0.0, pred[:, 2] - pred[:, 7]))
    return posterior, penalty


class RankNet(nn.Module):
    def __init__(self, count, width, hidden):
        super().__init__()
        self.register_buffer("mean", torch.zeros(width))
        self.register_buffer("scale", torch.ones(width))
        self.identity = nn.Embedding(count + 1, 16, padding_idx=count)
        self.body = nn.Sequential(
            nn.Linear(width + 16, hidden),
            nn.SiLU(),
            nn.Dropout(0.08),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Dropout(0.08),
            nn.Linear(hidden, hidden // 2),
            nn.SiLU(),
            nn.Linear(hidden // 2, len(TARGETS)),
        )

    def forward(self, x, i):
        z = ((x - self.mean) / self.scale).clamp(-5, 5)
        return self.body(torch.cat((z, self.identity(i)), 1))


def read_samples(samples):
    rows = []
    for folder in samples:
        batches = [*folder.glob("outcomes_*.jsonl"), *folder.glob("outcomes_*.jsonl.gz")]
        for p in sorted(batches):
            with gzip.open(p, "rt") if p.suffix == ".gz" else p.open() as stream:
                for line in stream:
                    r = json.loads(line)
                    if r.get("chosen"):
                        rows.append(encode_row(r))
    if not rows:
        raise ValueError("No measured outcomes")
    seeds, keys, x, y = map(np.stack, zip(*rows, strict=True))
    return seeds, keys, x, y


def compare(logits, y, index):
    diff = y[index[0]] - y[index[1]]
    gap = logits[index[0]] - logits[index[1]]
    return (F.softplus(-diff * gap) * diff.abs()).sum() / diff.abs().sum().clamp_min(1.0)


def fit(x, y, i, count, train, valid, comparisons, cfg, seed):
    torch.manual_seed(seed)
    net = RankNet(count, x.shape[1], cfg.hidden).to(x.device)
    net.mean.copy_(x[train].mean(0))
    net.scale.copy_(x[train].std(0).clamp_min(0.0005))
    optim = torch.optim.AdamW(net.parameters(), lr=cfg.lr, weight_decay=0.025)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optim, cfg.epochs, eta_min=0.00015)
    best = None
    for epoch in range(cfg.epochs + 1):
        if epoch % 4 == 0 or epoch == cfg.epochs:
            net.eval()
            with torch.no_grad():
                a = net(x[valid], i[valid])
                loss = float(F.binary_cross_entropy_with_logits(a, y[valid]))
                regret = float(compare(a, y[valid], comparisons[1]))
                score = loss + cfg.pair_weight * regret
                if best is None or score < best[0]:
                    best = (
                        score,
                        dict(loss=loss, ranking=regret, epoch=epoch),
                        {k: v.detach().cpu().clone() for k, v in net.state_dict().items()},
                    )
        if epoch == cfg.epochs:
            break
        net.train()
        for batch in train[torch.randperm(len(train), device=x.device)].split(cfg.batch):
            cols = torch.randint(comparisons[0].shape[1], (len(batch),), device=x.device)
            pair = train[comparisons[0][:, cols]]
            ids = torch.cat((batch, pair[0], pair[1]))
            # A missing goal embedding is the deployment path for new strokes.
            keys = torch.where(torch.rand(len(ids), device=x.device) < 0.19, count, i[ids])
            truth = y[ids]
            logit = net(x[ids], keys)
            n = len(batch)
            value = F.binary_cross_entropy_with_logits(logit[:n], truth[:n])
            value += cfg.pair_weight * compare(logit, truth, (slice(n, 2 * n), slice(2 * n, 3 * n)))
            optim.zero_grad(set_to_none=True)
            value.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            optim.step()
        schedule.step()
    return best[1:]


def train(cfg):
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    if min(cfg.epochs, cfg.batch, cfg.members, cfg.hidden) < 1 or not 0 <= cfg.pair_weight <= 2.0:
        raise ValueError("Invalid training schedule")
    if cfg.dataset is not None:
        with np.load(cfg.dataset, allow_pickle=False) as data:
            seeds, keys, x, y = [data[k] for k in ("seeds", "names", "x", "y")]
            if tuple(data["labels"].tolist()) != TARGETS:
                raise ValueError("Incompatible preference labels")
    else:
        seeds, keys, x, y = read_samples(cfg.samples)
    if (
        seeds.ndim != 1
        or seeds.dtype.kind not in "iu"
        or keys.shape != seeds.shape
        or keys.dtype.kind != "U"
        or x.shape != (len(seeds), 38)
        or not np.isfinite(x).all()
        or y.shape != (len(seeds), len(TARGETS))
        or not np.isin(y, [0, 1]).all()
    ):
        raise ValueError("Unexpected measured decision data")
    mask = held_out(seeds)
    train_ids, valid_ids = [np.flatnonzero(c) for c in (~mask, mask)]
    if len(train_ids) < 80 or len(valid_ids) < 16:
        raise ValueError("Too few independent seeds")
    cmp = [pairs(seeds[ids]) for ids in (train_ids, valid_ids)]
    if any(not a.shape[1] for a in cmp):
        raise ValueError("Need paired actions in both splits")
    names = sorted(set(keys[~mask].tolist()))
    lookup = {k: i for i, k in enumerate(names)}
    idx = np.array([lookup.get(k, len(names)) for k in keys])
    cfg.out.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(cfg.out / "samples.npz", seeds=seeds, names=keys, x=x, y=y, labels=TARGETS)
    t0 = monotonic()
    record = dict(
        config=vars(cfg),
        groups=[len(np.unique(seeds[q])) for q in (train_ids, valid_ids)],
        rows=[len(train_ids), len(valid_ids)],
        comparisons=[a.shape[1] for a in cmp],
        names=len(names),
        members=[],
    )
    print({k: v for k, v in record.items() if k != "config"}, flush=True)
    device = cfg.device
    raw = torch.as_tensor(x, device=device, dtype=torch.float32)
    x = geometry(raw)
    stride = None
    if getattr(cfg, "stride_model", None):
        from .g1_cycle_stride import catalogue, inputs

        stride = catalogue(cfg.stride_model, cfg.stride_steps, names)
        if getattr(cfg, "push_prior", None):
            from .g1_cycle_pushprior import index_table

            stride["pressure"] = index_table(cfg.push_prior, names, stride["steps"])
            record["measured_pairs"] = int(stride["pressure"][..., 0].sum())
        gpu = {k: v.to(device) for k, v in stride.items()}
        extra = inputs(raw, torch.as_tensor(idx, device=device), gpu)
        x = torch.cat([x, extra], 1)
    elif getattr(cfg, "stride_steps", None) or getattr(cfg, "push_prior", None):
        raise ValueError("Step metadata requires --stride-model")
    y = torch.as_tensor(y, device=device, dtype=torch.float32)
    i, tr, va, *comparisons = [torch.as_tensor(z, device=device) for z in (idx, train_ids, valid_ids, *cmp)]
    states = []
    for j in range(cfg.members):
        metrics, state = fit(x, y, i, len(names), tr, va, comparisons, cfg, cfg.seed + j)
        states.append(state)
        metrics.update(elapsed=monotonic() - t0)
        record["members"].append(metrics)
        print(j, metrics, flush=True)
        tmp = cfg.out / "saving.pt"
        torch.save(
            dict(
                version=FORMAT,
                stride=stride,
                names=names,
                labels=TARGETS,
                states=states,
                width=x.shape[1],
                hidden=cfg.hidden,
            ),
            tmp,
        )
        tmp.replace(cfg.out / "rank.pt")
        (cfg.out / "metrics.json").write_text(json.dumps(record, default=str, indent=2, allow_nan=False))


class Preference:
    def __init__(self, path, names, share, limit):
        if not 0 <= share <= 1 or not 0 <= limit <= 5:
            raise ValueError("Invalid preference mixture or joint cost")
        d = torch.load(path, map_location="cpu", weights_only=True)
        if d["version"] != FORMAT or tuple(d["labels"]) != TARGETS or not d["states"]:
            raise ValueError("Unknown route ranking policy")
        self.members = []
        lookup = {k: i for i, k in enumerate(d["names"])}
        self.index = np.asarray([lookup.get(k, len(lookup)) for k in names], dtype=np.int64)
        self.stride = self.training_stride = d.get("stride")
        self.stride_index = self.index
        self.share, self.limit = share, limit
        for state in d["states"]:
            model = RankNet(len(lookup), d["width"], d["hidden"])
            model.load_state_dict(state)
            self.members.append(model.eval())

    def infer_strides(self, player):
        from .g1_cycle_stride import infer

        self.stride_index, self.stride = infer(player, self.index, self.training_stride)

    @torch.inference_mode()
    def apply(self, prior, x, ii):
        u = geometry(x)
        keys = torch.as_tensor(self.index[ii])
        if self.stride is not None:
            from .g1_cycle_stride import inputs

            strides = torch.as_tensor(self.stride_index[ii])
            u = torch.cat([u, inputs(x, strides, self.stride)], 1)
        predictions = torch.stack([net(u, keys).sigmoid() for net in self.members]).mean(0).numpy()
        return blend(prior, predictions, self.share, self.limit)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    choice = p.add_mutually_exclusive_group(required=True)
    choice.add_argument("--samples", nargs="+", type=Path)
    choice.add_argument("--dataset", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--stride-model", type=Path, help="Frozen body controller for estimating approach length and speed"
    )
    p.add_argument("--stride-steps", type=Path, nargs="+", default=[])
    p.add_argument("--push-prior", type=Path, help="No-ball step and takeoff measurements for ranking")
    p.add_argument("--hidden", type=int, default=128)
    p.add_argument("--members", type=int, default=4)
    p.add_argument("--epochs", type=int, default=96)
    p.add_argument("--batch", type=int, default=1536)
    p.add_argument("--seed", type=int, default=5901271)
    p.add_argument("--lr", type=float, default=0.003)
    p.add_argument("--pair-weight", type=float, default=0.18)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    train(p.parse_args())
