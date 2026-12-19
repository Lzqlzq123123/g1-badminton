"""Fit conditional rally outcomes on executed proposals, then use them as a frozen PPO prior.

Only observations available before a shot enter the scorer. Counterfactual
rankings are estimates, so competing policies still need paired simulator tests.
"""

from __future__ import annotations

import argparse
import json
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .g1_cycle_duel import DuelNet, load_policy
from .g1_cycle_history import LABELS, RallyMemory

FORMAT = "g1_duel_outcomes_v1"
EXTRA = 12


def partition(ids, seed):
    """Keep every action from a launch, including repeated draws, in the same split."""
    ids = np.asarray(ids)
    if ids.ndim != 1:
        raise ValueError("Need a vector of launch seeds")
    unique, idx = np.unique(ids, return_inverse=True)
    if len(unique) < 10:
        raise ValueError("Need at least ten independent openings")
    group = np.random.default_rng(seed).permutation(len(unique))
    return np.minimum(2, np.maximum(0, (10 * group // len(group)) - 7))[idx]


def masked_loss(logits, y):
    present = y >= 0.0
    return (
        F.binary_cross_entropy_with_logits(logits, y.clamp_min(0.0), reduction="none") * present
    ).sum() / present.sum().clamp_min(1)


def geometry(x):
    """Add remaining preparation/recovery time, flight and relative displacement."""
    t = (x[..., 24] * 2).clamp_min(0.08)
    dist = x[..., 26:28].norm(dim=-1) * 4.0
    lateral = x[..., 27].abs() * 4.0
    own = x[..., 44] * 2.0
    athome = x[..., 1:3].norm(dim=-1) * 4.0
    vin = x[..., 8:11].norm(dim=-1) * 14.0
    vout = x[..., 11:14].norm(dim=-1) * 25.0
    launch = x[..., 13] * 25.0
    inputs = [
        t,
        dist,
        lateral,
        dist / t,
        lateral / t,
        t - dist / 2.3,
        x[..., 45] - own / 2.3,
        athome,
        vin,
        vout,
        launch,
        launch / vout.clamp_min(0.2),
    ]
    return torch.cat([x, torch.stack(inputs, -1)], -1)


def history_cost(x):
    """Soft penalty for repeating *both* the same interception and the same target."""

    def overlap(i):
        return x[..., i] * torch.exp(-1.6 * x[..., i + 5].square() - 1.05 * x[..., i + 6].square())

    return overlap(48) * (0.30 + 0.70 * overlap(56))


class ActionForecast(RallyMemory):
    """Shared actor with a fixed calibrated ensemble for action ranking."""

    checkpoint_format = FORMAT
    labels = LABELS
    extra = EXTRA
    default_weights = (2.0, 2.0, 1.3, 0.65, 0.68, 2.4, 3.2, 2.0, 1.4, 1.6, 1.1)

    def project(self, x):
        return geometry(x)

    def __init__(self, base=None):
        super().__init__(base)
        size = self.width + self.extra
        self.estimators = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(size, 96),
                    nn.LayerNorm(96),
                    nn.SiLU(),
                    nn.Linear(96, 96),
                    nn.SiLU(),
                    nn.Linear(96, len(self.labels)),
                )
                for _ in range(3)
            ]
        )
        self.estimators.requires_grad_(False)
        self.register_buffer("center", torch.zeros(size))
        self.register_buffer("scale", torch.ones(size))
        self.register_buffer("weights", torch.tensor(self.default_weights))
        self.register_buffer("gain", torch.tensor(1.0))
        self.register_buffer("repeat_cost", torch.tensor(1.45))

    def inputs(self, x):
        return ((self.project(x) - self.center) / self.scale).clamp(-6.0, 6.0)

    def probabilities(self, x):
        h = self.inputs(x)
        return torch.stack([model(h).sigmoid() for model in self.estimators]).mean(0)

    def proposal_logits(self, x, prior):
        prev = super().proposal_logits(x, prior)
        estimate = self.probabilities(x) @ self.weights
        advantage = estimate - (estimate * prev.softmax(-1)).sum(-1, keepdim=True)
        return prev + 3.6 * torch.tanh(self.gain * advantage / 3.6) - self.repeat_cost * history_cost(x)


CHAIN_LABELS = (*LABELS, "jump_returned", "both_run6", "both_jump6", "rival_run4", "four_legal")
CHAIN_FORMAT = "g1_duel_chain_v1"


def extended_labels(outcomes, seeds, replicas, sides):
    """Attach future events only as supervised targets in the training log.

    Arena emits rows in time order, one contiguous group per simulation.
    Matching seeds with different replicas must never share outcomes.
    """
    n = len(outcomes)
    if (
        not n
        or outcomes.shape != (n, len(LABELS))
        or any(np.shape(v) != (n,) for v in (seeds, replicas, sides))
    ):
        raise ValueError("Expected aligned trajectories")
    starts = np.r_[0, np.flatnonzero((seeds[1:] != seeds[:-1]) | (replicas[1:] != replicas[:-1])) + 1, n]
    if len(set(zip(seeds[starts[:-1]], replicas[starts[:-1]], strict=True))) != len(starts) - 1:
        raise ValueError("Interleaved replicas in trajectory")
    target = np.zeros((n, 5), dtype=np.float32)
    for lo, hi in zip(starts[:-1], starts[1:], strict=True):
        if (sides[lo + 1 : hi] == sides[lo : hi - 1]).any() or not np.isin(sides[lo:hi], [0, 1]).all():
            raise ValueError("Expected alternating turns")
        for i in range(lo, hi):
            obs = outcomes[i : min(i + 6, hi)]
            legal = obs[:, 0] > 0
            jump = (obs[:, 2] > 0) & legal
            run = (obs[:, 3] > 0) & legal
            # At most four shots for a returned jump and the rival's run.
            # The two player overlap events use six, including the current shot.
            flags = np.asarray(
                [
                    (jump[:3] & (obs[:3, 5] > 0)).any(),
                    run[::2].any() and run[1::2].any(),
                    jump[::2].any() and jump[1::2].any(),
                    run[1:4:2].any(),
                    len(obs) >= 4 and legal[:4].all(),
                ],
                np.float32,
            )
            if outcomes[i, 10] < 0.0:
                left = np.count_nonzero(obs[:, 0] >= 0.0)
                flags[(flags == 0) & (np.array([4, 6, 6, 4, 4]) > left)] = -1.0
            target[i] = flags
    return np.concatenate((outcomes, target), 1)


def chain_geometry(x):
    """Higher-order features from the two players' observed geometry and aim."""
    base = geometry(x)
    request = x[..., 11:14] * 25.0
    baseline = request - x[..., 14:17] * 3.0
    v = baseline.norm(dim=-1).clamp_min(0.1)
    t = x[..., 24] * 2.0
    diff = x[..., 26:28] * 4.0
    sideways = diff[..., 1].abs()
    projected = x[..., 22] * 6.7
    extra = [
        *baseline.unbind(-1),
        v,
        baseline[..., 2] / v,
        2 * x[..., 25] - 1.55,
        (projected - 4.8).abs(),
        (x[..., 23] * 2.59 + 1.1).abs(),
        ((request[..., 2] - 19.5) / 0.8).sigmoid(),
        ((t - 1.80) / 0.10).sigmoid(),
        t - (diff.norm(dim=-1) / 2.15 + 0.8),
        t - x[..., 18] - sideways / 2.1,
        x[..., 48] * x[..., 53],
        x[..., 48] * x[..., 54],
        x[..., 19] + x[..., 17],
        x[..., 20] - x[..., 17] - x[..., 19],
    ]
    return torch.cat([base, torch.stack(extra, -1)], -1)


class ChainForecast(ActionForecast):
    """Opt-in value over the short rally that can follow each proposed action."""

    checkpoint_format = CHAIN_FORMAT
    labels = CHAIN_LABELS
    extra = EXTRA + 16

    def project(self, x):
        return chain_geometry(x)

    default_weights = (2.1, 2.0, 1.35, 0.74, 0.7, 2.5, 3.3, 1.8, 1.4, 2.2, 1.25, 2.3, 3.2, 4.0, 1.6, 0.78)


def dataset(paths, *, chain=False):
    rows = []
    for path in paths:
        with np.load(path) as data:
            chosen = data["chosen"]
            idx = np.arange(len(chosen))
            y = data["outcomes"]
            if chosen.ndim != 1 or not np.issubdtype(chosen.dtype, np.integer):
                raise ValueError(f"Invalid action ids in {path}")
            if "selected_state" in data:
                state = data["selected_state"]
                counts, prior = data["proposal_count"], data["selected_prior"]
                if (
                    counts.shape != chosen.shape
                    or prior.shape != chosen.shape
                    or not np.issubdtype(counts.dtype, np.integer)
                    or "state" in data
                    or not np.isfinite(prior).all()
                    or not ((chosen >= 0) & (chosen < counts)).all()
                ):
                    raise ValueError(f"Invalid selected proposal in {path}")
            else:
                full, prior = data["state"], data["prior"]
                if (
                    full.ndim != 3
                    or full.shape[0] != len(chosen)
                    or prior.shape != full.shape[:2]
                    or not ((chosen >= 0) & (chosen < full.shape[1])).all()
                    or not np.isfinite(prior[idx, chosen]).all()
                ):
                    raise ValueError(f"Invalid on-policy samples in {path}")
                state = full[idx, chosen]
            if (
                state.shape != (len(chosen), RallyMemory.width)
                or y.shape != (len(chosen), len(LABELS))
                or not np.isfinite(y).all()
                or (y > 1.0).any()
                or (y < -1.0).any()
            ):
                raise ValueError(f"Invalid on-policy samples in {path}")
            if chain:
                y = extended_labels(y, data["seed"], data["replica"], data["side"])
            rows.append((state, y, data["seed"]))
    x, y, ids = (np.concatenate(col, axis=0) for col in zip(*rows, strict=True))
    if not np.isfinite(x).all():
        raise ValueError("Invalid action features")
    return torch.from_numpy(x), torch.from_numpy(y), ids


def metrics(prob, y, constant, labels=LABELS):
    out = {}
    for i, key in enumerate(labels):
        mask = y[:, i] >= 0.0
        p, t = prob[mask, i], y[mask, i]
        if len(t) == 0:
            out[key] = {"n": 0}
            continue
        summary = dict(
            n=len(t),
            target=t.mean().item(),
            prediction=p.mean().item(),
            brier=(p - t).square().mean().item(),
            constant=(t - constant[i]).square().mean().item(),
        )
        if ((t == 0) | (t == 1)).all() and t.min() != t.max():
            from scipy.stats import rankdata

            n1 = int(t.sum())
            scores = rankdata(p.numpy())
            summary["auc"] = float((scores[t.numpy() > 0].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(t) - n1)))
        out[key] = summary
    return out


def fit(args):
    if args.epochs < 1 or args.batch < 1:
        raise ValueError("Positive epochs and batch size required")
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    chain = getattr(args, "chain", False)
    x, y, ids = dataset(args.batches, chain=chain)
    group = partition(ids, args.seed)
    train, valid, test = [torch.from_numpy(np.flatnonzero(group == i)) for i in range(3)]
    base = load_policy(args.base)
    if not isinstance(base, DuelNet):
        raise ValueError("Expected the original 40-dimensional duel policy")
    model = ChainForecast(base) if chain else ActionForecast(base)
    feats = model.project(x[train])
    model.center.copy_(feats.mean(0))
    model.scale.copy_(feats.std(0).clamp_min(0.035))
    z = model.inputs(x)
    constant = y[train].clamp_min(0).sum(0) / (y[train] >= 0.0).sum(0).clamp_min(1)
    report = dict(
        settings=vars(args),
        sizes=[len(a) for a in [train, valid, test]],
        seeds=[len(np.unique(ids[group == k])) for k in range(3)],
        history=[],
    )
    args.out.mkdir(exist_ok=False, parents=True)
    for member, net in enumerate(model.estimators):
        net.requires_grad_(True)
        optimizer = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.009)
        best = float("inf")
        epoch_best = -1
        results = []
        for epoch in range(args.epochs):
            net.train()
            order = train[torch.randperm(len(train))]
            for sel in order.split(args.batch):
                optimizer.zero_grad(set_to_none=True)
                # Small input dropout only for supervised fitting, never for PPO sampling or scoring.
                logits = net(F.dropout(z[sel], 0.018))
                loss = masked_loss(logits, y[sel])
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                optimizer.step()
            net.eval()
            with torch.no_grad():
                value = masked_loss(net(z[valid]), y[valid]).item()
            results.append(value)
            if value < best - 1e-5:
                best = value
                state = deepcopy(net.state_dict())
                epoch_best = epoch
            elif epoch - epoch_best >= 8:
                break
        if epoch_best < 0:
            raise ValueError("Failed to fit finite outcome estimates")
        net.load_state_dict(state)
        net.requires_grad_(False)
        print(member, epoch_best + 1, best, flush=True)
        report["history"].append(dict(best=epoch_best + 1, valid=results))
    with torch.no_grad():
        report["test"] = metrics(model.probabilities(x[test]), y[test], constant, model.labels)
    for key, v in report["test"].items():
        print(key, [round(v[k], 4) for k in ("target", "prediction", "brier", "constant", "auc") if k in v])
    (args.out / "report.json").write_text(json.dumps(report, default=str, indent=2, allow_nan=False))
    for name, gain, cost in [
        ("policy", 1.0, 1.45),
        ("weak", 0.55, 0.9),
        ("strong", 1.85, 2.4),
        ("norepeat", 0.0, 2.4),
        ("estimate", 1.0, 0.0),
    ]:
        model.gain.fill_(gain)
        model.repeat_cost.fill_(cost)
        torch.save(dict(format=model.checkpoint_format, network=model.state_dict()), args.out / f"{name}.pt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument(
        "--chain", action="store_true", help="Supervise multi-stroke mobility and active rallies"
    )
    parser.add_argument("--batches", type=Path, nargs="+", required=True)
    parser.add_argument("--seed", type=int, default=874517)
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=55)
    parser.add_argument("--out", type=Path, required=True)
    fit(parser.parse_args())
