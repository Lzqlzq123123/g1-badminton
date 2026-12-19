"""Estimate the safety of chaining a physical approach onto a previous landing.

Only already measured proprioception, the current shot forecast and the
student's candidate descriptions enter the network. All labels are obtained
after autonomous paired simulation. This model cannot write to the plant.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import monotonic
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

from .g1_cycle_duel import DIRECTIONS, WIDTH

TASKS = (
    "falls_or_unsteady",
    "miss",
    "safe_legal",
    "jump",
    "run",
    "returned",
    "safe_both",
)


def stance(p, now):
    """Match the most recent completed force sample to its own reference."""
    observations = p.motion_log.samples[-10:]
    if not observations or not np.isfinite(now):
        raise ValueError("Missing support measurements")
    t, q, v, feet, _, _ = observations[-1]
    if not 0 <= now - t <= 0.021:
        raise ValueError("Foot measurements outside the causal observation window")
    sign = 1.0 if p.hand == "left" else -1.0
    j = int(round(t * 100.0 - 1e-7))
    w = np.clip(t * 100.0 - j, 0.0, 1.0)
    target = (1.0 - w) * p.nom[j] + w * p.nom[j + 1]
    ref = (1.0 - w) * p.speed[j] + w * p.speed[j + 1]
    pos = np.concatenate((q[:3], v[:3]))
    if p.frame is not None:
        pos = p.frame.local_flight(pos)
    err = pos[:3] - target[:3]
    diff = pos[3:] - ref[:3]
    forces = np.maximum(0.0, np.array([sample[4] for sample in observations]))
    if forces.shape != (len(observations), 2):
        raise ValueError("Expected bilateral support forces")
    loads = forces.mean(0)
    double = (forces > 45).all(1).mean()
    bias = (loads[1] - loads[0]) / max(1.0, loads.sum())
    goal = p.stance + p.translation
    previous = p.latest or {}
    return np.r_[
        float(bool(previous)),
        np.clip(p.free * 0.01 - now, -1.5, 1.5),
        bool(previous.get("step")),
        bool(previous.get("cover")),
        bool(previous.get("replant")),
        pos[2],
        pos[3] * sign,
        pos[4:],
        np.linalg.norm(pos[3:5]),
        np.linalg.norm(q[4:6]),
        v[3:6],
        np.linalg.norm(v[3:6]),
        err[0] * sign,
        err[1:],
        np.linalg.norm(err[:2]),
        diff[0] * sign,
        diff[1:],
        np.linalg.norm(diff),
        np.linalg.norm(q[7:19] - target[7:19]),
        np.linalg.norm(v[6:18] - ref[6:18]),
        np.linalg.norm(q[19:] - target[19:]),
        np.linalg.norm(v[18:] - ref[18:]),
        (pos[0] - goal[0]) * sign,
        pos[1] - goal[1],
        np.min(feet),
        np.max(feet),
        loads,
        double,
        bias,
        np.abs(bias),
        (forces > 45).any(1).mean(),
        forces.max(0),
    ]


def inputs(p, now, selected, x):
    if x.shape != (len(selected) * len(DIRECTIONS), WIDTH):
        raise ValueError("Unexpected candidate layout")
    shared = stance(p, now)
    direction = np.array([1.0 if p.hand == "left" else -1.0, 1.0])
    routes = []
    for gap, at, idx, forecast, step, *_ in selected:
        doc = p.docs[idx]
        prep = np.zeros(2) if step is None else step.offset
        duration = 0 if step is None else step.ticks
        approach = at - doc["lead"] - duration
        stroke = np.subtract(doc["finish_home"], doc["home"])
        target = np.subtract(doc["point"][:2], doc["home"]) + prep
        error = np.asarray(forecast)
        if p.frame is not None:
            error = p.frame.local_flight(error)
        delta = error[:3] - np.r_[p.stance + p.translation + target, doc["point"][2]]
        dv = error[3:] - doc["incoming"]
        routes.append(
            np.r_[
                shared,
                (approach - p.free) * 0.01,
                approach * 0.01 - now,
                prep * direction,
                stroke * direction,
                target * direction,
                np.linalg.norm(prep),
                np.linalg.norm(stroke),
                np.linalg.norm(prep + stroke),
                delta[:2] * direction,
                delta[2],
                dv[:2] * direction,
                dv[2],
                np.linalg.norm(dv),
                gap,
            ]
        )
    out = np.column_stack([np.repeat(routes, len(DIRECTIONS), axis=0), x]).astype(np.float32)
    if not np.isfinite(out).all():
        raise ValueError("Nonfinite transition inputs")
    return out


def outcome(row, i):
    """One label per executed decision, even if the racket never touched."""
    side = row["decisions"][i]["side"]
    later = any(e["side"] == side and e["shot"] for e in row["decisions"][i + 1 :])
    current = row["cycles"][i] if i < len(row["cycles"]) else None
    if current is not None and current["side"] != side:
        raise ValueError("Misaligned contact labels")
    legal = bool(current and current.get("legal") and current.get("stable"))
    unsafe = float(not row["side_ok"][side] and not later)
    censored = row["fault"] in {"end", "timeout", "interrupted"}
    truncated = censored or (row["fault"] == "fall" and row["side_ok"][side])
    if truncated and not later:
        unsafe = -1.0
        if not current and row["fault"] == "fall":
            return None
    labels = np.asarray(
        [
            unsafe,
            float(not current),
            legal,
            bool(current and current.get("bilateral_cycle")),
            legal and current["approach_m"] >= 0.8,
            i + 1 < row["nets"],
            row["stable"],
        ],
        dtype=np.float32,
    )
    if truncated and not later:
        # Neither an unfinished swing nor the other side's premature fall
        # is a missed shot or a confirmed failure to recover.
        if not current:
            labels[1:6] = -1.0
        elif i + 1 >= row["nets"]:
            labels[2:6] = -1.0
    if censored:
        labels[6] = -1.0
    return labels if np.any(labels >= 0.0) else None


def sample(job):
    from . import g1_cycle_match as match

    result = match.run(job)
    features = []
    for i, e in enumerate(result["decisions"]):
        if "support_input" not in e:
            continue
        label = outcome(result, i)
        if label is not None:
            features.append((e["support_input"], label, e["shot"], result["seed"], i))
    return result["nets"], result["stable"], features


def collect(args):
    from . import g1_cycle_match as match
    from .g1_cycle_bundle import FILES, REPEATED

    if not 0 < args.chunk <= args.trials or args.workers < 1 or args.temperature < 0:
        raise ValueError("Invalid rollout settings")
    config = json.loads((args.preset / "summary.json").read_text())["config"]
    if config["play"] != "duel" or not config.get("position_sensor"):
        raise ValueError("Use a measured, closed-loop duel policy")
    for k in FILES | REPEATED:
        if config.get(k):
            config[k] = list(map(Path, config[k])) if k in REPEATED else Path(config[k])
    torch.set_num_threads(1)
    config.update(lazy_motions=True, duel_temperature=args.temperature, workers=args.workers)
    match._args = SimpleNamespace(**config)
    match._goals = json.loads(config["test_goals"].read_text())
    match._players, match._docs = match.make(match._args)
    for p in match._players:
        p.log_support = True
    keys = config["keys"]
    args.out.mkdir(exist_ok=False, parents=True)
    config["support_labels"] = 2
    (args.out / "config.json").write_text(
        json.dumps(dict(parameters=vars(args), preset=config), default=str, indent=2)
    )
    t = monotonic()
    total = errors = nets = count = 0
    with ProcessPoolExecutor(args.workers, mp_context=mp.get_context("fork")) as pool:
        for start in range(0, args.trials, args.chunk):
            jobs = [
                (keys[i % len(keys)], args.seed + i, False)
                for i in range(start, min(args.trials, start + args.chunk))
            ]
            items = []
            for n, stable, examples in pool.map(sample, jobs, chunksize=2):
                nets += n
                errors += int(not stable)
                items.extend(examples)
                count += 1
            if items:
                x, y, shot, seed, index = map(np.stack, zip(*items, strict=True))
                np.savez_compressed(
                    args.out / f"game_{start:06}.npz", x=x, y=y, shot=shot, seed=seed, index=index
                )
                total += len(items)
            stats = dict(
                games=count,
                examples=total,
                unsteady=errors,
                nets=nets,
                seconds=round(monotonic() - t, 2),
            )
            (args.out / "metrics.json").write_text(json.dumps(stats, indent=2))
            print(stats, flush=True)


def network(width):
    return nn.Sequential(
        nn.Linear(width, 144),
        nn.LayerNorm(144),
        nn.SiLU(),
        nn.Linear(144, 112),
        nn.SiLU(),
        nn.Dropout(0.10),
        nn.Linear(112, 80),
        nn.SiLU(),
        nn.Linear(80, len(TASKS)),
    )


def loss(z, y):
    weights = z.new_tensor([3.5, 1.6, 2.3, 0.86, 0.73, 0.42, 0.51])
    present = (y >= 0) * weights
    terms = nn.functional.binary_cross_entropy_with_logits(z, y.clamp_min(0.0), reduction="none")
    return (terms * present).sum() / present.sum().clamp_min(1.0)


def load_batches(folders, limit):
    rows = []
    for root in folders:
        paths = sorted(root.glob("game_*.npz"))
        if limit:
            if len(paths) < limit:
                raise ValueError("Waiting for the requested training prefix")
            paths = paths[:limit]
        for path in paths:
            with np.load(path, allow_pickle=False) as data:
                rows.append(tuple(data[k] for k in ("x", "y", "seed", "index")))
    if not rows:
        raise ValueError("No training records")
    x, y, seeds, index = (np.concatenate(c) for c in zip(*rows, strict=True))
    if not np.isfinite(x).all() or not np.isin(y, [-1, 0, 1]).all() or y.shape != (len(x), len(TASKS)):
        raise ValueError("Bad support records")
    if len(set(zip(seeds.tolist(), index.tolist(), strict=True))) != len(x):
        raise ValueError("Duplicate seeded actions")
    return torch.from_numpy(x), torch.from_numpy(y), seeds


def train(args):
    from .g1_cycle_forecast import metrics, partition

    if min(args.epochs, args.members) <= 0 or args.limit < 0:
        raise ValueError("Invalid training options")
    args.out.mkdir(exist_ok=False, parents=True)
    torch.set_num_threads(1)
    x, y, seeds = load_batches(args.data, args.limit)
    groups = partition(seeds, args.seed)
    train, valid, test = [torch.from_numpy(np.flatnonzero(groups == i)) for i in range(3)]
    mean, std = x[train].mean(0), x[train].std(0, unbiased=False).clamp_min(1.0e-4)
    z = ((x - mean) / std).clamp(-5.0, 5.0)
    models, reports = [], []
    for member in range(args.members):
        torch.manual_seed(args.seed + 1207 * member)
        net = network(len(mean))
        opt = torch.optim.AdamW(net.parameters(), lr=0.0016, weight_decay=0.028)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs, eta_min=0.0001)
        best, state, saved = np.inf, None, 0
        for epoch in range(args.epochs):
            net.train()
            for i in train[torch.randperm(len(train))].split(192):
                pred = net(z[i])
                err = loss(pred, y[i])
                opt.zero_grad(set_to_none=True)
                err.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
                opt.step()
            schedule.step()
            net.eval()
            with torch.no_grad():
                score = float(loss(net(z[valid]), y[valid]))
            if score < best:
                state = {k: t.detach().clone() for k, t in net.state_dict().items()}
                best, saved = score, epoch
            if epoch - saved >= 12:
                break
        net.load_state_dict(state)
        models.append(net)
        reports.append(dict(epoch=saved + 1, validation=best))
        print(member, reports[-1], flush=True)
    with torch.no_grad():
        p = torch.stack([m(z[test]).sigmoid() for m in models]).mean(0)
    constant = y[train].clamp_min(0).sum(0) / (y[train] >= 0).sum(0).clamp_min(1)
    old = x[test, 0] > 0.5
    info = dict(
        settings=vars(args),
        width=z.size(1),
        fits=reports,
        decisions=[len(i) for i in (train, valid, test)],
        seeds=[len(np.unique(seeds[i.numpy()])) for i in (train, valid, test)],
        held_out=metrics(p, y[test], constant, TASKS),
        repeated=metrics(p[old], y[test][old], constant, TASKS),
    )
    torch.save(
        dict(
            version="g1_stance_1",
            tasks=TASKS,
            mean=mean,
            std=std,
            members=[m.state_dict() for m in models],
        ),
        args.out / "policy.pt",
    )
    (args.out / "metrics.json").write_text(json.dumps(info, default=str, indent=2))
    print("finished", info["decisions"], info["seeds"], flush=True)


def utility(prob):
    """Increase risk aversion once the likelihood of a failed recovery exceeds 15%."""
    unstable, miss, success, jump, run, reply, both = prob.unbind(-1)
    return (
        -2.6 * unstable
        - 3.4 * torch.relu(unstable - 0.15)
        - 0.44 * miss
        + 0.56 * success
        + 0.35 * jump
        + 0.19 * run
        + 0.13 * reply
        + 0.14 * both
    )


class Readiness:
    def __init__(self, path):
        data = torch.load(path, map_location="cpu", weights_only=True)
        if data["version"] != "g1_stance_1" or tuple(data["tasks"]) != TASKS or not data["members"]:
            raise ValueError("Unknown support policy")
        self.mean, self.std = data["mean"], data["std"]
        if (
            self.mean.ndim != 1
            or self.std.shape != self.mean.shape
            or not (self.mean.isfinite().all() and self.std.isfinite().all() and (self.std > 0).all())
        ):
            raise ValueError("Invalid support model normalization")
        self.nets = []
        for weights in data["members"]:
            net = network(len(self.mean))
            net.load_state_dict(weights)
            self.nets.append(net.eval())

    @torch.inference_mode()
    def score(self, x):
        z = ((torch.from_numpy(x) - self.mean) / self.std).clamp(-5.0, 5.0)
        prob = torch.stack([m(z).sigmoid() for m in self.nets])
        values = utility(prob)
        score = values.mean(0) - 0.25 * values.std(0, unbiased=False)
        return score.numpy(), prob[:, :, 0].mean(0).numpy()


def configure(players, args):
    path = getattr(args, "readiness_policy", None)
    gain = getattr(args, "readiness_gain", 0.0)
    if not 0.0 <= gain <= 4.0 or (gain and (not path or args.play != "duel" or not args.relative_starts)):
        raise ValueError("Need relative positions and a support policy for competitive play")
    model = Readiness(path) if gain else None
    for p in players:
        p.readiness_model = model
        p.readiness_gain = gain


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    p = sub.add_parser("collect")
    p.add_argument("--preset", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--trials", type=int, default=4096)
    p.add_argument("--chunk", type=int, default=96)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--temperature", type=float, default=0.67)
    p.add_argument("--seed", type=int, default=155280932)
    q = sub.add_parser("train")
    q.add_argument("--out", type=Path, required=True)
    q.add_argument("--data", type=Path, nargs="+", required=True)
    q.add_argument("--epochs", type=int, default=75)
    q.add_argument("--members", type=int, default=5)
    q.add_argument("--seed", type=int, default=6021103)
    q.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Optional number of completed batches per roll-out",
    )
    options = parser.parse_args()
    (collect if options.mode == "collect" else train)(options)
