"""Learn a two-arm follow-through from the swept-clearance teacher.

Training stores separate controller inputs and privileged simulation labels.
Inputs use only current encoders and the controller's own already planned
reference and setpoints. The student never needs a collision query, dynamics
rollout, contact annotation, ball label or the following rally decisions.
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

from .g1_cycle_release import TICKS, Teacher, smooth_controls

KNOTS = np.array([0, 3, 7, 11, 14])
WIDTH = 1 + (2 + 3 * len(KNOTS)) * 17
VERSION = "g1_clearance_1"


def observe(p, j):
    """Three waist and fourteen arm joints, on a common local clock."""
    if j < 0 or p.hand not in ("left", "right"):
        raise ValueError("Invalid strike hand or clock")
    if j + TICKS > min(len(p.u), len(p.nom) - 1, len(p.speed) - 1):
        return None
    q, v = p.d.qpos[19:36], p.d.qvel[18:35]
    at = j + KNOTS
    ref = p.nom[at, 19:36]
    span = p.limit[12:] / p.kp[12:]
    command = (p.u[at, 12:] - ref) / span
    x = np.concatenate(([float(p.hand == "left")], q, v, (ref - q).ravel(),
                        p.speed[at, 18:35].ravel(), command.ravel())).astype(np.float32)
    if x.shape != (WIDTH,) or not np.isfinite(x).all():
        raise ValueError("Nonfinite arm observation")
    return x


def target(record, diagnostics):
    row = np.zeros(32, np.float32)
    row[1:3] = diagnostics["excess"], diagnostics["gap"]
    if record is not None and record["option"]:
        original, chosen = record["loss"]
        row[0], row[3] = 1., original - chosen
        if row[3] <= 0. or len(record["act"]) != 28:
            raise ValueError("Expected a successful two-arm correction")
        row[4:] = record["act"]
    if not np.isfinite(row).all() or np.max(np.abs(row[4:])) > 1.051:
        raise ValueError("Invalid clearance target")
    return row


class Examples:
    """Apply the teacher on-policy and record every eligible opportunity."""

    def __init__(self, hand, threshold):
        self.teacher = Teacher(hand, threshold, swept=True)
        self.rows = []

    def apply(self, p, j):
        x = observe(p, j)
        if x is None:
            return
        stats = {}
        result = self.teacher.assess(p, j, diagnostics=stats)
        record = None if result is None else result[0]
        self.rows.append((x, target(record, stats)))
        if result is not None:
            p.u[j:j+TICKS] += result[1]
        return record


def collect_game(job):
    from . import g1_cycle_match as match

    key, seed, zone = job
    match._args.zone = zone
    for p in match._players:
        p.adapter.release.rows.clear()
    game = match.run((key, seed, False))
    rows = [r for p in match._players for r in p.adapter.release.rows]
    return game["nets"], rows


def collect(args):
    from . import g1_cycle_match as match
    from .g1_cycle_bundle import FILES, REPEATED

    cfg = json.loads((args.preset / "summary.json").read_text())["config"]
    if (cfg["play"] != "duel" or not cfg["position_sensor"] or cfg.get("opening")
            or cfg.get("release_guard") or cfg.get("clearance_policy") or cfg.get("swept_release")
            or min(args.workers, args.chunk, args.trials) < 1 or not 0. < args.threshold <= .35
            or args.seed < 0 or not args.zones or args.duration <= 0.):
        raise ValueError("Expected delayed-sensor duels, no pre-installed guard and a finite budget")
    torch.set_num_threads(1)
    for k in FILES | REPEATED:
        if cfg.get(k):
            cfg[k] = list(map(Path, cfg[k])) if k in REPEATED else Path(cfg[k])
    cfg.update(lazy_motions=True, duration=args.duration)
    match._args = SimpleNamespace(**cfg)
    match._goals = json.loads(cfg["test_goals"].read_text()) if cfg.get("test_goals") else None
    match._players, match._docs = match.make(match._args)
    for p in match._players:
        p.adapter.release = Examples(p.hand, args.threshold)
    args.out.mkdir(exist_ok=args.resume, parents=True)
    manifest = args.out / "config.json"
    settings = dict(preset=cfg, schema=VERSION, width=WIDTH, seed=args.seed, trials=args.trials,
                    chunk=args.chunk, zones=args.zones, threshold=args.threshold)
    raw = json.dumps(settings, default=str, indent=2)
    if args.resume:
        if json.loads(manifest.read_text()) != json.loads(raw):
            raise ValueError("Mismatched data collection arguments")
    else:
        manifest.write_text(raw)
    start = monotonic()
    keys = cfg["keys"]
    nets = events = actions = 0
    with ProcessPoolExecutor(args.workers, mp_context=mp.get_context("fork")) as pool:
        for begin in range(0, args.trials, args.chunk):
            end = min(begin + args.chunk, args.trials)
            dst = args.out / f"arms_{begin:06}.npz"
            if not dst.exists():
                jobs = [(keys[i % len(keys)], args.seed + i, args.zones[(i // len(keys)) % len(args.zones)])
                        for i in range(begin, end)]
                games = list(pool.map(collect_game, jobs))
                observations = [(job[1], x, y) for job, (_, samples) in zip(jobs, games, strict=True)
                                for x, y in samples]
                temp = dst.with_suffix(".part")
                with temp.open("xb") as h:
                    np.savez_compressed(
                        h, nets=np.array([g[0] for g in games]),
                        seed=np.array([r[0] for r in observations], np.int64),
                        x=np.asarray([r[1] for r in observations], np.float32).reshape(-1, WIDTH),
                        y=np.asarray([r[2] for r in observations], np.float32).reshape(-1, 32),
                    )
                temp.replace(dst)
            with np.load(dst, allow_pickle=False) as z:
                nets += int(z["nets"].sum())
                events += len(z["seed"])
                actions += int(z["y"][:, 0].sum())
            print(end, nets, events, actions, round(monotonic()-start, 2), flush=True)


def partitions(seed):
    """Separate full points, including every correction by either robot."""
    bucket = (seed * 7919 + 281) % 17
    return bucket >= 5, (bucket >= 3) & (bucket < 5), bucket < 3


def load(folder, prefix=None):
    header = json.loads((folder / "config.json").read_text())
    trials, chunk = header["trials"], header["chunk"]
    size = trials if prefix is None else prefix
    if (header["schema"] != VERSION or header["width"] != WIDTH or not 0 < size <= trials
            or chunk < 1 or (size != trials and size % chunk)):
        raise ValueError("Expected a complete, compatible range of game blocks")
    samples = []
    for begin in range(0, size, chunk):
        src = folder / f"arms_{begin:06}.npz"
        if not src.is_file():
            raise ValueError("Missing games in the requested training set")
        limit = min(size, begin + chunk)
        with np.load(src, allow_pickle=False) as z:
            seed, x, y = z["seed"], z["x"], z["y"]
            if (seed.ndim != 1 or seed.dtype.kind not in "iu" or len(z["nets"]) != limit-begin
                    or np.any(seed < header["seed"]+begin) or np.any(seed >= header["seed"]+limit)
                    or x.shape != (len(seed), WIDTH) or y.shape != (len(seed), 32)
                    or not np.isfinite(x).all() or not np.isfinite(y).all()
                    or not np.isin(y[:, 0], [0., 1.]).all() or np.any(np.abs(y[:, 4:]) > 1.051)):
                raise ValueError("Invalid game block")
            samples.append((seed, x, y))
    return (*[np.concatenate(rows) for rows in zip(*samples, strict=True)], size)


def network(hidden):
    nn = torch.nn
    return nn.Sequential(
        nn.Linear(WIDTH, hidden), nn.LayerNorm(hidden), nn.SiLU(),
        nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.SiLU(),
        nn.Linear(hidden, 64), nn.SiLU(), nn.Linear(64, 31),
    )


def loss(logits, truth):
    positive = truth[:, 0]
    gate = torch.nn.functional.binary_cross_entropy_with_logits(
        logits[:, 0], positive, pos_weight=logits.new_tensor(3.)
    )
    risk = torch.stack([truth[:, 1].clamp(-.12, .24) / .10, truth[:, 2] / .08], 1)
    supervised = torch.nn.functional.smooth_l1_loss(logits[:, 1:3], risk)
    weights = positive * (1. + .18 * truth[:, 3].clamp(0, 100).sqrt())
    err = torch.nn.functional.smooth_l1_loss(
        1.05 * logits[:, 3:].tanh(), truth[:, 4:], reduction="none", beta=.14
    ).mean(dim=1)
    return gate + .48 * supervised + 1.8 * (err * weights).sum() / weights.sum().clamp_min(1.)


@torch.inference_mode()
def estimate(models, x):
    outputs = torch.stack([model(x) for model in models])
    gate = torch.sigmoid(outputs[:, :, 0] - np.log(3.)).mean(0)
    command = 1.05 * outputs[:, :, 3:].tanh().mean(0)
    return gate, command


def describe(models, x, y):
    probability, action = estimate(models, x)
    positive = y[:, 0].bool()
    labels = y[positive, 4:]
    metrics = dict(size=len(x), target=int(positive.sum()),
                   brier=float((probability-y[:, 0]).square().mean()),
                   zero_rmse=float(labels.square().mean().sqrt()),
                   rmse=float((action[positive]-labels).square().mean().sqrt()), thresholds={})
    for threshold in (.12, .25, .4, .55, .7):
        active = probability >= threshold
        metrics["thresholds"][str(threshold)] = dict(
            applied=int(active.sum()), matched=int((positive & active).sum()),
            control_rmse=float((active[:, None]*action-y[:, 4:]).square().mean().sqrt()),
        )
    return metrics


def train(args):
    import copy

    torch.set_num_threads(1)
    if min(args.seed, args.epochs, args.members, args.batch, args.hidden) < 1 or not 0. < args.lr < 1.:
        raise ValueError("Invalid learning configuration")
    seeds, obs, label, games = load(args.samples, args.prefix)
    train, valid, test = partitions(seeds)
    groups = [dict(events=int(idx.sum()), positive=int(label[idx, 0].sum()),
                   nonempty_games=len(np.unique(seeds[idx]))) for idx in (train, valid, test)]
    if min(g["positive"] for g in groups) < 3:
        raise ValueError("Need more positive and held-out opportunities")
    args.out.mkdir(exist_ok=False, parents=True)
    print("games", games, "groups", groups, flush=True)
    x, y = torch.as_tensor(obs).float(), torch.as_tensor(label).float()
    mean, scale = x[train].mean(0), x[train].std(0).clamp_min(.05)
    x = ((x - mean) / scale).clamp(-7., 7.)
    indices = torch.from_numpy(np.flatnonzero(train))
    models, history = [], []
    for member in range(args.members):
        torch.manual_seed(args.seed + 3091 * member)
        net = network(args.hidden)
        optimizer = torch.optim.AdamW(net.parameters(), args.lr, weight_decay=.006)
        best, at, params = float("inf"), -1, None
        for epoch in range(args.epochs):
            order = indices[torch.randperm(len(indices))]
            for ids in order.split(args.batch):
                value = loss(net(x[ids]), y[ids])
                optimizer.zero_grad(set_to_none=True)
                value.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                optimizer.step()
            with torch.no_grad():
                score = float(loss(net(x[valid]), y[valid]))
            if score < best:
                best, at = score, epoch
                params = copy.deepcopy(net.state_dict())
            if epoch >= at + 15:
                break
        if params is None:
            raise ArithmeticError("Model did not produce a finite validation score")
        net.load_state_dict(params)
        models.append(net.eval())
        history.append(dict(epoch=at+1, loss=best))
        print(member, history[-1], flush=True)
    report = dict(config=vars(args), games=games, groups=groups, history=history,
                  validation=describe(models, x[valid], y[valid]), test=describe(models, x[test], y[test]))
    print(report["test"], flush=True)
    (args.out / "metrics.json").write_text(json.dumps(report, indent=2, default=str, allow_nan=False))
    torch.save(dict(version=VERSION, hidden=args.hidden, models=[m.state_dict() for m in models],
                    mean=mean, scale=scale), args.out / "release.pt")


class Policy:
    """A single neural forward pass per member, exactly 20 ms after the planned strike."""

    def __init__(self, path, threshold, strength):
        if not 0. <= threshold <= 1. or not 0. <= strength <= 1.8:
            raise ValueError("Invalid learned release settings")
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if checkpoint["version"] != VERSION or not checkpoint["models"]:
            raise ValueError("Incompatible arm policy")
        self.mean, self.scale = checkpoint["mean"], checkpoint["scale"]
        if (self.mean.shape != (WIDTH,) or self.scale.shape != (WIDTH,)
                or not self.mean.isfinite().all() or not self.scale.isfinite().all()
                or not torch.all(self.scale > 0.)):
            raise ValueError("Invalid arm normalizer")
        self.models = []
        for weights in checkpoint["models"]:
            net = network(checkpoint["hidden"])
            net.load_state_dict(weights)
            self.models.append(net.eval())
        self.threshold, self.strength = threshold, strength

    def apply(self, p, j):
        observation = observe(p, j)
        if observation is None:
            return None
        x = (torch.from_numpy(observation) - self.mean) / self.scale
        probability, command = estimate(self.models, x[None].clamp(-7., 7.))
        score = float(probability[0])
        if not np.isfinite(score) or not command.isfinite().all():
            raise ArithmeticError("Invalid arm command")
        active = bool(score >= self.threshold and self.strength)
        if active:
            delta = smooth_controls(command.numpy() * self.strength, p.limit / p.kp)[0]
            p.u[j:j+TICKS, 15:] += delta[:, 15:]
        return dict(probability=score, active=active)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    sample = commands.add_parser("collect")
    sample.add_argument("--preset", type=Path, required=True)
    sample.add_argument("--out", type=Path, required=True)
    sample.add_argument("--seed", type=int, required=True)
    sample.add_argument("--zones", nargs="+", default=["loft", "defensive_lift"])
    sample.add_argument("--threshold", type=float, default=.089)
    sample.add_argument("--duration", type=float, default=24.)
    sample.add_argument("--trials", type=int, default=4096)
    sample.add_argument("--workers", type=int, default=6)
    sample.add_argument("--chunk", type=int, default=32)
    sample.add_argument("--resume", action="store_true")
    fit = commands.add_parser("train")
    fit.add_argument("--samples", type=Path, required=True)
    fit.add_argument("--prefix", type=int)
    fit.add_argument("--out", type=Path, required=True)
    fit.add_argument("--members", type=int, default=5)
    fit.add_argument("--hidden", type=int, default=128)
    fit.add_argument("--seed", type=int, default=9113)
    fit.add_argument("--epochs", type=int, default=100)
    fit.add_argument("--batch", type=int, default=96)
    fit.add_argument("--lr", type=float, default=.0022)
    args = parser.parse_args()
    if args.command == "collect":
        collect(args)
    else:
        train(args)


if __name__ == "__main__":
    main()
