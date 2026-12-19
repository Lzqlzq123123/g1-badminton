"""Distil off-ball footwork from the return flights of simulated games.

Only the offline teacher receives the subsequent opponent shot. It scores
the additional interception opportunities of a completed step, with a second
approach allowed once the incoming shuttle is observed. These are geometric
opportunity labels. Performance requires new full-dynamics games.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .g1_cycle import Cycle
from .g1_cycle_cover import WAIT
from .g1_cycle_duel import project
from .g1_rally import Air
from .video_flight import DRAG


def rotation(yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s], [s, c]])


def features(previous, projection, current, side, yaw, offsets, times):
    """Policy inputs available at the end of the previous landing."""
    m = np.array([1.0 - 2.0 * side, 1.0])
    own = np.asarray(current) * m
    x = np.asarray(previous["predicted"])
    v = np.asarray(previous["requested"])
    elapsed = previous["free"] + WAIT * 0.01 - previous["impact"]
    target = projection[:2] * m
    speed = v[:2] * m
    state = np.r_[
        float(side),
        own,
        np.sin(yaw),
        x[:2] * m - own,
        x[2],
        x[3:5] * m,
        x[5],
        speed,
        v[2],
        target,
        projection[2:],
        elapsed,
        projection[2] - elapsed,
    ]
    d = offsets * m
    destination = d + own
    # Different high, fast and flat returns put different demands on balance.
    home = np.array([-3.62, -0.36])
    radius = np.linalg.norm(destination - home, axis=1)
    geometry = np.column_stack(
        [
            d,
            times,
            np.linalg.norm(d, axis=1),
            destination,
            radius,
            np.linalg.norm(own - home) - radius,
            d * (home - own),
            d * target,
            d * speed,
            d * own,
            np.maximum(0.0, times - projection[2] + elapsed + 0.28),
        ]
    )
    table = np.column_stack([np.broadcast_to(state, (len(d), len(state))), geometry]).astype(np.float32)
    if not np.isfinite(table).all() or (times < 0.0).any() or len(table) < 1:
        raise ValueError("Invalid off-ball candidate")
    return table


def scorer(width):
    return nn.Sequential(nn.Linear(width, 80), nn.SiLU(), nn.Linear(80, 64), nn.SiLU(), nn.Linear(64, 1))


class Student:
    def __init__(self, path):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        self.mean, self.scale = checkpoint["mean"], checkpoint["scale"]
        if (
            checkpoint["format"] != "g1_cover_v1"
            or self.mean.ndim != 1
            or self.scale.shape != self.mean.shape
            or not torch.isfinite(self.mean).all()
            or not torch.isfinite(self.scale).all()
            or not (self.scale > 0.0).all()
            or not checkpoint["nets"]
        ):
            raise ValueError("Invalid recovery network")
        self.models = []
        for state in checkpoint["nets"]:
            net = scorer(len(self.mean))
            net.load_state_dict(state)
            self.models.append(net.eval())

    @torch.no_grad()
    def choose(self, p, projection, budget, threshold):
        candidates = [s for s in p.steps if 0.01 * s.ticks <= budget]
        if not candidates:
            return None
        yaw = p.frame.yaw if p.frame is not None else 0.0
        offsets = np.vstack([np.zeros(2), *[s.offset for s in candidates]]) @ rotation(yaw).T
        duration = np.array([0.0] + [0.01 * s.ticks for s in candidates])
        x = features(p.latest, projection, p.world_starts[0], int(p.hand == "right"), yaw, offsets, duration)
        z = ((torch.from_numpy(x) - self.mean) / self.scale).clamp(-5.0, 5.0)
        q = torch.stack([model(z)[:, 0] for model in self.models])
        q = q - q[:, 0:1]
        score = q.mean(0) - 0.45 * q.std(0, unbiased=False)
        if not torch.isfinite(score).all():
            raise ValueError("Non-finite off-ball score")
        k = int(score.argmax())
        return (candidates[k - 1], float(score[k])) if k and score[k] > threshold else None


class Reach:
    """Estimate which measured future paths the available motion library can cover."""

    def __init__(self, docs, steps):
        from scipy.spatial import cKDTree

        self.steps = steps
        self.times = np.r_[0.0, [s[0] for s in steps.values()]]
        self.offsets = np.vstack([np.zeros(2), *[s[1] for s in steps.values()]])
        lead = np.array([d["lead"] for d in docs]) * 0.01
        goals = np.array([d["point"] for d in docs], dtype=float)
        goals[:, :2] -= np.array([d["home"] for d in docs])
        poses = goals[None] + np.column_stack([self.offsets, np.zeros(len(self.offsets))])[:, None, :]
        first = self.times[:, None] + lead
        # Small set of conservative time bins. A motion in a bin must be
        # feasible at the lower edge of that bin, never after its deadline.
        self.trees = {}
        for tick in range(4, 61):
            valid = first <= tick * 0.05 + 1e-9
            if valid.any():
                self.trees[tick] = cKDTree(poses[valid])

    def teach(self, current, yaw, when, incoming, ticks):
        now = incoming["decision_s"]
        state = np.asarray(incoming["estimated_state"])
        if state[2] <= 0.013 or abs(state[3]) < 1.0e-6:
            return None
        air = Air(now, state[:3], state[3:], drag=incoming.get("decision_drag", DRAG))
        end, _ = air.fault()
        # The opponent may strike before the cover step finishes. The
        # receiving controller cannot abandon a move already in progress.
        delay = np.maximum(0.0, when + self.times[ticks] - now)
        t = np.arange(4, min(61, int((end - now) * 20 + 1.0e-6) + 1))
        if not len(t):
            return None
        path = air.state(now + t * 0.05)[:, :3]
        path[:, :2] = (path[:, :2] - current) @ rotation(yaw)
        centers = path[None, :, :] - np.column_stack([self.offsets[ticks], np.zeros(len(ticks))])[:, None, :]
        slots = t[None, :] - np.ceil(delay[:, None] * 20 - 1.0e-7).astype(int)
        error = np.full(slots.shape, np.inf)
        for idx in np.unique(slots):
            if idx in self.trees:
                a, b = np.nonzero(slots == idx)
                error[a, b] = self.trees[idx].query(centers[a, b], distance_upper_bound=0.76)[0]
        heights = path[:, 2]
        quality = np.exp(-0.5 * (error / 0.255) ** 2)
        score = quality.max(axis=1)
        smash = (quality * ((heights > 2.14) & (heights < 2.75))).max(axis=1)
        # Prefer a genuine overhead opportunity if reach is comparable.
        return score + 0.26 * smash - 0.035 * self.times[ticks]


def documents(paths):
    docs = {}
    for p in paths:
        data = Cycle.load(p)[1]
        if docs.keys() & data.keys():
            raise ValueError("Ambiguous motion names")
        docs.update(data)
    return docs


def training_rows(config, sources):
    model = Path(config["model"])
    motions = documents([model.parent / k for k in json.loads(model.read_text())["checkpoints"]])
    legs = documents(config["footwork"])
    banks = []
    for hand in ["left", "right"]:
        steps = {
            k: (0.01 * (d["lead"] + d["follow"]), np.subtract(d["finish_home"], d["home"]))
            for k, d in legs.items()
            if d["hand"] == hand
        }
        banks.append(Reach([d for d in motions.values() if d["hand"] == hand], steps))
    seen = set()
    for path in sources:
        with (path / "results.jsonl").open() as handle:
            for line in handle:
                row = json.loads(line)
                stances = row.get("stances")
                if not stances:
                    continue
                bases = np.asarray([s["start"] for s in stances], dtype=float)
                receive = row["decisions"]
                for i, prev in enumerate(receive[:-2]):
                    side = prev["side"]
                    name = prev.get("shot")
                    step = prev.get("step")
                    bank = banks[side]
                    if (
                        not name
                        or name not in motions
                        or (step and step not in bank.steps)
                        or prev.get("cover")
                    ):
                        break
                    yaw = stances[side]["yaw"]
                    doc = motions[name]
                    delta = np.subtract(doc["finish_home"], doc["home"])
                    if step:
                        delta += bank.steps[step][1]
                    bases[side] += rotation(yaw) @ delta
                    upcoming = receive[i + 2]
                    when = prev["free"] + 0.01 * WAIT
                    if (
                        "estimated_state" not in upcoming
                        or side != upcoming["side"]
                        or when >= upcoming["time"]
                        or "requested" not in prev
                        or prev["requested"][2] < 3.0
                    ):
                        continue
                    key = (row["seed"], i, tuple(np.round(upcoming["estimated_state"], 5)))
                    if key in seen:
                        continue
                    seen.add(key)
                    yield bank, side, prev, bases[side].copy(), yaw, upcoming, when, row["seed"]


def examples(config, sources):
    rows = list(training_rows(config, sources))
    if not rows:
        raise ValueError("No measured return flights")
    out = []
    for start in range(0, len(rows), 1024):
        batch = rows[start : start + 1024]
        # Keep each trajectory's own measured drag coefficient.
        points = np.array([r[2]["predicted"][:3] for r in batch])
        requests = np.array([r[2]["requested"] for r in batch])
        drag = np.array([r[2].get("decision_drag", DRAG) for r in batch])
        projected = project(points, requests, drag)
        for (bank, side, prev, current, yaw, upcoming, when, seed), estimate in zip(
            batch, projected, strict=True
        ):
            budget = min(0.65, estimate[2] - (when - prev["impact"]) - 0.13)
            ids = np.flatnonzero(bank.times <= budget)
            if len(ids) < 2:
                continue
            value = bank.teach(current, yaw, when, upcoming, ids)
            if value is None:
                continue
            offsets = bank.offsets[ids] @ rotation(yaw).T
            x = features(prev, estimate, current, side, yaw, offsets, bank.times[ids])
            out.append((x, value.astype("f"), seed))
        print("teachers", start + len(batch), len(out), flush=True)
    return out


def train(args):
    torch.set_num_threads(1)
    if args.epochs < 1:
        raise ValueError("Invalid epoch count")
    args.out.mkdir(exist_ok=False, parents=True)
    torch.manual_seed(args.seed)
    cfg = json.loads(args.preset.read_text())["config"]
    (args.out / "config.json").write_text(json.dumps(vars(args), default=str, indent=2))
    samples = examples(cfg, args.sources)
    if not samples:
        raise ValueError("No eligible off-ball decisions")
    count = max(len(x) for x, _, _ in samples)
    width = samples[0][0].shape[1]
    x = torch.zeros((len(samples), count, width))
    y = torch.zeros((len(samples), count))
    mask = torch.zeros_like(y, dtype=torch.bool)
    ids = torch.tensor([s for _, _, s in samples])
    for i, (features_, grade, _) in enumerate(samples):
        x[i, : len(features_)] = torch.from_numpy(features_)
        y[i, : len(grade)] = torch.from_numpy(grade - grade[0])
        mask[i, : len(grade)] = True
    np.savez_compressed(
        args.out / "samples.npz", x=x.numpy(), y=y.numpy(), mask=mask.numpy(), seed=ids.numpy()
    )
    train = (ids % 10) >= 2
    valid = ids % 10 == 1
    test = ids % 10 == 0
    if min(int(a.sum()) for a in (train, valid, test)) < 4:
        raise ValueError("Need more distinct points")
    # All variants and decisions of a launch stay in the same split.
    raw = x[train][mask[train]]
    mean = raw.mean(0)
    scale = raw.std(0).clamp_min(0.025)
    z = ((x - mean) / scale).clamp(-5.0, 5.0)

    def relative(net, t):
        q = net(z[t]).squeeze(-1)
        return q - q[:, :1]

    def objective(net, t):
        q = relative(net, t)
        return ((q - y[t]).square() * mask[t]).sum(1).div(mask[t].sum(1)).mean()

    models = []
    epochs = []
    for _ in range(4):
        net = scorer(width)
        opt = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0.024)
        ids_train = torch.where(train)[0]
        best = float("inf")
        for epoch in range(args.epochs):
            for j in torch.randperm(len(ids_train)).split(128):
                loss = objective(net, ids_train[j])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            with torch.no_grad():
                loss = float(objective(net, valid))
                if loss < best:
                    best = loss
                    state = {k: v.clone() for k, v in net.state_dict().items()}
                    at = epoch + 1
        net.load_state_dict(state)
        epochs.append(at)
        models.append(net.eval())
    torch.save(
        dict(format="g1_cover_v1", nets=[n.state_dict() for n in models], mean=mean, scale=scale),
        args.out / "policy.pt",
    )
    with torch.no_grad():
        estimates = torch.stack([relative(n, test) for n in models])
        q = estimates.mean(0) - 0.45 * estimates.std(0, unbiased=False)
        q = q.masked_fill(~mask[test], -torch.inf)
        value = y[test].masked_fill(~mask[test], -torch.inf)
        quality = {}
        for cutoff in [0.0, 0.015, 0.035, 0.07]:
            moved = q.amax(1) > cutoff
            choice = moved * q.argmax(1)
            realized = value[torch.arange(len(q)), choice]
            quality[cutoff] = dict(
                moved=int(moved.sum()),
                gain=float(realized.mean()),
                harms=int((realized < -0.02).sum()),
                helps=int((realized > 0.02).sum()),
            )
    metric = dict(
        samples=len(samples),
        members=epochs,
        width=width,
        splits=[int(a.sum()) for a in (train, valid, test)],
        seeds=[len(ids[a].unique()) for a in (train, valid, test)],
        oracle=float(value.amax(1).mean()),
        quality=quality,
    )
    print(metric, flush=True)
    (args.out / "metrics.json").write_text(json.dumps(metric, indent=2, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preset", type=Path, required=True)
    parser.add_argument("--sources", nargs="+", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=41766235)
    parser.add_argument("--epochs", type=int, default=40)
    train(parser.parse_args())
