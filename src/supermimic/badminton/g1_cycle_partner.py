"""Distil rally intentions from a partner-aware teacher.

The teacher can inspect the receiver's available skills. The student only
sees a pre-serve position and heading, the hitter's planned motion parameters
and a causal flight forecast. Neither receives a realized landing point.
Only the training loader interprets a teacher's selected flight duration.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .g1_cycle_rk import flight, shoot

# Joint clusters over the intended intercept and flight duration.  Time
# matters: identical 3-D targets can be reached by a clear or a drive.
SPREAD = np.array([0.27, 0.23, 0.14, 0.105], float)


def axes(side, yaw):
    sign = 1.0 - 2.0 * side
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[sign * c, sign * s], [-s, c]])


def encode(side, forecast, doc, opponent, remaining, gap):
    sign = 1.0 - 2.0 * int(side)
    direction = np.array([sign, 1.0, 1.0])
    pos = np.asarray(forecast[:3]) * direction
    speed = np.asarray(forecast[3:]) * direction
    outgoing = np.asarray(doc["outgoing"]) * direction
    before = np.array(doc["point"]) - np.r_[doc["home"], 0.0]
    after = np.subtract(doc["finish_home"], doc["home"])
    other = np.asarray(opponent[:2]) * direction[:2]
    return np.r_[
        sign,
        pos,
        speed,
        outgoing,
        other,
        opponent[2] * sign,
        other - pos[:2],
        before * direction,
        after * direction[:2],
        doc["lead"] * 0.01,
        doc["follow"] * 0.01,
        remaining,
        gap,
        np.linalg.norm(outgoing),
        np.linalg.norm(before[:2]),
        outgoing[2] < 0.0,
        outgoing[2] > 14.0,
        np.linalg.norm(outgoing) > 34.0,
    ].astype(np.float32)


def arrival_context(side, pose, estimate, elapsed, drag, opening):
    """Approximate the previous contact from the delayed filter estimate.

    Invert drag locally with a bounded constant-direction approximation.
    This backwards estimate is only an input to the intent model. Existing
    forecasting and physical flight are not affected.
    """
    x = np.asarray(estimate, float)
    if x.shape != (6,) or not np.isfinite(x).all() or not 0 <= elapsed <= 1.1 or not 0 < drag < 1:
        raise ValueError("Invalid observation at decision time")
    a = axes(side, pose[2])
    offset = np.r_[a @ (x[:2] - pose[:2]), x[2]]
    v = np.r_[a @ x[3:5], x[5]]
    t = float(elapsed)
    d = min(0.88, float(drag) * t * np.linalg.norm(v))
    factor = -np.log1p(-d) / d if d > 1.0e-8 else 1.0
    origin = offset - v * t * factor
    origin[2] -= 4.905 * t * t
    return np.r_[offset, v, t, float(opening), origin].astype(np.float32)


def last_plan(entry):
    """Copy only the player's own earlier 3-D forecast, command and chosen time."""
    if entry is None or "requested" not in entry:
        return None
    return (
        np.asarray(entry["predicted"][:3], float).copy(),
        np.asarray(entry["requested"], float).copy(),
        float(entry["impact"]),
    )


def memory(side, pose, estimate, elapsed, drag, opening, now, last):
    """Derive context from a measured return and the player's previous request.

    'now' is the start of this flight at the sensor boundary. The backward
    estimate is bounded because inverting drag amplifies position noise.
    No measured strike velocity or opponent intent is available.
    """
    from .video_flight import rk4

    if not np.isfinite(now) or (last is not None and opening):
        raise ValueError("Invalid memory at launch")
    first = arrival_context(side, pose, estimate, elapsed, drag, opening)
    axes2 = axes(side, pose[2])

    def vec(x):
        return np.r_[axes2 @ x[:2], x[2]]

    def coord(x):
        return np.r_[axes2 @ (x[:2] - pose[:2]), x[2]]

    point = np.asarray(estimate[:3], float).copy()
    speed = np.asarray(estimate[3:], float).copy()
    steps = max(1, round(elapsed * 100))
    for _ in range(steps):
        delta, speed = rk4(speed, -elapsed / steps, drag)
        point += delta
        speed *= min(1.0, 96.0 / max(1.0, np.linalg.norm(speed)))
    measured = np.r_[first[:8], coord(point), vec(speed)]
    earlier = np.zeros(14)
    if last is not None:
        p, v, t = last
        duration = now - t
        if not 0 <= duration <= 6.0 or np.shape(p) != (3,) or np.shape(v) != (3,):
            raise ValueError("Only a previous motion of this player is allowed")
        shift, end = flight(v, duration, k=drag, steps=24)
        predicted = p + shift
        earlier = np.r_[1.0, duration, coord(predicted), vec(end), vec(point - predicted), vec(v)]
    context = np.r_[measured, earlier]
    if context.shape != (28,) or not np.isfinite(context).all():
        raise ValueError("Invalid shuttle history")
    return context.astype(np.float32)


def intended_position(side, pose, local):
    point = local[:3].copy()
    point[:2] = np.asarray(pose[:2]) + axes(side, pose[2]).T @ point[:2]
    return point


def jump_credit(game, i):
    """Bonus for demonstrated transitions into an actual complete jump."""
    for delay, bonus in ((1, 1.0), (2, 0.35)):
        at = i + delay
        if at < game["nets"] and at < len(game["cycles"]):
            stroke = game["cycles"][at]
            if stroke.get("legal") and stroke.get("bilateral_cycle"):
                return bonus
    return 0.0


def examples(sources, docs, credit=0.0, context=False, temporal=False):
    positions = []
    vel = []
    ticks = []
    shifts = []
    matrices = []
    scatter = []
    inputs = []
    seeds = []
    weights = []
    seen = set()
    games = 0
    for src in sources:
        config = json.loads((src / "summary.json").read_text())["config"]
        if config["play"] not in ("pressure", "tempo") or not config.get("position_sensor"):
            raise ValueError("Need position-sensed cooperative teacher decisions")
        with (src / "results.jsonl").open() as stream:
            for line in stream:
                game = json.loads(line)
                if not game.get("stances"):
                    continue
                games += 1
                for i, entry in enumerate(game["decisions"]):
                    name = entry.get("shot")
                    aim = entry.get("aim") or {}
                    if name not in docs or not aim.get("flight") or "decision_s" not in entry:
                        continue
                    chosen = entry.get("nominal_request", entry["requested"])
                    seed = game["seed"]
                    label = (seed, i, name, *entry["predicted"], *chosen)
                    if label in seen:
                        continue
                    seen.add(label)
                    side = entry["side"]
                    stance = game["stances"][1 - side]
                    pose = np.r_[stance["start"], stance["yaw"]]
                    contact = entry["predicted"]
                    inputs.append(
                        encode(
                            side,
                            contact,
                            docs[name],
                            pose,
                            entry["impact"] - entry["decision_s"],
                            entry["gap"],
                        )
                    )
                    if temporal:
                        prev = game["decisions"][i - 2] if i >= 2 else None
                        if prev is not None and prev["side"] != side:
                            raise ValueError("Inconsistent sides in point history")
                        hx = memory(
                            side,
                            pose,
                            entry["estimated_state"],
                            entry["decision_s"] - entry["time"],
                            entry["decision_drag"],
                            i == 0,
                            entry["time"],
                            last_plan(prev),
                        )
                        inputs[-1] = np.concatenate([inputs[-1], hx])
                    elif context:
                        previous = arrival_context(
                            side,
                            pose,
                            entry["estimated_state"],
                            entry["decision_s"] - entry["time"],
                            entry["decision_drag"],
                            i == 0,
                        )
                        inputs[-1] = np.concatenate([inputs[-1], previous])
                    positions.append(contact[:3])
                    vel.append(chosen)
                    ticks.append(aim["flight"])
                    shifts.append(pose[:2])
                    matrices.append(axes(side, pose[2]))
                    scatter.append(aim.get("offset", [0.0, 0.0, 0.0]))
                    seeds.append(seed)
                    # Future information is used only to reweight supervision.
                    # Limit the influence of nearly periodic points.
                    more = game["nets"] - i
                    weights.append(
                        (0.55 + 0.45 * (more >= 1) + 0.56 * (more >= 2) + 0.4 * (more >= 4))
                        * (1.0 + credit * jump_credit(game, i) if credit else 1.0)
                        / max(1.0, np.sqrt(len(game["decisions"]) / 12))
                    )
    if not inputs:
        raise ValueError("No usable teacher flights")
    delta = flight(np.asarray(vel), np.asarray(ticks), steps=32)[0]
    targets = delta + np.asarray(positions) - np.asarray(scatter)
    targets[:, :2] = np.einsum("nij,nj->ni", np.asarray(matrices), targets[:, :2] - np.asarray(shifts))
    y = np.c_[targets, ticks] / SPREAD
    return np.stack(inputs), y.astype("f"), np.asarray(seeds), np.asarray(weights, dtype="f"), games


def cluster(y, k, generator):
    """Fit anchors on the training split only, using squared distances."""
    if len(y) < k:
        raise ValueError("Insufficient targets for clustering")
    chosen = [y[generator.integers(len(y))]]
    best = np.full(len(y), np.inf)
    for _ in range(1, k):
        best = np.minimum(best, ((y - chosen[-1]) ** 2).sum(1))
        if best.max() < 1.0e-7:
            break
        chosen.append(y[generator.choice(len(y), p=best / best.sum())])
    centres = np.stack(chosen)
    for _ in range(22):
        cost = ((y[:, None] - centres) ** 2).sum(2)
        ids = cost.argmin(1)
        updated = np.stack([y[ids == i].mean(0) if (ids == i).any() else c for i, c in enumerate(centres)])
        if np.allclose(updated, centres, atol=1.0e-5):
            break
        centres = updated
    return centres


class PartnerNet(nn.Module):
    def __init__(self, width, units, count):
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Linear(width, units),
            nn.LayerNorm(units),
            nn.SiLU(),
            nn.Linear(units, units),
            nn.LayerNorm(units),
            nn.SiLU(),
            nn.Linear(units, units),
            nn.SiLU(),
        )
        self.classify = nn.Linear(units, count)
        self.shift = nn.Linear(units, count * 4)

    def forward(self, x):
        hidden = self.trunk(x)
        return self.classify(hidden), self.shift(hidden).reshape(len(x), -1, 4)


def aggregate(paths):
    """Join separately collected examples while preserving per-point validation."""
    parts = []
    games = 0
    keys = ("inputs", "labels", "seed", "weight")
    for path in paths:
        with np.load(path, allow_pickle=False) as data:
            row = [data[k] for k in keys]
            x, y, seed, weight = row
            if not np.array_equal(data["valid"], seed % 7 == 3):
                raise ValueError("Changed validation groups")
            if seed.ndim != 1 or seed.dtype.kind not in "iu" or not len(seed):
                raise ValueError("Bad example seeds")
            if (
                x.ndim != 2
                or len(x) != len(seed)
                or y.shape != (len(seed), 4)
                or weight.shape != seed.shape
                or not (weight > 0).all()
                or not all(v.dtype == np.float32 and np.isfinite(v).all() for v in [x, y, weight])
            ):
                raise ValueError("Bad demonstration or student examples")
            if any(np.intersect1d(seed, other[2]).size for other in parts):
                raise ValueError("Use independent points for additional student datasets")
            parts.append(row)
            games += int(data["games"])
    if not parts or len({x[0].shape[1] for x in parts}) != 1:
        raise ValueError("Missing or inconsistent input dimensions")
    return (*[np.concatenate(values) for values in zip(*parts, strict=True)], games)


def train(args):
    from .g1_cycle import Cycle

    torch.set_num_threads(1)
    if min(args.epochs, args.hidden, args.modes, args.members) < 1:
        raise ValueError("Invalid model size")
    credit = getattr(args, "jump_credit", 0.0)
    if not 0 <= credit <= 12.0:
        raise ValueError("Invalid demonstration bonus")
    if getattr(args, "dataset", None):
        if credit:
            raise ValueError("A training dataset already contains demonstration weights")
        if args.model or args.samples:
            raise ValueError("Choose a training dataset or teacher runs")
        x, y, seed, weight, games = aggregate([args.dataset, *(getattr(args, "append_data", None) or [])])
    else:
        if getattr(args, "append_data", None):
            raise ValueError("Use --append-data alongside a base --dataset")
        if not args.model or not args.samples:
            raise ValueError("Provide --dataset or both --model and --samples")
        _, docs = Cycle.load(args.model)
        x, y, seed, weight, games = examples(
            args.samples, docs, credit, getattr(args, "context", False), getattr(args, "memory", False)
        )
    if (
        seed.ndim != 1
        or seed.dtype.kind not in "iu"
        or x.shape not in ((len(seed), 29), (len(seed), 40), (len(seed), 57))
        or y.shape != (len(seed), 4)
        or weight.shape != (len(seed),)
        or not (weight > 0).all()
        or not all(np.isfinite(v).all() and v.dtype == np.float32 for v in (x, y, weight))
    ):
        raise ValueError("Bad partner training dataset")
    valid = (seed % 7) == 3
    args.out.mkdir(parents=True, exist_ok=False)
    if not valid.any() or valid.all():
        raise ValueError("Training and validation launches must be disjoint")
    raw_x, raw_y = x, y
    observer = None
    if getattr(args, "observer", None):
        from .g1_cycle_observer import Observer

        observer = torch.load(args.observer, map_location="cpu", weights_only=True)
        # The same measured estimate is used to center labels, train the actor,
        # and restore world targets at deployment. Never center on truth.
        x, offset = Observer(observer).transform(x)
        y = y.copy()
        y[:, :2] -= offset / SPREAD[:2]
    rng = np.random.default_rng(args.seed)
    centres = torch.from_numpy(cluster(y[~valid], args.modes, rng))
    width = x.shape[1]
    z = torch.from_numpy(x)
    y = torch.from_numpy(y)
    mean = z[~valid].mean(0)
    std = z[~valid].std(0).clamp_min(0.035)
    z = ((z - mean) / std).clamp(-6, 6)
    weight = torch.from_numpy(weight)
    train_ids = torch.from_numpy(np.flatnonzero(~valid))
    evaluation = torch.from_numpy(np.flatnonzero(valid))
    error = y[:, None] - centres
    label = error.square().sum(2).argmin(1)
    states = []
    reports = []
    for member in range(args.members):
        torch.manual_seed(args.seed + member * 34943)
        net = PartnerNet(width, args.hidden, len(centres))
        optimizer = torch.optim.AdamW(net.parameters(), lr=0.00315, weight_decay=0.018)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs, eta_min=0.00018)
        best = float("inf")
        for epoch in range(1, args.epochs + 1):
            order = train_ids[torch.randperm(len(train_ids))]
            for ids in order.split(384):
                zz = z[ids]
                logits, offset = net(zz + torch.randn_like(zz) * 0.022)
                take = label[ids]
                ix = torch.arange(len(ids))
                reg = nn.functional.smooth_l1_loss(offset[ix, take], error[ids, take], reduction="none").sum(
                    1
                )
                loss = nn.functional.cross_entropy(logits, take, reduction="none")
                cost = ((loss + 1.85 * reg) * weight[ids]).mean()
                optimizer.zero_grad(set_to_none=True)
                cost.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 1.3, error_if_nonfinite=True)
                optimizer.step()
            scheduler.step()
            if epoch % 4 == 0 or epoch == args.epochs:
                with torch.no_grad():
                    logits, correction = net(z[evaluation])
                    picked = logits.argmax(1)
                    forecast = centres[picked] + correction[torch.arange(len(picked)), picked]
                    diff = (forecast - y[evaluation]) * torch.as_tensor(SPREAD)
                    norm = diff[:, :3].norm(dim=1)
                    accurate = ((norm < 0.15) & (diff[:, 3].abs() < 0.06)).float().mean()
                    val = float(nn.functional.cross_entropy(logits, label[evaluation]) - 0.4 * accurate)
                    if val < best:
                        best = val
                        state = {k: v.detach().clone() for k, v in net.state_dict().items()}
                        report = dict(
                            member=member,
                            epoch=epoch,
                            loss=val,
                            accurate=float(accurate),
                            median_m=float(norm.median()),
                            median_s=float(diff[:, 3].abs().median()),
                            mode_accuracy=float((picked == label[evaluation]).float().mean()),
                        )
        print(json.dumps(report), flush=True)
        reports.append(report)
        states.append(state)
    metrics = dict(
        games=games,
        seeds=len(np.unique(seed)),
        train=len(train_ids),
        valid=len(evaluation),
        train_seeds=len(np.unique(seed[~valid])),
        valid_seeds=len(np.unique(seed[valid])),
        modes=len(centres),
        members=reports,
    )
    (args.out / "metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=False))
    (args.out / "config.json").write_text(json.dumps(vars(args), indent=2, default=str))
    np.savez_compressed(
        args.out / "samples.npz",
        inputs=raw_x,
        labels=raw_y,
        seed=seed,
        valid=valid,
        weight=weight.numpy(),
        games=games,
    )
    torch.save(
        dict(
            version=1,
            mean=mean,
            std=std,
            centres=centres,
            hidden=args.hidden,
            states=states,
            **({"observer": observer} if observer is not None else {}),
        ),
        args.out / "actor.pt",
    )


class Partner:
    """Choose a requested return with no link to the opponent controller."""

    def __init__(self, path, limit=5, residual=1.0):
        data = torch.load(path, map_location="cpu", weights_only=True)
        if data["version"] != 1 or not 1 <= limit <= 16 or not 0.0 <= residual <= 1.0:
            raise ValueError("Invalid aiming model or beam size")
        self.mean, self.std, self.centres = data["mean"], data["std"], data["centres"]
        if len(self.mean) not in (29, 40, 57, 58) or (len(self.mean) == 58) != ("observer" in data):
            raise ValueError("Unsupported intent inputs")
        self.context = len(self.mean) != 29
        self.temporal = len(self.mean) in (57, 58)
        self.observer = None
        if "observer" in data:
            from .g1_cycle_observer import Observer

            self.observer = Observer(data["observer"])
        self.limit = limit
        self.residual = residual
        self.members = []
        for state in data["states"]:
            net = PartnerNet(len(self.mean), data["hidden"], len(self.centres))
            net.load_state_dict(state)
            self.members.append(net.eval())

    @torch.inference_mode()
    def predict(self, feature):
        offset = None
        if getattr(self, "observer", None) is not None:
            feature, offset = self.observer.transform(feature)
        x = torch.from_numpy(feature)
        x = ((x - self.mean) / self.std).clamp(-6.0, 6.0)
        logit, shift = zip(*(net(x) for net in self.members), strict=True)
        beliefs = torch.stack(logit).softmax(-1)
        probs = beliefs.mean(0)
        residual = (beliefs[..., None] * torch.stack(shift)).mean(0) / probs[..., None].clamp_min(1.0e-7)
        local = self.centres + self.residual * residual.clamp(-1.5, 1.5)
        points = local.numpy() * SPREAD
        if offset is not None:
            points[:, :, :2] += offset[:, None]
        return probs.numpy(), points

    def choose(self, side, doc, pose, forecast, remaining, gap, incoming=None):
        return next(
            self.propose(side, doc, pose, forecast, remaining, gap, incoming),
            (np.array(doc["outgoing"]), None),
        )

    def propose(self, side, doc, pose, forecast, remaining, gap, incoming=None):
        x = encode(side, forecast, doc, pose, remaining, gap)
        if getattr(self, "context", False):
            if np.shape(incoming) != (28 if getattr(self, "temporal", False) else 11,):
                raise ValueError("This intent model needs an observed flight context")
            x = np.concatenate([x, np.asarray(incoming, np.float32)])
        probs, local = self.predict(x[None])
        order = np.argsort(-probs[0])[: self.limit]
        base = np.asarray(doc["outgoing"])
        fast = np.linalg.norm(base) > 34.0
        cap = (5.6 if fast else 3.6) * 1.65
        for rank, i in enumerate(order):
            target = local[0, i]
            point = intended_position(side, pose, target)
            t = float(target[3])
            if not 0.3 < t < 2.3 or point[2] < 0.15 or (1 - 2 * side) * point[0] < 0.3:
                continue
            try:
                velocity = shoot(point - forecast[:3], t, steps=32)
            except (ValueError, np.linalg.LinAlgError):
                continue
            if np.linalg.norm(velocity - base) > cap:
                continue
            yield (
                velocity,
                dict(
                    style="student",
                    flight=t,
                    cluster=int(i),
                    rank=rank,
                    confidence=float(probs[0, i]),
                    predicted_intercept=point,
                ),
            )
        # Leave other directional correction methods available for an
        # out-of-distribution sample. Never call the cooperative teacher.
        return


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--samples", nargs="+", type=Path)
    p.add_argument("--model", type=Path)
    p.add_argument("--dataset", type=Path)
    p.add_argument("--observer", type=Path, help="Predict the opponent's support from measured returns")
    p.add_argument("--append-data", type=Path, nargs="+", help="Independent relabeled student episodes")
    context = p.add_mutually_exclusive_group()
    context.add_argument("--context", action="store_true", help="Include the delayed arrival estimate")
    context.add_argument(
        "--memory", action="store_true", help="Condition on this flight and the actor's previous request"
    )
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--members", type=int, default=4)
    p.add_argument("--epochs", type=int, default=80)
    p.add_argument("--modes", type=int, default=62)
    p.add_argument("--hidden", type=int, default=112)
    p.add_argument("--seed", type=int, default=883121)
    p.add_argument(
        "--jump-credit",
        type=float,
        default=0.0,
        help="Upweight teacher requests followed by an observed jump",
    )
    train(p.parse_args())
