"""Estimate the opponent's next support location from the sensed flight.

Supervision is the end of the last nominal approach at the other end of
the court. The deployed filter has no access to its identity, clock, pose
stream, movement library or instantaneous contact. Opening calibration,
a delayed flight and the student's own last motor request are sufficient.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .g1_cycle_partner import PartnerNet, cluster, last_plan, memory

SCALE = np.array([0.20, 0.20, 0.125], np.float32)


def target(docs, home, previous, now, side):
    """Label in the opponent frame, prior to the new decision."""
    from .g1_cycle_dagger import support

    if previous is None:
        return np.zeros(3, np.float32)
    position, until = support(docs, home, previous, now)
    return np.r_[(position - home) * [1 - 2 * side, 1], max(0.0, until * 0.01 - now)].astype(np.float32)


def recenter(feature, offset):
    """Change the intercept reference, preserving every measured world coordinate."""
    x = np.array(feature, dtype=np.float32, copy=True)
    off = np.asarray(offset, dtype=np.float32)
    if x.shape != (len(x), 57) or off.shape != (len(x), 2) or not np.isfinite(off).all():
        raise ValueError("Temporal features and a finite horizontal offset are required")
    c, s = np.cos(x[:, 12]), np.sin(x[:, 12])
    signed = np.stack([c * off[:, 0] - s * off[:, 1], s * off[:, 0] + c * off[:, 1]], axis=1)
    x[:, 10:12] += signed
    x[:, 13:15] += signed
    x[:, 29:31] -= off
    x[:, 37:39] -= off
    x[:, 45:47] -= off * x[:, 43:44]
    return x


def collect(sources, docs):
    rows = []
    seen = set()
    homes = [np.asarray(next(d["home"] for d in docs.values() if d["hand"] == h)) for h in ("left", "right")]
    for source in sources:
        cfg = json.loads((source / "summary.json").read_text())["config"]
        if not cfg.get("relative_starts") or not cfg.get("position_sensor") or cfg.get("opponent_front"):
            raise ValueError("Need relative starts, standard initial stances and measured shuttle positions")
        openings = json.loads(Path(cfg["test_goals"]).read_text()) if cfg.get("test_goals") else docs
        with (source / "results.jsonl").open() as stream:
            for line in stream:
                game = json.loads(line)
                base = homes.copy()
                first = openings[game["key"]]
                base[int(first["hand"] == "right")] = np.asarray(first["home"])
                history = [None, None]
                for index, e in enumerate(game["decisions"]):
                    if "decision_s" not in e:
                        continue
                    side = e["side"]
                    previous = history[1 - side]
                    own = history[side]
                    if e["shot"]:
                        history[side] = e
                    if not index or not previous:
                        continue
                    pose = game["stances"][1 - side]
                    at = e["decision_s"]
                    x = memory(
                        side,
                        np.r_[pose["start"], pose["yaw"]],
                        e["estimated_state"],
                        at - e["time"],
                        e["decision_drag"],
                        False,
                        e["time"],
                        last_plan(own),
                    )
                    hx = np.r_[np.float32(1 - 2 * side), x]
                    y = target(docs, base[1 - side], previous, at, side)
                    seed = game["seed"]
                    key = (seed, index, hx.tobytes(), y.tobytes())
                    if key in seen:
                        continue
                    seen.add(key)
                    rows.append((hx, y, seed))
    if not rows:
        raise ValueError("No measured returns")
    return tuple(np.stack(a) for a in zip(*rows, strict=True))


def make_label(x, y, direct=False):
    # Predict the offset from the back-projected hit, an approximately
    # translation-invariant quantity for a given recovery movement.
    a = y.copy()
    if not direct:
        a[:, :2] -= x[:, 9:11]
    return a / SCALE


def decode(x, pos, direct=False):
    pred = pos * SCALE
    if not direct:
        pred[:, :2] += x[:, 9:11]
    pred[:, 2] = np.clip(pred[:, 2], 0.0, 4.0)
    return pred


def score(y, pred):
    diff = np.linalg.norm(y[:, :2] - pred[:, :2], axis=1)
    duration = np.abs(y[:, 2] - pred[:, 2])
    d = np.linalg.norm(y[:, :2], axis=1)
    return dict(
        n=len(diff),
        mean_m=float(diff.mean()),
        median_m=float(np.median(diff)),
        p90_m=float(np.quantile(diff, 0.9)),
        below_10cm=float(np.mean(diff < 0.1)),
        mean_s=float(duration.mean()),
        moved=int((d > 0.15).sum()),
        moved_ok=int(((d > 0.15) & (diff < 0.10)).sum()),
        stationary_ok=int(((d < 0.05) & (diff < 0.10)).sum()),
    )


class Observer:
    def __init__(self, data):
        if data["version"] != 1 or len(data["mean"]) != 29:
            raise ValueError("Bad court observer")
        self.mean, self.std, self.centres = data["mean"], data["std"], data["centres"]
        self.direct = data.get("direct", False)
        self.models = []
        for s in data["states"]:
            net = PartnerNet(29, data["hidden"], len(self.centres))
            net.load_state_dict(s)
            self.models.append(net.eval())

    @torch.inference_mode()
    def predict(self, x):
        data = torch.from_numpy(x)
        z = ((data - self.mean) / self.std).clamp(-6, 6)
        logit, delta = zip(*(net(z) for net in self.models), strict=True)
        p = torch.stack(logit).softmax(-1)
        prob = p.mean(0)
        residual = (torch.stack(delta)[..., :3] * p[..., None]).mean(0) / prob[..., None].clamp_min(1e-8)
        guesses = self.centres + residual.clamp(-2, 2)
        # Nearby modes should be combined. Avoid interpolating two widely
        # separated candidate stances into a physically implausible midpoint.
        best = guesses[torch.arange(len(prob)), prob.argmax(1)]
        dist = ((guesses - best[:, None])[:, :, :2]).square().sum(-1)
        weight = prob * torch.exp(-0.72 * dist)
        mean = (weight[..., None] * guesses).sum(1) / weight.sum(1, keepdim=True).clamp_min(1e-8)
        return decode(x, mean.numpy(), self.direct)

    def transform(self, feature):
        if feature.shape != (len(feature), 57):
            raise ValueError("Only the temporal student can use a court observer")
        estimate = np.zeros((len(feature), 3), np.float32)
        # The boolean opening indicator is known from the start of the point.
        valid = feature[:, 36] < 0.5
        ids = np.flatnonzero(valid)
        for start in range(0, len(ids), 1024):
            batch = ids[start : start + 1024]
            hx = np.column_stack([feature[batch, 0], feature[batch, 29:]])
            estimate[batch] = self.predict(hx)
        shift = estimate[:, :2]
        x = recenter(feature, shift)
        return np.column_stack((x, estimate[:, 2])), shift


def fit(args):
    torch.set_num_threads(1)
    if args.dataset:
        if args.model or args.sources:
            raise ValueError("Choose either trajectories or a saved dataset")
        with np.load(args.dataset, allow_pickle=False) as z:
            x, y, seed = [z[k] for k in ("inputs", "labels", "seed")]
            if not np.array_equal(z["valid"], seed % 7 == 3):
                raise ValueError("Changed observer split")
    else:
        from .g1_cycle import Cycle

        if not args.model or not args.sources:
            raise ValueError("Need --model and --sources")
        _, docs = Cycle.load(args.model)
        x, y, seed = collect(args.sources, docs)
    if (
        x.shape != (len(seed), 29)
        or y.shape != (len(seed), 3)
        or seed.shape != (len(seed),)
        or seed.dtype.kind not in "iu"
        or not all(v.dtype == np.float32 and np.isfinite(v).all() for v in (x, y))
        or min(args.members, args.hidden, args.modes, args.epochs) < 1
    ):
        raise ValueError("Invalid observer dataset or size")
    valid = seed % 7 == 3
    if not valid.any() or valid.all():
        raise ValueError("Need separate training and validation launches")
    args.out.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(args.out / "samples.npz", inputs=x, labels=y, seed=seed, valid=valid)
    (args.out / "config.json").write_text(json.dumps(vars(args), indent=2, default=str))
    labels = make_label(x, y, args.direct)
    centres = torch.from_numpy(cluster(labels[~valid], args.modes, np.random.default_rng(args.seed)))
    z = torch.from_numpy(x)
    mu = z[~valid].mean(0)
    sigma = z[~valid].std(0, unbiased=False).clamp_min(0.035)
    z = ((z - mu) / sigma).clamp(-6, 6)
    train = torch.from_numpy(np.flatnonzero(~valid))
    validation = torch.from_numpy(np.flatnonzero(valid))
    diff = torch.from_numpy(labels)[:, None] - centres
    cls = diff.square().sum(-1).argmin(1)
    pack = dict(
        version=1, mean=mu, std=sigma, centres=centres, hidden=args.hidden, states=[], direct=args.direct
    )
    reports = []
    for i in range(args.members):
        torch.manual_seed(args.seed + 937 * i)
        model = PartnerNet(29, args.hidden, len(centres))
        opt = torch.optim.AdamW(model.parameters(), lr=0.0035, weight_decay=0.016)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs, eta_min=0.00018)
        best = float("inf")
        for epoch in range(1, args.epochs + 1):
            for idx in train[torch.randperm(len(train))].split(384):
                a = z[idx]
                logits, offset = model(a + 0.016 * torch.randn_like(a))
                k = cls[idx]
                reg = nn.functional.smooth_l1_loss(offset[torch.arange(len(idx)), k, :3], diff[idx, k])
                loss = nn.functional.cross_entropy(logits, k) + 4.8 * reg
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.3, error_if_nonfinite=True)
                opt.step()
            sched.step()
            if epoch % 4 == 0 or epoch == args.epochs:
                with torch.no_grad():
                    logits, offset = model(z[validation])
                    j = logits.argmax(1)
                    delta = offset[torch.arange(len(j)), j, :3].clamp(-2.0, 2.0)
                    pred = centres[j] + delta
                    d = score(y[valid], decode(x[valid], pred.numpy(), args.direct))
                    cost = d["mean_m"] + 0.30 * d["mean_s"] - 0.08 * d["below_10cm"]
                    if cost < best:
                        best = cost
                        record = dict(epoch=epoch, member=i, **d)
                        state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        pack["states"].append(state)
        reports.append(record)
        print(record, flush=True)
    torch.save(pack, args.out / "observer.pt")
    pred = Observer(pack).predict(x[valid])
    metrics = dict(
        train=len(train),
        valid=len(validation),
        seeds=len(np.unique(seed)),
        train_seeds=len(np.unique(seed[~valid])),
        valid_seeds=len(np.unique(seed[valid])),
        baseline=score(y[valid], np.zeros_like(pred)),
        observer=score(y[valid], pred),
        members=reports,
    )
    (args.out / "metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=False))
    print(metrics["observer"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sources", type=Path, nargs="+")
    p.add_argument("--model", type=Path)
    p.add_argument("--dataset", type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument(
        "--direct", action="store_true", help="Regress the displacement from the opening calibration"
    )
    p.add_argument("--members", type=int, default=4)
    p.add_argument("--hidden", type=int, default=96)
    p.add_argument("--modes", type=int, default=44)
    p.add_argument("--epochs", type=int, default=64)
    p.add_argument("--seed", type=int, default=718319)
    fit(p.parse_args())
