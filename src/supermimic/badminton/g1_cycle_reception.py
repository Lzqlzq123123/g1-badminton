"""Learn action quality from executed exchanges using local reach geometry.

The input ends at the decision. Neither the opponent's future movement nor
simulated contact/landing records enter the actor. The labels are computed
offline from the two motors' physical outcomes.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .g1_cycle_cover_fit import documents, rotation
from .g1_cycle_duel import project

LABELS = (
    "legal",
    "safe_return",
    "jump",
    "run",
    "reply",
    "reply_jump",
    "reply_run",
    "third",
    "fourth",
    "both_standing",
    "won",
    "racket_limit",
)
DEFAULT = (1.25, 3.5, 2.3, 0.76, 2.35, 2.0, 1.15, 1.25, 0.55, 1.12, 1.35, -1.6)


def describe(side, home, yaw, opponent, doc, step, incoming, wait, drag):
    """Proprioceptive goal error just before calling the stroke controller."""
    R = rotation(yaw)
    sign = 1.0 - 2.0 * side
    m = np.array([sign, 1.0, 1.0])
    at = np.asarray(incoming, dtype=float)
    visual = at[:3].copy()
    visual[:2] = (visual[:2] - home) @ R
    relative = np.asarray(doc["point"], float).copy()
    relative[:2] -= doc["home"]
    relative[:2] += step[1]
    nominal = np.asarray(doc["outgoing"], float)
    velocity = at[3:].copy()
    velocity[:2] = velocity[:2] @ R
    error = visual - relative
    closes = velocity - np.asarray(doc["incoming"])
    depth = step[0]
    t, s = doc["lead"] * 0.01, doc["follow"] * 0.01
    own = np.asarray(home) * m[:2]
    other = np.asarray(opponent) * m[:2]
    dev = error * m
    goal = relative * m
    direction = np.subtract(doc["finish_home"], doc["home"]) * m[:2]
    speed = velocity * m
    target = nominal * m
    state = np.r_[
        sign,
        own,
        other,
        sign * np.sin(yaw),
        at[:3] * m,
        speed,
        target,
        goal,
        dev,
        closes * m,
        step[1] * m[:2],
        direction,
        depth,
        t,
        s,
        wait,
        wait - depth - t,
        drag,
        np.linalg.norm(error),
        np.linalg.norm(closes),
        np.linalg.norm(velocity),
        np.linalg.norm(relative[:2]),
        np.linalg.norm(step[1]),
        np.linalg.norm(target),
        np.abs(error),
        dev * speed,
    ]
    return state


def assemble(static, requests, landing):
    """Batch the direction choices of all feasible approaches."""
    n = len(requests)
    if not n or static.ndim != 2 or len(static) != n or requests.shape != (n, 3) or landing.shape != (n, 4):
        raise ValueError("Mismatched action features")
    sign = static[:, 0]
    m = np.column_stack([sign, np.ones((n, 2))])
    sin = sign * static[:, 5]
    cos = np.sqrt(np.maximum(0.0, 1.0 - sin * sin))
    ux, uy, uz = requests.T
    v = np.column_stack([ux * cos + uy * sin, uy * cos - ux * sin, uz]) * m
    correction = v - static[:, 12:15]
    goal = landing[:, :2] * m[:, :2]
    diff = goal - static[:, 3:5]
    wall = np.minimum(6.7 - goal[:, 0], 2.59 - np.abs(goal[:, 1]))
    radius = np.linalg.norm(diff, axis=1)
    out = np.column_stack(
        [
            static,
            v,
            correction,
            np.abs(correction),
            np.linalg.norm(correction, axis=1),
            goal,
            landing[:, 2:],
            diff,
            wall,
            radius,
            radius / np.maximum(0.1, landing[:, 2]),
            np.linalg.norm(v, axis=1),
        ]
    )
    if not np.isfinite(out).all():
        raise ValueError("Nonfinite proposal")
    return out.astype("f")


def outcomes(row, i):
    events = row["cycles"]
    side = row["decisions"][i]["side"]
    censored = row["fault"] == "end"

    def event(j, condition):
        if j >= len(events):
            return -1.0 if censored else 0.0
        e = events[j]
        if e["side"] != (side + j - i) % 2:
            raise ValueError("Expected alternating physical contacts")
        return float(e.get("legal", False) and condition(e))

    def legal(e):
        return True

    def jump(e):
        return bool(e.get("bilateral_cycle"))

    def run(e):
        return e.get("approach_m", 0.0) >= 0.8 and e.get("stable", False)

    winner = row.get("winner")
    quality = -1.0
    if row.get("motor_audit"):
        a = row["motor_audit"][side]
        d = row["decisions"][i]
        if a["joint_excess_rad"] <= 0.10:
            quality = 0.0
        elif d["start"] <= a["at_s"] < d["free"]:
            quality = 1.0
    return np.asarray(
        [
            event(i, legal),
            event(i, lambda e: e.get("stable", False)),
            event(i, jump),
            event(i, run),
            event(i + 1, legal),
            event(i + 1, jump),
            event(i + 1, run),
            event(i + 2, legal),
            event(i + 3, legal),
            row["stable"] if not censored else -1.0,
            float(winner == side) if winner is not None else -1.0,
            quality,
        ],
        dtype="f",
    )


def recorded(row, motions, steps):
    """Rebuild the planned stance by adding completed nominal displacements."""
    if not row.get("stances"):
        return
    start = np.array([s["start"] for s in row["stances"]], dtype=float)
    home = start.copy()
    for i, e in enumerate(row["decisions"]):
        side = e["side"]
        name = e.get("shot")
        key = e.get("step")
        if not name or name not in motions or (key and key not in steps):
            break
        doc = motions[name]
        yaw = row["stances"][side]["yaw"]
        step = steps[key] if key else (0.0, np.zeros(2))
        if (
            "decision_drag" in e
            and "decision_s" in e
            and "requested" in e
            and "predicted" in e
            and "impact" in e
            and "start" in e
            and "free" in e
        ):
            feature = describe(
                side,
                home[side],
                yaw,
                start[1 - side],
                doc,
                step,
                e["predicted"],
                e["impact"] - e["decision_s"],
                e["decision_drag"],
            )
            # The proposal is scored before the terminal aiming calibrator.
            # The corrected velocity is downstream of this decision.
            target = e.get("nominal_request", e["requested"])
            yield i, feature, np.asarray(target), np.asarray(e["predicted"][:3]), e["decision_drag"]
        delta = step[1] + np.subtract(doc["finish_home"], doc["home"])
        if e.get("cover"):
            delta = delta + np.asarray(e["cover"]["delta"])
        home[side] += rotation(yaw) @ delta


def examples(config, sources):
    model = Path(config["model"])
    docs = documents([model.parent / f for f in json.loads(model.read_text())["checkpoints"]])
    steps = {
        k: (0.01 * (d["lead"] + d["follow"]), np.subtract(d["finish_home"], d["home"]))
        for k, d in documents(config["footwork"]).items()
    }
    seen = set()
    vectors = []
    for folder in sources:
        with (folder / "results.jsonl").open() as h:
            for line in h:
                row = json.loads(line)
                if not row.get("cycles") and not row["decisions"]:
                    continue
                for i, feature, request, point, drag in recorded(row, docs, steps):
                    # Same opening may appear with multiple *downstream*
                    # opponents. Never overweight duplicate actions.
                    fingerprint = (row["seed"], i, np.round(np.r_[feature, request], 5).tobytes())
                    if fingerprint in seen:
                        continue
                    seen.add(fingerprint)
                    vectors.append((feature, request, point, drag, outcomes(row, i), row["seed"]))
    if not vectors:
        raise ValueError("No games compatible with the selected student")
    s, v, p, k, y, ids = [np.stack(col) for col in zip(*vectors, strict=True)]
    last = project(p, v, k)
    return torch.from_numpy(assemble(s, v, last)), torch.from_numpy(y), ids


def make_network(width):
    return nn.Sequential(
        nn.Linear(width, 128),
        nn.LayerNorm(128),
        nn.SiLU(),
        nn.Linear(128, 128),
        nn.SiLU(),
        nn.Linear(128, 80),
        nn.SiLU(),
        nn.Linear(80, len(LABELS)),
    )


def loss(logits, y):
    label = y.clamp_min(0.0)
    mask = y >= 0.0
    return (
        F.binary_cross_entropy_with_logits(logits, label, reduction="none") * mask
    ).sum() / mask.sum().clamp_min(1)


class ResponseScore:
    def __init__(self, path):
        ck = torch.load(path, map_location="cpu", weights_only=True)
        if ck["version"] != "g1_receive_v1" or tuple(ck["labels"]) != LABELS:
            raise ValueError("Incompatible return model")
        self.mean, self.std = ck["mean"], ck["std"]
        self.members = []
        for state in ck["members"]:
            net = make_network(len(self.mean))
            net.load_state_dict(state)
            self.members.append(net.eval())
        if (
            not self.members
            or not torch.isfinite(self.mean).all()
            or not torch.isfinite(self.std).all()
            or not (self.std > 0.0).all()
        ):
            raise ValueError("Invalid return model")
        self.weights = torch.tensor(DEFAULT)

    @torch.no_grad()
    def score(self, p, selected, request, end, drag):
        if not len(selected) or len(request) % len(selected):
            raise ValueError("Inconsistent steering alternatives")
        side = int(p.hand == "right")
        yaw = 0.0 if p.frame is None else p.frame.yaw
        if not p.relative_starts or not hasattr(p, "court_pose"):
            raise ValueError("Expected relative stance and the initial court pose")
        features = []
        for _, at, idx, landing, step, _ in selected:
            offset = (0.0, np.zeros(2)) if step is None else (0.01 * step.ticks, step.offset)
            features.append(
                describe(
                    side,
                    p.world_starts[0],
                    yaw,
                    p.court_pose[:2],
                    p.docs[idx],
                    offset,
                    landing,
                    (at - p.step) * 0.01,
                    drag,
                )
            )
        static = np.repeat(np.stack(features), len(request) // len(features), axis=0)
        x = torch.from_numpy(assemble(static, request, end))
        z = ((x - self.mean) / self.std).clamp(-6.0, 6.0)
        predicted = torch.stack([model(z).sigmoid() for model in self.members])
        values = predicted @ self.weights
        estimate = values.mean(0) - 0.28 * values.std(0, unbiased=False)
        if not torch.isfinite(estimate).all():
            raise ArithmeticError("Invalid return estimates")
        return estimate.numpy()


def configure(players, args):
    path = getattr(args, "receive_policy", None)
    gain = getattr(args, "receive_gain", 0.0)
    if (
        not 0.0 <= gain <= 4.0
        or gain
        and (not path or args.play != "duel" or not args.partner_policy or not args.relative_starts)
    ):
        raise ValueError("Return scoring requires two measured stances and the duel controller")
    model = ResponseScore(path) if gain else None
    for p in players:
        p.receive_score = model
        p.receive_gain = gain


def train(args):
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    if args.epochs < 1:
        raise ValueError("Expected at least one epoch")
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "config.json").write_text(json.dumps(vars(args), default=str, indent=2))
    config = json.loads(args.preset.read_text())["config"]
    x, y, ids = examples(config, args.sources)
    if not torch.isfinite(x).all() or not torch.isfinite(y).all():
        raise ValueError("Non-finite examples")
    np.savez_compressed(args.out / "data.npz", x=x.numpy(), y=y.numpy(), ids=ids)
    fit, valid, test = [torch.from_numpy(m) for m in [ids % 10 >= 2, ids % 10 == 1, ids % 10 == 0]]
    if min(int(a.sum()) for a in (fit, valid, test)) < 10:
        raise ValueError("Too few independent openings")
    mean = x[fit].mean(0)
    std = x[fit].std(0).clamp_min(0.01)
    z = ((x - mean) / std).clamp(-6.0, 6.0)
    print(len(ids), len(np.unique(ids)), x.shape, y.shape, flush=True)
    ensemble = []
    estimates = []
    epochs = []
    ix = torch.where(fit)[0]
    for _ in range(4):
        net = make_network(x.shape[1])
        opt = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0.017)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs, eta_min=0.00022)
        best = float("inf")
        for epoch in range(args.epochs):
            for j in torch.randperm(len(ix)).split(384):
                logits = net(z[ix[j]])
                value = loss(logits, y[ix[j]])
                opt.zero_grad(set_to_none=True)
                value.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
                opt.step()
            schedule.step()
            with torch.no_grad():
                score = loss(net(z[valid]), y[valid]).item()
                if score < best:
                    best = score
                    state = {k: v.clone() for k, v in net.state_dict().items()}
                    at = epoch + 1
        net.load_state_dict(state)
        ensemble.append(state)
        epochs.append(at)
        with torch.no_grad():
            estimates.append(net.eval()(z[test]).sigmoid())
        print("fit", len(ensemble), at, best, flush=True)
    torch.save(
        dict(version="g1_receive_v1", labels=LABELS, mean=mean, std=std, members=ensemble),
        args.out / "model.pt",
    )
    from scipy.stats import rankdata

    prediction = torch.stack(estimates).mean(0).numpy()
    results = {}
    for k, (target, est) in enumerate(zip(y[test].numpy().T, prediction.T, strict=True)):
        known = target >= 0.0
        t, e = target[known], est[known]
        if not len(t):
            continue
        n1 = int(t.sum())
        n0 = len(t) - n1
        auc = float((rankdata(e)[t > 0].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)) if n0 * n1 else None
        results[LABELS[k]] = dict(
            n=len(t),
            rate=float(t.mean()),
            predicted=float(e.mean()),
            brier=float(np.mean((e - t) ** 2)),
            auc=auc,
        )
    report = dict(
        width=x.shape[1],
        epochs=epochs,
        rows=[int(a.sum()) for a in (fit, valid, test)],
        seeds=[len(np.unique(ids[a.numpy()])) for a in (fit, valid, test)],
        test=results,
    )
    (args.out / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    print("finished", report["rows"], report["seeds"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preset", type=Path, required=True)
    parser.add_argument("--sources", nargs="+", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=9360207)
    parser.add_argument("--epochs", type=int, default=48)
    train(parser.parse_args())
