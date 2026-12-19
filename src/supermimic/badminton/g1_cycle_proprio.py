"""Train a short support-history classifier on paired, hidden G1 floor conditions.

All candidate materials for a given starting seed share one split, noise
draw and nominal equilibrium. The input contains no absolute position,
material parameters, task identifiers, ball data or observer seed.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

from .g1_cycle_material import DEFAULT, Observer, material_pair


def excitation(amplitude):
    """Bounded, zero-mean ankle probe lasting four 100 Hz target samples."""
    if not 0.0 <= amplitude <= 0.135:
        raise ValueError("Invalid support pulse amplitude")
    y = np.zeros((4, 29))
    s = amplitude * np.array([1.0, -0.45, -0.90, 0.35])
    y[:, 4] = s
    y[:, 10] = -s
    y[:, 5] = np.array([0.2, -0.85, 0.2, 0.45]) * amplitude
    y[:, 11] = -y[:, 5]
    return y


def probe(path=None):
    if not path:
        return None
    with np.load(path, allow_pickle=False) as f:
        x = f["selected"]
    if x.shape != (4, 29) or not np.isfinite(x).all() or np.abs(x).max() > 0.135:
        raise ValueError("Invalid leg probe dimensions or strength")
    if np.any(x[:, 12:] != 0.0) or not np.allclose(x.sum(0), 0.0, atol=1.0e-6):
        raise ValueError("The pulse must have zero mean, and affect only the legs")
    return x.copy()


def support_features(states, targets):
    """Six 100 Hz intervals of base and leg velocities and motor targets."""
    if len(targets) < 6 or len(states) != len(targets) + 1:
        raise ValueError("Need six completed, causal support transitions")
    v = np.stack([s[1][:18] for s in states[:7]])
    u = np.stack([a[:12] for a in targets[:6]])
    if v.shape != (7, 18) or u.shape != (6, 12):
        raise ValueError("Invalid proprioception shape")
    # Only relative target changes are needed. Do not train on side-specific poses.
    data = np.r_[v.ravel(), np.diff(u, axis=0).ravel()]
    if not np.isfinite(data).all():
        raise ValueError("Non-finite support measurement")
    return data.astype(np.float32)


class Complete(Exception):
    pass


class Recorder:
    measure = Observer.measure
    command = Observer.command

    def reset(self, seed):
        self.states = []
        self.targets = []

    def decide(self):
        self.record = support_features(self.states, self.targets)
        raise Complete


def support_trial(job):
    """Use the production controller's actual noisy start and rest dynamics."""
    from .g1_cycle_native import configure_ground, trial

    side, seed, scale = job
    p, home, equilibrium, key = hands[side]
    rng = np.random.default_rng(seed + 3126513)
    start = rng.uniform(0.002, 0.022)
    velocity = rng.uniform(0.008, 0.065)
    joint = rng.uniform(0.0004, 0.0024)
    motor = rng.uniform(0.4, 1.3)
    features = []
    for profile in profiles:
        configure_ground(p, *profile)
        p._stance_cache[home] = equilibrium
        obs = p.surface_observer
        obs.noise = scale
        # Within each group, the same proprioceptive errors and the same
        # motor randomization, independently of material.
        obs.random = np.random.default_rng(seed + 1359283)
        try:
            trial(
                p,
                key,
                seed,
                1.0,
                starting_noise=start,
                initial_speed=velocity,
                joint_noise=joint,
                motor_noise=motor,
                extent=0.23,
                angle=4.8,
                watch=6,
                opening=opening[side],
            )
        except Complete:
            features.append(obs.record)
        else:
            raise RuntimeError("Missing pre-swing support prefix")
    return np.stack(features)


def setup(args):
    from .g1_cycle import Cycle
    from .g1_cycle_native import Motor, apply_material, high_clear

    global hands, profiles, opening
    profiles = [DEFAULT] + [material_pair(z) for z in args.extra]
    if len(set(profiles)) != len(profiles) or len(profiles) < 2 or args.pairs < 10 or args.workers < 1:
        raise ValueError("Need distinct paired materials and independent starts")
    torch.set_num_threads(1)
    net, docs = Cycle.load(args.model)
    hands = []
    opening = []
    for key in ("ret62_left", "ret61_right"):
        d = docs[key]
        p = Motor(net, docs, d["hand"], lazy=True)
        apply_material(
            [p],
            SimpleNamespace(
                blind_sole=True,
                support_pulse=args.support_pulse,
                watch=6,
                excitation_profile=getattr(args, "excitation_profile", None),
            ),
        )
        p.surface_observer = Recorder()
        home = tuple(d["home"])
        hands.append((p, home, p.ready(home), key))
        opening.append(high_clear(d["hand"], 39230))


def collect(args):
    setup(args)
    args.out.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(args.seed + 2)
    jobs = [(i % 2, args.seed + i, float(rng.uniform(0.0, 1.7))) for i in range(args.pairs)]
    with ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context("fork")) as pool:
        rows = []
        for x in pool.map(support_trial, jobs, chunksize=6):
            rows.append(x)
            if len(rows) % 512 == 0:
                print(len(rows), len(profiles), flush=True)
    samples = np.stack(rows)
    np.savez_compressed(
        args.out / "samples.npz",
        x=samples,
        seed=[j[1] for j in jobs],
        noise=[j[2] for j in jobs],
        profiles=profiles,
        pulse=args.support_pulse,
        excitation=probe(args.excitation_profile) if args.excitation_profile else np.empty((0, 29)),
    )
    (args.out / "config.json").write_text(json.dumps(vars(args), indent=2, default=str))
    print(samples.shape, flush=True)


def model(width, n):
    return nn.Sequential(
        nn.Linear(186, width),
        nn.LayerNorm(width),
        nn.SiLU(),
        nn.Linear(width, width),
        nn.SiLU(),
        nn.Linear(width, width // 2),
        nn.SiLU(),
        nn.Linear(width // 2, n),
    )


def prepare(dataset, allowed):
    with np.load(dataset, allow_pickle=False) as d:
        profiles = [material_pair(a) for a in d["profiles"]]
        seeds = d["seed"]
        if profiles[0] != DEFAULT or len(set(profiles)) != len(profiles) or not 2 <= allowed <= len(profiles):
            raise ValueError("Expected distinct ordered materials")
        if seeds.ndim != 1 or len(np.unique(seeds)) != len(seeds):
            raise ValueError("Need a unique seed for each paired start")
        x = d["x"]
        pulse = float(d.get("pulse", 0.0))
        if "excitation" in d and len(d["excitation"]):
            pulse = d["excitation"].tolist()
    if x.shape != (len(seeds), len(profiles), 186) or not np.isfinite(x).all():
        raise ValueError("Incomplete support data")
    train = torch.as_tensor((seeds % 5) != 0)
    if not train.any() or train.all():
        raise ValueError("Need independent motion examples")
    x = torch.tensor(x[:, :allowed], dtype=torch.float32)
    mean = x[train].mean((0, 1))
    std = x[train].flatten(0, 1).std(0).clamp_min(1.0e-6)
    z = ((x - mean) / std).clamp(-7.0, 7.0)
    return profiles[:allowed], mean, std, z[train], z[~train], pulse


def train(args):
    torch.set_num_threads(1)
    profiles, mean, std, train, valid, pulse = prepare(args.dataset, args.profiles)
    args.out.mkdir(parents=True, exist_ok=False)
    reports = []
    states = []
    for member in range(args.ensemble):
        torch.manual_seed(args.seed + member * 7919)
        net = model(args.hidden, args.profiles)
        op = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=0.001)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(op, args.epochs, eta_min=args.lr * 0.05)
        best = np.inf
        labels = torch.arange(args.profiles)
        for epoch in range(args.epochs):
            net.train()
            for ids in torch.randperm(len(train)).split(96):
                logits = net(train[ids].flatten(0, 1))
                y = labels.repeat(len(ids))
                loss = nn.functional.cross_entropy(logits, y)
                op.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 1.5)
                op.step()
            schedule.step()
            with torch.no_grad():
                net.eval()
                score = net(valid.flatten(0, 1))
                truth = labels.repeat(len(valid))
                val = nn.functional.cross_entropy(score, truth).item()
                if val < best:
                    best = val
                    state = {k: t.clone() for k, t in net.state_dict().items()}
                    report = dict(
                        epoch=epoch + 1, loss=best, correct=float((score.argmax(1) == truth).float().mean())
                    )
        states.append(state)
        reports.append(report)
        print(member, report, flush=True)
    pack = dict(
        version=1, pulse=pulse, profiles=profiles, width=args.hidden, mean=mean, std=std, states=states
    )
    torch.save(pack, args.out / "observer.pt")
    detector = Detector(args.out / "observer.pt", profiles, pulse)
    with torch.inference_mode():
        val = detector.classify(valid.flatten(0, 1))
        idx = val.argmax(-1).view(-1, args.profiles)
    confusion = torch.stack([torch.bincount(i, minlength=args.profiles) for i in idx.T])
    results = dict(
        config=vars(args),
        profiles=profiles,
        train=len(train),
        valid=len(valid),
        predictions=confusion.tolist(),
        members=reports,
    )
    (args.out / "metrics.json").write_text(json.dumps(results, indent=2, default=str, allow_nan=False))
    print(confusion, flush=True)


class Detector:
    def __init__(self, path, profiles, pulse=0.0):
        data = torch.load(path, weights_only=True, map_location="cpu")
        table = [material_pair(x) for x in data["profiles"]]
        if data["version"] != 1 or table != profiles or not data["states"] or data.get("pulse", 0.0) != pulse:
            raise ValueError("Wrong material observer or calibration order")
        self.members = []
        for state in data["states"]:
            net = model(data["width"], len(profiles))
            net.load_state_dict(state)
            self.members.append(net.eval())
        self.mean, self.std = data["mean"], data["std"]

    def classify(self, z):
        return torch.stack([net(z).softmax(-1) for net in self.members]).mean(0)

    @torch.inference_mode()
    def __call__(self, states, targets):
        x = torch.from_numpy(support_features(states, targets))
        prob = self.classify(((x - self.mean) / self.std).clamp(-7.0, 7.0)[None])[0]
        if not torch.isfinite(prob).all():
            raise ArithmeticError("Non-finite material score")
        return prob.numpy()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="mode", required=True)
    a = sub.add_parser("collect")
    b = sub.add_parser("train")
    for s in (a, b):
        s.add_argument("--out", type=Path, required=True)
    a.add_argument("--model", type=Path, required=True)
    a.add_argument("--excitation-profile", type=Path)
    a.add_argument("--support-pulse", type=float, default=0.0)
    a.add_argument("--pairs", type=int, default=8192)
    a.add_argument("--workers", type=int, default=8)
    a.add_argument(
        "--extra", nargs=2, type=float, action="append", required=True, metavar=("SECONDS", "FRICTION")
    )
    a.add_argument("--seed", type=int, default=72182641)
    b.add_argument("--dataset", type=Path, required=True)
    b.add_argument("--seed", type=int, default=136752)
    b.add_argument("--profiles", type=int, default=4)
    b.add_argument("--hidden", type=int, default=128)
    b.add_argument("--ensemble", type=int, default=3)
    b.add_argument("--lr", type=float, default=0.0014)
    b.add_argument("--epochs", type=int, default=64)
    opt = p.parse_args()
    (collect if opt.mode == "collect" else train)(opt)
