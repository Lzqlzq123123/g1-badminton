"""Select a short leg probe with matched noisy examples in native physics."""

from __future__ import annotations

import argparse
import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from . import g1_cycle_proprio as data


def pulses(seed, count):
    rng = np.random.default_rng(seed)
    yield np.zeros((4, 29))
    yield data.excitation(0.112)
    patterns = np.array(
        [
            [1.0, -1.0, 1.0, -1.0],
            [1.0, 0.6, -1.0, -0.6],
            [1.0, -0.5, -0.8, 0.3],
            [1.0, -0.8, -0.65, 0.45],
            [0.4, 1.0, -0.4, -1.0],
        ]
    )
    for j in range(count - 2):
        x = np.zeros((4, 29))
        # Isolated joint actions first, then coupled leg actions with mirrored torques.
        if j < 24:
            x[:, j % 6] = patterns[(j // 6) % 2] * 0.10
            x[:, 6 + j % 6] = (-1.0 if j < 12 else 1.0) * x[:, j % 6]
        else:
            x[:, :6] = patterns[rng.integers(len(patterns), size=6)].T * rng.uniform(-0.12, 0.12, size=6)
            x[:, 6:12] = x[:, :6] * rng.choice([-1, 1], 6)
        yield x


def score(a):
    """Estimate paired surface separation; penalize the remaining body speed."""
    if a.ndim != 3 or a.shape[1:] != (4, 186) or len(a) < 24:
        raise ValueError("Need at least 24 starts on four surfaces")
    z = a.astype(float)
    velocity = z[:, :, 108:114]
    drift = float(np.linalg.norm(velocity[:, :, :3], axis=-1).mean())
    spin = float(np.linalg.norm(velocity[:, :, 3:], axis=-1).mean())
    signal = []
    for i, j in [(0, 1), (0, 3), (1, 3), (3, 2)]:
        fold = []
        for k in range(3):
            m = np.arange(len(a)) % 3 != k
            u = z[:, [i, j]]
            X = u[m].reshape(-1, a.shape[2])
            std = X.std(0).clip(1.0e-6)
            v = u / std
            mean = v[m].mean(0)
            dx = (v[m] - mean).reshape(-1, a.shape[2])
            weight = np.linalg.solve(dx.T @ dx / len(dx) + np.eye(dx.shape[1]) * 0.05, mean[1] - mean[0])
            out = (v[~m] - mean.mean(0)) @ weight
            fold.append(out)
        prob = np.concatenate(fold)
        effect = (prob[:, 1].mean() - prob[:, 0].mean()) / max(1.0e-5, prob.std(0).mean())
        signal.append(float(np.clip(effect, -1.0, 8.0)))
    reward = np.dot([0.50, 0.24, 0.18, 0.08], np.logaddexp(0.0, np.array(signal))) - 2.9 * drift - 0.38 * spin
    return dict(merit=float(reward), speed=drift, spin=spin, snr=signal)


def evaluate(task):
    i, x, count, seed = task
    for p, *_ in data.hands:
        p.support_excitation = x
    rows = [data.support_trial((j % 2, seed + j, 1.0)) for j in range(count)]
    return dict(index=i, **score(np.stack(rows)))


def run(args):
    args.support_pulse = 0.0
    args.extra = [(0.020, 0.55), (0.012, 0.60), (0.018, 0.60)]
    data.setup(args)
    args.out.mkdir(parents=True, exist_ok=False)
    actions = list(pulses(args.seed + 132, args.count))
    jobs = [(i, x, args.pairs, args.seed) for i, x in enumerate(actions)]
    reports = []
    with ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context("fork")) as pool:
        for r in pool.map(evaluate, jobs):
            print(
                r["index"],
                round(r["merit"], 3),
                np.round(r["snr"], 2),
                round(r["speed"], 3),
                round(r["spin"], 3),
                flush=True,
            )
            reports.append(r)
    best = max(reports, key=lambda r: r["merit"])
    print(best, flush=True)
    (args.out / "metrics.json").write_text(
        json.dumps(
            dict(config=vars(args), reports=reports, choice=best["index"]),
            default=str,
            indent=2,
            allow_nan=False,
        )
    )
    np.savez_compressed(args.out / "pulses.npz", actions=actions, selected=actions[best["index"]])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--pairs", type=int, default=96)
    p.add_argument("--count", type=int, default=72)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--seed", type=int, default=41257688)
    run(p.parse_args())
