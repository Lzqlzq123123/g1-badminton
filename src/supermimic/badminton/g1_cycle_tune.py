"""Fit task-conditioned local response parameters with native episode returns.

Cross-entropy search complements PPO. A sample means a complete run, shot
and recovery with a new incoming flight, initial offset and velocity. The
same disturbances are paired within a generation. Finalists compete on a
fresh batch before exporting motor and flight gains for distillation.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from .g1_cycle import Cycle
from .g1_cycle_balance import candidate, plant
from .g1_cycle_native import Motor, summary, trial
from .g1_cycle_reach import Response, controller, endpoints

# Shooting horizon, terminal accuracy and torque regularization; controller
# blend and contact uncertainty; small corrections to spatial/speed biases.
MEAN = np.array(
    [
        26.0,
        0.39,
        0.10,
        0.007,
        0.007,
        0.14,
        0.06,
        0.28,
        0.4,
        1.0,
        0.94,
        0.98,
        0.56,
        0.275,
        0.80,
        0.13,
        1.0,
        1.0,
        1.4,
        1.5,
        0.0,
        0.0,
        0.0,
        0.0,
    ]
)
STD = np.array(
    [
        4.0,
        0.17,
        0.09,
        0.003,
        0.003,
        0.057,
        0.084,
        0.32,
        0.46,
        0.145,
        0.20,
        0.185,
        0.55,
        0.102,
        0.19,
        0.18,
        0.33,
        0.32,
        1.1,
        0.85,
        0.012,
        0.012,
        0.016,
        0.21,
    ]
)
LOW = np.array(
    [
        13.0,
        0.08,
        0.011,
        0.0025,
        0.0025,
        0.05,
        0.0,
        -0.38,
        0.0,
        0.55,
        0.42,
        0.47,
        0.0,
        0.095,
        0.0,
        0.0,
        0.50,
        0.48,
        0.35,
        0.25,
        -0.04,
        -0.04,
        -0.052,
        -0.7,
    ]
)
HIGH = np.array(
    [
        30.0,
        0.9,
        0.38,
        0.024,
        0.023,
        0.5,
        0.36,
        1.45,
        1.15,
        1.35,
        1.5,
        1.4,
        1.0,
        0.62,
        1.0,
        0.65,
        1.79,
        1.82,
        4.0,
        4.0,
        0.04,
        0.04,
        0.052,
        0.7,
    ]
)


def initial():
    a = MEAN.copy()
    a[:13] = [27.0, 0.43, 0.045, 0.007, 0.006, 0.12, 0.0, 0.25, 0.0, 1.0, 1.0, 1.0, 0.0]
    return a


@lru_cache(maxsize=3)
def load_data(key):
    folder = _folders[key]
    data = dict(np.load(folder / "control.npz"))
    doc = json.loads((folder / "metrics.json").read_text())
    sim, d, w = plant(doc["hand"])
    F = np.load(_cache / (key + ".npy"))
    ens = np.load(_cache / (key + "_e.npy"))
    dynamics = np.concatenate([F[None], ens])
    norm = np.abs(dynamics).max((2, 3))
    ii, jj = np.where(norm > 600.0)
    dynamics[ii, jj] = dynamics[norm[:, jj].argmin(0), jj]
    endpoint, J = endpoints(sim, d, data, doc["lead"])
    return data, doc, sim, dynamics, endpoint, J


def proposal(key, x):
    data, doc, sim, dynamics, endpoint, J = load_data(key)
    window, effort, posture, position, angle, speed, waist, lift, shift, scale, xy, normal = x[:12]
    blend, gain, mix, risk, pose, rate, root, aim = x[12:20]
    K = data["K"]
    if blend > 0.0:
        other = candidate(sim, data, doc, dynamics, (gain, mix, risk, pose, rate, root, 30.0, aim))
        K = (1.0 - blend) * K + blend * other
    w = int(round(window))
    stop = doc["lead"]
    s = slice(stop - w, stop)
    T = controller(
        dynamics[0, s], K[s], J, sim.span, doc["hand"], effort, position, angle, speed, posture, waist
    )
    adapt = np.zeros((7, 8))
    adapt[:, :7] = np.diag([xy] * 3 + [normal] * 3 + [1.0])
    adapt[:3, -1] = x[20:23]
    adapt[6, -1] = x[23]
    law = {
        key + "_law": T * scale,
        key + "_endpoint": endpoint,
        key + "_adapt": adapt,
        key + "_lift": lift,
        key + "_shift": shift,
    }
    return K, law


def evaluate(job):
    key, x, seed, count = job
    p = next(p for p in _players if key in p.names)
    i = p.names.index(key)
    try:
        K, law = proposal(key, x)
    except (ArithmeticError, np.linalg.LinAlgError):
        return dict(score=-10.0)
    b = p.book[i]
    prev = b["K"]
    b["K"] = K
    _adapter.law = dict(_base, **law)
    rng = np.random.default_rng(seed)
    values = []
    rows = []
    try:
        for j in range(count):
            level = rng.uniform(0.65, 1.43)
            noise = rng.uniform(0.005, 0.032)
            row = trial(p, key, int(seed + j), level, starting_noise=noise, adapter=_adapter, **_scenario)
            rows.append(row)
            if row.get("chosen") != key:
                continue
            stable, inside = row["stable"], row["inside"]
            value = 2.0 * stable + 1.3 * inside + 2.75 * row["return_stable"] - 1.8 * row["fall"]
            value += 1.25 * row["complete_jump"] + 0.5 * row["bilateral_cycle"]
            if row["contact"]:
                value += (
                    0.65 + 0.5 / (1.0 + (row["exit_error"] / 1.5) ** 2) + 0.33 * (1.0 - row["impact_offset"])
                )
                if np.linalg.norm(p.docs[i]["outgoing"]) > 30.0:
                    value += 0.5 * row["jump_smash"]
            value += 0.25 / (1.0 + (row["drift_before_m"] / 0.05) ** 2) + 0.69 / (
                1.0 + (row["drift_after_m"] / 0.075) ** 2
            )
            value += 0.3 / (1.0 + (row["final_gap"] / 0.06) ** 2)
            if _scenario:
                value += 2.4 * row["bilateral_cycle"] + 1.75 * row["return_stable"] - 1.45 * row["fall"]
                value += 0.74 / (1.0 + (row["max_joint_excess_rad"] / 0.067) ** 2)
                value += 0.43 / (1.0 + (row["self_penetration_m"] / 0.014) ** 2)
                value += 0.52 / (1.0 + (row["torque_saturation"] / 0.024) ** 2)
            values.append(value)
    except (FloatingPointError, ArithmeticError):
        return dict(score=-10.0)
    finally:
        b["K"] = prev
    return dict(score=float(np.mean(values)) if values else -5.0, **summary(rows))


def setup(args):
    global _players, _folders, _cache, _adapter, _base, _scenario
    torch.set_num_threads(1)
    net, docs = Cycle.load(args.model)
    _players = [Motor(net, docs, h) for h in ("left", "right")]
    cfg = json.loads((args.model.parent / "config.json").read_text())
    _folders = {Path(p).name: Path(p) for p in cfg["skills"]}
    _cache = args.cache
    _adapter = Response(args.law)
    _scenario = {}
    if getattr(args, "robust", False):
        _adapter.live = True
        _scenario = dict(watch=5, drag_jitter=0.028, extent=0.56, angle=7.0, reach=0.33, initial_speed=0.025)
    for path in getattr(args, "reflex", None) or []:
        _adapter.load_reflex(path)
    _base = _adapter.law.copy()
    return docs


def export(keys, selected, args, docs):
    bundle = {}
    result = args.out / "final"
    result.mkdir(exist_ok=False)
    for key in docs:
        b, doc, sim, F, endpoint, J = load_data(key)
        x = np.array(selected[key]) if key in selected else initial()
        if args.retain and key not in selected:
            K = b["K"]
            law = {k: v for k, v in _base.items() if k.startswith(key + "_")}
        else:
            K, law = proposal(key, x)
        folder = result / key
        folder.mkdir()
        np.savez(folder / "control.npz", **dict(b, K=K))
        (folder / "metrics.json").write_text(json.dumps(dict(doc, theta=x.tolist()), indent=2))
        bundle.update(law)
    np.savez_compressed(args.out / "response.npz", **bundle)


def train(args):
    docs = setup(args)
    keys = args.keys or list(docs)
    args.out.mkdir(exist_ok=False, parents=True)
    (args.out / "config.json").write_text(json.dumps(vars(args), default=str, indent=2))
    mean = np.tile(MEAN, (len(keys), 1))
    std = np.tile(STD, (len(keys), 1))
    rng = np.random.default_rng(args.seed)
    top = np.tile(initial(), (len(keys), 1, 1))
    hall = []
    start = monotonic()
    with ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context("fork")) as pool:
        for gen in range(args.generations + 1):
            final = gen == args.generations
            if final:
                theta = np.concatenate([np.tile(initial(), (len(keys), 1, 1)), *hall], axis=1)
            else:
                theta = (
                    rng.normal(size=(len(keys), args.population, len(MEAN))) * std[:, None] + mean[:, None]
                )
                theta = theta.clip(LOW, HIGH)
                theta[:, 0] = top[:, 0]
                theta[:, 1] = mean
                if gen == 0:
                    theta[:, 2] = initial()
                    theta[:, 2, 8] = 1.0
                    theta[:, 3 : args.population // 2, 12] = 0.0
            trials = args.validation if final else args.trials
            jobs = [
                (k, x, int(args.seed + 100000 * gen + i * 1000), trials)
                for i, k in enumerate(keys)
                for x in theta[i]
            ]
            reports = list(pool.map(evaluate, jobs))
            scores = np.array([r["score"] for r in reports]).reshape(theta.shape[:2])
            rank = np.argsort(-scores, axis=1)
            rows = np.arange(len(keys))[:, None]
            top = theta[rows, rank[:, : args.elites]]
            hall.append(top[:, :1])
            mean = 0.22 * mean + 0.78 * top.mean(1)
            std = np.maximum(0.23 * STD, 0.68 * top.std(1) + 0.24 * std)
            print(
                gen,
                "trials",
                len(jobs) * trials,
                "elapsed",
                round(monotonic() - start, 1),
                "score",
                np.round(scores[:, 0].mean(), 3),
                np.round(scores.max(1).mean(), 3),
                flush=True,
            )
            (args.out / f"gen{gen:03}.json").write_text(
                json.dumps(
                    dict(keys=keys, ranking=rank.tolist(), proposals=theta.tolist(), results=reports),
                    allow_nan=False,
                )
            )
            if final:
                selected = {k: top[i, 0].tolist() for i, k in enumerate(keys)}
                for i, k in enumerate(keys):
                    chosen = rank[i, 0]
                    print(k, chosen, reports[i * theta.shape[1] + chosen], flush=True)
    export(keys, selected, args, docs)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--law", type=Path, required=True)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--keys", nargs="+")
    p.add_argument("--robust", action="store_true")
    p.add_argument("--reflex", type=Path, action="append")
    p.add_argument("--retain", action="store_true")
    p.add_argument("--seed", type=int, default=189378)
    p.add_argument("--workers", type=int, default=20)
    p.add_argument("--population", type=int, default=16)
    p.add_argument("--elites", type=int, default=4)
    p.add_argument("--trials", type=int, default=8)
    p.add_argument("--validation", type=int, default=20)
    p.add_argument("--generations", type=int, default=4)
    train(p.parse_args())
