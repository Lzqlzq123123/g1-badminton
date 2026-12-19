"""Offline finite-horizon calibration of the run, swing and approach students.

The student is frozen. For each supported goal compare actual perturbed G1
rollouts with and without a small contact-specific readout. Select by
tracking, racket pose, recovery and joint travel on training worlds only.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import time
from contextlib import redirect_stdout
from functools import lru_cache
from io import StringIO
from pathlib import Path

import numpy as np
import torch

from .g1_cycle import Cycle
from .g1_cycle_material import material_pair
from .g1_cycle_native import synthesize
from .g1_cycle_tread import adapt, fit, signature, transfer
from .g1_ddp import Model, hit_terms, refine_prior, riccati, run
from .g1_rally import build
from .g1_skills import equilibrium


@lru_cache(maxsize=4)
def systems(hand, tau, friction):
    m, d, mot = build(hand)
    ids = mot.foot_capsules.ravel()
    m.geom_solref[ids, 0] = tau
    m.geom_friction[ids, 0] = friction
    s = Model(m, mot, threads=1, contact_segments=True)
    basic, _, mot0 = build(hand)
    return s, d, basic, mot0


def compare(sim, d, objective, doc, original, models, initial, rest, seed, trials):
    """Score with fixed K, including 0.55 s of unassisted support after release."""
    n = len(original["ctrl"])
    hold = 55

    def extend(x, y):
        return np.concatenate([x, np.broadcast_to(y, (hold,) + y.shape)])

    goal = np.r_[rest[0], np.zeros(35)]
    X = np.vstack([extend(objective.X[:-1], goal), goal])
    K = extend(original["K"], original["rest_gain"])
    rng = np.random.default_rng(seed)
    changes = np.zeros((trials, len(K), 29))
    for i in range(1, trials):
        changes[i, :5] = rng.normal(0.0, 0.009, (5, 29)) * sim.span
    j = doc["lead"]
    if np.any(objective.hits[j, 0]):
        start = 15 if doc["hand"] == "left" else 22
        arm = slice(start, start + 7)
        changes[1:, max(0, j - 9) : j, arm] = rng.normal(0.0, 0.018, (trials - 1, 1, 7)) * sim.span[arm]
    U = np.concatenate([extend(b["ctrl"], rest[1])[None] + changes for b in models])
    x, _, _ = sim.shoot(
        initial, np.zeros(35), X, U, np.full(len(K), 20), K, np.zeros((len(K), 29)), np.zeros(len(U)), 0.60
    )
    distance = np.linalg.norm(x[:, :, :3] - X[None, :, :3], axis=-1)
    v = np.linalg.norm(x[:, -18:, 36:39], axis=-1).max(1)
    lean = np.linalg.norm(x[:, -18:, 4:6], axis=-1).max(1)
    drift = distance.max(1)
    stand = (
        (drift < 0.32) & (distance[:, -1] < 0.18) & (v < 0.38) & (lean < 0.165) & (x[:, :, 2].min(1) > 0.32)
    )
    lim = sim.m.jnt_range[1:]
    excess = np.maximum(0.0, np.maximum(lim[:, 0] - x[:, :, 7:36], x[:, :, 7:36] - lim[:, 1]).max((1, 2)))
    if objective.hits[j, 0]:
        h = np.stack([hit_terms(sim, d, a, objective.hits[j])[0] for a in x[:, j]])
        gap = np.linalg.norm(h[:, :3], axis=-1)
        error = np.linalg.norm(h / np.r_[[0.065] * 3, [0.08] * 3, 1.9], axis=1)
    else:
        gap = distance[:, n]
        error = gap / 0.04
    success = stand & (gap < 0.10)
    score = 2.0 * stand + 3.0 * success + 1.0 / (1.0 + (drift / 0.06) ** 2) + 1.0 / (1.0 + error**2)
    score += 0.5 / (1.0 + (v / 0.07) ** 2) + 0.5 / (1.0 + (distance[:, -1] / 0.035) ** 2)
    score -= 0.55 * (excess > 0.1) + np.minimum(1.0, np.maximum(0.0, excess - 0.075) * 5.0)
    metrics = []
    for s in range(0, len(U), trials):
        sl = slice(s, s + trials)
        metrics.append(
            dict(
                stand=int(stand[sl].sum()),
                success=int(success[sl].sum()),
                gap=round(float(np.median(gap[sl])), 5),
                drift=round(float(np.median(drift[sl])), 5),
                joint=round(float(np.max(excess[sl])), 5),
                score=round(float(score[sl].mean()), 5),
            )
        )
    return metrics


def local_solution(obj, b, initial):
    sim = obj.model
    X, U = obj.X, obj.U
    F, pred = sim.linearize(X[:-1, :36], X[:-1, 36:], U, b["steps"], 1)
    H, grad = obj.quadratic(0, X, U, 0.0)
    K, k = riccati(F, sim.diff(X[1:], pred), H, grad)
    x, u, _ = sim.shoot(initial, np.zeros(35), X, U, b["steps"], K, k, [1.0, 0.65], 0.60)
    i = np.argmin(obj.value(0, x, u))
    return x[i], u[i]


def bridge_solution(obj, b, initial, loops):
    obj.X[0] = initial
    with redirect_stdout(StringIO()):
        data, history = run(
            obj,
            initial_gain=b["K"],
            horizon=52,
            loops=loops,
            pieces=1,
            commit=18 if loops >= 3 else 24,
            use_bridge=True,
            short_search=True,
            carry=True,
            reg=0.37,
        )
    if len(data["ctrl"]) == len(b["ctrl"]):
        return (np.column_stack([data["q"], data["v"]]), data["ctrl"]), history
    return None, history


def calibrate(key):
    start = time.monotonic()
    net, doc, is_step = _source[key]
    tau, mu = material_pair((_args.seconds, _args.friction))
    sim, d, basic, mot0 = systems(doc["hand"], tau, mu)
    if is_step:
        b = net.generate(doc)
        n = len(b["ctrl"])
        b.update(hits=np.zeros((n + 1, 8)), recoil=np.zeros((n, 35)))
    else:
        b = synthesize(net, doc, sim.m, d)
    obj = refine_prior(sim, b, 0.20, 18.0, 1.0, 1.0, 1.0)
    j = doc["lead"]
    if not is_step:
        obj.hits[j, -1] += hit_terms(sim, d, obj.X[j], obj.hits[j])[0][-1]
    initial = np.r_[equilibrium(basic, mot0, doc["hand"], doc["home"])[0], np.zeros(35)]
    rest = equilibrium(basic, mot0, doc["hand"], doc["finish_home"])

    def assess(model):
        return compare(sim, d, obj, doc, b, [model], initial, rest, _args.seed, _args.trials)[0]

    measures = {"student": assess(b)}
    log = []
    selected = "student"
    coefs = None
    record = {}
    for method in ["linear"] + (["bridge"] if _args.loops else []):
        previous = measures[selected]
        if (
            previous["success"] == _args.trials
            and previous["gap"] < 0.037
            and previous["drift"] < 0.09
            and previous["joint"] < 0.14
        ):
            break
        if method == "linear":
            solution = local_solution(obj, b, initial)
        else:
            solution, log = bridge_solution(obj, b, initial, _args.loops)
            if solution is None:
                continue
        X, U = solution
        if np.max(np.linalg.norm(X[:, :3] - obj.X[:, :3], axis=-1)) > 0.35 or np.min(X[:, 2]) < 0.32:
            continue
        target = transfer(sim, b, X, U)
        if (abs(target / sim.span) > 1.8).any():
            continue
        w = fit(b, target)
        trained = adapt(b, w)
        val = measures[method] = assess(trained)
        record[method] = dict(
            max_error=float(abs(trained["ctrl"] - b["ctrl"] - target).max()),
            peak=float(abs(target / sim.span).max()),
        )
        if (val["success"], val["stand"], val["score"] - 0.03) > (
            previous["success"],
            previous["stand"],
            previous["score"],
        ):
            selected, coefs = method, w
    report = dict(
        name=key,
        is_step=is_step,
        hand=doc["hand"],
        ticks=len(b["ctrl"]),
        signature=signature(b),
        outcomes=measures,
        selected=selected,
        fit=record,
        history=log,
        wall=round(time.monotonic() - start, 2),
    )
    if coefs is not None:
        np.save(_args.out / (key + ".npy"), coefs, allow_pickle=False)
    (_args.out / (key + ".json")).write_text(json.dumps(report, allow_nan=False))
    return key, selected, measures["student"]["success"], measures[selected]["success"], report["wall"]


def library(paths):
    source = {}
    for i, path in enumerate(paths):
        net, docs = Cycle.load(path)
        for key, doc in docs.items():
            if (
                key in source
                or key != Path(key).name
                or key.startswith(".")
                or (i and (not key.startswith("step") or any(doc["outgoing"])))
            ):
                raise ValueError("Invalid or duplicate motion key " + key)
            source[key] = (net, doc, bool(i))
    return source


def train(args):
    global _args, _source
    torch.set_num_threads(1)
    _source = library([args.model, *args.footwork])
    _args = args
    if not 1 <= args.trials <= 32 or not 0 <= args.loops <= 6 or args.workers < 1:
        raise ValueError("Invalid optimization settings")
    keys = list(_source) if not args.keys else args.keys
    if len(set(keys)) != len(keys) or set(keys) - set(_source):
        raise ValueError("Unexpected or repeated motion")
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "config.json").write_text(json.dumps(vars(args), default=str, indent=2))
    start = time.monotonic()
    with mp.get_context("fork").Pool(args.workers) as pool:
        for i, row in enumerate(pool.imap_unordered(calibrate, keys), 1):
            print(i, *row, round(time.monotonic() - start, 2), flush=True)


def package(paths, out, exclude=()):
    from .g1_cycle_tread import confidence

    layers = {}
    reliability = {}
    profile = None
    for path in paths:
        cfg = json.loads((path / "config.json").read_text())
        local = material_pair((cfg["seconds"], cfg["friction"]))
        if profile is None:
            profile = local
        if local != profile:
            raise ValueError("Mixed contact models")
        for source in sorted(path.glob("*.json")):
            if source.name == "config.json" or source.stem in exclude:
                continue
            entry = json.loads(source.read_text())
            n = entry["name"]
            if (
                n != source.stem
                or n in reliability
                or (entry["selected"] != "student" and not source.with_suffix(".npy").is_file())
            ):
                raise ValueError("Bad or duplicate material report " + n)
            reliability[n] = confidence(entry["outcomes"][entry["selected"]], cfg["trials"])
        for p in sorted(path.glob("*.npy")):
            n = p.stem
            if n in exclude:
                continue
            if n in layers:
                raise ValueError("Two heads for " + n)
            report = json.loads(p.with_suffix(".json").read_text())
            data = np.load(p, allow_pickle=False)
            if (
                report["name"] != n
                or report["selected"] == "student"
                or data.shape != (report["ticks"], 29)
                or not np.isfinite(data).all()
            ):
                raise ValueError("Invalid calibration " + n)
            layers[n] = dict(
                signature=report["signature"],
                weights=torch.from_numpy(data),
                hand=report["hand"],
                step=report["is_step"],
            )
    if not layers:
        raise ValueError("No successful adaptation")
    with out.open("xb") as stream:
        torch.save(
            dict(version="g1_tread_v1", calibration=profile, heads=layers, reliability=reliability), stream
        )
    print(len(layers), sum(v["weights"].numel() for v in layers.values()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="job", required=True)
    a = sub.add_parser("train")
    a.add_argument("--model", required=True, type=Path)
    a.add_argument("--footwork", type=Path, nargs="*", default=[])
    a.add_argument("--out", type=Path, required=True)
    a.add_argument("--keys", nargs="+")
    a.add_argument("--seconds", type=float, default=0.020)
    a.add_argument("--friction", type=float, default=0.55)
    a.add_argument("--seed", type=int, default=172391)
    a.add_argument("--trials", type=int, default=3)
    a.add_argument("--workers", type=int, default=1)
    a.add_argument("--loops", type=int, default=2)
    a = sub.add_parser("pack")
    a.add_argument("paths", type=Path, nargs="+")
    a.add_argument("--out", type=Path, required=True)
    a.add_argument("--exclude", nargs="*", default=[])
    options = parser.parse_args()
    if options.job == "train":
        train(options)
    else:
        package(options.paths, options.out, options.exclude)
