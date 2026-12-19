"""Fit one continuous control law across a preparatory step and a jump.

The join exists only in the offline objective. The solver must roll forward
from one initial stance. At deployment an optional residual changes servo
commands, with the measured state and the live shuttle left untouched.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np


def join_prior(step, approach, shot, stroke):
    """Construct translated DDP objectives on the existing motor clock."""
    if approach.get("motion") != "step" or approach["hand"] != stroke["hand"]:
        raise ValueError("Expected an approach and stroke of the same hand")
    for item in (step, shot):
        n = len(item["ctrl"])
        if (not n or item["q"].shape != (n + 1, 36) or item["v"].shape != (n + 1, 35)
                or item["K"].shape != (n, 29, 70) or item["ctrl"].shape != (n, 29)
                or item["steps"].shape != (n,) or not np.all(item["steps"] == 20)
                or not np.allclose(item["t"], np.arange(n + 1) * .01, atol=1.e-7, rtol=0)):
            raise ValueError("Expected a 100 Hz G1 control prior")
    k, m = len(step["ctrl"]), len(shot["ctrl"])
    if (stroke["lead"] + stroke["follow"] != m or shot["hits"].shape != (m + 1, 8)
            or shot["recoil"].shape != (m, 35)
            or not np.array_equal(np.flatnonzero(shot["hits"][:, 0]), [stroke["lead"]])):
        raise ValueError("Expected a single timed racket objective")
    offset = np.subtract(approach["finish_home"], stroke["home"])
    q = np.vstack([step["q"][:-1], shot["q"]])
    q[k:, :2] += offset
    hits = np.pad(shot["hits"], ((k, 0), (0, 0)))
    hits[k + stroke["lead"], 1:3] += offset
    merged = dict(shot, t=np.arange(k + m + 1) * .01, q=q, hits=hits,
                  v=np.vstack([step["v"][:-1], shot["v"]]),
                  recoil=np.pad(shot["recoil"], ((k, 0), (0, 0))))
    if "warm" in shot:
        merged["warm"] = np.pad(shot["warm"], ((k, 0), (0, 0)))
    for field in ("ctrl", "steps", "K"):
        merged[field] = np.concatenate([step[field], shot[field]])
    meta = dict(stroke, home=approach["home"], lead=k + stroke["lead"],
                finish_home=np.add(stroke["finish_home"], offset).tolist(),
                point=np.add(stroke["point"], np.r_[offset, 0.0]).tolist())
    return merged, meta


def optimize(sim, d, motors, b, doc, args):
    """Solve through both takeoff and touchdown without resetting the body."""
    from .g1_cycle_paths import WristReserve
    from .g1_ddp import BodyCost, refine_prior, window
    from .g1_skills import equilibrium
    from .g1_support import install

    n = len(b["ctrl"])
    end, _ = equilibrium(sim.m, motors, doc["hand"], doc["finish_home"])
    obj = refine_prior(sim, b, effort=.32, terminal=39., racket=15., pose=1.4, rate=.95)
    obj.body_cost = BodyCost(sim, 5.4, 1.7, 2.7, .84, limb=.012)
    if args.reserve:
        obj.passage_cost = WristReserve(doc["hand"], sim.m.jnt_range[1:], args.reserve)
    player = SimpleNamespace(home=end, m=sim.m, mot=motors, nom=b["q"], free=n)
    install(SimpleNamespace(p=player, obj=obj, model=sim), 425., 26)
    seed = SimpleNamespace(model=sim, d=d, X=np.column_stack([b["q"], b["v"]]),
                           U=obj.U, steps=obj.steps, t=obj.t, recoil=obj.recoil,
                           value=obj.value, quadratic=obj.quadratic)
    return window(seed, 0, seed.X[0], np.zeros(35), n, args.loops, args.pieces,
                  initial_gain=b["K"], use_bridge=True, close_gaps=args.close_gaps,
                  short_search=True)


def read(folder):
    with np.load(folder / "control.npz", allow_pickle=False) as data:
        return dict(data), json.loads((folder / "metrics.json").read_text())


def prefix(b, count):
    if not 1 <= count <= len(b["ctrl"]):
        raise ValueError("Run-up exceeds the motion length")
    return dict(q=b["q"][:count + 1], v=b["v"][:count + 1], ctrl=b["ctrl"][:count])


def score(probe):
    # A settled torso is required even when the face passes close to the
    # offline target. These probes have no live projectile.
    return (probe["stand"] + .6 * probe["hit"]) / probe["trials"] + .11 * probe["score"]


class RunUp:
    """Read the joint correction from the chosen plans at reservation time."""

    def __init__(self, path, strength=1.0):
        if not 0.0 <= strength <= 1.0:
            raise ValueError("Expected run-up strength in [0,1]")
        self.gain, self.rows = strength, {}
        with np.load(path, allow_pickle=False) as z:
            names, lengths = z["pairs"], z["steps"]
            if (z["version"].item() != "g1_runup_v1" or names.ndim != 2
                    or names.shape[1] != 2 or not len(names) or names.dtype.kind != "U"
                    or lengths.shape != (len(names),) or lengths.dtype.kind not in "iu"):
                raise ValueError("Invalid run-up policy schema")
            for i, (pair, n) in enumerate(zip(names, lengths, strict=True)):
                key, w = tuple(pair), z[f"w{i}"]
                if (key in self.rows or n < 1 or w.ndim != 2 or w.shape[1] != 29
                        or not 1 <= len(w) - int(n) <= 36 or not np.isfinite(w).all()):
                    raise ValueError("Invalid run-up readout")
                self.rows[key] = (int(n), w)

    def apply(self, p, step, index, start):
        from .g1_cycle_tread import adapt

        matched = self.rows.get((step.name, p.names[index]))
        if not self.gain or matched is None:
            return False
        n, weights = matched
        end = start + len(weights)
        if (n != step.ticks or start < p.step or end > len(p.u)
                or len(weights) - n + 28 >= p.docs[index]["lead"]):
            raise ValueError("Incompatible run-up clock")
        body = dict(q=p.nom[start:end + 1], v=p.speed[start:end + 1], ctrl=p.u[start:end])
        p.u[start:end] = adapt(body, weights, self.gain)["ctrl"]
        return True


def train_pair(paths, args):
    from .g1_cycle_balance import assess, plant
    from .g1_cycle_tread import adapt, fit, transfer
    from time import monotonic

    start = monotonic()
    a, s = paths
    leg, prior = read(a)
    arm, stroke = read(s)
    b, meta = join_prior(leg, prior, arm, stroke)
    n = len(leg["ctrl"])
    sim, d, motors = plant(meta["hand"], 1)

    def probe(controller):
        return assess(sim, d, motors, controller, meta, controller["K"], args.seed, args.trials)

    base = probe(b)
    out = dict(step=a.name, shot=s.name, ticks=n, original=base, selected=base,
               extra=None, probes=[], weight=None)
    if base["hit"] < args.trials or base["stand"] < args.trials:
        best, hist = optimize(sim, d, motors, b, meta, args)
        residual = transfer(sim, b, best["X"], best["U"])
        out["search"] = hist
        for overlap in args.overlap:
            count = n + overlap
            if overlap + 28 >= stroke["lead"]:
                raise ValueError("Keep the contact controller independent of the run-up head")
            short = prefix(b, count)
            w = fit(short, residual[:count])
            command = b["ctrl"].copy()
            command[:count] = adapt(short, w)["ctrl"]
            candidate = probe(dict(b, ctrl=command))
            out["probes"].append(dict(extra=overlap, **candidate))
            if (candidate["stand"] >= base["stand"] and candidate["hit"] >= base["hit"]
                    and candidate["stand"] >= 0.75 * args.trials
                    and candidate["hit"] >= 0.75 * args.trials
                    and score(candidate) > score(out["selected"]) + .025):
                out.update(extra=overlap, weight=w, selected=candidate)
    out["elapsed"] = monotonic() - start
    return out


def train(args):
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor
    from functools import partial
    from pathlib import Path

    if (not 0 < args.workers <= 64 or not 4 <= args.trials <= 32 or not 0 < args.loops <= 60
            or args.pieces not in (1, 2, 4) or not 0 <= args.reserve <= 1
            or any(not 1 <= k <= 36 for k in args.overlap) or not 0 <= args.close_gaps <= 12):
        raise ValueError("Invalid run-up fitting configuration")
    pairs = [(Path(a), Path(b)) for a, b in json.loads(args.pairs.read_text())]
    if not pairs or len({(a.name, b.name) for a, b in pairs}) != len(pairs):
        raise ValueError("Expected unique approach and stroke pairs")
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "config.json").write_text(json.dumps(vars(args), default=str, indent=2))
    weights = {}
    names, counts = [], []
    with (args.out / "fit.jsonl").open("x") as h, ProcessPoolExecutor(
        args.workers, mp_context=mp.get_context("fork")
    ) as pool:
        for i, row in enumerate(pool.map(partial(train_pair, args=args), pairs)):
            w = row.pop("weight")
            print(json.dumps(row, allow_nan=False), file=h, flush=True)
            if w is not None:
                weights[f"w{len(names)}"] = w
                names.append([row["step"], row["shot"]])
                counts.append(row["ticks"])
                # Keep a partial checkpoint through a long offline solve.
                tmp = args.out / "saving.npz"
                np.savez_compressed(tmp, version="g1_runup_v1", pairs=names, steps=counts, **weights)
                tmp.replace(args.out / "runup.npz")
            print(i + 1, len(names), row["step"], row["shot"][-21:], row["extra"],
                  *[row[k]["stand"] for k in ("original", "selected")], round(row["elapsed"], 2),
                  flush=True)


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pairs", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=612501)
    p.add_argument("--loops", type=int, default=10)
    p.add_argument("--pieces", type=int, default=2)
    p.add_argument("--reserve", type=float, default=.47)
    p.add_argument("--trials", type=int, default=8)
    p.add_argument("--overlap", type=int, nargs="+", default=[8, 22])
    p.add_argument("--close-gaps", type=int, default=4)
    train(p.parse_args())
