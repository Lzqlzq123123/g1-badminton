"""Refit the long retreat to use a previously stable takeoff and landing.

Primitives on a common 100 Hz grid are aligned by strike time. Blending
creates an offline cost only. A full forward solve from two-foot support is
required at every stage, including across the transition and through landing.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import monotonic
from types import SimpleNamespace

import numpy as np

from .g1_cycle_balance import assess, plant
from .g1_ddp import BodyCost, hit_terms, refine_prior, window
from .g1_skills import equilibrium
from .g1_support import install


def desired(base, lead, teacher, teacher_lead, start, stop, amount):
    if not 0.0 <= amount <= 1.0 or not -min(lead, teacher_lead) < start < stop <= 0:
        raise ValueError("Invalid transfer interval or strength")
    n = len(base["ctrl"])
    if (
        len(teacher["ctrl"]) - teacher_lead != n - lead
        or (base["steps"] != 20).any()
        or (teacher["steps"] != 20).any()
    ):
        raise ValueError("Landing horizons and clocks must agree")
    w = np.clip((np.arange(n + 1) - lead - start) / (stop - start), 0.0, 1.0)
    w = w * w * (3.0 - 2.0 * w) * amount
    out = {k: v.copy() for k, v in base.items()}
    # Keep this task's racket constraints and initial and final stances.
    for key in ("q", "v", "ctrl"):
        x = out[key]
        y = teacher[key][(np.arange(len(x)) - lead + teacher_lead).clip(0)]
        if key == "q":
            y[:, 3:7] *= np.where((x[:, 3:7] * y[:, 3:7]).sum(1) < 0.0, -1.0, 1.0)[:, None]
        x += w[: len(x), None] * (y - x)
        if key == "q":
            idx = w > 0.0
            x[idx, 3:7] /= np.linalg.norm(x[idx, 3:7], axis=1, keepdims=True)
    return out


def solve(job):
    source, target, method, args = job
    base = dict(np.load(source / "control.npz"))
    tutor = dict(np.load(target / "control.npz"))
    doc = json.loads((source / "metrics.json").read_text())
    aux = json.loads((target / "metrics.json").read_text())
    if doc["hand"] != aux["hand"] or not np.allclose(doc["finish_home"], aux["finish_home"]):
        raise ValueError("Transfer requires the same hand and finishing stance")
    sim, d, w = plant(doc["hand"], args.threads)
    k = doc["lead"]
    home, _ = equilibrium(sim.m, w, doc["hand"], doc["finish_home"])
    q0, _ = equilibrium(sim.m, w, doc["hand"], doc["home"])
    n = len(base["ctrl"])
    records = []
    current = base
    for stage in range(args.stages):
        goal = desired(
            base, k, tutor, aux["lead"], args.start, args.end, (stage + 1) / args.stages * args.strength
        )
        obj = refine_prior(
            sim, goal, effort=args.effort, terminal=40.0, racket=args.racket, pose=args.pose, rate=args.rate
        )
        obj.body_cost = BodyCost(sim, args.joint, 1.6, args.self_contact, 0.86, limb=0.012)
        p = SimpleNamespace(home=home, m=sim.m, mot=w, nom=goal["q"], free=n)
        install(SimpleNamespace(p=p, obj=obj, model=sim), args.capture, 26)
        seed = SimpleNamespace(
            X=np.column_stack([current["q"], current["v"]]),
            U=current["ctrl"],
            steps=obj.steps,
            recoil=obj.recoil,
            t=obj.t,
            value=obj.value,
            quadratic=obj.quadratic,
            model=sim,
        )
        bridge = method == "bridge"
        best, hist = window(
            obj if bridge else seed,
            0,
            np.r_[q0, np.zeros(35)],
            np.zeros(35),
            n,
            args.loops,
            args.pieces,
            initial_gain=current["K"],
            use_bridge=bridge,
            short_search=not args.full,
        )
        if best["X"][:, 2].min() < 0.34:
            raise RuntimeError(f"{source.name} failed to converge")
        current = dict(
            base, q=best["X"][:, :36], v=best["X"][:, 36:], ctrl=best["U"], K=best["K"], warm=best["warm"]
        )
        err = hit_terms(sim, d, best["X"][k], base["hits"][k])[0]
        scores = assess(sim, d, w, current, doc, current["K"], args.seed, 24)
        lim = sim.m.jnt_range[1:]
        joint = current["q"][:, 7:]
        peak = float(np.maximum(joint - lim[:, 1], lim[:, 0] - joint).max())
        records.append(dict(stage=stage, error=err.tolist(), iterations=hist, scores=scores, excess=peak))
        doc["transfer"] = dict(method=method, source=str(source), tutor=str(target), stages=records)
        out = args.out / (method + str(stage)) / source.name
        out.mkdir(exist_ok=False, parents=True)
        (out / "metrics.json").write_text(json.dumps(doc, indent=2, allow_nan=False))
        np.savez(out / "control.npz", **current)
        print(
            method,
            source.name,
            stage,
            round(peak, 4),
            round(np.linalg.norm(err[:3]), 4),
            round(err[-1], 4),
            scores,
            flush=True,
        )
    return str(out)


def anchor(sim, source, tutor, k, lead, args, hold):
    """Train the run to enter the stabilizing region of another controller.

    A narrow shooting window gives more weight to the state just before
    takeoff. Simulate the continuation from the achieved state including
    its contact solver warm start. A discontinuous pose is never inserted.
    """
    cut = k + hold
    index = lead + hold
    begin = max(0, k + args.prefix)
    if not 0 <= begin < cut < k or not 0 < index < lead:
        raise ValueError("Invalid training prefix")
    x = np.column_stack([source["q"], source["v"]])
    goal = desired(source, k, tutor, lead, min(hold - 15, args.start), hold, 1.0)
    obj = refine_prior(sim, goal, args.effort, args.terminal, 0.0, args.pose, args.rate)
    obj.body_cost = BodyCost(sim, args.joint, 1.6, args.self_contact, 0.86, limb=0.012)
    seed = SimpleNamespace(
        X=x,
        U=source["ctrl"],
        steps=obj.steps,
        recoil=obj.recoil,
        t=obj.t,
        value=obj.value,
        quadratic=obj.quadratic,
        model=sim,
    )
    best, hist = window(
        seed,
        begin,
        x[begin],
        source["warm"][begin],
        cut - begin,
        args.loops,
        args.pieces,
        initial_gain=source["K"],
        short_search=not args.full,
    )
    ref = np.column_stack([tutor["q"][index:], tutor["v"][index:]])
    u = tutor["ctrl"][index:]
    gain = tutor["K"][index:]
    rec = tutor["recoil"][index:]
    out = sim.shoot(
        best["X"][-1],
        best["warm"][-1],
        ref,
        u,
        tutor["steps"][index:],
        gain,
        np.zeros_like(u),
        [0.0],
        cap=0.6,
        recoil=rec,
    )
    mismatch = sim.diff(ref[:1], out[0][0, :1])[0]
    plan = {key: v.copy() for key, v in source.items()}
    plan["q"][begin:cut] = best["X"][:-1, :36]
    plan["v"][begin:cut] = best["X"][:-1, 36:]
    for key, field in (("K", "K"), ("ctrl", "U"), ("warm", "warm")):
        plan[key][begin:cut] = best[field][: cut - begin]
    plan["q"][cut:] = out[0][0, :, :36]
    plan["v"][cut:] = out[0][0, :, 36:]
    plan["ctrl"][cut:] = out[1][0]
    plan["K"][cut:] = gain
    plan["warm"][cut:] = out[2][0]
    plan["hits"][cut:] = tutor["hits"][index:]
    plan["recoil"][cut:] = rec
    if args.close:
        # The unexecuted combination can have a state defect at the handoff.
        # The next solve is allowed to change the preceding foot placement
        # as well as the following motor commands to close that gap.
        plan["q"][cut:] = ref[:, :36]
        plan["v"][cut:] = ref[:, 36:]
        plan["ctrl"][cut:] = u
        same = plan["q"][cut - 1, 3:7] @ plan["q"][cut, 3:7]
        if same < 0.0:
            plan["q"][cut:, 3:7] *= -1.0
        obj = refine_prior(sim, plan, args.effort, 48.0, args.racket, args.pose, args.rate)
        obj.body_cost = BodyCost(sim, args.joint, 1.6, args.self_contact, 0.86, limb=0.012)
        first = max(begin, cut - 56)
        res, joined = window(
            obj,
            first,
            obj.X[first],
            plan["warm"][first],
            len(plan["ctrl"]) - first,
            args.close,
            args.pieces,
            initial_gain=plan["K"],
            use_bridge=True,
            short_search=False,
            close_gaps=args.defects,
        )
        hist = hist + joined
        plan["q"][first:] = res["X"][:, :36]
        plan["v"][first:] = res["X"][:, 36:]
        for key, field in (("K", "K"), ("ctrl", "U"), ("warm", "warm")):
            plan[key][first:] = res[field]
    return plan, hist, mismatch


def solve_anchor(job):
    source, target, hold, args = job
    base = dict(np.load(source / "control.npz"))
    tutor = dict(np.load(target / "control.npz"))
    doc = json.loads((source / "metrics.json").read_text())
    aux = json.loads((target / "metrics.json").read_text())
    if doc["hand"] != aux["hand"] or not np.allclose(doc["finish_home"], aux["finish_home"]):
        raise ValueError("Expected same hand and home")
    sim, d, w = plant(doc["hand"], args.threads)
    k = doc["lead"]
    current, hist, diff = anchor(sim, base, tutor, k, aux["lead"], args, hold)
    if args.gain_until:
        stop = k + args.gain_until
        if not 0 < stop < k:
            raise ValueError("Initial feedback must switch before impact")
        current["K"][:stop] = base["K"][:stop]
    for key in ("point", "incoming", "outgoing"):
        doc[key] = aux[key]
    err = hit_terms(sim, d, np.r_[current["q"][k], current["v"][k]], current["hits"][k])[0]
    good = bool(current["q"][:, 2].min() > 0.34 and np.linalg.norm(err[:3]) < 0.24)
    scores = assess(sim, d, w, current, doc, current["K"], args.seed, 24) if good else None
    doc["anchor"] = dict(
        source=str(source),
        tutor=str(target),
        hold=hold,
        difference=diff.tolist(),
        iterations=hist,
        usable=good,
        error=err.tolist(),
        scores=scores,
    )
    out = args.out / f"at{-hold}" / source.name
    out.mkdir(exist_ok=False, parents=True)
    (out / "metrics.json").write_text(json.dumps(doc, indent=2, allow_nan=False))
    if good:
        np.savez(out / "control.npz", **current)
    print(
        hold,
        source.name,
        len(hist),
        np.round([np.linalg.norm(diff[i:j]) for i, j in [(0, 3), (3, 35), (35, 38), (38, 70)]], 3),
        round(np.linalg.norm(err[:3]), 3),
        scores,
        flush=True,
    )
    return str(out)


def main(args):
    args.out.mkdir(exist_ok=False, parents=True)
    (args.out / "config.json").write_text(json.dumps(vars(args), default=str, indent=2))
    jobs = [
        (base, tutor, k, args)
        for k in args.methods
        for base, tutor in zip(args.skills, args.tutors, strict=True)
    ]
    if args.anchors:
        jobs = [
            (base, tutor, k, args)
            for k in args.anchors
            for base, tutor in zip(args.skills, args.tutors, strict=True)
        ]
    t = monotonic()
    with ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        for dest in pool.map(solve_anchor if args.anchors else solve, jobs):
            print(dest, round(monotonic() - t, 1), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--skills", nargs="+", type=Path, required=True)
    p.add_argument("--tutors", nargs="+", type=Path, required=True)
    p.add_argument("--methods", nargs="+", choices=["cost", "bridge"], default=["cost", "bridge"])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--threads", type=int, default=5)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--start", type=int, default=-68)
    p.add_argument("--end", type=int, default=-23)
    p.add_argument("--strength", type=float, default=1.0)
    p.add_argument("--stages", type=int, default=3)
    p.add_argument("--loops", type=int, default=13)
    p.add_argument("--pieces", type=int, default=2)
    p.add_argument("--joint", type=float, default=4.7)
    p.add_argument("--self-contact", type=float, default=3.7)
    p.add_argument("--racket", type=float, default=8.0)
    p.add_argument("--pose", type=float, default=2.1)
    p.add_argument("--rate", type=float, default=1.3)
    p.add_argument("--effort", type=float, default=0.31)
    p.add_argument("--capture", type=float, default=225.0)
    p.add_argument("--full", action="store_true")
    p.add_argument("--seed", type=int, default=917538)
    p.add_argument("--anchors", type=int, nargs="+")
    p.add_argument("--prefix", type=int, default=-104)
    p.add_argument("--terminal", type=float, default=650.0)
    p.add_argument("--gain-until", type=int, default=0)
    p.add_argument("--close", type=int, default=0)
    p.add_argument("--defects", type=int, default=2)
    main(p.parse_args())
