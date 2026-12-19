"""Make neighboring running examples by refitting the entire motor cycle.

Only the running cost and racket task are changed. A tracking solution must
start from the original two-foot equilibrium, take off, strike and settle
using actuator torques under contact dynamics. The nominal displacements in
this module never act on a simulated robot.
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

from .g1_approach import profile
from .g1_cycle_balance import assess, plant
from .g1_ddp import BodyCost, hit_terms, refine_prior, window
from .g1_skills import equilibrium
from .g1_support import install


def pivot(q, v, phase, angle):
    """Rotate an optimization cost around the stance while counter-turning the waist.

    Left-multiply each root quaternion by world yaw. MuJoCo stores angular
    velocity in the body frame, so the extra world yaw rate is projected to
    the old body axes. No simulated state is passed into this transformation.
    """
    theta, rate = (phase * angle).T
    c, s = np.cos(theta), np.sin(theta)
    origin = q[0, :2].copy()
    dx, dy = (q[:, :2] - origin).T
    px, py = c * dx - s * dy, s * dx + c * dy
    q[:, 0], q[:, 1] = origin[0] + px, origin[1] + py
    vx, vy = v[:, :2].copy().T
    v[:, 0] = c * vx - s * vy - rate * py
    v[:, 1] = s * vx + c * vy + rate * px
    w, x, y, z = q[:, 3:7].copy().T
    c, s = np.cos(theta * 0.5), np.sin(theta * 0.5)
    q[:, 3:7] = np.column_stack([c * w - s * z, c * x - s * y, c * y + s * x, c * z + s * w])
    axis = np.column_stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1.0 - 2 * (x * x + y * y)])
    v[:, 3:6] += rate[:, None] * axis
    q[:, 19] -= theta
    v[:, 18] -= rate


def displace(q, v, phase, impact, delta, carry):
    """Vary the follow-through target independently of the interception.

    All shifts are costs for an offline solve from the same support pose.
    The desired velocity reaches zero at the end, even for a new stance.
    """
    if not 0.0 <= carry <= 1.0 or not np.allclose(phase[impact], [1.0, 0.0]):
        raise ValueError("Expected a support share and a stationary reach at impact")
    wave = phase.copy()
    wave[impact:] *= 1.0 - carry
    wave[impact:, 0] += carry
    q[:-1, :2] += wave[:, 0, None] * delta
    q[-1, :2] += carry * delta
    v[:-1, :2] += wave[:, 1, None] * delta


def quicker(data, impact, amount):
    """Retain the public acceleration-only interface."""
    if not isinstance(amount, int) or amount <= 0:
        raise ValueError("Need a positive amount for acceleration")
    return retime_run(data, impact, -amount)


def retime_run(data, impact, extra):
    """Retarget the approach time, retaining the 100 Hz actuator clock.

    The shifted grid is an offline seed for forward optimization. Do not
    rescale an impulse, send kinematic states to the plant or change the
    actual simulator step. Keep the final 110 ms and all recovery unchanged.
    """
    from .g1_tempo import clock

    n = len(data["ctrl"])
    if (
        not isinstance(extra, int)
        or extra == 0
        or extra <= -impact
        or extra > impact
        or not np.array_equal(np.flatnonzero(data["hits"][:, 0]), [impact])
        or not np.all(data["steps"] == 20)
        or not np.allclose(np.diff(data["t"]), 0.01)
    ):
        raise ValueError("Expected one stroke and a changed 100 Hz approach")
    lead = impact + extra
    grid = clock(impact, n - impact, lead, n - impact)

    def sample(x, at):
        base = np.floor(at).astype(int)
        frac = (at - base).reshape((-1,) + (1,) * (x.ndim - 1))
        return (1.0 - frac) * x[base] + frac * x[np.minimum(base + 1, len(x) - 1)]

    out = {k: a.copy() for k, a in data.items()}
    out["t"] = (
        data["t"][: n + extra + 1].copy()
        if extra < 0
        else np.concatenate([data["t"], data["t"][-1] + 0.01 * np.arange(1, extra + 1)])
    )
    out["steps"] = np.full(n + extra, 20, dtype=data["steps"].dtype)
    for key in ("q", "v", "warm"):
        out[key] = sample(data[key], grid)
    q = out["q"]
    q[:, 3:7] /= np.linalg.norm(q[:, 3:7], axis=1)[:, None]
    out["v"] *= np.gradient(grid)[:, None]
    for key in ("ctrl", "K"):
        out[key] = sample(data[key], grid[:-1])
    for key in ("hits", "recoil"):
        if np.any(data[key][:impact]):
            raise ValueError("Approach must precede the first impact")
        out[key] = np.concatenate(
            [np.zeros((lead, *data[key].shape[1:]), dtype=data[key].dtype), data[key][impact:]]
        )
    return out


def continue_run(seed, feedback, initial, hits, span, loops):
    """Shoot overlapping short windows before fitting the whole accelerated motion.

    Fast takeoffs change the contact modes. An incomplete rollout cannot be
    spliced onto a teacher. Reject it and retain the original initial guess.
    """
    from .g1_ddp import run

    if not 25 <= span <= 160 or not 1 <= loops <= 8:
        raise ValueError("Invalid continuation horizon or iteration count")
    proposal = SimpleNamespace(**vars(seed))
    proposal.X = seed.X.copy()
    proposal.X[0] = initial
    if not hasattr(proposal, "d"):
        raise ValueError("Missing scratch data for racket observations")
    proposal.hits = hits
    result, rows = run(
        proposal,
        horizon=span,
        loops=loops,
        commit=max(8, span // 3),
        pieces=1,
        initial_gain=feedback,
        use_bridge=True,
        short_search=True,
        carry=True,
        reg=0.37,
        log=1000,
    )
    complete = len(result["ctrl"]) == len(seed.U)
    report = dict(complete=complete, history=rows, horizon=span, loops=loops)
    if not complete:
        return seed, feedback, report
    proposal.X = np.column_stack([result["q"], result["v"]])
    proposal.U = result["ctrl"]
    return proposal, result["K"], report


def reshape(folder, name, delta, args):
    b = dict(np.load(folder / "control.npz"))
    doc = json.loads((folder / "metrics.json").read_text())
    sim, d, w = plant(doc["hand"], args.threads)
    k = doc["lead"]
    shorten = getattr(args, "shorten", 0)
    extra = getattr(args, "lengthen", 0) - shorten
    if extra:
        b = retime_run(b, k, extra)
        k += extra
        doc["lead"] = k
    shape, radius = profile(b["q"][:-1, 2], k, 0)
    if radius <= 0.0 or np.linalg.norm(delta) > radius + 0.001:
        raise ValueError(f"{name} displacement exceeds running phase {radius}")
    q0, _ = equilibrium(sim.m, w, doc["hand"], doc["home"])
    carry = getattr(args, "carry", 0.0)
    height = getattr(args, "height", 0.0)
    if carry:
        doc["finish_home"] = (np.asarray(doc.get("finish_home", doc["home"])) + carry * delta).tolist()
    home, _ = equilibrium(sim.m, w, doc["hand"], doc.get("finish_home", doc["home"]))
    n = len(b["ctrl"])
    desired = {key: z.copy() for key, z in b.items()}
    turn = 0.0
    if getattr(args, "turn", False):
        arm = b["q"][k, :2] - b["q"][0, :2]
        length = np.linalg.norm(arm)
        if length <= args.radius:
            raise ValueError("Pivot requires a run before impact")
        turn = np.copysign(2.0 * np.arcsin(0.5 * args.radius / length), delta[1] * arm[0])
        pivot(desired["q"][:-1], desired["v"][:-1], shape, turn)
        delta = desired["q"][k, :2] - b["q"][k, :2]
    else:
        displace(desired["q"], desired["v"], shape, k, delta, carry)
    desired["hits"][k, 3] += height
    desired["hits"][k, 1:3] += delta
    obj = refine_prior(
        sim, desired, effort=args.effort, terminal=39.0, racket=args.racket, pose=args.pose, rate=0.96
    )
    obj.body_cost = BodyCost(sim, args.joint, 1.7, 2.7, 0.84, limb=0.012)
    p = SimpleNamespace(home=home, m=sim.m, mot=w, nom=b["q"], free=n)
    install(SimpleNamespace(p=p, obj=obj, model=sim), args.capture, 26)
    # Warm start on the previous feasible dynamics. The costs and derivatives
    # see the shifted target while the integrator sees only motor commands.
    seed = SimpleNamespace(
        X=np.column_stack([b["q"], b["v"]]),
        U=obj.U,
        steps=obj.steps,
        recoil=obj.recoil,
        t=obj.t,
        value=obj.value,
        quadratic=obj.quadratic,
        model=sim,
        d=d,
    )
    initial = np.r_[q0, np.zeros(35)]
    gain = b["K"]
    continuation = None
    if getattr(args, "continuation_window", 0):
        seed, gain, continuation = continue_run(
            seed, gain, initial, obj.hits, args.continuation_window, args.continuation_loops
        )
    integrated = bool(continuation and continuation["complete"])
    best, hist = window(
        seed,
        0,
        initial,
        np.zeros(35),
        n,
        args.loops,
        args.pieces,
        initial_gain=gain,
        use_bridge=bool(extra) and not integrated,
        close_gaps=0 if integrated else getattr(args, "close_gaps", 0),
        short_search=True,
    )
    updated = dict(
        b,
        q=best["X"][:, :36],
        v=best["X"][:, 36:],
        ctrl=best["U"],
        K=best["K"],
        warm=best["warm"],
        hits=desired["hits"],
    )
    err = hit_terms(sim, d, best["X"][k], desired["hits"][k])[0]
    disp = updated["q"][k, :2] - b["q"][k, :2]
    doc["point"] = desired["hits"][k, 1:4].tolist()
    doc["path"] = dict(
        source=str(folder), delta=delta.tolist(), achieved=disp.tolist(), error=err.tolist(), history=hist
    )
    if continuation is not None:
        doc["path"]["continuation"] = continuation
    if shorten:
        doc["path"]["shorten_ticks"] = shorten
    if extra > 0:
        doc["path"]["added_ticks"] = extra
    if turn:
        doc["path"].update(turn=turn, direction=float(np.sign(delta[1])))
    if carry or height:
        doc["path"].update(carry=carry, height=height)
    gauges = assess(sim, d, w, updated, doc, updated["K"], args.seed, 12)
    doc["path"]["probe"] = gauges
    out = args.out / name
    out.mkdir(exist_ok=False, parents=True)
    (out / "metrics.json").write_text(json.dumps(doc, indent=2, allow_nan=False))
    np.savez(out / "control.npz", **updated)
    return (
        name,
        disp.round(3),
        np.round([np.linalg.norm(err[:3]), np.linalg.norm(err[3:6]), err[-1]], 3),
        gauges,
    )


def solve(inputs):
    """Continuation from the last dynamically feasible example.

    Each target is shifted incrementally. Every new run still starts at
    the original two-foot equilibrium, including its warm-start reset.
    """
    src, name, offset, args = inputs
    key, hand = name.rsplit("_", 1)
    reports = []
    for index in range(1, args.stages + 1):
        name = f"{key}r{index}_{hand}" if args.stages > 1 else name
        if args.resume and (args.out / name / "control.npz").exists():
            path = json.loads((args.out / name / "metrics.json").read_text())["path"]
            same = (
                path.get("direction") == float(np.sign(offset[1]))
                if getattr(args, "turn", False)
                else np.allclose(path["delta"], offset)
            )
            if Path(path["source"]) != src or not same:
                raise ValueError("Incompatible previous example")
            e = np.asarray(path["error"])
            row = (
                name,
                np.asarray(path["achieved"]),
                np.array([np.linalg.norm(e[:3]), np.linalg.norm(e[3:6]), e[-1]]),
                path["probe"],
            )
        else:
            row = reshape(src, name, offset, args)
        if args.stages == 1:
            return row
        reports.append(row)
        _, _, err, probe = row
        print(name, np.round(err, 3), probe, flush=True)
        if probe["stand"] < 3 or err[0] > 0.145:
            break
        src = args.out / name
    return name, len(reports), reports[-1][2], reports[-1][3]


def validate(args):
    if not 0.0 < args.radius < 1.3 or min(args.workers, args.threads, args.loops) < 1:
        raise ValueError("Invalid optimizer arguments")
    if getattr(args, "shorten", 0) and getattr(args, "lengthen", 0):
        raise ValueError("Choose one time adjustment")
    if not 0 <= getattr(args, "lengthen", 0) <= 18 or not 0 <= getattr(args, "shorten", 0) <= 18:
        raise ValueError("Use up to 18 ticks per stage")
    if getattr(args, "turn", False) and (args.extend or not set(args.directions) <= {2, 6}):
        raise ValueError("Use --turn with lateral directions 2 and/or 6")
    carry, height = getattr(args, "carry", 0.0), getattr(args, "height", 0.0)
    if not 0.0 <= carry <= 1.0 or not -0.16 <= height <= 0.16 or (getattr(args, "turn", False) and carry):
        raise ValueError("Invalid landing shift or strike height adjustment")
    if len(set(args.directions)) != len(args.directions) or any(i not in range(8) for i in args.directions):
        raise ValueError("Specify unique directions between 0 and 7")
    if len(set(p.name for p in args.skills)) != len(args.skills):
        raise ValueError("Each source must have a distinct name")
    for src in args.skills:
        for filename in ("control.npz", "metrics.json"):
            if not (src / filename).is_file():
                raise FileNotFoundError(src / filename)
        doc = json.loads((src / "metrics.json").read_text())
        if doc.get("hand") not in ("left", "right") or not src.name.endswith("_" + doc["hand"]):
            raise ValueError("Hand mismatch for " + src.name)
        with np.load(src / "control.npz") as control:
            _, radius = profile(control["q"][:-1, 2], doc["lead"], 0)
            if args.radius > radius + 0.001:
                raise ValueError("Step exceeds running phase of " + src.name)


def main(args):
    validate(args)
    if args.stages < 1 or args.stages > 16:
        raise ValueError("Expected 1 to 16 continuation stages")
    args.out.mkdir(exist_ok=args.resume, parents=True)
    cfg = json.loads(json.dumps({k: v for k, v in vars(args).items() if k != "resume"}, default=str))
    if args.resume and json.loads((args.out / "config.json").read_text()) != cfg:
        raise ValueError("Different continuation arguments")
    (args.out / "config.json").write_text(json.dumps(cfg, indent=2))
    t = monotonic()
    jobs = []
    for src in args.skills:
        key, hand = src.name.rsplit("_", 1)
        if args.extend:
            doc = json.loads((src / "metrics.json").read_text())
            ray = np.asarray(doc["path"]["delta"])
            if np.linalg.norm(ray) < 0.001:
                raise ValueError("No direction to extend")
            jobs.append((src, src.name, ray * args.radius / np.linalg.norm(ray), args))
            continue
        for i in args.directions:
            phi = i * np.pi / 4.0
            offset = np.array([np.cos(phi), np.sin(phi)]) * args.radius
            if hand == "right":
                offset[0] *= -1.0
            suffix = "turn" if args.turn else ("reach" if args.carry or args.height else "path")
            if args.shorten:
                suffix += f"fast{args.shorten}d"
            if getattr(args, "lengthen", 0):
                suffix += f"long{args.lengthen}d"
            jobs.append((src, f"{key}{suffix}{i}_{hand}", offset, args))
    with ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        for key, move, err, score in pool.map(solve, jobs):
            print(key, move, err, score, round(monotonic() - t, 1), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--skills", nargs="+", type=Path, required=True)
    p.add_argument("--directions", nargs="+", type=int, default=[0, 4, 2, 6])
    p.add_argument("--extend", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--stages", type=int, default=1)
    p.add_argument(
        "--turn", action="store_true", help="Refit a turning approach per stage, compensating at the waist"
    )
    p.add_argument(
        "--carry",
        type=float,
        default=0.0,
        help="Proportion of approach displacement retained at final support",
    )
    p.add_argument(
        "--height",
        type=float,
        default=0.0,
        help="Signed vertical change at the strings per optimization stage",
    )
    p.add_argument(
        "--close-gaps",
        type=int,
        choices=range(0, 13),
        default=0,
        help="Feasibility passes for off-clock initial guesses before shooting",
    )
    p.add_argument(
        "--continuation-window",
        type=int,
        default=0,
        help="Fit overlapping segments before the full motion. Zero skips this step",
    )
    p.add_argument("--continuation-loops", type=int, default=3)
    p.add_argument("--shorten", type=int, default=0, help="Refit the run this many ticks faster per stage")
    p.add_argument(
        "--lengthen", type=int, default=0, help="Add 10 ms ticks to a longer sprint before the swing"
    )
    p.add_argument("--radius", type=float, default=0.15)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--threads", type=int, default=5)
    p.add_argument("--loops", type=int, default=15)
    p.add_argument("--pieces", type=int, default=2)
    p.add_argument("--joint", type=float, default=4.1)
    p.add_argument("--racket", type=float, default=5.0)
    p.add_argument("--pose", type=float, default=1.42)
    p.add_argument("--effort", type=float, default=0.246)
    p.add_argument("--capture", type=float, default=210.0)
    p.add_argument("--seed", type=int, default=391572)
    main(p.parse_args())
