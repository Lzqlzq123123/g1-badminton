"""Build fast local G1 blocks with a full shooting solve and a stability probe.

The targets are a small cover of the home-stance workspace from development
serves. Each one is solved independently for both arms. Only the learned
cycle and its force-feedback law go into the match. No launch, intercept
tick, optimized poses or control stream are looked up by a rally seed.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np

# Far court x, y, z and incoming velocity in SI units. Mirror the depth axis
# only, so opposite hands have the same signed side-of-body coverage.
COVER = (
    (3.37, -.06, 1.02, 12.4, -.43, -3.40),
    (3.42, -.32, .97, 11.9, -.62, -3.60),
    (3.32, .19, 1.13, 12.9, .05, -3.25),
    (3.07, .16, .88, 10.93, .29, -3.68),
    (3.07, -.20, .76, 10.57, -.28, -3.81),
    (3.22, .52, .88, 11.13, .38, -3.70),
    (3.62, .04, 1.13, 10.75, -.07, -3.17),
    (3.22, -.68, .88, 10.30, -.44, -3.63),
    (3.52, -.56, 1.13, 10.82, -.41, -3.22),
    (3.07, -.44, .76, 10.24, .04, -3.82),
    (3.52, .52, 1.13, 11.14, -.19, -3.12),
    (3.22, -.08, .88, 11.05, -.06, -3.65),
    (3.07, .64, .88, 10.97, .72, -3.68),
    (3.22, .40, .76, 10.44, .41, -3.83),
    (3.07, .04, .76, 9.81, .35, -3.87),
    (3.62, .16, .88, 10.87, -.38, -3.53),
    (3.52, -.20, 1.13, 11.49, -.33, -3.19),
    (3.07, -.44, 1.00, 11.46, -.31, -3.51),
    (3.31, .67, .93, 10.83, .60, -3.66),
    (3.35, -.82, 1.15, 11.14, -.65, -3.22),
    (3.23, .63, 1.26, 12.43, .52, -3.09),
    (3.69, .08, 1.26, 10.78, .14, -3.01),
    (3.59, -.42, 1.04, 11.21, -.47, -3.29),
    (3.23, .38, .93, 11.84, .18, -3.58),
    (3.35, -.52, 1.37, 11.07, -.59, -2.96),
    (3.69, .38, 1.15, 10.62, -.04, -3.05),
    (3.05, -.62, .71, 9.91, -.50, -3.84),
    (3.05, .18, .71, 9.89, .46, -3.91),
    (2.99, -.22, .93, 12.01, -.40, -3.66),
    (3.11, .08, 1.04, 10.82, .04, -3.43),
)


def pair(index, hand):
    if not 1 <= index <= len(COVER) or hand not in ("left", "right"):
        raise ValueError("Unknown block target or arm")
    x, y, z, vx, vy, vz = COVER[index - 1]
    s = 1. if hand == "right" else -1.
    return dict(hand=hand, home=[s * 3.65, -.48], point=[s * x, y, z],
                incoming=[s * vx, vy, vz], outgoing=[-s * 11.3, 0., 12.85],
                lead=20 if index <= 3 else 16, follow=58)


def trim_idle(source, lead):
    """Remove up to four initial *stationary* targets before optimizing."""
    from .g1_fit import Target

    events = np.flatnonzero(source.hits[:, 0])
    if events.tolist() != [20] or not 16 <= lead <= 20:
        raise ValueError("Expected one stroke and at least 160 ms")
    skip = 20 - lead
    first = slice(None, skip + 1)
    if (not np.allclose(source.q[first], source.q[0], atol=1.e-10, rtol=0.)
            or np.any(np.abs(source.v[first]) > 1.e-10)
            or not np.all(source.on[first])):
        raise ValueError("Refusing to truncate any moving target or support change")
    return Target(source.t[skip:] - source.t[skip], source.q[skip:].copy(),
                  source.v[skip:].copy(), source.on[skip:].copy(), source.hits[skip:].copy())


def solve(folder, spec, threads):
    from .g1_rally import MASS
    from .g1_skills import equilibrium, solve_swing, swing_target
    from .video_grip import Grip

    hand = spec["hand"]
    grip = Grip(hand == "left")
    ready, u = equilibrium(grip.m, grip.mot, hand, spec["home"])
    incoming, outgoing = spec["incoming"], spec["outgoing"]
    source = swing_target(grip, ready, spec["point"], incoming, outgoing, 20, spec["follow"])
    prior = trim_idle(source, spec["lead"])
    impulse = MASS * np.linalg.norm(np.subtract(outgoing, incoming))
    settings = dict(iterations=82, loops=7, commit=12, hold=6, threads=threads)
    b, doc = solve_swing(grip, ready, u, prior, impulse, **settings)
    doc.update(**spec, side="near" if hand == "left" else "far", options=settings)
    folder.mkdir(exist_ok=False)
    np.savez_compressed(folder / "control.npz", **b)
    (folder / "metrics.json").write_text(json.dumps(doc, indent=2, allow_nan=False))
    return b, doc


def build(job):
    from .g1_cycle_balance import assess, plant

    root, index, hand, threads, trials = job
    dest = root / f"parry{index:02d}_{hand}"
    with (root / (dest.name + ".log")).open("x", buffering=1) as log, redirect_stdout(log):
        try:
            b, doc = solve(dest, pair(index, hand), threads)
        except (ArithmeticError, ValueError) as exc:
            return dict(name=dest.name, failed=str(exc))
        sim, d, w = plant(hand, threads)
        limits = sim.m.jnt_range[1:]
        joint = b["q"][:, 7:]
        excess = np.abs(joint - joint.clip(limits[:, 0], limits[:, 1])).max()
        result = assess(sim, d, w, b, doc, b["K"], 114623, trials)
        result.update(max_joint=float(excess), end_v=float(doc["end_speed"]),
                      ik=float(np.linalg.norm(doc["residual"][:3])))
        (dest / "jitter98.json").write_text(json.dumps(result, indent=2, allow_nan=False))
        return dict(name=dest.name, **result)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--indices", nargs="+", type=int, choices=range(1, len(COVER) + 1),
                   default=list(range(1, 4)))
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--trials", type=int, default=36)
    a = p.parse_args()
    if min(a.threads, a.workers, a.trials) < 1 or len(set(a.indices)) != len(a.indices):
        raise ValueError("Invalid worker settings or repeated block targets")
    a.out.mkdir(exist_ok=False, parents=True)
    jobs = [(a.out, i, arm, a.threads, a.trials) for i in a.indices for arm in ("left", "right")]
    with ProcessPoolExecutor(a.workers, mp_context=mp.get_context("fork")) as pool:
        for result in pool.map(build, jobs):
            print(json.dumps(result, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
