"""Translate a future shot using a learned physical approach.

The translations below apply to nominal state targets only. Joints, trunk
and foot positions in the simulation change as a result of actuation.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .g1_cycle import Cycle
from .g1_rally import Air


@dataclass
class Step:
    name: str
    offset: np.ndarray
    commands: dict
    origin: np.ndarray

    @property
    def ticks(self):
        return len(self.commands["ctrl"])


def step_span(offset, motion, calibration):
    """Share one estimate of support displacement between selection and control.

    The last predicted pelvis point can differ from the requested endpoint,
    especially after a fast shuffle. Only the *next reference* is translated.
    Neither the stepping commands nor the physical state are changed.
    """
    if not 0 <= calibration <= 1:
        raise ValueError("Step calibration must be in [0,1]")
    if not calibration:
        return offset
    q = motion["q"]
    if q.ndim != 2 or q.shape[1] != 36 or len(q) != len(motion["ctrl"]) + 1:
        raise ValueError("Need a terminal pose on the full G1 control clock")
    actual = q[-1, :2] - q[0, :2]
    if not np.isfinite(actual).all() or actual @ offset <= 0.0 or np.linalg.norm(actual) >= 1.3:
        raise ValueError("Invalid predicted step displacement")
    return (1.0 - calibration) * offset + calibration * actual


def load_steps(paths, *, calibration=0.0):
    steps = {"left": [], "right": []}
    names = set()
    for path in paths:
        student, docs = Cycle.load(path)
        for name, doc in docs.items():
            origin = np.asarray(doc["home"])
            motion = student.generate(doc)
            offset = np.subtract(doc["finish_home"], origin)
            if (
                name in names
                or not name.startswith("step")
                or not 0.0 < np.linalg.norm(offset) < 1.3
                or any(doc["outgoing"])
                or np.linalg.norm(motion["q"][0, :2] - origin) > 0.01
            ):
                raise ValueError("Invalid approach policy " + name)
            span = step_span(offset, motion, calibration)
            steps[doc["hand"]].append(Step(name, span, motion, origin))
            names.add(name)
    return steps


def offsets(p):
    """Origin of each possible motion in the current stance coordinate system."""
    if getattr(p, "relative_starts", False):
        return (p.stance + p.translation) - p.starts
    return np.broadcast_to(p.translation, p.starts.shape)


def align(p, idx):
    """Change the reference origin only. Do not remove any tracking error."""
    if getattr(p, "relative_starts", False):
        p.translation = p.stance + p.translation - p.starts[idx]
        p.stance = p.starts[idx].copy()


def refresh_points(p):
    shift = offsets(p)
    points = p.points.copy()
    points[:, :2] += shift
    stances = p.starts + shift
    p.world_points = points if p.frame is None else p.frame.global_position(points)
    p.world_starts = (
        stances if p.frame is None else p.frame.global_position(np.c_[stances, np.zeros(len(stances))])[:, :2]
    )


def before_stroke(p, idx, delay, step):
    """Place a step immediately before the stroke, without editing the past."""
    before = p.translation.copy()
    start = delay if step is None else delay - step.ticks
    if start < p.step:
        raise ValueError("Insufficient time for a physical step")
    if step is not None:
        from .g1_cycle_tread import approach

        b = approach(p, step)
        window = slice(start, delay)
        p.nom[window] = b["q"][:-1]
        p.nom[window, :2] += p.starts[idx] + before - step.origin
        p.speed[window] = b["v"][:-1]
        p.K[window] = b["K"]
        p.u[window] = b["ctrl"]
        p.translation = before + step.offset
    length = len(p.book[idx]["ctrl"])
    end = delay + length
    p.nom[delay:end, :2] += p.translation
    p.nom[end:, :2] = np.asarray(p.docs[idx]["finish_home"]) + p.translation
    p.plan["hits"][delay + p.docs[idx]["lead"], 1:3] += p.translation
    runup = getattr(p, "runup", None)
    if runup is not None and step is not None:
        runup.apply(p, step, idx, start)
    return start


def arrivals(path, grid, centres, first, reach, *, window=0):
    """Feasible ticks near closest approach, respecting the entire motor prefix.

    An earlier or later contact point can be easier for the hand even at a
    slightly greater distance. All distances are to the causal air forecast.
    """
    if not isinstance(window, int) or not 0 <= window <= 8:
        raise ValueError("Contact window must be between zero and eight ticks")
    if not len(grid) or not len(centres):
        return np.empty(0, int), np.empty(0, int), np.empty(0)
    d = path[:, :3]
    # A single distance matrix avoids a separate forecast per leg/arm pair.
    cost = (centres * centres).sum(1)[:, None] + (d * d).sum(1) - 2.0 * (centres @ d.T)
    cost[grid < first[:, None]] = np.inf
    best = cost.argmin(1)
    gap = np.sqrt(np.maximum(0.0, cost[np.arange(len(cost)), best]))
    ids = np.flatnonzero(gap < reach)
    if window and len(ids):
        candidate = best[ids, None] + np.arange(-window, window + 1)
        i, j = np.nonzero((candidate >= 0) & (candidate < len(grid)))
        stamps = candidate[i, j]
        rows = ids[i]
        delta = cost[rows, stamps]
        keep = delta < reach**2
        return rows[keep], stamps[keep], np.sqrt(np.maximum(0.0, delta[keep]))
    return ids, best[ids], gap[ids]


def playable(centres, finish, direction):
    """Contact location and nominal final stance for a translated run."""
    return (
        (centres[:, 0] * direction > 0.0)
        & (np.abs(centres[:, 1]) < 3.25)
        & (np.abs(centres[:, 0]) < 7.2)
        & (finish[:, 0] * direction > 0.48)
        & (np.abs(finish[:, 0]) < 7.95)
        & (np.abs(finish[:, 1]) < 3.65)
    )


def feasible_parry(special, steps, incoming, gap, radius):
    """Short blocks are local strokes. Check only the current flight estimate."""
    if not 0. < radius <= .55:
        raise ValueError("Invalid short block reach")
    return (~special | ((steps == 0) & (np.abs(incoming[:, 3]) >= 8.6)
                        & (incoming[:, 5] < -.6) & (incoming[:, 2] >= .52)
                        & (gap <= radius)))


def options(p, now, state, valid, free, reach, drag, frame=None, *, scored=False):
    """Compute contact candidates from the observed shuttle alone."""
    if state[2] <= 0.013 or abs(state[3]) < 1.0e-6:
        return []
    begin = max(int(np.ceil(now * 100.0 - 1.0e-8)), int(free))
    air = Air(now, state[:3], state[3:], drag=drag)
    stop, _ = air.fault()
    grid = np.arange(begin, int(np.ceil(stop * 100.0 - 1.0e-8)))
    if not len(grid):
        return []
    path = air.state(grid * 0.01)
    steps = [None] + [s for s in p.steps if s.ticks < len(grid)]
    shift = np.vstack([np.zeros(2) if step is None else step.offset for step in steps])
    duration = np.array([0 if step is None else step.ticks for step in steps])
    ii = np.flatnonzero(valid)
    js = np.repeat(np.arange(len(steps)), len(ii))
    ii = np.tile(ii, len(steps))
    first = begin + duration[js] + np.rint(100.0 * p.leads[ii]).astype(int)
    centres = p.points[ii].copy()
    displacement = offsets(p)[ii] + shift[js]
    centres[:, :2] += displacement
    if frame is not None:
        centres = frame.global_position(centres)
    good = (centres[:, 0] * state[3] > 0.0) & (first <= grid[-1]) & (np.abs(centres[:, 1]) < 3.25)
    if getattr(p, "relative_starts", False):
        # Translated runs must still finish on the receiving side. The offset
        # affects the nominal rest state. It never changes physical joint data.
        finish = p.finishes[ii] + displacement
        if frame is not None:
            finish = frame.global_position(np.c_[finish, np.zeros(len(finish))])[:, :2]
        good &= playable(centres, finish, np.sign(state[3]))
    ii, js, centres, first = (a[good] for a in (ii, js, centres, first))
    ix, k, gap = arrivals(path, grid, centres, first, reach, window=getattr(p, "contact_window", 0))
    if len(ix) and getattr(p, "parry_reach", 0.):
        keep = feasible_parry(p.parry[ii[ix]], js[ix], path[k], gap, p.parry_reach)
        ix, k, gap = ix[keep], k[keep], gap[keep]
    if not len(ix):
        return []
    ii, js = ii[ix], js[ix]
    # A small cost for another support change avoids needless prep hops.
    cost = gap + 0.021 * (js != 0) + 0.018 * np.linalg.norm(shift[js], axis=1)
    if p.router is not None:
        cost = p.router(p, ii, js, gap, path[k], centres[ix], steps, cost, frame)
    if getattr(p, "tread_risk", 0.0):
        from .g1_cycle_tread import route_margin

        cost = cost + route_margin(p, ii, js, steps)
    rank = np.lexsort((ii, grid[k], cost))
    return [
        (float(gap[r]), int(grid[k[r]]), int(ii[r]), path[k[r]], steps[js[r]])
        + ((float(cost[r]),) if scored else ())
        for r in rank
        if np.isfinite(cost[r])
    ]


def configure(players, args):
    paths = getattr(args, "footwork", None)
    calibration = getattr(args, "step_calibration", 0.0)
    if calibration and not paths:
        raise ValueError("Step calibration requires a footwork policy")
    steps = load_steps(paths, calibration=calibration) if paths else None
    runup = None
    if getattr(args, "runup_policy", None):
        if not paths:
            raise ValueError("Run-up corrections require a footwork policy")
        from .g1_cycle_runup import RunUp

        runup = RunUp(args.runup_policy, getattr(args, "runup_strength", 1.0))
    for p in players:
        p.runup = runup
        p.parry_reach = getattr(args, "parry_reach", 0.)
        p.parry_isolated = getattr(args, "parry_isolated", False)
        if not 0. <= p.parry_reach <= .55 or (p.parry_isolated and not p.parry_reach):
            raise ValueError("Expected a bounded short block reach")
        if p.parry_reach:
            p.parry = np.array([name.startswith("parry") for name in p.names])
        gain = getattr(args, "joint_brake", 0.0)
        p.joint_brake = None
        if gain:
            from .g1_cycle_brake import JointBrake

            p.joint_brake = JointBrake.motor(p, gain, getattr(args, "brake_lead", 0.009))
        if getattr(args, "preference_min_height", 0.0) and not getattr(args, "preference", None):
            raise ValueError("A minimum preference height requires --preference")
        if getattr(args, "infer_stride", False) and not getattr(args, "preference", None):
            raise ValueError("--infer-stride requires a preference policy")
        p.contact_window = getattr(args, "contact_window", 0)
        if not 0 <= p.contact_window <= 8:
            raise ValueError("Contact window must be between zero and eight ticks")
        p.intent_gain = getattr(args, "intent_gain", 0.0)
        if not 0.0 <= p.intent_gain <= 1.0:
            raise ValueError("Expected a direction correction gain in [0, 1]")
        p.relative_starts = getattr(args, "relative_starts", False)
        p.steps = steps[p.hand] if steps else []
        p.router = None
        if getattr(args, "picker", None):
            from .g1_cycle_picker import Picker

            p.router = Picker(
                args.picker,
                p,
                args.picker_gain,
                getattr(args, "picker_risk", 0.82),
                getattr(args, "picker_floor", None),
                getattr(args, "picker_jump", 0.65),
            )
            if getattr(args, "preference", None):
                from .g1_cycle_rank import Preference

                p.router.minimum_height = getattr(args, "preference_min_height", 0.0)
                if not 0.0 <= p.router.minimum_height <= 5.0:
                    raise ValueError("Invalid minimum height")

                if p.router.models[0].width != 38:
                    raise ValueError("A comparison network needs the 38-feature picker")
                p.router.preference = Preference(
                    args.preference,
                    p.names,
                    getattr(args, "preference_share", 0.65),
                    getattr(args, "limit_risk", 0.20),
                )
                if getattr(args, "infer_stride", False):
                    p.router.preference.infer_strides(p)
            if getattr(args, "route_policy", None):
                p.router.load_route(args.route_policy, args.route_gain)
        elif getattr(args, "preference", None):
            raise ValueError("A comparison network requires --picker")
        elif getattr(args, "route_policy", None):
            raise ValueError("--route-policy requires the prior --picker")
        elif getattr(args, "picker_floor", None) is not None:
            raise ValueError("A route acceptance threshold requires a trained picker")
        p.translation = np.zeros(2)
    if getattr(args, "tread", None):
        from .g1_cycle_tread import install

        install(
            players, args.tread, getattr(args, "contact_scale", 1.0), risk=getattr(args, "tread_risk", 0.0)
        )
    elif getattr(args, "tread_risk", 0.0):
        raise ValueError("Calibration cost requires --tread")


def add_start_options(parser):
    parser.add_argument("--base-depth", type=float, help="Distance from the net before the serve, in metres")
    parser.add_argument("--base-y", type=float, help="Lateral coordinate before the serve, in metres")


def add_options(parser):
    parser.add_argument("--parry-reach", type=float, default=0.,
                        help="Gate short blocks by forecast speed, height and reach (m)")
    parser.add_argument("--parry-isolated", action="store_true",
                        help="Use only the distilled local regulator on short blocks")
    parser.add_argument(
        "--lazy-motions", action="store_true", help="Generate each worker's feedback plans on first use"
    )
    parser.add_argument(
        "--wrist-floor",
        type=float,
        nargs=2,
        metavar=("WINDOW", "METRES"),
        help="Minimum planned contact height for one wrist stage, indexed by remaining ticks",
    )
    add_start_options(parser)
    parser.add_argument("--runup-policy", type=Path, help="Correct the approach and launch as a single motion")
    parser.add_argument("--runup-strength", default=1.0, type=float, help="Strength of the learned run-up adjustment")
    parser.add_argument(
        "--step-calibration", type=float, default=0.0,
        help="Use the learned step end point for routing and handoff (0=requested, 1=predicted)"
    )
    parser.add_argument(
        "--joint-brake", type=float, default=0.0, help="Predictive PD braking fraction near joint stops"
    )
    parser.add_argument("--brake-lead", type=float, default=0.009, help="Joint extrapolation time in seconds")
    parser.add_argument(
        "--contact-window",
        type=int,
        default=0,
        help="Also score feasible ticks either side of closest approach (100 Hz)",
    )
    parser.add_argument(
        "--intent-gain",
        type=float,
        default=0.0,
        help="Adapt free-shot racket intention to forecast and court geometry",
    )
    parser.add_argument(
        "--support-blend",
        type=float,
        default=0.0,
        help="Interpolate adjacent strokes with matching start, finish and duration",
    )
    parser.add_argument("--landing-policy", type=Path, help="Optional post-impact PPO on trained skills")
    parser.add_argument("--follow", type=Path, help="Learned braking at the end of a swing")
    parser.add_argument("--follow-strength", type=float, default=1.0)
    parser.add_argument(
        "--replant", action="store_true", help="Test a support-centred target after completing each motion"
    )
    parser.add_argument(
        "--arm-guard", type=float, default=0.0, help="Optional pre-contact arm limit threshold in radians"
    )
    parser.add_argument("--rescue", type=Path, help="Late 14-axis learned arm correction")
    parser.add_argument("--rescue-mode", choices=("direct", "check", "ensemble"), default="check")
    parser.add_argument("--rescue-low", type=float, default=0.939)
    parser.add_argument("--pitch-guard", type=float, default=0., help="Short-range speed and depth teacher")
    parser.add_argument("--pitch-window", type=int, default=4, help="Ticks before impact for --pitch-guard")
    parser.add_argument("--pitch-policy", type=Path, help="Distilled late trajectory correction")
    parser.add_argument("--pitch-min", type=float, default=.4)
    parser.add_argument("--pitch-strength", type=float, default=1.)
    parser.add_argument("--windup-policy", type=Path, help="Learned correction 60 ms before contact")
    parser.add_argument("--windup-min", type=float, default=.25)
    parser.add_argument("--windup-strength", type=float, default=1.)
    parser.add_argument("--clearance-policy", type=Path, help="Learned two-arm follow-through")
    parser.add_argument("--clearance-min", type=float, default=.4)
    parser.add_argument("--clearance-strength", type=float, default=1.)
    parser.add_argument(
        "--clearance-preview", action="store_true",
        help="Screen learned arm proposals with a 150 ms nominal dynamics rollout",
    )
    parser.add_argument(
        "--swept-release", action="store_true", help="Test mid-tick arm and shaft clearance after a stroke"
    )
    parser.add_argument(
        "--release-guard",
        type=float,
        default=0.0,
        help="Optional post-strike clearance check threshold in radians",
    )
    parser.add_argument(
        "--relative-starts",
        action="store_true",
        help="Reuse each motor cycle at the current support location, preserving tracking errors",
    )
    parser.add_argument("--route-policy", type=Path, help="Categorical route PPO checkpoint")
    parser.add_argument("--route-gain", type=float, default=1.0)
    parser.add_argument(
        "--picker-jump",
        type=float,
        default=0.65,
        help="Value of a predicted stable dual-foot smash in route choice",
    )
    parser.add_argument("--picker", type=Path)
    parser.add_argument(
        "--preference", type=Path, help="Network comparing candidate actions on matching launches"
    )
    parser.add_argument(
        "--infer-stride", action="store_true",
        help="Use the generated approach of previously unseen experts to rank their movements",
    )
    parser.add_argument("--preference-share", type=float, default=0.65)
    parser.add_argument(
        "--preference-min-height",
        type=float,
        default=0.0,
        help="Require a feasible predicted contact at least this high before comparing the set",
    )
    parser.add_argument("--limit-risk", type=float, default=0.20, help="Cost for predicted joint excursions")
    parser.add_argument(
        "--picker-risk", type=float, default=0.82, help="Fall penalty when ranking possible strokes"
    )
    parser.add_argument(
        "--picker-floor",
        type=float,
        help="Minimum predicted stable return probability minus 0.72 times the fall probability",
    )
    parser.add_argument("--picker-gain", type=float, default=0.22)
    parser.add_argument(
        "--footwork", type=Path, action="append", help="Student for physical approach steps, may be repeated"
    )


class Ready:
    """Unload the feet and regain a launch stance in an unbooked interval."""

    def __init__(self, path, hand, index, threshold):
        net, docs = Cycle.load(path)
        name = f"ready{index}_{hand}"
        doc = docs[name]
        if (
            doc["hand"] != hand
            or doc["lead"] != index
            or any(doc["outgoing"])
            or not np.allclose(doc["home"], doc["finish_home"])
            or not 0.0 <= threshold < 0.5
        ):
            raise ValueError("Expected an in-place recovery policy")
        self.b = net.generate(doc)
        self.origin = np.asarray(doc["home"])
        self.threshold = threshold
        self.name = name

    def book(self, p, j, entry):
        """Schedule only after a completed motion. Never replace a new shot."""
        b = self.b
        stop = j + len(b["ctrl"])
        if (
            p.free != j
            or p.step != j
            or stop >= len(p.u)
            or "ready" in entry
            or p.docs[p.last_stroke]["lead"] > 45
        ):
            return False
        # Read leg angles and velocity, not a privileged future landing pose.
        leg_error = np.linalg.norm(p.d.qpos[7:19] - b["q"][0, 7:19])
        if (
            leg_error < self.threshold
            or leg_error > 0.65
            or p.d.qpos[2] < 0.64
            or np.linalg.norm(p.d.qvel[:3]) > 0.40
        ):
            return False
        section = slice(j, stop)
        p.nom[section] = b["q"][:-1]
        p.nom[section, :2] += p.stance + p.translation - self.origin
        p.speed[section] = b["v"][:-1]
        p.K[section] = b["K"]
        p.u[section] = b["ctrl"]
        p.free = stop
        entry.update(ready=self.name, ready_start=j * 0.01, leg_error=leg_error, free=stop * 0.01)
        return True
