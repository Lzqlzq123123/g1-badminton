"""Native closed-loop assay for goal-conditioned motor cycles.

Trials start in two-foot support before the approach. A launch is the only
ball input supplied by the test. The policy must forecast the contact time,
strike a freely falling shuttle and settle even if it misses.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import monotonic

import mujoco
import numpy as np
import torch

from . import g1_cycle_route as route
from . import g1_cycle_sensor as sensing
from .g1_audit import jump, propulsion
from .g1_benchmark import jump_smash
from .g1_cycle import Cycle
from .g1_cycle_rk import shoot
from .g1_exchange import contact_grid
from .g1_rally import Air, Player, build
from .g1_skills import equilibrium
from .video_flight import DRAG


def synthesize(net, doc, m, d):
    """Build a standalone local feedback law from the network and goal."""
    plan = net.generate(doc)
    n = len(plan["ctrl"])
    plan["hits"] = np.zeros((n + 1, 8))
    plan["recoil"] = np.zeros((n, 35))
    k = doc["lead"]
    d.qpos[:] = plan["q"][k]
    mujoco.mj_fwdPosition(m, d)
    delta = np.subtract(doc["outgoing"], doc["incoming"])
    normal = delta / np.linalg.norm(delta)
    sign = np.sign(normal @ d.site("near/sweet_spot").xmat.reshape(3, 3)[:, 2])
    plan["hits"][k] = np.r_[sign, doc["point"], normal, 0.0]
    return plan


class LazyBook:
    """Generate just the selected feedback laws for a single point.

    Forward kinematics for the racket face must always use scratch data.
    A late cache miss must leave the live free base and joints untouched.
    """

    def __init__(self, net, docs, model):
        self.net, self.docs, self.model = net, docs, model
        self.scratch = mujoco.MjData(model)
        self.cache = {}

    def __len__(self):
        return len(self.docs)

    def __getitem__(self, index):
        i = range(len(self))[index]
        if i not in self.cache:
            self.cache[i] = synthesize(self.net, self.docs[i], self.model, self.scratch)
        return self.cache[i]


class Motor(Player):
    def __init__(self, net, goals, hand, *, lazy=False):
        self.hand = hand
        self._stance_cache = {}
        self.translation = np.zeros(2)
        self.steps = []
        self.router = None
        self.side = "near" if hand == "left" else "far"
        self.m, self.d, self.mot = m, d, mot = build(hand)
        self.dt = m.opt.timestep
        self.ddp = True
        self.scale, self.cap = 1.0, 0.6
        self.kp = m.actuator_gainprm[mot.a, 0]
        self.limit = m.actuator_forcerange[mot.a, 1]
        self.site = m.site("near/sweet_spot").id
        self.grip = m.site_bodyid[self.site]
        self.collision = mujoco.MjData(m)
        self.delta = np.empty(70)
        self.names = [name for name, doc in goals.items() if doc["hand"] == hand]
        self.docs = [goals[k] for k in self.names]
        self.book = LazyBook(net, self.docs, m) if lazy else [synthesize(net, doc, m, d) for doc in self.docs]
        self.points = np.array([doc["point"] for doc in self.docs])
        self.leads = np.array([doc["lead"] * 0.01 for doc in self.docs])
        self.starts = np.array([doc["home"] for doc in self.docs])
        self.finishes = np.array([doc["finish_home"] for doc in self.docs])

    def control(self, k):
        j = self.step
        super().control(k)
        brake = getattr(self, "joint_brake", None)
        if brake is not None and self.step != j and j < len(self.u):
            axes = self.mot.a
            self.d.ctrl[axes] = brake(self.d.qpos[7:], self.d.qvel[6:], self.d.ctrl[axes])

    def ready(self, home):
        home = tuple(home)
        if home not in self._stance_cache:
            if len(self._stance_cache) >= 8:
                self._stance_cache.pop(next(iter(self._stance_cache)))
            model, motors = getattr(self, "support_model", (self.m, self.mot))
            self._stance_cache[home] = equilibrium(model, motors, self.hand, home)
        return self._stance_cache[home]

    def wait(self, home, ticks):
        """Start in support. There is no chosen swing at this point."""
        self.translation = np.zeros(2)
        self.stance = np.array(home, dtype=float)
        q, u = self.ready(tuple(home))
        self.nom = np.tile(q, (ticks + 1, 1))
        self.speed = np.zeros((ticks + 1, 35))
        self.K = np.tile(self.book[0]["rest_gain"], (ticks, 1, 1))
        self.plan = dict(ctrl=np.tile(u, (ticks, 1)))
        self.index = np.arange(ticks + 1) * 20
        self.begin()

    def reserve(self, idx, delay, tail, *, in_progress=False):
        b, doc = self.book[idx], self.docs[idx]
        # During a delayed start the robot must hold its own support. The
        # selected stroke may have been trained several metres away.
        origin = self.stance if in_progress and getattr(self, "relative_starts", False) else doc["home"]
        q0, u0 = self.ready(tuple(origin))
        q1, u1 = self.ready(tuple(doc["finish_home"]))
        n = len(b["ctrl"])

        def extend(start, motion, end):
            return np.concatenate(
                (
                    np.broadcast_to(start, (delay, *start.shape)),
                    motion,
                    np.broadcast_to(end, (tail, *end.shape)),
                )
            )

        rest = b["rest_gain"]
        self.K = extend(rest, b["K"], rest)
        ctrl = extend(u0, b["ctrl"], u1)
        self.nom = np.vstack([extend(q0, b["q"][:-1], q1), q1])
        self.speed = np.vstack([extend(np.zeros(35), b["v"][:-1], np.zeros(35)), np.zeros(35)])
        self.index = np.arange(len(ctrl) + 1) * 20
        self.plan = dict(
            q=self.nom,
            v=self.speed,
            ctrl=ctrl,
            K=self.K,
            t=self.index * self.dt,
            hits=np.zeros((len(ctrl) + 1, 8)),
            recoil=np.zeros((len(ctrl), 35)),
            steps=np.full(len(ctrl), 20),
        )
        self.plan["hits"][delay : delay + n] = b["hits"][:-1]
        if in_progress:
            if self.step > delay:
                raise ValueError("Cannot change a past action")
            self.u = ctrl.copy()
        else:
            self.begin()
        return n


def launched(task, seed, level, delay):
    """Vary opponent origin, flight time and 3D intercept independently."""
    rng = np.random.default_rng(seed)
    direction = 1 if task["hand"] == "left" else -1
    # Vary the opposing player's location while keeping the feed over the net.
    origin = np.array([direction * 2.55, 0.0, 1.78])
    p = np.array(task["point"])
    for _ in range(24):
        a = origin + level * rng.uniform([-1.0, -1.85, -0.6], [1.0, 1.85, 0.56])
        target = p + level * rng.uniform([-0.10, -0.12, -0.07], [0.10, 0.12, 0.07])
        arrival = max(0.65, 0.01 * (task["lead"] + delay)) + level * rng.uniform(-0.065, 0.065)
        try:
            v = shoot(target - a, arrival, steps=38)
        except ValueError:
            continue
        if np.linalg.norm(v) > 85:
            continue
        flight = Air(0.0, a, v)
        if flight.fault()[0] > arrival and flight.net() is not None:
            return np.r_[a, v]
    raise RuntimeError("No valid feed")


ZONES = {"front": (0.25, 2.25), "middle": (2.25, 4.50), "deep": (4.50, 6.69)}


TWINS = ("twin_drop", "twin_clear")
SERVES = (*ZONES, "loft", *TWINS, "defensive_lift", "fast_smash")


def twin_feed(hand, seed, zone):
    """Matched launches at two depths, independent of players or skills.

    A pair shares its origin and target lateral coordinate. Only the free
    flight initial velocity changes. Neither the caller's requested depth
    nor the ground target is made available to the deployed controller.
    """
    if hand not in ("left", "right") or zone not in TWINS:
        raise ValueError("Invalid hand or paired flight")
    rng = np.random.default_rng(526911 + seed)
    sign = 1.0 if hand == "left" else -1.0
    origin = np.array([sign * rng.uniform(0.78, 2.8), rng.uniform(-2.18, 2.18), rng.uniform(1.85, 2.48)])
    y = rng.uniform(-2.45, 2.45)
    short = rng.uniform(0.76, 2.19)
    deep = rng.uniform(5.36, 6.61)
    drop = zone == "twin_drop"
    target = np.array([-sign * (short if drop else deep), y, .013])
    for i in range(32):
        if drop:
            span = rng.uniform(1.12, 1.60) if i < 16 else rng.uniform(1.60, 1.84)
        else:
            span = rng.uniform(2.05, 2.46)
        try:
            speed = shoot(target - origin, span, steps=44)
        except ValueError:
            continue
        if np.linalg.norm(speed) > 85.0:
            continue
        air = Air(0.0, origin, speed)
        t, fault = air.fault()
        if fault == "ground" and air.net() is not None and np.linalg.norm(air.state(t)[:3] - target) < .002:
            return np.r_[origin, speed]
    raise ArithmeticError(f"Cannot serve the requested pair at seed {seed}")


def high_clear(hand, seed):
    """Draw a descending high ball over the full singles width.

    Neither the hitter nor a skill bank is an argument. Keep the sampled
    cross-court location fixed while retrying origins. Reject net faults,
    lines outside singles and trajectories too fast to be training feeds.
    """
    if hand not in ("left", "right"):
        raise ValueError("Unknown receiving hand")
    direction = 1 if hand == "left" else -1
    rng = np.random.default_rng(seed + 861782)
    x, y = rng.uniform(4.05, 5.55), rng.uniform(-2.37, 2.37)
    place = np.array([-direction * x, y, 2.45])
    for i in range(50):
        start_y = rng.uniform(-2.35, 2.35) if i < 16 else np.clip(y + rng.uniform(-0.15, 0.15), -2.45, 2.45)
        start = np.array([direction * rng.uniform(1.05, 4.15), start_y, rng.uniform(1.18, 2.42)])
        duration = rng.uniform(1.55, 2.15)
        try:
            speed = shoot(place - start, duration, steps=44)
        except ValueError:
            continue
        if np.linalg.norm(speed) > 85.0:
            continue
        air = Air(0.0, start, speed)
        stop, fault = air.fault()
        if fault != "ground" or air.net() is None or stop <= duration:
            continue
        end = air.state(stop)
        mark = air.state(duration)
        if (
            abs(end[0]) <= 6.70
            and abs(end[1]) <= 2.59
            and mark[5] < -1.0
            and np.linalg.norm(mark[:3] - place) < 0.004
        ):
            return np.r_[start, speed]
    raise ArithmeticError("Could not serve a legal high clear")


def defensive_lift(hand, seed):
    """A random lift from an opponent defending a smash in the middle court.

    Sample launch position and velocity, never a contact location, destination
    or receiver state. Reject faults before play. No path is saved or passed
    to the robot. Ranges cover the central part of the defensive replies in
    the development duels, with extra lateral and speed variation.
    """
    if hand not in ("left", "right"):
        raise ValueError("Unknown receiving hand")
    direction = 1 if hand == "left" else -1
    rng = np.random.default_rng(seed + 628371)
    for _ in range(64):
        x = rng.uniform([2.70, -0.84, 0.80, -13.4, -1.55, 11.5],
                        [3.42, 0.84, 1.54, -10.0, 1.55, 18.8])
        x[[0, 3]] *= direction
        air = Air(0.0, x[:3], x[3:])
        t, fault = air.fault()
        landing = air.state(t)
        if (fault == "ground" and air.net() is not None and -6.70 <= direction * landing[0] < 0
                and abs(landing[1]) <= 2.59):
            return x
    raise ArithmeticError("Could not draw a legal defensive lift")


def fast_smash(hand, seed):
    """A varied, central smash from free launch states independent of the robot.

    Reject faults using only the air model. Include steep and flat attacks,
    including balls out of immediate reach. The tracker receives positions
    at its usual latency. No hand target or impact time enters the policy.
    """
    if hand not in ("left", "right"):
        raise ValueError("Unknown receiving hand")
    direction = 1 if hand == "left" else -1
    rng = np.random.default_rng(seed + 951637)
    for _ in range(128):
        x = rng.uniform([2.05, -.48, 1.94, -46.0, -3.1, -8.4],
                        [2.87, .48, 2.29, -32.0, 3.1, -3.7])
        x[[0, 3]] *= direction
        air = Air(0., x[:3], x[3:])
        t, fault = air.fault()
        if fault == "ground" and air.net() is not None:
            landing = air.state(t)
            if -6.70 <= direction * landing[0] < 0. and abs(landing[1]) <= 2.59:
                return x
    raise ArithmeticError("Could not draw a legal smash")


def court_feed(hand, seed, zone):
    """An independent test server. It knows neither the skills nor the pose.

    Draw an untouched ground point before choosing the launch. Keep this
    point fixed on retries, even for difficult cross-court feeds. Only the
    physical initial state is returned to the simulator.
    """
    if zone in TWINS:
        return twin_feed(hand, seed, zone)
    if zone == "loft":
        return high_clear(hand, seed)
    if zone == "defensive_lift":
        return defensive_lift(hand, seed)
    if zone == "fast_smash":
        return fast_smash(hand, seed)
    if hand not in ("left", "right") or zone not in ZONES:
        raise ValueError("Choose a hand and a singles court zone")
    sign = 1.0 if hand == "left" else -1.0
    rng = np.random.default_rng(seed + 17963 * list(ZONES).index(zone))
    target = np.array([-sign * rng.uniform(*ZONES[zone]), rng.uniform(-2.58, 2.58), 0.013])
    for i in range(64):
        if zone == "deep":
            x = rng.uniform(1.3, 4.35)
            span = rng.uniform(1.98, 2.42)
        elif zone == "middle":
            x = rng.uniform(1.2, 4.55)
            span = rng.uniform(1.05, 1.87)
        else:
            x = rng.uniform(0.50, 2.8) if i < 8 else rng.uniform(0.32, 0.60)
            span = rng.uniform(1.08, 1.67)
        origin = np.array([sign * x, rng.uniform(-2.25, 2.25), rng.uniform(1.42, 2.48)])
        try:
            v = shoot(target - origin, span, steps=48)
        except ValueError:
            continue
        if np.linalg.norm(v) > 85.0:
            continue
        air = Air(0.0, origin, v)
        t, why = air.fault()
        if why == "ground" and air.net() is not None and np.linalg.norm(air.state(t)[:3] - target) < 0.005:
            return np.r_[origin, v]
    raise ArithmeticError("Could not serve the drawn ground point")


def schedule(player, opening, home, reach=0.235, frame=None, tick=0, drag=DRAG, *, subset=None):
    # Only the incoming free-flight state is visible. No target name or target
    # XYZ from the launch generator is provided to the controller.
    valid = np.linalg.norm(player.starts - home, axis=1) < 1.0e-5
    portable = getattr(player, "relative_starts", False)
    if portable:
        valid[:] = True
    if subset is not None:
        valid &= subset
    if portable or getattr(player, "steps", None) or getattr(player, "router", None) is not None:
        choices = route.options(player, tick * 0.01, opening, valid, tick, reach, drag, frame)
        if not choices:
            return None
        gap, stamp, idx, forecast, step = choices[0]
        return idx, stamp - player.docs[idx]["lead"], forecast, gap, step
    points = player.points if frame is None else frame.global_position(player.points)
    hits = contact_grid(tick * 0.01, opening, points, player.leads, tick, reach, valid, drag=drag)
    if not hits:
        return None
    gap, stamp, idx, forecast = hits[0]
    return idx, stamp - player.docs[idx]["lead"], forecast, gap


def result(info, t, q, v, sole, load, contact, net, landing, finish, other, desired):
    # Signed root attitude is not tied to a quaternion hemisphere.
    tilt = 2 * np.arcsin(np.clip(np.linalg.norm(q[:, 4:6], axis=1), 0.0, 1.0))
    path = np.linalg.norm(np.diff(q[:, :2], axis=0), axis=1)
    start = q[0, :2]
    floor = (q[:, 2] < 0.33) | (tilt > 1.39)
    stable = (
        not floor.any()
        and other < 0.005
        and np.all(q[-20:, 2] > 0.59)
        and tilt[-20:].max() < 0.37
        and np.linalg.norm(v[-20:, :3], axis=1).max() < 0.45
        and np.linalg.norm(q[-1, :2] - finish) < 0.29
        and load[-20:].mean(0).min() > 20.0
    )
    tick = contact["time"] if contact else info["scheduled"]
    air = jump(t, sole, tick)
    push = propulsion(t, load, air)
    launch = air["takeoff_s"] if air["takeoff_s"] is not None else tick
    lift = int(np.argmin(abs(t - launch)))
    strike = int(np.argmin(abs(t - tick)))
    travel = float(np.linalg.norm(q[lift, :2] - start))
    speed = float(np.max(np.linalg.norm(v[: lift + 1, :2], axis=1)))
    active = bool(speed >= 2.0 and travel >= 0.8)
    smash = bool(contact and jump_smash(contact, air))
    ok = bool(net and landing is not None and abs(landing[0]) <= 6.70 and abs(landing[1]) <= 2.59)
    landed = bool(air["landing_s"] is not None and air["landing_s"] < t[-1] - 0.1)
    complete = bool(ok and stable and active and smash and landed)
    return dict(
        info,
        initial_xy=start.tolist(),
        takeoff_xy=q[lift, :2].tolist() if air["takeoff_s"] is not None else None,
        root_at_impact=q[strike, :3].tolist() if contact else None,
        root_scheduled=q[np.argmin(abs(t - info["scheduled"])), :3].tolist(),
        wrist_arc_rad=np.ptp(q[: strike + 1, 7:][:, [19, 20, 21, 26, 27, 28]], axis=0).tolist(),
        contact=contact is not None,
        cross=bool(net),
        inside=ok,
        stable=bool(stable),
        fall=bool(floor.any()),
        return_stable=bool(ok and stable),
        complete_jump=complete,
        bilateral_cycle=bool(complete and push["bilateral"]),
        takeoff_s=air["takeoff_s"],
        touchdown_s=air["landing_s"],
        strike_s=contact["time"] if contact else None,
        measured_push=push,
        low_foot_m=min(air["left_m"], air["right_m"]),
        peak_foot_m=air["peak_low_foot_m"],
        impact_offset=contact["offset"] if contact else None,
        incoming=contact["incoming"].tolist() if contact else None,
        outgoing=contact["outgoing"].tolist() if contact else None,
        point=contact["point"].tolist() if contact else None,
        impact_normal=contact["normal"].tolist() if contact else None,
        missed_after_fall=bool(floor[t < tick].any()),
        final_z=float(q[-1, 2]),
        first_fall_s=float(t[floor][0]) if floor.any() else None,
        jump_smash=smash,
        bilateral=bool(push["bilateral"]),
        flight_s=air["flight_s"],
        contact_height=float(contact["point"][2]) if contact else None,
        impact_speed=float(np.linalg.norm(contact["outgoing"])) if contact else None,
        exit_error=float(np.linalg.norm(contact["outgoing"] - desired)) if contact else None,
        approach_m=travel,
        peak_mps=speed,
        path_m=float(path.sum()),
        nonfoot=other,
        landing=None if landing is None else landing.tolist(),
        final_gap=float(np.linalg.norm(q[-1, :2] - finish)),
        final_speed=float(np.linalg.norm(v[-1, :3])),
        final_support=load[-20:].mean(0).tolist(),
    )


def trial(
    p,
    key,
    seed,
    level,
    post=0.5,
    starting_noise=0.0,
    adapter=None,
    *,
    extent=0.0,
    angle=0.0,
    test_goals=None,
    reach=0.235,
    drag_jitter=0.0,
    watch=0,
    intercept_xy=None,
    initial_speed=0.0,
    joint_noise=0.0,
    zone=None,
    opening=None,
    subset=None,
    sensor=None,
    motor_noise=0.0,
    base_depth=None,
    base_y=None,
    trace=None,
):
    from .g1_cycle_frame import Stance

    requested = p.docs[p.names.index(key)] if not test_goals else test_goals[key]
    home = np.array(requested["home"])
    if intercept_xy is not None:
        requested = dict(requested, point=np.asarray(requested["point"]) + np.r_[intercept_xy, 0.0])
    frame = None
    if extent or angle or base_depth is not None or base_y is not None:
        frame = Stance.sample(home, seed, extent, angle, depth=base_depth, lateral=base_y)
        requested = dict(requested, point=frame.global_position(requested["point"]))
    p.court_frame = frame
    if opening is not None:
        state = np.array(opening, dtype=float, copy=True)
        if state.shape != (6,) or not np.isfinite(state).all() or zone is not None:
            raise ValueError("Expected a single finite free-flight opening")
    else:
        state = court_feed(p.hand, seed, zone) if zone else launched(requested, seed, level, 15)
    from .g1_cycle_reach import FlightObserver

    if not 0 <= watch <= 20:
        raise ValueError("Observation interval must be 0 to 200 ms")
    tracker = FlightObserver() if sensor is None else sensor.start(seed)
    info = dict(key=key, seed=seed, level=level, initial_ball=state.tolist())
    if frame is not None:
        info.update(start_xy=(home + frame.offset).tolist(), start_yaw=float(frame.yaw))
    trigger = watch
    refresh = getattr(sensor, "refresh", 0)
    observer = getattr(p, "surface_observer", None)
    probe = getattr(p, "support_excitation", None)
    if observer is not None:
        observer.reset(seed)
    p.wait(home, watch + refresh + 1)
    m, d = p.m, p.d
    if starting_noise:
        rng = np.random.default_rng(seed + 833)
        d.qpos[:2] += rng.uniform(-1.0, 1.0, 2) * starting_noise
        d.qvel[:2] += rng.uniform(-1.0, 1.0, 2) * starting_noise * 4
    if initial_speed or joint_noise:
        errors = np.random.default_rng(seed + 66211)
        d.qvel[:2] += initial_speed * errors.uniform(-1.0, 1.0, 2)
        d.qpos[7:] += joint_noise * errors.uniform(-1.0, 1.0, 29)
        info.update(initial_velocity=d.qvel[:3].tolist(), initial_joint_noise=joint_noise)
    if motor_noise:
        if not 0.0 <= motor_noise <= 2.0:
            raise ValueError("Invalid actuator randomization")
        drives = np.random.default_rng(seed + 729193)
        amplitude = motor_noise * np.clip(drives.uniform(-0.4, 1.6), 0.0, 1.0)
        d.qpos[7:] += drives.uniform(-1.0, 1.0, 29) * 0.0027 * amplitude
        d.qvel[3:6] += drives.uniform(-1.0, 1.0, 3) * 0.036 * amplitude
        d.qvel[6:] += drives.uniform(-1.0, 1.0, 29) * 0.05 * amplitude
        bias = drives.uniform(-1.0, 1.0, 29) * 0.0016 * amplitude
        lag = drives.uniform(0.0, 0.042) * amplitude
        previous = p.plan["ctrl"][0].copy()
        info.update(motor_amplitude=float(amplitude), response_lag=float(lag))
    # The sensor never sees the sampled value. Drag applies to both sides
    # of the collision and remains constant during the point.
    drag = DRAG * (1.0 + drag_jitter * np.random.default_rng(seed + 727).uniform(-1.0, 1.0))
    incoming = Air(0.0, state[:3], state[3:], drag=drag)
    info["physical_drag"] = drag
    if zone:
        info.update(zone=zone, untouched_landing=incoming.state(incoming.fault()[0])[:3].tolist())
    if incoming.fault()[1] == "net":
        return dict(info, chosen=None, feed_fault=True)
    # Balls is an internal simulator cache. A sensor sees at most one entry
    # per control tick. It cannot index into the future.
    stop_tick = int(incoming.fault()[0] / p.dt)
    balls = incoming.state(np.arange(stop_tick + 1) * p.dt)
    contact = None
    net = False
    landing = None
    samples = []
    commands = []
    scratch = mujoco.MjData(m)
    deepest = 0.0
    penetration = 0.0
    sole_depth = 0.0
    saturated = 0
    from .g1_cycle_contacts import ContactAudit

    meter = ContactAudit(m, p.mot.foot_capsules)
    body = p
    if frame is not None:
        # Initialize once. p.d then holds local measurements only.
        body = frame.start(p)
        d = body.d
    k = 0
    armed = False
    while k < p.index[-1]:
        if k % 20 == 0:
            tick = k // 20
            if frame is not None:
                frame.read(p, body)
            if observer is not None and tick <= watch:
                observer.measure(p.d.qpos, p.d.qvel)
                if tick == watch:
                    info.update(observer.decide())
            observed = balls[k] if k < len(balls) and contact is None else None
            if sensor is not None and observed is not None:
                observed = tracker.read(tick, observed[:3])
            local = observed if frame is None else frame.local_flight(observed)
            if not armed:
                if observed is not None:
                    tracker.update(tick, local)
                if tick == trigger and observed is None and refresh:
                    trigger = sensor.recheck(watch, tick, None)
                if tick == trigger:
                    if observed is None:
                        return dict(info, chosen=None, insufficient_observations=True)
                    if sensor is not None:
                        info.update(
                            samples=tracker.n,
                            estimated_state=observed.tolist(),
                            speed_error_mps=float(np.linalg.norm(observed[3:] - balls[k, 3:])),
                        )
                    decision = schedule(p, observed, home, reach, frame, tick, tracker.drag, subset=subset)
                    if refresh and (tick == watch or sensor.scan_gap):
                        prep = decision[4] if decision and len(decision) > 4 else None
                        trigger = sensor.recheck(
                            watch, tick, decision[1] if decision else None, prep.ticks if prep else 0
                        )
                        if trigger > tick and "first_choice" not in info:
                            info.update(
                                first_choice=p.names[decision[0]] if decision else None,
                                first_samples=tracker.n,
                                first_forecast=decision[2].tolist() if decision else None,
                            )
                    if tick == trigger:
                        if decision is None:
                            nearest = schedule(
                                p, observed, home, 6.0, frame, tick, tracker.drag, subset=subset
                            )
                            if nearest:
                                info.update(nearest=p.names[nearest[0]], minimum_gap=nearest[3])
                            return dict(info, chosen=None)
                        i, delay, forecast, gap = decision[:4]
                        step = decision[4] if len(decision) > 4 else None
                        doc = p.docs[i]
                        p.reserve(i, delay, round(post * 100), in_progress=True)
                        route.align(p, i)
                        if step is not None or np.any(p.translation):
                            begin = route.before_stroke(p, i, delay, step)
                            info.update(
                                step=step.name if step else None,
                                displacement=p.translation.tolist(),
                                step_start=0.01 * begin,
                            )
                        scheduled = delay + doc["lead"]
                        info.update(
                            chosen=p.names[i],
                            gap=gap,
                            scheduled=scheduled * 0.01,
                            decision_s=tick * 0.01,
                            decision_drag=tracker.drag,
                        )
                        desired = np.array(doc["outgoing"])
                        if getattr(p, "intent_gain", 0.0):
                            from .g1_cycle_intent import aim

                            info["nominal_request"] = desired.tolist()
                            desired = aim(forecast, desired, tracker.drag, p.intent_gain)
                        if adapter is not None:
                            if frame is None:
                                adapter.reset(p, i, delay, forecast, desired)
                            else:
                                adapter.reset(p, i, delay, frame.local_flight(forecast), desired @ frame.R)
                            adapter.tracker = tracker
                            if getattr(adapter, "blended", None):
                                info["blended"] = adapter.blended
                        armed = True
            if armed and adapter is not None:
                adapter.observe(p, tick, local)
            p.control(k)
            if probe is not None and tick < min(watch, len(probe)):
                # Short opposing ankle targets. The only plant input is the
                # ordinary limited motor, subject to the same bias and lag.
                p.d.ctrl[p.mot.a] += probe[tick]
            if observer is not None and tick < watch:
                observer.command(p.d.ctrl[p.mot.a])
            if motor_noise:
                previous = (1.0 - lag) * (p.d.ctrl[p.mot.a] + bias) + lag * previous
                p.d.ctrl[p.mot.a] = previous
            if frame is not None:
                d.ctrl[:] = p.d.ctrl
        if k < len(balls) and contact is None:
            contact = body.intercept(k * p.dt, incoming, balls[k])
            if contact:
                d.qvel[:] += contact.pop("dv")
                free = Air(contact["time"], contact["point"], contact["outgoing"], drag=drag)
                stop, why = free.fault()
                net = free.net() is not None and free.net() < stop and why == "ground"
                if net:
                    landing = free.state(stop)[:3]
        if k % 10 == 0:
            if trace is not None:
                commands.append(d.ctrl[p.mot.a].copy())
            scratch.qpos[:] = d.qpos
            scratch.qvel[:] = d.qvel
            scratch.ctrl[:] = d.ctrl
            scratch.qacc_warmstart[:] = d.qacc_warmstart
            mujoco.mj_forward(m, scratch)
            load, gap_depth, self_depth, _ = meter.measure(scratch)
            samples.append((k * p.dt, d.qpos.copy(), d.qvel.copy(), p.mot.sole_clearance(scratch), load))
            sole_depth = max(sole_depth, -float(samples[-1][-2].min()))
            saturated += int(np.sum(abs(scratch.actuator_force[p.mot.a]) > 0.999 * p.limit))
            penetration = max(penetration, self_depth)
            deepest = max(deepest, gap_depth)
        mujoco.mj_step(m, d)
        k += 1
    if any(w.number for w in d.warning):
        raise ArithmeticError("MuJoCo warning")
    ts, qs, vs, soles, loads = map(np.stack, zip(*samples, strict=True))
    if trace is not None:
        # Post-hoc diagnostic only. No recorded trajectory is an input to
        # planning, control, the sensor or the physical dynamics.
        end = stop if contact is not None else incoming.fault()[0]
        hit = contact["time"] if contact is not None else np.inf
        ball = incoming.state(np.minimum(ts, min(hit, end)))
        post_hit = ts >= hit
        if post_hit.any():
            ball[post_hit] = free.state(np.minimum(ts[post_hit], end))
        ball[ts > end, 3:] = 0.0
        trace.update(
            t=ts, q=qs, v=vs, ctrl=np.stack(commands), sole=soles, load=loads, ball=ball, arc=post_hit
        )
    nominal = p.nom[np.rint(ts[::2] * 100.0).astype(int)]
    finish = np.array(doc["finish_home"]) + p.translation
    ref = nominal[:, :3]
    if frame is not None:
        ref = frame.global_position(ref)
        finish = frame.global_position(np.r_[finish, 0.0])[:2]
    dist = np.linalg.norm(qs[::2, :3] - ref, axis=1)
    if adapter is not None and adapter.live:
        info.update(estimated_drag=adapter.tracker.drag, last_forecast=adapter.inbound.tolist())
    lim = m.jnt_range[1:]
    excess = np.maximum(qs[:, 7:] - lim[:, 1], lim[:, 0] - qs[:, 7:])
    peak = np.unravel_index(excess.argmax(), excess.shape)
    info.update(
        self_penetration_m=penetration,
        max_sole_penetration_m=sole_depth,
        torque_saturation=saturated / (29 * len(samples)),
        max_joint_excess_rad=max(0.0, float(excess[peak])),
        max_joint_excess_index=int(peak[1]),
        max_joint_excess_s=float(ts[peak[0]]),
        peak_joint_speed=float(abs(vs[:, 6:]).max()),
        forecast=forecast.tolist(),
        desired=desired.tolist(),
        drift_before_m=float(dist[: scheduled + 1].max()),
        drift_after_m=float(dist[scheduled:].max()),
        first_drift_s=float(ts[::2][dist > 0.12][0]) if (dist > 0.12).any() else None,
    )
    return result(info, ts, qs, vs, soles, loads, contact, net, landing, finish, deepest, desired)


def summary(rows):
    def frac(key):
        return round(sum(bool(r.get(key)) for r in rows) / len(rows), 5)

    return dict(
        n=len(rows),
        selected=frac("chosen"),
        **{
            k: frac(k)
            for k in (
                "contact",
                "cross",
                "inside",
                "stable",
                "fall",
                "return_stable",
                "jump_smash",
                "complete_jump",
                "bilateral",
                "bilateral_cycle",
            )
        },
    )


def run(item, *, trace=None):
    key, seed, level, noise, dy, zone = item
    p = next(p for p in _players if key in p.names)
    row = trial(
        p,
        key,
        seed,
        level,
        starting_noise=noise,
        adapter=_adapter,
        intercept_xy=None if dy is None else [0.0, dy],
        zone=zone,
        trace=trace,
        **_scenario,
    )
    if dy is not None:
        row["lateral_m"] = dy
    return row


def paired(rows, *, include_switch=False):
    """Identical pose and serve origin, one change to the inbound velocity.

    Record exclusions explicitly, including changes of approach and failures.
    Measure location at the scheduled time even when the stroke misses.
    """
    if not rows or len(rows) % 2:
        raise ValueError("Expected pairs")
    groups = {}
    for a, b in zip(rows[::2], rows[1::2], strict=True):
        key = a["key"]
        if (
            any(a[x] != b[x] for x in ("seed", "key", "level"))
            or a["lateral_m"] != -b["lateral_m"]
            or b["lateral_m"] <= 0.0
        ):
            raise ValueError("Mismatched lateral pair")
        data = groups.setdefault(
            key,
            dict(
                total=0,
                origin_changed=0,
                skipped=0,
                switched=0,
                both_returned=0,
                both_strict=0,
                root=[],
                feet=[],
                actual=[],
            ),
        )
        data["total"] += 1
        if a["initial_ball"][:3] != b["initial_ball"][:3]:
            data["origin_changed"] += 1
            continue
        if not a.get("chosen") or not b.get("chosen"):
            data["skipped"] += 1
            continue
        if a["initial_xy"] != b["initial_xy"]:
            raise ValueError("Initial robot position changed")
        if (a["chosen"], a.get("step")) != (b["chosen"], b.get("step")):
            data["switched"] += 1
            if not include_switch:
                continue
        data["both_returned"] += int(a["return_stable"] and b["return_stable"])
        data["both_strict"] += int(a["bilateral_cycle"] and b["bilateral_cycle"])
        data["root"].append(b["root_scheduled"][1] - a["root_scheduled"][1])
        if a["takeoff_xy"] is not None and b["takeoff_xy"] is not None:
            data["feet"].append(b["takeoff_xy"][1] - a["takeoff_xy"][1])
        if a["point"] is not None and b["point"] is not None:
            data["actual"].append(b["point"][1] - a["point"][1])
    for data in groups.values():
        for attr, label in [
            ("root", "root_at_scheduled_time"),
            ("feet", "root_at_takeoff"),
            ("actual", "contact"),
        ]:
            differences = data.pop(attr)
            data[label] = dict(
                n=len(differences),
                positive=sum(d > 0 for d in differences),
                median_m=float(np.median(differences)) if differences else None,
            )
    return groups


def configure_ground(player, time_constant, friction):
    """Apply an independent sole material to this native evaluation model.

    Only positive-time-constant contacts with the configured foot capsules
    are changed. The model is private to the evaluation player. Compute the
    initial static equilibrium afresh before the first controller tick.
    """
    if time_constant is None and friction is None:
        return
    if time_constant is not None and not 0.003 <= time_constant <= 0.04:
        raise ValueError("Sole contact time must be in 3 to 40 ms")
    if friction is not None and not 0.1 <= friction <= 1.8:
        raise ValueError("Unsupported sliding friction")
    ids = player.mot.foot_capsules.ravel()
    if time_constant is not None:
        if not np.all(player.m.geom_solref[ids, 0] > 0):
            raise ValueError("Sole geometry uses direct contact parameters")
        player.m.geom_solref[ids, 0] = time_constant
    if friction is not None:
        player.m.geom_friction[ids, 0] = friction
    player._stance_cache.clear()


def add_material_options(parser):
    parser.add_argument(
        "--tread-risk",
        type=float,
        default=0.0,
        help="Cost of unreliable steps or strokes on a detected floor",
    )
    parser.add_argument(
        "--nominal-probe",
        action="store_true",
        help="Use a separate nominal G1 for all short wrist predictions as well as initial support",
    )
    parser.add_argument(
        "--landing-bank",
        action="append",
        type=Path,
        help="Use this post-impact policy when the matching contact bank layer is selected",
    )
    parser.add_argument("--blind-sole", action="store_true", help="Solve standing on the nominal material")
    parser.add_argument(
        "--tread", type=Path, action="append", help="Extra motor readout on an inferred contact layer"
    )
    parser.add_argument("--contact-bank", type=Path, action="append", help="Infer which residual to use")
    parser.add_argument("--excitation-profile", type=Path, help="Optimized, zero-mean 40 ms support pulse")
    parser.add_argument("--support-pulse", type=float, default=0.0, help="Opposing ankle target in radians")
    parser.add_argument("--contact-detector", type=Path, help="Learned support-history classifier")
    parser.add_argument(
        "--contact-noise", type=float, default=0.0, help="Proprioception noise for identification"
    )
    parser.add_argument("--contact-policy", type=Path, help="Calibrated contact residual network")
    parser.add_argument("--contact-scale", type=float, default=1.0)
    parser.add_argument(
        "--sole-time", type=float, help="Change foot contact time constant in seconds (native test)"
    )
    parser.add_argument("--sole-friction", type=float, help="Change foot sliding friction (native test)")


def apply_material(players, args):
    """Share the exact plant and support setup with training-state collection."""
    for player in players:
        configure_ground(player, getattr(args, "sole_time", None), getattr(args, "sole_friction", None))
    bank = getattr(args, "contact_bank", None)
    pulse = getattr(args, "support_pulse", 0.0)
    profile = getattr(args, "excitation_profile", None)
    if pulse or profile:
        if pulse and profile:
            raise ValueError("Supply one leg probe")
        if args.watch < 6:
            raise ValueError("Support identification needs the full observation window")
        from .g1_cycle_proprio import excitation, probe

        stimulus = probe(profile) if profile else excitation(pulse)
        if profile:
            pulse = stimulus.tolist()
        for p in players:
            p.support_excitation = stimulus
    if getattr(args, "landing_bank", None) and (not bank or not getattr(args, "policy", None)):
        raise ValueError("A landing bank needs a support observer and a reactive policy")
    if getattr(args, "blind_sole", False) or bank or getattr(args, "nominal_probe", False):
        for player in players:
            # Never use the hidden material to solve the controller's
            # support commands or to initialize the free base and joints.
            template, _, motors = build(player.hand)
            player.support_model = (template, motors)
            if getattr(args, "nominal_probe", False):
                player.preview_model = template
    if bank:
        from .g1_cycle_material import install_bank

        if args.watch < 1 or getattr(args, "contact_policy", None):
            raise ValueError("The material estimator needs past motion and its own policy bank")
        detector = getattr(args, "contact_detector", None)
        if detector is not None and args.watch < 6:
            raise ValueError("The learned material observer needs 60 ms of standing history")
        install_bank(players, bank, args.contact_scale, args.contact_noise, detector, pulse)
    elif getattr(args, "contact_noise", 0.0) or getattr(args, "contact_detector", None):
        raise ValueError("A contact sensor requires a contact bank")
    if getattr(args, "contact_policy", None):
        from .g1_cycle_floor import install

        install(players, args.contact_policy, getattr(args, "contact_scale", 1.0))


def prepare(args):
    global _players, _adapter, _scenario
    torch.set_num_threads(1)
    net, docs = Cycle.load(args.model)
    lazy = args.trials == 1 or getattr(args, "lazy_motions", False)
    _players = [Motor(net, docs, h, lazy=lazy) for h in ("left", "right")]
    apply_material(_players, args)
    route.configure(_players, args)
    _scenario = dict(
        sensor=sensing.Sensor.options(args),
        motor_noise=getattr(args, "motor_noise", 0.0),
        base_depth=getattr(args, "base_depth", None),
        base_y=getattr(args, "base_y", None),
        initial_speed=args.initial_speed,
        joint_noise=args.joint_noise,
        watch=args.watch,
        drag_jitter=args.drag_jitter,
        extent=args.extent,
        angle=args.yaw,
        reach=args.reach,
        test_goals=json.loads(args.test_goals.read_text()) if args.test_goals else None,
    )
    _adapter = None
    if args.policy:
        from .g1_cycle_rl import Reactive

        _adapter = Reactive(args.policy, args.law, args.strength)
    elif args.law:
        from .g1_cycle_reach import Response

        _adapter = Response(args.law, args.scale, args.margin)
    if _adapter is not None:
        _adapter.load_options(args)
    elif (
        args.live
        or args.field
        or args.reflex
        or args.wrist
        or args.guard
        or args.lift_reflex
        or getattr(args, "landing_policy", None)
        or getattr(args, "support_blend", 0.0)
    ):
        raise ValueError("A calibrated law or policy is required with residuals")
    keys = args.keys or list(docs)
    if not set(keys) <= set(docs):
        raise ValueError("Unknown task name")
    if not 0.0 <= args.pair_offset <= 0.5:
        raise ValueError("Expected a lateral offset up to half a metre")
    offsets = [-args.pair_offset, args.pair_offset] if args.pair_offset else [None]
    if args.zones and (args.pair_offset or len(args.levels) != 1):
        raise ValueError("Independent court feeds have no local spread or paired shift")
    jobs = [
        (key, args.seed + 10000 * i + j, level, args.start_noise, dy, zone)
        for zone in (args.zones or [None])
        for level in args.levels
        for i, key in enumerate(keys)
        for j in range(args.trials)
        for dy in offsets
    ]
    return jobs


def check(args):
    jobs = prepare(args)
    t = monotonic()
    rows = []
    with ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context("fork")) as pool:
        for r in pool.map(run, jobs):
            rows.append(r)
            if args.trials == 1:
                print(
                    r["key"],
                    r.get("chosen"),
                    r.get("contact"),
                    r.get("cross"),
                    r.get("stable"),
                    round(r.get("approach_m", 0), 2),
                    round(r.get("flight_s", 0), 2),
                    r.get("bilateral"),
                    flush=True,
                )
    report = {str(level): summary([r for r in rows if r["level"] == level]) for level in args.levels}
    if args.zones:
        report["zones"] = {z: summary([r for r in rows if r["zone"] == z]) for z in args.zones}
    if args.pair_offset:
        report["paired"] = paired(rows)
        report["paired_all_strokes"] = paired(rows, include_switch=True)
    print(report, monotonic() - t, flush=True)
    args.out.write_text(
        json.dumps(
            dict(summary=report, rows=rows, config=json.loads(json.dumps(vars(args), default=str))),
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--keys", nargs="+")
    parser.add_argument("--law", type=Path)
    parser.add_argument("--policy", type=Path)
    parser.add_argument("--inverse", type=Path)
    parser.add_argument("--reflex", type=Path, action="append")
    parser.add_argument("--guard", type=Path)
    parser.add_argument("--guard-strength", type=float, default=1.0)
    parser.add_argument("--lift-reflex", type=Path)
    parser.add_argument("--wrist", type=Path, action="append")
    parser.add_argument("--wrist-strength", type=float, default=1.0)
    parser.add_argument("--zones", nargs="+", choices=list(SERVES))
    parser.add_argument("--pair-offset", type=float, default=0.0)
    parser.add_argument("--watch", type=int, default=0)
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--drag-jitter", type=float, default=0.0)
    parser.add_argument("--field", type=Path)
    parser.add_argument("--field-scale", type=float, default=1.0)
    parser.add_argument("--field-feedback", type=float, default=0.0)
    parser.add_argument("--field-deadzone", type=float, default=0.0)
    parser.add_argument("--steer", type=Path)
    parser.add_argument("--steer-scale", type=float, default=1.0)
    parser.add_argument("--blend", type=float, default=1.0)
    parser.add_argument("--strength", type=float)
    parser.add_argument("--scale", type=float, default=1.0)
    parser.add_argument("--margin", type=float, default=0.0)
    parser.add_argument("--trials", type=int, default=1)
    parser.add_argument("--levels", type=float, nargs="+", default=[0.0, 1.0])
    parser.add_argument("--seed", type=int, default=8734)
    parser.add_argument("--motor-noise", type=float, default=0.0)
    add_material_options(parser)
    parser.add_argument(
        "--initial-speed", type=float, default=0.0, help="Additional initial horizontal speed range (m/s)"
    )
    parser.add_argument(
        "--joint-noise", type=float, default=0.0, help="Uniform initial joint angle noise in radians"
    )
    parser.add_argument("--start-noise", type=float, default=0.0)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--extent", type=float, default=0.0, help="Lateral stance range in metres")
    parser.add_argument("--yaw", type=float, default=0.0, help="Initial heading range in degrees")
    route.add_options(parser)
    sensing.add_options(parser)
    parser.add_argument("--reach", type=float, default=0.235)
    parser.add_argument("--test-goals", type=Path, help="Lock launch distribution across policy revisions")
    check(parser.parse_args())
