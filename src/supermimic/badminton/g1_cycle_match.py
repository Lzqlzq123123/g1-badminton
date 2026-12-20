"""Autonomous two-student exchanges and trajectory-free motor audits.

The only initial shot input is one six-dimensional launch state. Each new
decision is made after the previous impact from the current shuttle state.
No player sees the opponent's future controls, a landing label, an event list
or an optimizer. The return target is a request, never the outgoing velocity.
"""

from __future__ import annotations

import argparse
import copy
import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import monotonic

import mujoco
import numpy as np
import torch

from . import g1_cycle_cover as cover
from . import g1_cycle_route as route
from . import g1_cycle_sensor as sensing
from .g1_cycle import Cycle
from .g1_cycle_frame import Stance
from .g1_cycle_grade import MotionLog, grade
from .g1_cycle_native import SERVES, Motor, court_feed, launched
from .g1_cycle_reach import FlightObserver, Response
from .g1_cycle_rk import shoot
from .g1_exchange import Athlete, contact_grid
from .g1_rally import Player, recovery, simulate


class AthleteStudent(Motor):
    prepare = Athlete.prepare

    def available(self):
        if getattr(self, "relative_starts", False):
            return np.ones(len(self.names), dtype=bool)
        return Athlete.available(self)

    def initialize(self, home, seconds, noise, seed):
        self.translation = np.zeros(2)
        self.support_report = None
        observer = getattr(self, "surface_observer", None)
        if observer is not None:
            observer.reset(seed)
        self.stance = np.asarray(home).copy()
        q, u = self.ready(tuple(self.stance))
        self.home = q.copy()
        n = round(seconds * 100) + 600
        self.index = np.arange(n + 1) * 20
        self.nom = np.repeat(q[None], n + 1, axis=0)
        self.speed = np.zeros((n + 1, 35))
        self.K = np.repeat(self.book[0]["rest_gain"][None], n, axis=0)
        self.plan = dict(
            t=self.index * self.dt,
            q=self.nom,
            v=self.speed,
            K=self.K,
            ctrl=np.repeat(u[None], n, axis=0),
            hits=np.zeros((n + 1, 8)),
            recoil=np.zeros((n, 35)),
        )
        self.free = 0
        self.saved = 0
        self.changed_stance = False
        self.last_stroke = -1
        self.overlap = np.zeros((len(self.book) + 1, len(self.book)), dtype=int)
        self.active = False
        self.measured = None
        self.motion_log = MotionLog(self)
        self.contact_audit = self.motion_log.meter
        self.in_play = True
        self.latest = None
        self.has_prior_reply = False
        self.receives = []
        self.intent_history = []
        self.frame = None
        self.world_points = self.points
        self.world_starts = self.starts
        self.noise = noise
        self.seed = seed

    def begin(self):
        super().begin()
        rng = np.random.default_rng(self.seed + 833)
        self.d.qpos[:2] += rng.uniform(-1.0, 1.0, 2) * self.noise
        self.d.qvel[:2] += rng.uniform(-1.0, 1.0, 2) * self.noise * 4.0

    def control(self, k):
        if self.frame is None:
            self.motion_log.observe(self, k)
        if (
            self.active
            and self.in_play
            and self.step == self.free
            and self.latest is not None
            and getattr(self, "recover", None) is not None
            and k == self.index[self.step]
        ):
            if self.recover.book(self, self.step, self.latest):
                self.active = False
        if (
            self.active
            and getattr(self, "replant", None) is not None
            and self.step == self.free
            and k == self.index[self.step]
        ):
            decision = self.replant.apply(self, self.step)
            if decision is not None and self.latest is not None:
                self.latest["replant"] = decision
        if self.active and self.step < self.free + 50 and k == self.index[self.step]:
            self.adapter.observe(self, self.step, self.measured)
        j = self.step
        super().control(k)
        if j == self.step:
            return
        # A measured flight is valid for one motor tick. The terminal
        # control command may still run after the final camera sample.
        self.measured = None
        pulse = getattr(self, "support_excitation", None)
        if pulse is not None and j < len(pulse):
            self.d.ctrl[self.mot.a] += pulse[j]
        observer = getattr(self, "surface_observer", None)
        if observer is not None and j < self.sensor_watch and self.in_play:
            observer.command(self.d.ctrl[self.mot.a])


class WorldPlayer(Player):
    """An independent physical G1. The student receives local observations.

    Only initialization can write a transformed pose to the live MjData.
    A measured pose is copied back into the controller, never the reverse.
    """

    def __init__(self, student, frame):
        self.agent = student
        self.frame = student.frame = frame
        self.m = student.m
        self.dt = student.dt
        self.index = student.index
        self.hand = student.hand
        self.mot = student.mot
        self.contact_audit = getattr(student, "contact_audit", None)
        self.site = student.site
        self.grip = student.grip
        self.collision = mujoco.MjData(self.m)
        student.world_points = frame.global_position(student.points)
        student.world_starts = frame.global_position(np.c_[student.starts, np.zeros(len(student.starts))])[
            :, :2
        ]
        student.body = self

    def begin(self):
        self.agent.begin()
        self.d = self.frame.start(self.agent).d
        self.last_contact = -1.0
        self.previous = None

    @property
    def step(self):
        return self.agent.step

    def control(self, k):
        self.agent.motion_log.observe(self, k)
        if k % 20 == 0:
            self.frame.read(self.agent, self)
            self.agent.control(k)
            self.d.ctrl[:] = self.agent.d.ctrl


def request(p, other, idx, forecast, at, play, settle=0.0, reaction=0.047):
    doc = p.docs[idx]
    baseline = np.array(doc["outgoing"])
    if play == "attack":
        return baseline, None
    # Rank reachable *intentions* using only the current flight and the
    # opponent's support position and recovery clock. No shot is forced.
    hits = []
    # When the last shot returned from the front court, allow the
    # opponent time to brake at the new stance. This affects only the
    # requested trajectory. Actual time and speed still follow impact.
    extra = settle if getattr(other, "changed_stance", False) and other.last_stroke >= 0 else 0.0
    busy = max(0.0, (other.free - at) * 0.01 + extra)
    targets_available = other.available()
    if getattr(p, "central_targets", False):
        # Nearby arm/leg variants expand the receiver's physical options.
        # They are not extra tactical targets with inflated selection odds.
        targets_available = targets_available & other.centres
    for i in np.flatnonzero(targets_available):
        # When using a delayed sensor, reserve time for two observations
        # and the receive decision. This affects only the requested return.
        first = max(0.35, busy + other.leads[i] + 0.047, other.leads[i] + reaction)
        if baseline[2] < 0.0:
            last = 0.64
        else:
            last = 2.15
            first = max(first, 0.78)
        if first > last:
            continue
        for time in np.linspace(first, last, 9):
            hits.append((i, time))
    if not hits:
        return baseline, None
    ids, times = map(np.array, zip(*hits, strict=True))
    targets = other.world_points[ids]
    # Vary only the requested racket outcome. Air and intercept never see
    # the request. The receiver observes the resulting flight after impact.
    spread = getattr(p, "scatter", 0.0)
    lateral = getattr(p, "lift_width", 0.0) if baseline[2] > 14.0 else 0.0
    if spread or lateral:
        long_clear = baseline[2] > 14.0
        amplitude = spread if long_clear else 0.32 * spread if baseline[2] > 9.0 else 0.15 * spread
        offset = p.random_target.uniform([-0.68, -1.0, -0.23], [0.68, 1.0, 0.23]) * amplitude
        if lateral:
            # A wider goal distribution only for deep lifts. The subsequent
            # court half is reached solely via the measured racket impact.
            offset[1] += p.random_target.uniform(-lateral, lateral)
        targets = targets + offset
    try:
        allv = shoot(targets - forecast[:3], times, steps=32)
    except ValueError:
        return baseline, None
    attack = np.linalg.norm(baseline) > 34.0
    quality = np.linalg.norm(allv - baseline, axis=1) / (5.6 if attack else 3.6)
    jumps = np.linalg.norm(np.array([other.docs[i]["outgoing"] for i in ids]), axis=1) > 32.0
    # Strong lifts favor a running receiver, including a jump smash.
    if not attack and baseline[2] > 14.0:
        quality -= jumps * 1.38
        quality -= 0.45 * (other.world_points[ids, 2] > 2.35)
    if not attack and baseline[2] < 14.0:
        quality -= 0.28 * (other.world_points[ids, 2] > 1.0)
    if play in ("pressure", "tempo"):
        # In practice, reward a return the receiver can attack from.
        # A deep high clear invites a running jump smash. Shorter, lower
        # shots target the sides of the body instead of always the center.
        height = other.world_points[ids, 2]
        speed = np.linalg.norm(np.array([other.docs[i]["outgoing"] for i in ids]), axis=1)
        effort = np.linalg.norm(other.world_points[ids, :2] - other.world_starts[ids], axis=1)
        if not attack and baseline[2] > 14.0 and play == "pressure":
            quality -= np.clip((height - 2.05) / 0.45, 0.0, 1.0) * 2.25 + 0.12 * effort
        if not attack and 9.0 < baseline[2] < 14.0:
            side_distance = np.abs(other.world_points[ids, 1])
            quality -= 0.68 * (speed > 19.0) + 0.11 * side_distance
        # Do not make the recovering hitter start a new run before landing.
        quality += 0.15 * np.maximum(0.12 - (times - other.leads[ids] - busy), 0.0)
    score = quality
    policy = getattr(p, "placement", None)
    if policy is not None:
        bias = policy.bias(p.names[idx], [other.names[i] for i in ids])
        score = np.where(quality <= 1.65, quality + bias, np.inf)
    value_model = getattr(p, "continuation", None)
    if value_model is not None:
        playable = quality <= 1.65
        if not playable.any():
            return baseline, None
        value = np.zeros_like(score)
        # Include only requests within the existing swing envelope. The
        # training target is realized continuation in independent matches.
        value[playable] = value_model.values(
            p.names[idx],
            [other.names[i] for i in ids[playable]],
            forecast,
            allv[playable],
            times[playable],
            max(0.0, (other.free - at) * 0.01),
        )
        score = np.where(playable, score - value_model.gain * value, np.inf)
    variation = getattr(p, "variety_cost", 0.0)
    if variation:
        from .g1_cycle_diversity import repetition

        penalty = variation * repetition(targets, other.receives)
        # Never allow novelty to promote an infeasible racket request.
        score = np.where(quality <= 1.65, score + penalty, np.inf)
    k = int(score.argmin())
    if quality[k] > 1.65:
        return baseline, None
    target = dict(receiver=other.names[ids[k]], flight=float(times[k]))
    if variation:
        target["repetition_cost"] = float(penalty[k])
    if value_model is not None:
        target["continuation"] = float(value[k])
    if spread or lateral:
        target["offset"] = offset.tolist()
    return allv[k], target


def choose_request(p, other, choices, play, settle, reaction):
    """Select a physical approach and a racket request in one decision.

    The alternatives see the same aim perturbation. The value network estimates
    possible continuations without rolling out future contacts or modifying the
    clock or either player. Only the selected request consumes random numbers.
    """
    limit = getattr(p, "joint_choices", 1)
    gain = getattr(p, "continuation_route_gain", 0.0)
    if limit < 2 or gain == 0.0 or len(choices) == 1:
        _, at, idx, forecast = choices[0][:4]
        desired, target = request(p, other, idx, forecast, at, play, settle, reaction)
        return choices[0], desired, target, {}
    best = None
    tested = set()
    for rank, option in enumerate(choices):
        gap, at, idx, forecast, _, cost = option
        # 1.38 is an upper bound on the sum of positive value weights.
        if len(tested) >= limit or (best is not None and cost - 1.38 * gain >= best[0]):
            break
        if idx in tested:
            continue
        tested.add(idx)
        actor = copy.copy(p)
        if getattr(p, "random_target", None) is not None:
            actor.random_target = copy.deepcopy(p.random_target)
        desired, target = request(actor, other, idx, forecast, at, play, settle, reaction)
        value = float(target["continuation"]) if target is not None else 0.0
        transition = getattr(p, "transition", None)
        penalty = transition.cost(p, other, option, desired) if transition is not None else 0.0
        similar = target.get("repetition_cost", 0.0) if target else 0.0
        score = cost - gain * value + penalty + 0.22 * similar
        if best is None or score < best[0]:
            best = (score, rank, option, desired, target, actor, penalty)
    score, rank, chosen, desired, target, actor, penalty = best
    if getattr(p, "random_target", None) is not None:
        p.random_target = actor.random_target
    audit = dict(
        routes_compared=len(tested),
        selected_rank=rank,
        initial_route=p.names[choices[0][2]],
        route_cost=chosen[5],
        joint_cost=score,
    )
    if penalty:
        audit["transition_cost"] = penalty
    return chosen, desired, target, audit


def handoff_ticks(now, free, delay, entry):
    """One bounded delay while a previously reserved motion still owns the motors."""
    if not isinstance(delay, int) or not 0 <= delay <= 300:
        raise ValueError("Expected 0 to 300 control ticks of handoff delay")
    if "deferred_ticks" in entry:
        return 0
    return min(delay, max(0, free - now))


class Exchange:
    def __init__(
        self, players, play, reach, watch=0, settle=0.0, sensor=None, seed=0, *, handoff_delay=0
    ):
        self.handoff_delay = handoff_delay
        self.release_ticks = 0
        self.observe_only = False
        self.reaction = 0.047
        self.sensor = sensor
        self.seed = seed
        self.settle = settle
        self.watch = watch
        self.players = players
        self.play = play
        self.reach = reach
        self.log = []
        self.balance = []
        self.seen = -1
        self.current = None

    def observe(self, k, air, count):
        if k % 20:
            return
        now = k * 0.0005
        # Complete both support estimates before any movement gets booked.
        if k // 20 <= self.watch:
            for p in self.players:
                observer = getattr(p, "surface_observer", None)
                if observer is not None:
                    if p.frame is not None:
                        p.frame.read(p, p.body)
                    observer.measure(p.d.qpos, p.d.qvel)
                    if k // 20 == self.watch:
                        p.support_report = observer.decide()
        x = air.state(now)
        if self.seen != count:
            self.seen = count
            for p in self.players:
                p.measured = None
            # With position sensing, identify the receiving half by the
            # launch side. Velocity and drag are unobserved.
            side = int(x[3] > 0.0) if self.sensor is None else int(x[0] < 0.0)
            p = self.players[side]
            self.current = side
            self.tracker = FlightObserver() if self.sensor is None else self.sensor.start(self.seed, count)
            self.trigger = self.first_trigger = k // 20 + self.watch
            self.log.append(dict(time=now, side=side, state=x, shot=None))
        side = self.current
        if count and cover.enabled(self.players[1 - side]):
            cover.consider(self.players[1 - side], k // 20)
        p = self.players[side]
        if self.sensor is not None:
            x = self.tracker.read(k // 20, x[:3])
            if x is None:
                if k // 20 == self.trigger:
                    self.trigger = self.sensor.recheck(self.first_trigger, k // 20, None)
                    if self.trigger == k // 20:
                        self.log[-1]["insufficient_observations"] = True
                return
        local = x if p.frame is None else p.frame.local_flight(x)
        if k // 20 <= self.trigger:
            self.tracker.update(k // 20, local)
        if k // 20 == self.trigger:
            entry = self.log[-1]
            if self.sensor is not None:
                entry.update(samples=self.tracker.n, estimated_state=x.tolist())
            entry.update(decision_s=now, decision_drag=self.tracker.drag)
            free = max(k // 20, p.free)
            allowance = self.release_ticks
            if count >= 2 and getattr(p, "timing", None) is not None:
                from .g1_cycle_timing import decide

                allowance = decide(p, k // 20, count, entry, local, self.tracker.drag)
            if allowance and count >= 2:
                from .g1_cycle_reengage import opportunity

                tick, free = opportunity(p, k // 20, allowance, observe_only=self.observe_only)
                if self.observe_only:
                    entry["observe_only"] = True
                if tick > k // 20:
                    entry.setdefault("await_support", now)
                    self.trigger = tick
                    p.measured = None
                    return
                if free < p.free:
                    entry.update(support_confirmed=now, reserved_until=p.free * 0.01)
            if p.steps or p.router is not None or p.relative_starts:
                options = route.options(
                    p,
                    now,
                    x,
                    p.available(),
                    free,
                    self.reach,
                    self.tracker.drag,
                    p.frame,
                    scored=getattr(p, "joint_choices", 1) > 1
                    or self.play == "duel"
                    or getattr(p, "rally", None) is not None,
                )
            else:
                options = contact_grid(
                    now, x, p.world_points, p.leads, free, self.reach, p.available(), drag=self.tracker.drag
                )
            if getattr(self.sensor, "refresh", 0) and (
                self.trigger == self.first_trigger or self.sensor.scan_gap
            ):
                proposal = options[0] if options else None
                step = proposal[4] if proposal and len(proposal) > 4 else None
                start = proposal[1] - p.docs[proposal[2]]["lead"] if proposal else None
                self.trigger = self.sensor.recheck(
                    self.first_trigger, k // 20, start, step.ticks if step else 0
                )
                if self.trigger > k // 20:
                    if "first_choice" not in entry:
                        entry.update(
                            first_choice=p.names[proposal[2]] if proposal else None,
                            first_samples=self.tracker.n,
                        )
                    p.measured = local
                    return
            if self.handoff_delay and count and p.latest is not None:
                extra = handoff_ticks(k // 20, free, self.handoff_delay, entry)
                if extra:
                    # Preserve the running adapter until the handoff. The
                    # delayed tracker continues to assimilate positions.
                    entry["deferred_ticks"] = int(extra)
                    self.trigger = k // 20 + extra
                    p.measured = None
                    return
            if options:
                if getattr(getattr(p, "partner", None), "temporal", False):
                    from .g1_cycle_partner import last_plan, memory

                    p.incoming_context = memory(
                        side,
                        p.court_pose,
                        x,
                        now - entry["time"],
                        self.tracker.drag,
                        count == 0,
                        entry["time"],
                        last_plan(p.latest),
                    )
                elif getattr(getattr(p, "partner", None), "context", False):
                    from .g1_cycle_partner import arrival_context

                    p.incoming_context = arrival_context(
                        side, p.court_pose, x, now - entry["time"], self.tracker.drag, count == 0
                    )
                if self.play == "duel":
                    opponent = self.players[1 - side]
                    observed = opponent.body if opponent.frame is not None else opponent
                    chosen, desired, goal, audit = p.duel.choose(
                        p,
                        observed.d.qpos[:2].copy(),
                        options,
                        self.tracker.drag,
                        now=now,
                        elapsed=now - entry["time"],
                    )
                elif self.play == "student" and getattr(p, "rally", None) is not None:
                    chosen, desired, goal, audit = p.rally.choose(p, side, options, now, now - entry["time"])
                elif self.play == "student":
                    chosen = options[0]
                    gap, at, idx, forecast = chosen[:4]
                    desired, goal = p.partner.choose(
                        side,
                        p.docs[idx],
                        p.court_pose,
                        forecast,
                        at * 0.01 - now,
                        gap,
                        getattr(p, "incoming_context", None),
                    )
                    audit = dict(student_fallback=goal is None)
                else:
                    chosen, desired, goal, audit = choose_request(
                        p, self.players[1 - side], options, self.play, self.settle, self.reaction
                    )
                entry.update(audit)
                gap, at, idx, forecast = chosen[:4]
                step = chosen[4] if len(chosen) > 4 else None
                if goal is None and getattr(p, "intent_gain", 0.0):
                    from .g1_cycle_intent import aim

                    entry["nominal_request"] = desired.copy()
                    desired = aim(forecast, desired, self.tracker.drag, p.intent_gain)
                if free < p.free:
                    from .g1_cycle_reengage import reserve

                    reserve(p, entry, free, at, idx, step)
                route.align(p, idx)
                start = p.prepare(at, idx)
                begin = start
                if step is not None or np.any(p.translation):
                    begin = route.before_stroke(p, idx, start, step)
                    entry.update(
                        step=step.name if step else None,
                        displacement=p.translation.copy(),
                        approach=begin * 0.01,
                    )
                if p.relative_starts or step is not None or np.any(p.translation):
                    route.refresh_points(p)
                if goal and getattr(p, "calibration", None) is not None:
                    entry.update(nominal_request=desired.copy())
                    desired = p.calibration.refine(p, idx, forecast, desired)
                if p.frame is None:
                    p.adapter.reset(p, idx, start, forecast, desired)
                else:
                    p.frame.read(p, p.body)
                    p.adapter.reset(p, idx, start, p.frame.local_flight(forecast), desired @ p.frame.R)
                p.adapter.tracker = self.tracker
                if getattr(p.adapter, "blended", None):
                    entry["blended"] = p.adapter.blended
                if (
                    getattr(getattr(p, "rally", None), "variety", 0.0)
                    and goal
                    and "predicted_intercept" in goal
                ):
                    p.intent_history.append(np.asarray(goal["predicted_intercept"]).copy())
                    del p.intent_history[:-9]
                if p.variety_cost:
                    p.receives.append(forecast.copy())
                p.active = True
                p.has_prior_reply = p.latest is not None
                p.latest = entry
                entry.update(
                    shot=p.names[idx],
                    predicted=forecast,
                    gap=gap,
                    start=start * 0.01,
                    impact=at * 0.01,
                    free=p.free * 0.01,
                    requested=desired,
                    aim=goal,
                )
        if self.current is not None:
            holding = (
                "deferred_ticks" in self.log[-1] or "await_support" in self.log[-1]
            ) and k // 20 < self.trigger
            self.players[self.current].measured = None if holding else local


def make(args, player_class=None):
    torch.set_num_threads(1)
    net, docs = Cycle.load(args.model)
    player_class = player_class or AthleteStudent
    lazy = player_class is AthleteStudent and (
        getattr(args, "lazy_motions", False) or (getattr(args, "trials", 0) == 1 and len(args.keys) == 1)
    )
    players = [
        player_class(net, docs, hand, **({"lazy": True} if lazy else {})) for hand in ("left", "right")
    ]
    from .g1_cycle_native import apply_material

    apply_material(players, args)
    for p in players:
        p.sensor_watch = getattr(args, "watch", 0)
    route.configure(players, args)
    if getattr(args, "receive_policy", None) or getattr(args, "receive_gain", 0.0):
        from .g1_cycle_reception import configure as configure_reception

        configure_reception(players, args)
    if getattr(args, "readiness_policy", None) or getattr(args, "readiness_gain", 0.0):
        from .g1_cycle_readiness import configure as configure_readiness

        configure_readiness(players, args)
    if getattr(args, "decision_policy", None) or getattr(args, "decision_scale", 0.0):
        from .g1_cycle_rerank import configure as configure_decisions

        configure_decisions(players, args)
    if getattr(args, "offense_policy", None) or getattr(args, "offense_min", 0.):
        from .g1_cycle_offense import configure as configure_offense

        configure_offense(players, args)
    if getattr(args, "forward_policy", None) or getattr(args, "forward_gain", 0.):
        from .g1_cycle_forward import configure as configure_forward

        configure_forward(players, args)
    if getattr(args, "timing_policy", None):
        from .g1_cycle_timing import configure as configure_timing

        configure_timing(players, args)
    if getattr(args, "cover_gain", 0.0) or getattr(args, "cover_policy", None):
        cover.configure(players, args)
    if getattr(args, "replant", False):
        from .g1_cycle_replant import Replant

        for p in players:
            p.replant = Replant(p.hand)
    if getattr(args, "play", None) == "duel":
        from .g1_cycle_duel import Duel, load_policy

        if not getattr(args, "picker", None) or not getattr(args, "position_sensor", False):
            raise ValueError("A duel requires a route picker and position sensing")
        if getattr(args, "continuation", None) or getattr(args, "joint_choices", 1) > 1:
            raise ValueError("Use separate cooperative and competitive controllers")
        paths = [getattr(args, "duel_policy", None), getattr(args, "duel_other", None)]
        if not getattr(args, "duel_split", False):
            if paths[1]:
                raise ValueError("Select --duel-split for unequal team policies")
            paths[1] = paths[0]
        for actor, path in zip(players, paths, strict=True):
            actor.duel = Duel(
                load_policy(path),
                getattr(args, "duel_routes", 3),
                temperature=getattr(args, "duel_temperature", 0.0),
            )
            actor.duel_scale = getattr(args, "duel_scale", 1.0)
            if not 0.0 < actor.duel_scale <= 1.0:
                raise ValueError("Duel steering scale must be in (0, 1]")
    elif any(getattr(args, k, None) for k in ("duel_other", "duel_policy", "duel_split")):
        raise ValueError("A competitive checkpoint needs --play duel")
    if getattr(args, "play", None) == "student" or (
        getattr(args, "play", None) == "duel" and getattr(args, "partner_policy", None)
    ):
        from .g1_cycle_partner import Partner

        if (
            not getattr(args, "partner_policy", None)
            or not getattr(args, "position_sensor", None)
            or getattr(args, "continuation", None)
            or getattr(args, "joint_choices", 1) > 1
        ):
            raise ValueError("A position-based student needs its own aiming network only")
        partner = Partner(args.partner_policy, args.partner_modes, args.partner_residual)
        for actor in players:
            actor.partner = partner
    elif getattr(args, "partner_policy", None):
        raise ValueError("Distilled aiming requires --play student or duel")
    extra = getattr(args, "extra_motions", 0)
    if extra and (not 1 <= extra <= 16 or args.play != "duel" or not getattr(args, "rally_policy", None)):
        raise ValueError("A ranked duel supports up to sixteen additional motion options")
    if getattr(args, "rally_policy", None):
        if (
            args.play not in ("student", "duel")
            or not getattr(args, "picker", None)
            or not getattr(args, "partner_policy", None)
        ):
            raise ValueError("Student route valuation needs a student aim model and route picker")
        from .g1_cycle_rally import Rally

        strategy = Rally(
            args.rally_policy,
            docs,
            args.rally_gain,
            args.rally_routes,
            args.rally_prior,
            getattr(args, "rally_jump", None),
            getattr(args, "rally_lift", 0.0),
            getattr(args, "rally_variety", 0.0),
        )
        strategy.attack_offers = getattr(args, "attack_offers", False)
        if strategy.attack_offers and args.play != "duel":
            raise ValueError("Attack proposals require two competitive players")
        for actor in players:
            actor.rally = strategy
            actor.extra_motions = extra
    elif (
        getattr(args, "rally_lift", 0.0)
        or getattr(args, "attack_offers", False)
        or getattr(args, "rally_variety", 0.0)
        or getattr(args, "rally_jump", None) is not None
    ):
        raise ValueError("A lift or jump preference needs a rally model")
    placement = None
    if getattr(args, "placement", None):
        from .g1_cycle_tactic import Placement

        placement = Placement(args.placement, args.placement_gain)
    continuation = None
    if getattr(args, "continuation", None):
        from .g1_cycle_sequence import Continuation

        continuation = Continuation(args.continuation, docs, args.continuation_gain)
    transition = None
    if getattr(args, "transition", None):
        from .g1_cycle_transition import Transition

        if getattr(args, "joint_choices", 1) < 2 or not getattr(args, "continuation_route_gain", 0.55):
            raise ValueError("Transition scoring needs joint route selection")
        transition = Transition(args.transition, docs, args.transition_gain)
    calibration = None
    if getattr(args, "calibrate", None):
        from .g1_cycle_aim import Calibration

        calibration = Calibration(args.calibrate, args.gain, args.calibration_keys)
    for p in players:
        p.variety_cost = getattr(args, "variety_cost", 0.0)
        if not 0.0 <= p.variety_cost <= 5.0:
            raise ValueError("Expected receive variety cost in [0, 5]")
        p.transition = transition
        p.calibration = calibration
        p.placement = placement
        p.continuation = continuation
        p.joint_choices = getattr(args, "joint_choices", 1)
        p.continuation_route_gain = getattr(args, "continuation_route_gain", 0.55)
        if not 1 <= p.joint_choices <= 16 or not 0.0 <= p.continuation_route_gain <= 4.0:
            raise ValueError("Invalid number of candidate strokes or continuation weight")
        if p.joint_choices > 1 and (
            continuation is None or p.router is None or getattr(args, "play", "") == "attack"
        ):
            raise ValueError("Joint requests require a route picker and continuation model for practice")
        if getattr(args, "recover", None):
            p.recover = route.Ready(args.recover, p.hand, args.recover_index, args.recover_threshold)
        if args.policy:
            from .g1_cycle_rl import Reactive

            p.adapter = Reactive(args.policy, args.law, args.strength)
        elif args.law:
            p.adapter = Response(args.law, margin=args.margin)
        else:
            raise ValueError("Select a policy or calibrated response")
        p.adapter.load_options(args)
        p.central_targets = getattr(args, "central_targets", False)
        p.centres = np.array([name + "_parent" not in p.adapter.law for name in p.names])
    if getattr(args, "followup_rescue", None):
        from .g1_cycle_rescue import configure_followup

        configure_followup(players, args)
    return players, docs


def encode(x):
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, Path):
        return str(x)
    raise TypeError(type(x).__name__)


def frames(homes, seed, args):
    extent, yaw = getattr(args, "extent", 0.0), getattr(args, "yaw", 0.0)
    depth, lateral = getattr(args, "base_depth", None), getattr(args, "base_y", None)
    if not (extent or yaw or depth is not None or lateral is not None):
        return None
    return [
        Stance.sample(home, seed + j * 18463, extent, yaw, depth=depth, lateral=lateral)
        for j, home in enumerate(homes)
    ]


def point(players, opening, homes, seed, args, save=False):
    for j, p in enumerate(players):
        p.initialize(homes[j], args.duration, args.noise, seed + j * 1000)
        if args.play == "duel":
            p.duel.reset(seed + 781319 + j * 17293)
        p.scatter = getattr(args, "scatter", 0.0)
        if not 0.0 <= p.scatter <= 1.0:
            raise ValueError("Shot variation must be in [0,1] metres")
        p.lift_width = getattr(args, "lift_width", 0.0)
        if not 0.0 <= p.lift_width <= 1.0:
            raise ValueError("Invalid lateral target distribution")
        if p.scatter or p.lift_width:
            p.random_target = np.random.default_rng(seed + 179179 * (j + 1))
    coordinates = frames(homes, seed, args)
    bodies = (
        players
        if coordinates is None
        else [WorldPlayer(p, frame) for p, frame in zip(players, coordinates, strict=True)]
    )
    for p in players:
        if p.relative_starts:
            route.refresh_points(p)
    if args.play == "student" or (args.play == "duel" and getattr(args, "partner_policy", None)):
        # This is a pre-serve court calibration, fixed throughout a rally.
        # No opponent state, busy-clock or action list is passed to choose().
        for side, p in enumerate(players):
            j = 1 - side
            f = None if coordinates is None else coordinates[j]
            p.court_pose = np.r_[homes[j], 0.0] if f is None else np.r_[homes[j] + f.offset, f.yaw]
    coach = Exchange(
        players,
        args.play,
        args.reach,
        args.watch,
        getattr(args, "settle", 0.0),
        sensing.Sensor.options(args),
        seed,
        handoff_delay=getattr(args, "handoff_delay", 0),
    )
    coach.release_ticks = getattr(args, "release_ticks", 0)
    coach.observe_only = getattr(args, "observe_only", False)
    if not isinstance(coach.release_ticks, int) or not 0 <= coach.release_ticks <= 60:
        raise ValueError("Recovery allowance must be 0 to 60 ticks")
    coach.reaction = getattr(args, "reaction", 0.047)
    if not 0.0 <= coach.reaction <= 0.24:
        raise ValueError("Invalid receiver observation budget")
    from .g1_cycle_ball import FlightSamples

    trace, info = simulate(
        bodies, opening, args.duration, coach, save_inputs=save, samples=FlightSamples(bodies[0].dt)
    )
    if coordinates is not None:
        info["stances"] = [
            dict(start=home + f.offset, yaw=f.yaw) for home, f in zip(homes, coordinates, strict=True)
        ]
    info.update(
        mode="closed_loop_rally",
        assisted=False,
        controller="cycle_student",
        config=vars(args),
        initial_homes=homes,
        seed=seed,
    )
    if info["fault"] != "fall":
        for p in players:
            p.measured = None
            p.in_play = False
        remaining = max(0.60, max(p.free for p in players) * 0.01 - info["duration"] + 0.65)
        tick = int(trace["physics_end"]) if save else int(np.ceil(info["duration"] / 0.0005 - 1.0e-7))
        after, report = recovery(bodies, tick, remaining)
        if save:
            trace.update(after)
        info["recovery"] = report
    if args.play == "duel":
        from .g1_cycle_duel import adjudicate

        first = int(opening[0] < 0.0)
        winner, why = adjudicate(info, trace["q"][-1], trace["ball"][-1], first)
        info.update(winner=winner, decision=why)
    if any(getattr(p, "surface_observer", None) is not None for p in players):
        info["material"] = [p.support_report for p in players]
    info["cycles"] = grade(players, info, trace)
    if getattr(args, "stroke_audit", False):
        from .g1_cycle_windows import assess

        info["stroke_audit"] = assess(players, info["aim"], info["hits"])
    info["motor_audit"] = [p.motion_log.diagnostics(p) for p in players]
    return trace, info


def run(job):
    key, seed, save = job
    doc = (_goals or _docs)[key]
    side = int(doc["hand"] == "right")
    homes = [p.starts[0] for p in _players]
    homes[side] = doc["home"]
    if _args.opponent_front:
        other = _players[1 - side]
        homes[1 - side] = other.starts[np.abs(other.starts[:, 0]).argmin()]
    coordinates = frames(homes, seed, _args)
    if coordinates is not None:
        doc = dict(doc, point=coordinates[side].global_position(doc["point"]))
    start = court_feed(doc["hand"], seed, _args.zone) if _args.zone else launched(doc, seed, _args.level, 15)
    if _args.opening:
        start = np.asarray(_args.opening)
    trace, info = point(_players, start, homes, seed, _args, save)
    stable = "recovery" in info and all(
        not r["fell"]
        and r["final_speed_mps"] < 0.45
        and r["final_height_m"] > 0.59
        and r["nonfoot_floor"]["depth_m"] < 0.005
        for r in info["recovery"]
    )
    result = dict(
        key=key,
        seed=seed,
        opening=start,
        motor_audit=info["motor_audit"],
        stances=info.get("stances"),
        cycles=info["cycles"],
        contacts=info["contacts"],
        nets=info["net_crossings"],
        fault=info["fault"],
        stable=stable,
        duration=info["duration"],
        decisions=info["aim"],
        velocities=[r["outgoing"] for r in info["hits"]],
    )
    if "stroke_audit" in info:
        result["stroke_audit"] = info["stroke_audit"]
    if "material" in info:
        result["material"] = info["material"]
    if _args.play == "duel":
        if info["fault"] == "fall":
            pose = trace["q"][-1]
            ok = ((pose[:, 2] >= 0.33) & ((pose[:, 4:6] ** 2).sum(-1) <= 0.41)).tolist()
        else:
            ok = [
                bool(
                    not rec["fell"]
                    and rec["final_speed_mps"] < 0.45
                    and rec["final_height_m"] > 0.59
                    and rec["nonfoot_floor"]["depth_m"] < 0.005
                )
                for rec in info["recovery"]
            ]
        result.update(
            winner=info["winner"],
            decision=info["decision"],
            side_ok=ok,
            end_position=trace["ball"][-1, :3].tolist(),
        )
    if save:
        out = _args.out
        out.mkdir(exist_ok=False, parents=True)
        np.savez_compressed(out / "pair.npz", **trace)
        (out / "metrics.json").write_text(json.dumps(info, default=encode, indent=2, allow_nan=False))
        from .g1_audit import audit

        check = audit(out, out.with_name(out.name + "_audit"))
        result.update(verified=True, strokes=check["strokes"], recovery=info.get("recovery"))
    return result


def main(args):
    global _players, _docs, _args, _goals
    _goals = json.loads(args.test_goals.read_text()) if args.test_goals else None
    _players, _docs = make(args)
    _args = args
    t = monotonic()
    keys = args.keys
    if len(keys) == 1 and args.trials == 1:
        print(json.dumps(run((keys[0], args.seed, True)), default=encode, allow_nan=False))
        return
    jobs = [(key, args.seed + i * 10000 + j, False) for i, key in enumerate(keys) for j in range(args.trials)]
    args.out.mkdir(exist_ok=False, parents=True)
    rows = []
    with ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context("fork")) as pool:
        with (args.out / "results.jsonl").open("w") as f:
            for row in pool.map(run, jobs):
                print(json.dumps(row, default=encode, allow_nan=False), file=f, flush=True)
                rows.append(row)
    report = dict(
        config=vars(args),
        elapsed=monotonic() - t,
        n=len(rows),
        standing=sum(r["stable"] for r in rows),
        contacts=np.bincount([r["contacts"] for r in rows]),
        nets=np.bincount([r["nets"] for r in rows]),
    )
    print(report["contacts"], report["nets"], report["elapsed"], flush=True)
    (args.out / "summary.json").write_text(json.dumps(report, default=encode, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--law", type=Path)
    p.add_argument("--policy", type=Path)
    p.add_argument("--inverse", type=Path)
    p.add_argument("--reflex", type=Path, action="append")
    p.add_argument("--guard", type=Path)
    p.add_argument("--guard-strength", type=float, default=1.0)
    p.add_argument("--lift-reflex", type=Path)
    p.add_argument("--wrist", type=Path, action="append")
    p.add_argument("--wrist-strength", type=float, default=1.0)
    p.add_argument("--stroke-audit", action="store_true",
                   help="After play, attribute limit excursions to each attempted stroke at 200 Hz")
    p.add_argument("--watch", type=int, default=0)
    p.add_argument(
        "--handoff-delay", type=int, default=0,
        help="Wait up to this many 10 ms ticks for an existing action before committing the next one",
    )
    p.add_argument(
        "--release-ticks", type=int, default=0,
        help="Allow up to 60 ticks of earlier approach after confirmed recovery from overhead strokes",
    )
    p.add_argument("--live", action="store_true")
    p.add_argument("--field", type=Path)
    p.add_argument("--field-scale", type=float, default=1.0)
    p.add_argument("--field-feedback", type=float, default=0.0)
    p.add_argument("--field-deadzone", type=float, default=0.0)
    p.add_argument("--steer", type=Path)
    p.add_argument("--steer-scale", type=float, default=1.0)
    p.add_argument("--blend", type=float, default=1.0)
    p.add_argument("--margin", type=float, default=0.0)
    p.add_argument("--strength", type=float)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--duration", type=float, default=16.0)
    p.add_argument(
        "--receive-policy", type=Path, help="Learned return probabilities in local shot coordinates"
    )
    p.add_argument(
        "--receive-gain",
        type=float,
        default=0.0,
        help="Strength of return outcome scores in the action prior",
    )
    p.add_argument("--followup-rescue", type=Path, help="Wrist student after this player's first stroke")
    p.add_argument("--timing-policy", type=Path, help="Learn when to shorten the post-landing hold")
    p.add_argument("--timing-min", type=float, default=0.1)
    p.add_argument("--observe-only", action="store_true",
                   help="Match the timing policy's observation window but preserve the full prior stroke")
    p.add_argument("--decision-policy", type=Path, help="Rank movements and shots with paired outcomes")
    p.add_argument("--decision-scale", type=float, default=0.0)
    p.add_argument("--decision-recovery", action="store_true", help="Rerank only after a previous movement")
    p.add_argument("--readiness-policy", type=Path, help="Recovery and movement risk estimator")
    p.add_argument("--readiness-gain", type=float, default=0.0, help="Use sole loads to rank follow-up strokes")
    p.add_argument("--cover-policy", type=Path, help="Learned choice of an off-ball step after landing")
    p.add_argument("--cover-min", type=float, default=0.015, help="Required predicted advantage over waiting")
    p.add_argument(
        "--cover-gain", type=float, default=0.0, help="Step toward a recovery base after regaining support"
    )
    p.add_argument(
        "--cover-lateral", type=float, default=-0.24, help="Lateral offset of the recovery base in metres"
    )
    route.add_options(p)
    from .g1_cycle_native import add_material_options

    add_material_options(p)
    sensing.add_options(p)
    p.add_argument("--calibrate", type=Path)
    p.add_argument(
        "--variety-cost", type=float, default=0.0, help="Downweight similar recent receive locations"
    )
    p.add_argument("--transition", type=Path, help="Movement outcome ensemble using recent strokes")
    p.add_argument("--transition-gain", type=float, default=0.50)
    p.add_argument("--continuation", type=Path, help="Expected exchange value for practice requests")
    p.add_argument("--continuation-gain", type=float, default=3.0)
    p.add_argument(
        "--joint-choices", type=int, default=1, help="Score multiple approaches for a playable reply"
    )
    p.add_argument("--continuation-route-gain", type=float, default=0.55)
    p.add_argument("--gain", type=float, default=0.70, help="Shot compensation gain")
    p.add_argument("--calibration-keys", nargs="+")
    p.add_argument("--reaction", type=float, default=0.047, help="Planned receiver observation time (s)")
    p.add_argument("--recover", type=Path)
    p.add_argument("--recover-index", type=int, default=20)
    p.add_argument("--recover-threshold", type=float, default=0.075)
    p.add_argument("--central-targets", action="store_true")
    p.add_argument("--lift-width", type=float, default=0.0)
    p.add_argument("--scatter", type=float, default=0.0)
    p.add_argument("--placement", type=Path)
    p.add_argument("--placement-gain", type=float, default=2.4)
    p.add_argument("--reach", type=float, default=0.235)
    p.add_argument("--test-goals", type=Path)
    p.add_argument("--extent", type=float, default=0.0)
    p.add_argument("--yaw", type=float, default=0.0)
    p.add_argument(
        "--settle", type=float, default=0.0, help="Extra recovery allowance after a change of stance"
    )
    p.add_argument("--noise", type=float, default=0.006)
    p.add_argument("--zone", choices=list(SERVES))
    p.add_argument("--level", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=285032)
    p.add_argument("--keys", nargs="+", default=["get71_left"])
    p.add_argument("--opening", nargs=6, type=float)
    p.add_argument("--duel-policy", type=Path)
    p.add_argument("--duel-other", type=Path)
    p.add_argument("--duel-split", action="store_true", help="Separate near and far side duel networks")
    p.add_argument("--duel-routes", type=int, default=3)
    p.add_argument("--extra-motions", type=int, default=0,
                   help="Add the best-ranked shot for each omitted movement, up to this budget")
    p.add_argument("--attack-offers", action="store_true", help="Add physically screened flat attack intents")
    p.add_argument("--offense-policy", type=Path, help="Compare attack and control from the same state")
    p.add_argument("--offense-min", type=float, default=0., help="Minimum predicted gain to override the actor")
    p.add_argument("--forward-policy", type=Path, help="Predict a complete forward running jump before takeoff")
    p.add_argument("--forward-gain", type=float, default=0., help="Scale for the measured attack prior")
    p.add_argument("--duel-scale", type=float, default=1.0)
    p.add_argument(
        "--duel-temperature",
        type=float,
        default=0.0,
        help="Sample the trained actor using separate seeds for the two players. Zero takes the highest score",
    )
    p.add_argument("--opponent-front", action="store_true")
    p.add_argument("--partner-policy", type=Path)
    p.add_argument("--partner-modes", type=int, default=5)
    p.add_argument("--partner-residual", type=float, default=1.0)
    p.add_argument("--rally-policy", type=Path)
    p.add_argument("--rally-routes", type=int, default=5)
    p.add_argument(
        "--rally-jump", type=float, help="Value of an actual jump return, for a reply-trained model only"
    )
    p.add_argument("--rally-gain", type=float, default=0.52)
    p.add_argument("--rally-prior", type=float, default=0.065)
    p.add_argument(
        "--rally-variety",
        type=float,
        default=0.0,
        help="Soft cost for repeating this player's own recent intentions",
    )
    p.add_argument(
        "--rally-lift", type=float, default=0.0, help="Prefer high, playable lifts from learned intents"
    )
    p.add_argument(
        "--play", choices=["return", "attack", "pressure", "tempo", "duel", "student"], default="return"
    )
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--trials", type=int, default=1)
    main(p.parse_args())
