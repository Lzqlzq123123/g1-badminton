"""Contact-conditioned residual over the distilled whole-body policy.

Fit a linear response to the measured flight and the live motor error for
each stage before impact. Only gains, local features and actor weights are
exported. The online controller never optimizes or replays an arm path.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
import torch

from .g1_cycle import Cycle
from .g1_cycle_native import Motor
from .g1_cycle_rk import flight
from .g1_ddp import Model, hit_terms
from .g1_rally import reaction
from .video_flight import DRAG


def controller(
    F,
    K,
    J,
    span,
    hand,
    effort=0.15,
    position=0.014,
    angle=0.016,
    speed=0.32,
    posture=0.3,
    waist=0.0,
    axis=None,
    depth=0.0,
):
    """Finite-horizon response of a locally linear residual actor."""
    n = len(K)
    start = 15 if hand == "left" else 22
    joints = np.r_[12:15, start : start + 7] if waist else np.arange(start, start + 7)
    scale = span[joints] * effort
    if waist:
        scale[:3] *= waist
    Q = np.diag((posture / np.repeat([0.032, 0.075, 0.16, 0.34, 1.0, 2.6], [3, 3, 29, 3, 3, 29])) ** 2)
    H = np.diag(np.repeat([position, angle, speed], [3, 3, 1]) ** -2)
    if depth > 0.0 and axis is not None:
        H[:3, :3] += (depth**-2 - position**-2) * np.outer(axis, axis)
    R = np.diag(scale**-2)
    P = J.T @ H @ J + Q * 2.0
    V = -J.T @ H
    coeff = np.zeros((n, 29, 77))
    for t in reversed(range(n)):
        B = F[t, :, 70:][:, joints]
        A = F[t, :, :70] + F[t, :, 70:] @ K[t]
        C = np.linalg.solve(R + B.T @ P @ B, -B.T)
        L = C @ P @ A
        D = C @ V
        coeff[t, joints, :70] = L
        coeff[t, joints, 70:] = D
        P = Q + L.T @ R @ L + (A + B @ L).T @ P @ (A + B @ L)
        V = (A + B @ L).T @ V
        P = (P + P.T) * 0.5
    if not np.isfinite(coeff).all():
        raise ArithmeticError("Invalid controller")
    return coeff


def endpoints(sim, d, b, lead):
    x = np.r_[b["q"][lead], b["v"][lead]]
    hit = b["hits"][lead].copy()
    hit[1:] = 0.0
    y, J = hit_terms(sim, d, x, hit)
    n = y[3:6]
    d.qpos[:] = x[:36]
    d.qvel[:] = x[36:]
    mujoco.mj_fwdPosition(sim.m, d)
    jac, _, r = reaction(sim.m, d, sim.site, n, y[:3] - 0.013 * n)
    # Linearize normal velocity about the moving contact, including
    # the rotation of the strings during a change of the motor state.
    hit[4:7] = n
    _, jacobian = hit_terms(sim, d, x, hit)
    velocity = jac @ d.qvel
    J[6] = jacobian[6] + velocity @ J[3:6]
    return np.r_[y[:6], n @ velocity, n @ r], J


def residual(endpoint, forecast, desired, margin=0.0):
    """3 Cartesian coordinates, unit normal and closing speed on impact."""
    v = np.array(desired, dtype=float, copy=True)
    v[..., 2] += margin
    delta = v - forecast[..., 3:]
    norm = np.linalg.norm(delta, axis=-1, keepdims=True).clip(0.1)
    normal = delta / norm
    speed = (forecast[..., 3:] * normal).sum(-1, keepdims=True) + norm * (
        1.0 + 0.005 * endpoint[..., 7:]
    ) / 1.72
    return np.concatenate([forecast[..., :3], normal, speed], axis=-1) - endpoint[..., :7]


def compile_law(args):
    torch.set_num_threads(1)
    net, docs = Cycle.load(args.model)
    bundle = {}
    for h in ("left", "right"):
        p = Motor(net, docs, h)
        sim = Model(p.m, p.mot, 10, contact_segments=True)
        for key, b, doc in zip(p.names, p.book, p.docs, strict=True):
            end = doc["lead"]
            s = slice(end - args.window, end)
            if s.start < 0:
                raise ValueError("Not enough time for response")
            if args.cache and (args.cache / (key + ".npy")).is_file():
                F = np.load(args.cache / (key + ".npy"))[s]
            else:
                F = sim.linearize(b["q"][s], b["v"][s], b["ctrl"][s], b["steps"][s], pieces=5)[0]
            endpoint, J = endpoints(sim, p.d, b, end)
            T = controller(
                F,
                b["K"][s],
                J,
                sim.span,
                h,
                args.effort,
                args.position,
                args.angle,
                args.speed,
                args.posture,
                args.waist,
                endpoint[3:6],
                args.depth,
            )
            bundle[key + "_endpoint"] = endpoint
            bundle[key + "_law"] = T
    np.savez_compressed(
        args.out, combined=args.combined, config=json.dumps(vars(args), default=str), **bundle
    )


class FlightObserver:
    """Estimate drag causally from the horizontal velocity loss per metre."""

    def __init__(self):
        self.first = None
        self.distance = 0.0
        self.drag = DRAG

    def update(self, tick, state):
        speed = float(np.linalg.norm(state[3:]))
        horizontal = float(np.linalg.norm(state[3:5]))
        if self.first is None:
            self.first = horizontal
        else:
            h = (tick - self.tick) * 0.01
            if h < 0.0:
                raise ValueError("Observation time reversed")
            v = state[3:]
            mid = 0.5 * (v + self.velocity) + 0.125 * h * self.drag * (speed * v - self.last * self.velocity)
            self.distance += h * (self.last + 4.0 * np.linalg.norm(mid) + speed) / 6.0
            if self.distance > 0.8 and min(horizontal, self.first) > 0.1:
                measured = np.log(self.first / horizontal) / self.distance
                self.drag = float(np.clip(measured, 0.82 * DRAG, 1.18 * DRAG))
        self.tick = tick
        self.last = speed
        self.velocity = np.array(state[3:], copy=True)

    def forecast(self, state, ticks):
        gap, velocity = flight(np.asarray(state[3:]), ticks * 0.01, k=self.drag, steps=14)
        return np.r_[state[:3] + gap, velocity]


def wrist_stages(actors, name, parent, height=0.0):
    """Prefer a specialized actor over transfer at the same control tick."""
    actors = [a for a in actors if height >= getattr(a, "min_height", 0.0)]
    exact = {a.window for a in actors if name in a.keys}
    transferred = {a.window for a in actors if parent in a.keys and getattr(a, "transfer", False)}
    hand = "@" + name.rsplit("_", 1)[-1]
    return [
        a
        for a in actors
        if name in a.keys
        or (a.window not in exact and parent in a.keys and getattr(a, "transfer", False))
        or (a.window not in exact and a.window not in transferred and hand in a.keys)
    ]


class Response:
    def __init__(self, path, scale=1.0, margin=0.0):
        from .g1_cycle_banks import load_laws

        self.law = load_laws(path)
        self.scale = scale
        self.margin = margin
        self.correctors = []
        self.swing = None
        self.swings = {}
        self.steering = {}
        self.field = None
        self.support_blend = None
        self.guard = None
        self.lift = None
        self.steer_scale = 1.0
        self.live = False

    def load_field(self, path, scale=1.0, feedback=0.0, deadzone=0.0):
        from .g1_cycle_field import Field

        self.field = Field(path, scale, feedback, deadzone)

    def load_wrist(self, path, strength=1.0):
        from .g1_cycle_wrist import Adjust

        policy = Adjust(path, strength)
        if any(old.window == policy.window and set(old.keys) & set(policy.keys) for old in self.correctors):
            raise ValueError("Conflicting corrections for the same time and skill")
        self.correctors.append(policy)
        self.correctors.sort(key=lambda x: -x.window)

    def load_steering(self, path, scale=1.0):
        self.steering = dict(np.load(path))
        self.steer_scale = scale

    def load_reflex(self, path):
        from .g1_cycle_reflex import Swing

        new = Swing(path)
        if set(new.actors).intersection(self.swings):
            raise ValueError("Duplicate terminal actor for a skill")
        for name in new.actors:
            self.swings[name] = new

    def load_guard(self, path, strength=1.0):
        from .g1_cycle_guard import Guard

        self.guard = Guard(path, strength)

    def load_lift(self, path):
        from .g1_cycle_reflex import Swing

        self.lift = Swing(path)

    def load_options(self, args):
        """Use the same order and strengths in collection, tests and rallies."""
        self.live = args.live
        if getattr(args, "rescue", None):
            from .g1_cycle_rescue import Rescue

            if not hasattr(self, "rescue"):
                raise ValueError("Wrist rescue requires the reactive controller")
            self.rescue = Rescue(
                args.rescue, getattr(args, "rescue_mode", "check"), getattr(args, "rescue_low", 0.939)
            )
        if getattr(args, "pitch_guard", 0.) or getattr(args, "pitch_policy", None):
            if (not hasattr(self, "pitch") or bool(self.law.get("combined", False))
                    or (getattr(args, "pitch_guard", 0.) and getattr(args, "pitch_policy", None))):
                raise ValueError("Use one swing-depth controller with an additive reactive policy")
            if getattr(args, "pitch_policy", None):
                from .g1_cycle_pitch import Policy as DepthPolicy

                self.pitch = DepthPolicy(args.pitch_policy, getattr(args, "pitch_min", .4),
                                         getattr(args, "pitch_strength", 1.))
            else:
                from .g1_cycle_pitch import Teacher as DepthTeacher

                self.pitch = DepthTeacher(getattr(args, "pitch_window", 4), args.pitch_guard)
        if getattr(args, "windup_policy", None):
            from .g1_cycle_windup import Policy

            if (not hasattr(self, "windup") or bool(self.law.get("combined", False))
                    or getattr(args, "arm_guard", 0.)):
                raise ValueError("Use a single pre-contact guard on an additive reactive controller")
            self.windup = Policy(args.windup_policy, getattr(args, "windup_min", .25),
                                 getattr(args, "windup_strength", 1.))
        if getattr(args, "arm_guard", 0.0):
            if (
                not hasattr(self, "arm_guard")
                or bool(self.law.get("combined", False))
                or not 0.02 <= args.arm_guard <= 0.25
            ):
                raise ValueError(
                    "Arm guard requires an additive reactive controller and threshold 0.02 to 0.25"
                )
            self.arm_guard = args.arm_guard
        preview = getattr(args, "clearance_preview", False)
        if preview and not getattr(args, "clearance_policy", None):
            raise ValueError("Arm preview requires a learned clearance policy")
        if getattr(args, "clearance_policy", None):
            if preview:
                from .g1_cycle_recheck import Screened as Policy
            else:
                from .g1_cycle_clearance import Policy

            if (not hasattr(self, "release") or getattr(args, "release_guard", 0.)
                    or getattr(args, "swept_release", False)):
                raise ValueError("The learned release replaces the simulation guard")
            self.release = Policy(args.clearance_policy, getattr(args, "clearance_min", .4),
                                  getattr(args, "clearance_strength", 1.))
        elif getattr(args, "release_guard", 0.0):
            from .g1_cycle_release import Guard

            if not hasattr(self, "release"):
                raise ValueError("Post-strike guard requires the reactive controller")
            self.release = Guard(args.release_guard, getattr(args, "swept_release", False))
        elif getattr(args, "swept_release", False):
            raise ValueError("Swept release checks need the post-strike guard")
        if getattr(args, "support_blend", 0.0):
            from .g1_cycle_field import SupportBlend

            self.support_blend = SupportBlend(self.law, args.support_blend)
        if getattr(args, "landing_bank", None):
            from .g1_cycle_material import associate
            from .g1_cycle_rl import Landing

            if not hasattr(self, "landing_bank"):
                raise ValueError("Material-specific recovery requires the reactive controller")
            layers = [Landing(path, self.repeat, self.strength, self.policy) for path in args.landing_bank]
            self.landing_bank = associate(args.contact_bank, layers)
        if getattr(args, "landing_policy", None):
            from .g1_cycle_rl import Landing

            if not hasattr(self, "policy"):
                raise ValueError("Landing PPO requires the trained full movement policy")
            self.landing = Landing(args.landing_policy, self.repeat, self.strength, self.policy)
        if getattr(args, "follow", None):
            from .g1_cycle_follow import Brake

            if not hasattr(self, "policy"):
                raise ValueError("Braking was trained with the reactive policy")
            self.follow = Brake(args.follow, args.follow_strength)
        if args.field:
            self.load_field(args.field, args.field_scale, args.field_feedback, args.field_deadzone)
        if args.steer:
            self.load_steering(args.steer, args.steer_scale)
        for path in args.reflex or []:
            self.load_reflex(path)
        for path in getattr(args, "wrist", None) or []:
            self.load_wrist(path, args.wrist_strength)
        if getattr(args, "wrist_floor", None) is not None:
            ticks, floor = args.wrist_floor
            selected = [s for s in self.correctors if s.window == ticks]
            if not selected or not 0 <= floor <= 3.5:
                raise ValueError("Expected an existing wrist stage and a valid contact height")
            for stage in selected:
                stage.min_height = floor
        if getattr(args, "guard", None):
            self.load_guard(args.guard, args.guard_strength)
        if getattr(args, "lift_reflex", None):
            self.load_lift(args.lift_reflex)
        if args.inverse:
            self.load_inverse(args.inverse, args.blend)

    def load_inverse(self, path, blend):
        from .g1_cycle_inverse import Inverse

        self.inverse, self.names = Inverse.load(path)
        self.blend = blend

    def reset(self, p, i, delay, forecast, desired):
        name = p.names[i]
        law = self.law[name + "_law"]
        end = delay + p.docs[i]["lead"]
        start = end - len(law)
        if start < delay:
            raise ValueError("Short interception")
        delta = self.law.get(name + "_shift", 0.0) * (p.d.qpos[:2] - p.nom[p.step, :2])
        if np.any(delta):
            p.nom[p.step :, :2] += delta
        delta = delta + getattr(p, "translation", 0.0)
        self.endpoint = self.law[name + "_endpoint"]
        self.body_shift = np.zeros(2)
        if self.field is not None:
            correction = self.field.apply(p, i, delay, forecast[:2] - delta - p.points[i, :2])
            self.endpoint = self.endpoint + correction
            self.body_shift = correction[:2]
        self.blended = None
        if self.support_blend is not None and (
            self.field is None or name + "_size" not in self.field.weights
        ):
            error = forecast[:3] - p.points[i] - np.r_[delta, 0.0]
            correction = self.support_blend.apply(p, i, delay, error)
            if correction is not None:
                partner, weight, change = correction
                self.endpoint = self.endpoint + change
                self.body_shift = change[:2]
                self.blended = dict(partner=partner, weight=weight)
        self.parent = str(self.law.get(name + "_parent", name))
        self.isolated = bool(getattr(p, "parry_isolated", False) and p.parry[i])
        if self.isolated:
            self.parent = name
        self.wrists = ([] if self.isolated else
                       wrist_stages(self.correctors, name, self.parent, p.docs[i]["point"][2]))
        self.swing_key = name if name in self.swings else self.parent
        self.relative = np.zeros(2)
        if self.parent != name:
            if self.parent not in p.names:
                raise ValueError("Unknown parent goal " + self.parent)
            self.relative = p.points[i, :2] - p.points[p.names.index(self.parent), :2]
        if self.guard is not None and not self.isolated:
            self.guard.apply(p, i, end, self.parent)
        self.swing = self.swings.get(self.swing_key)
        if (
            self.lift is not None
            and name in self.lift.actors
            and np.linalg.norm(forecast[3:5]) < 3.4
            and (desired[2] > 18.4 or desired[1] < -1.0)
        ):
            self.swing = self.lift
            self.swing_key = name
        if self.swing is not None:
            shift = delta + self.body_shift
            if self.swing_key != name:
                shift = shift + self.relative
            self.swing.reset(p, i, end, shift, forecast, desired, key=self.swing_key)
        contact = np.array(forecast, copy=True)
        contact[:2] -= delta
        if name + "_adjust" in self.steering:
            from .g1_cycle_adapt import apply

            if delay < p.step:
                raise ValueError("The stride change must start in the future")
            # The residual acts only on future actuator commands. The field
            # may already have accounted for part of the predicted error.
            offset = contact[:3] - p.points[i] - np.r_[self.body_shift, 0.0]
            section = slice(delay, delay + len(p.book[i]["ctrl"]))
            apply(self.steering, name, p.u[section], offset, self.steer_scale)
        elif name + "_steer" in self.steering:
            from .g1_cycle_steer import choose

            coeff = self.steering[name + "_steer"]
            gain = self.steering[name + "_gain"] * self.steer_scale
            offset = contact[:2] - p.points[i, :2]
            direction = choose(gain, self.steering[name + "_radius"], offset)
            if coeff.shape != (len(p.book[i]["ctrl"]), 29, 2):
                raise ValueError("Steering gain does not match the selected student")
            p.u[delay : delay + len(coeff)] += coeff @ direction
        self.name = name
        self.anchor = delta
        self.inbound = forecast
        self.desired = desired
        self.first = start
        self.stop = end
        self.tracker = FlightObserver()
        target = self.aim(name, contact, desired)
        p.K[start:end] += law[:, :, :70] * self.scale
        bias = law[:, :, 70:] @ target * self.scale
        self.combined = bool(self.law.get("combined", False))
        self.bias = bias
        if not self.combined:
            p.u[start:end] += bias

    def aim(self, name, contact, desired):
        extra = self.law.get(name + "_lift", 0.0)
        target = residual(self.endpoint, contact, desired, self.margin + extra)
        if name + "_adapt" in self.law:
            target = self.law[name + "_adapt"] @ np.r_[target, 1.0]
        if hasattr(self, "inverse") and name in self.names:
            with torch.no_grad():
                obs = torch.as_tensor(target[None], dtype=torch.float32)
                act = self.inverse(torch.tensor([self.names.index(name)]), obs)[0].numpy()
            lim = np.array([0.092, 0.104, 0.063, 0.104, 0.104, 0.104, 1.7])
            target += self.blend * np.clip(act - target, -lim, lim)
        return target

    def track(self, p, j, state):
        if not self.live or state is None or j >= self.stop:
            return
        self.tracker.update(j, state)
        has_swing = self.swing is not None and self.swing.model is not None
        if j not in (self.first, self.swing.start if has_swing else self.stop - 6):
            return
        self.inbound = self.tracker.forecast(state, self.stop - j)
        estimate = self.inbound.copy()
        estimate[:2] -= self.anchor
        if has_swing:
            self.swing.flight = estimate.copy()
            self.swing.flight[:2] -= self.body_shift
            if self.swing_key != self.name:
                self.swing.flight[:2] -= self.relative
        start = max(j, self.first)
        target = self.aim(self.name, estimate, self.desired)
        law = self.law[self.name + "_law"]
        updated = law[:, :, 70:] @ target * self.scale
        if not self.combined:
            p.u[start : self.stop] += (updated - self.bias)[start - self.first :]
        self.bias = updated

    def observe(self, p, j, state):
        self.track(p, j, state)
        if self.swing is not None:
            self.swing.observe(p, j)
        if state is not None and self.wrists:
            for actor in self.wrists:
                if j == self.stop - actor.window:
                    actor.observe(p, self, j, state)
        if self.combined and self.first <= j < self.stop:
            # Clip the net command increment once, after cancellation
            # between state feedback and the desired flight contribution.
            mujoco.mj_differentiatePos(p.m, p.delta[:35], 1.0, p.nom[j], p.d.qpos)
            p.delta[35:] = p.d.qvel - p.speed[j]
            inc = p.K[j] @ p.delta + self.bias[j - self.first]
            if self.swing is not None and not self.swing.residual and self.swing.active(j):
                inc[self.swing.arm] = 0.0
            limit = p.cap * p.limit / p.kp
            p.u[j] += np.clip(inc, -limit, limit)
            p.K[j].fill(0.0)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--cache", type=Path)
    p.add_argument("--window", type=int, default=22)
    p.add_argument("--effort", type=float, default=0.15)
    p.add_argument("--position", type=float, default=0.014)
    p.add_argument("--angle", type=float, default=0.016)
    p.add_argument("--speed", type=float, default=0.32)
    p.add_argument("--posture", type=float, default=0.3)
    p.add_argument("--waist", type=float, default=0.0)
    p.add_argument("--depth", type=float, default=0.0)
    p.add_argument("--combined", action="store_true")
    compile_law(p.parse_args())
