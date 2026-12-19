"""Infer the floor once from a short proprioceptive history, before committing.

Each hypothesis advances a separate, nominal G1 over *past* 10 ms intervals.
The only inputs from the scene are measured free-base and joint states and
requested motor targets, taken before lag or bias. No court parameter, applied
torque, force, future frame, ball state or teacher action is supplied.
"""

from __future__ import annotations

import mujoco
import numpy as np

from .g1_cycle import intent
from .g1_cycle_floor import adapt, load_policy
from .g1_rally import build

DEFAULT = (0.020, 0.60)


class Books:
    """Layer immutable material-specific predictions over the nominal motor."""

    def __init__(self, nominal, overlays):
        self.nominal = nominal
        self.layers = [{}, *overlays]
        self.selected = 0

    def __len__(self):
        return len(self.nominal)

    def __getitem__(self, i):
        key = range(len(self))[i]
        changes = self.layers[self.selected]
        return changes[key] if key in changes else self.nominal[key]


def material_pair(parameters):
    if parameters is None or len(parameters) != 2:
        raise ValueError("Missing calibration for material observer")
    t, mu = map(float, parameters)
    if not (0.003 <= t <= 0.04 and 0.1 <= mu <= 1.8):
        raise ValueError("Invalid material calibration")
    return t, mu


class Observer:
    def __init__(self, hand, books, profiles, noise, detector=None):
        if not 0.0 <= noise <= 10.0:
            raise ValueError("Invalid contact sensor noise")
        self.books = books
        self.profiles = [material_pair(x) for x in profiles]
        if (
            len(set(self.profiles)) != len(profiles)
            or self.profiles[0] != DEFAULT
            or len(profiles) != len(books.layers)
        ):
            raise ValueError("Need distinct profiles, starting with the nominal model")
        self.detector = detector
        if detector is None:
            self.m, self.d, self.mot = build(hand)
        self.noise = noise
        self.reset(0)

    def reset(self, seed):
        self.books.selected = 0
        self.random = np.random.default_rng(190043 + seed)
        self.states = []
        self.targets = []

    def measure(self, position, velocity):
        if len(self.states) != len(self.targets):
            raise ValueError("Expected the previous motor target")
        q, v = position.copy(), velocity.copy()
        if self.noise:
            q += self.random.normal(0.0, self.noise * 0.0005, q.shape)
            q[3:7] /= np.linalg.norm(q[3:7])
            v += self.random.normal(0.0, self.noise * 0.01, v.shape)
        self.states.append((q, v))

    def command(self, ctrl):
        if len(self.states) != len(self.targets) + 1:
            raise ValueError("Expected the pre-command measurement")
        self.targets.append(ctrl.copy())

    def residual(self, profile):
        m, d = self.m, self.d
        ids = self.mot.foot_capsules.ravel()
        m.geom_solref[ids, 0], m.geom_friction[ids, 0] = profile
        diff = []
        for j, u in enumerate(self.targets):
            mujoco.mj_resetData(m, d)
            d.qpos[:], d.qvel[:] = self.states[j]
            d.ctrl[self.mot.a] = u
            mujoco.mj_step(m, d, nstep=20)
            diff.append(d.qvel - self.states[j + 1][1])
        return np.stack(diff)

    def decide(self):
        if not self.targets or len(self.targets) + 1 != len(self.states):
            raise ValueError("Require completed state transitions to identify material")
        if self.detector is not None:
            prob = self.detector(self.states, self.targets)
            self.books.selected = int(np.argmax(prob))
            return dict(material_choice=self.books.selected, material_prob=prob.tolist(), material_samples=6)
        residuals = np.stack([self.residual(x) for x in self.profiles])
        scores = np.linalg.norm(residuals, axis=-1).mean(axis=-1)
        if not np.isfinite(scores).all():
            raise ArithmeticError("Invalid observation residuals")
        self.books.selected = int(scores.argmin())
        return dict(
            material_choice=self.books.selected,
            material_scores=scores.tolist(),
            material_samples=len(self.targets),
        )


def install_bank(players, paths, strength, noise, path=None, pulse=0.0):
    profiles = [DEFAULT]
    corrections = [[] for _ in players]
    for checkpoint in paths:
        net, goals, calibration = load_policy(checkpoint)
        profiles.append(material_pair(calibration))
        used = set()
        for shelf, p in zip(corrections, players, strict=True):
            changed = {}
            for i, key in enumerate(p.names):
                if key in goals:
                    doc = p.docs[i]
                    if intent(doc) != goals[key]:
                        raise ValueError("Changed motion " + key)
                    changed[i] = adapt(net, p.book[i], doc, strength)
                    used.add(key)
            shelf.append(changed)
        if used != set(goals) or not used:
            raise ValueError("Incomplete ground motion coverage")
    detector = None
    if path is not None:
        from .g1_cycle_proprio import Detector

        detector = Detector(path, profiles, pulse)
    for p, shelf in zip(players, corrections, strict=True):
        p.book = Books(p.book, shelf)
        p.surface_observer = Observer(p.hand, p.book, profiles, noise, detector)


def associate(contacts, actors):
    """Bind by portable training asset names. Profile zero uses the usual PPO."""
    from pathlib import Path

    def tag(path):
        return Path(path).parts[-2:]

    tags = [tag(k) for k in contacts or []]
    if len(tags) != len(set(tags)):
        raise ValueError("Ambiguous calibration folders")
    index = {}
    for a in actors:
        if not a.calibration or tag(a.calibration) not in tags:
            raise ValueError("Missing requested calibration in motor bank")
        key = tags.index(tag(a.calibration)) + 1
        if key in index:
            raise ValueError("Duplicate post-impact policy on one material")
        index[key] = a
    return index
