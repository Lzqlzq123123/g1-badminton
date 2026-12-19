"""Fit a bounded free-arm follow-through on observed striking states.

Only the unoccupied shoulder and elbow receive a short drive/braking
residual. Training uses motor rollouts and distances at finer resolution
than the motor clock. At runtime the correction is added to the original
servo commands. It does not set joint states, forces or the shuttle.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mujoco
import numpy as np
import torch

from .g1_cycle import Cycle
from .g1_cycle_native import Motor, trial
from .g1_cycle_reach import Response
from .g1_ddp import Model
from .g1_tuck import _pairs


def action(hand, span, coeff):
    """Two overlapping pulses, with a learned amplitude per motion."""
    u = np.asarray(coeff)
    if (
        hand not in ("left", "right")
        or u.shape[-1:] != (8,)
        or not np.isfinite(u).all()
        or np.abs(u).max() > 0.61
    ):
        raise ValueError("Expected a bounded free-arm residual")
    a = 22 if hand == "left" else 15
    t = np.arange(12) + 0.5
    drive = np.sin(np.pi * np.clip((t + 1.0) / 6.5, 0.0, 1.0)) ** 2
    decel = np.sin(np.pi * np.clip((t - 3.5) / 8.5, 0.0, 1.0)) ** 2
    out = np.zeros((*u.shape[:-1], 12, 29))
    out[..., a : a + 4] = (u[..., None, :4] * drive[:, None] + u[..., None, 4:] * decel[:, None]) * span[
        a : a + 4
    ]
    return out


class Guard:
    def __init__(self, path, strength=1.0):
        if not 0.0 <= strength <= 1.5:
            raise ValueError("Invalid free-arm strength")
        with np.load(path) as data:
            self.lead = int(data["lead"]) if "lead" in data else 0
            self.gains = {name: strength * data[name] for name in data if name != "lead"}
        if not 0 <= self.lead <= 6:
            raise ValueError("Invalid free-arm timing")

    def apply(self, p, i, end, parent=None):
        gain = self.gains.get(p.names[i], self.gains.get(parent))
        if gain is None:
            return
        if len(p.book[i]["ctrl"]) - p.docs[i]["lead"] < 12:
            raise ValueError("Incomplete follow-through")
        start = end - self.lead
        p.u[start : start + 12] += action(p.hand, p.limit / p.kp, gain)


class Sample(Exception):
    pass


class Capture(Response):
    def observe(self, p, j, state):
        super().observe(p, j, state)
        if j == self.stop - self.lead:
            section = slice(j, self.stop + 12)
            ref = np.column_stack([p.nom[j : self.stop + 13], p.speed[j : self.stop + 13]])
            raise Sample(
                self.name,
                np.r_[p.d.qpos, p.d.qvel],
                p.d.qacc_warmstart.copy(),
                ref,
                p.K[section].copy(),
                p.u[section].copy(),
            )


def capture(job):
    name, seed = job
    p = _players[name.rsplit("_", 1)[-1]]
    rng = np.random.default_rng(seed + 178)
    try:
        trial(
            p,
            name,
            seed,
            rng.uniform(0.55, 1.65),
            starting_noise=rng.uniform(0.003, 0.018),
            adapter=_sensor,
            watch=5,
            reach=0.33,
            extent=0.32,
            angle=5.0,
        )
    except Sample as branch:
        key, x, warm, ref, k, u = branch.args
        if key == name and x[2] > 0.61 and np.linalg.norm(x[:3] - ref[0, :3]) < 0.23:
            return x, warm, ref, k, u
    return None


def evaluate(sim, states, coeff, margin, lead):
    delta = action(sim.mot_hand, sim.span, coeff)
    delta = np.pad(delta, ((0, 0), (0, lead), (0, 0)))
    n, batch = delta.shape[1], len(delta)
    total, distances = [], []
    for x, warm, ref, k, u in states:
        # Approximate the mean impact impulse for the training branch only.
        recoil = np.zeros((n, 35))
        if lead:
            from .g1_rally import reaction

            d = mujoco.MjData(sim.m)
            d.qpos[:] = ref[lead, :36]
            d.qvel[:] = ref[lead, 36:]
            mujoco.mj_fwdPosition(sim.m, d)
            impulse = 0.005 * np.subtract(sim.spec["incoming"], sim.spec["outgoing"])
            recoil[lead] = reaction(sim.m, d, sim.site, impulse, d.site_xpos[sim.site])[1]
        y, _, _ = sim.shoot(
            x,
            warm,
            ref,
            delta + u,
            np.full(n, 20),
            k,
            np.zeros_like(u),
            np.zeros(batch),
            cap=0.60,
            recoil=recoil,
        )
        # Inspect the sweep every 2.5 ms between 20 and 110 ms. The
        # independent audit subsequently tests the actual 0.5 ms substeps.
        i = np.arange(8, 45) + 4 * lead
        b = (i % 4)[None, :, None] / 4.0
        q = (1.0 - b) * y[:, i // 4, :36] + b * y[:, i // 4 + 1, :36]
        q[:, :, 3:7] /= np.linalg.norm(q[:, :, 3:7], axis=-1, keepdims=True)
        gap = sim.clearance(q)
        distances.append(gap)
        short = np.maximum(margin - gap, 0.0) / 0.006
        index = slice(sim.start, sim.start + 4)
        lo, hi = sim.m.jnt_range[1:][index].T
        v = y[:, :, 42:][:, :, index]
        pos = y[:, :, 7:36][:, :, index]
        excess = np.maximum(0.0, np.maximum(lo + 0.02 - pos, pos - (hi - 0.02)))
        effort = (coeff**2).sum(1)
        arm_err = y[:, -1, 7:36][:, index] - ref[-1, 7:36][index]
        wrist = np.linalg.norm(arm_err, axis=1)
        vel = np.linalg.norm(y[:, -1, 42:][:, index] - ref[-1, 42:][index], axis=1)
        impact = y[:, lead]
        own = slice(22, 29) if sim.mot_hand == "left" else slice(29, 36)
        diff = impact[:, own] - impact[0, own]
        root = impact[:, 3:7] - impact[0, 3:7]
        cost = ((diff / 0.032) ** 2).sum(1) + ((root / 0.012) ** 2).sum(1)
        total.append(
            cost
            + short**2
            + 6.0 * effort
            + (excess.max((1, 2)) / 0.015) ** 2
            + (np.maximum(0.0, np.abs(v) - 24.0).max((1, 2)) / 4.0) ** 2
            + (wrist / 0.35) ** 2
            + (vel / 8.0) ** 2
        )
    losses = np.stack(total)
    return losses.mean(0) + 0.40 * losses.max(0), np.stack(distances)


def train(name, states, sim, args, rng):
    mean = np.zeros(8)
    std = np.full(8, 0.18)
    library = []
    history = []
    for j in range(args.generations):
        candidates = rng.normal(mean, std, (args.batch, 8)).clip(-0.46, 0.46)
        candidates[0] = 0.0
        candidates[1] = mean
        idx = rng.choice(len(states), min(args.samples, len(states)), replace=False)
        loss, gap = evaluate(sim, [states[t] for t in idx], candidates, args.margin, args.lead)
        keep = loss.argsort()[: max(3, args.batch // 5)]
        mean = 0.2 * mean + 0.8 * candidates[keep].mean(0)
        std = np.maximum(0.012, 0.30 * std + 0.70 * candidates[keep].std(0))
        library.extend([mean.copy(), candidates[keep[0]].copy()])
        history.append(dict(step=j, initial=float(loss[0]), best=float(loss[keep[0]]), mean=mean.tolist()))
        print(
            name,
            j,
            round(loss[0], 3),
            round(loss[keep[0]], 3),
            np.round(gap[:, [0, keep[0]]].min(0), 4),
            flush=True,
        )
    bank = np.vstack([np.zeros(8), library])
    score, gap = evaluate(sim, states, bank, args.margin, args.lead)
    best = score.argmin()
    return bank[best], dict(
        history=history,
        n=len(states),
        scores=score.tolist(),
        choice=int(best),
        before=gap[:, 0].tolist(),
        after=gap[:, best].tolist(),
    )


def main(a):
    global _players, _sensor
    if not 1 <= a.generations <= 100 or not 6 <= a.batch <= 256 or not 0.0 < a.margin <= 0.05:
        raise ValueError("Invalid optimizer settings")
    torch.set_num_threads(1)
    a.out.mkdir(exist_ok=False, parents=True)
    (a.out / "config.json").write_text(json.dumps(vars(a), default=str, indent=2))
    net, docs = Cycle.load(a.model)
    _players = {hand: Motor(net, docs, hand) for hand in ("left", "right")}
    _sensor = Capture(a.law)
    if not 0 <= a.lead <= 6:
        raise ValueError("Timing must fall in the last six control ticks")
    _sensor.lead = a.lead
    _sensor.live = True
    for path in a.reflex or []:
        _sensor.load_reflex(path)
    for path in a.wrist or []:
        _sensor.load_wrist(path, a.wrist_strength)
    if a.field:
        _sensor.load_field(a.field, a.field_scale)
    rng = np.random.default_rng(a.seed)
    records = {}
    gains = {}
    from .g1_fit import native, pointer

    lib = native("g1_cycle_guard")
    for j, name in enumerate(a.keys):
        jobs = [(name, a.seed + 10000 * j + i) for i in range(a.trials)]
        with ProcessPoolExecutor(a.workers, mp_context=multiprocessing.get_context("fork")) as pool:
            states = [s for s in pool.map(capture, jobs) if s is not None]
        if not states:
            raise ValueError("No valid approaches for " + name)
        np.savez_compressed(
            a.out / (name + "_states.npz"),
            **{
                k: np.stack(batch)
                for k, batch in zip(("x", "warm", "ref", "K", "u"), zip(*states, strict=True), strict=True)
            },
        )
        p = _players[docs[name]["hand"]]
        sim = Model(p.m, p.mot, a.workers)
        pairs = np.ascontiguousarray(_pairs(p.m, p.hand), dtype=np.float64)
        sim.mot_hand = p.hand
        sim.spec = docs[name]
        sim.start = 22 if p.hand == "left" else 15

        def clearance(q, pairs=pairs, p=p):
            q = np.ascontiguousarray(q, dtype=np.float64)
            if q.ndim != 3 or q.shape[-1] != 36 or not len(pairs):
                raise ValueError("Invalid sweep geometry")
            gap = np.empty(len(q))
            code = lib.guard_gap(
                pointer(p.m),
                len(q),
                q.shape[1],
                len(pairs),
                a.workers,
                pointer(pairs),
                pointer(q),
                pointer(gap),
            )
            if code or not np.isfinite(gap).all():
                raise ValueError("Invalid gap")
            return gap

        sim.clearance = clearance
        gain, metric = train(name, states, sim, a, rng)
        gains[name] = gain
        records[name] = metric
        np.savez(a.out / "guard.npz", lead=a.lead, **gains)
        (a.out / "metrics.json").write_text(json.dumps(records, allow_nan=False, indent=2))
        print(
            name,
            "chosen",
            gain.round(3),
            np.round([min(metric[key]) for key in ("before", "after")], 4),
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--law", type=Path, required=True)
    p.add_argument("--reflex", type=Path, action="append")
    p.add_argument("--wrist", type=Path, action="append")
    p.add_argument("--wrist-strength", type=float, default=0.9)
    p.add_argument("--field", type=Path)
    p.add_argument("--field-scale", type=float, default=0.8)
    p.add_argument("--keys", nargs="+", default=["get71_left", "get71_right", "ret62_left", "ret61_right"])
    p.add_argument("--lead", type=int, default=4)
    p.add_argument("--seed", type=int, default=248909)
    p.add_argument("--trials", type=int, default=24)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--samples", type=int, default=6)
    p.add_argument("--generations", type=int, default=12)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--margin", type=float, default=0.018)
    main(p.parse_args())
