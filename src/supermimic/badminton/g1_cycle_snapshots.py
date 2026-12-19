"""Collect real post-swing initial conditions for landing PPO, training only.

Every record is a single state observed in a complete native trial. The
episode result is used to resample difficult starts, never for inference.
The suffix must use the unmodified motion student's feedback and commands.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from .g1_cycle import Cycle
from .g1_cycle_candidates import settings
from .g1_cycle_native import Motor, apply_material, trial
from .g1_cycle_rl import Reactive
from .g1_cycle_route import configure
from .g1_cycle_sensor import Sensor

KEYS = ("ret62_left", "ret61_right")


def local_snapshot(data, translation):
    """Express one measured state in the motion's local XY frame.

    Remove only the known initial stance/approach translation. The measured
    tracking error, posture, velocities and applied motor history are intact.
    """
    shifts = np.asarray(translation, float)
    if shifts.shape != (2,) or not np.isfinite(shifts).all():
        raise ValueError("Invalid approach translation")
    out = dict(data)
    for name in ("q", "offset", "forecast", "goal", "finish"):
        out[name] = data[name].copy()
        out[name][:2] -= shifts
    out["translation"] = shifts.copy()
    return out


class Capture(Reactive):
    snapshot = None
    any_motion = False

    @torch.no_grad()
    def observe(self, p, j, state):
        if self.any_motion and self.field is not None and self.name + "_size" in self.field.weights:
            # The continuously deformed reference and feedback of a field
            # controller are not reproduced by the fixed suffix trainer.
            return super().observe(p, j, state)
        if (
            self.snapshot is None
            and (self.any_motion or self.name in KEYS)
            and j % self.repeat == 0
            and j >= self.end + self.lag
        ):
            source = p.book[p.names.index(self.name)]
            age = j - self.begin
            n = len(source["ctrl"]) - age
            window = slice(j, j + n)
            delta = p.nom[j, :2] - source["q"][age, :2]
            same = [
                np.allclose(p.u[window], source["ctrl"][age:], atol=1.0e-7),
                np.allclose(p.K[window], source["K"][age:]),
                np.allclose(p.speed[window], source["v"][age:-1]),
                np.allclose(p.nom[window, 2:], source["q"][age:-1, 2:]),
                np.allclose(p.nom[window, :2] - delta, source["q"][age:-1, :2]),
                self.swing is None or not self.swing.active(j),
            ]
            if n < 1 or not all(same):
                raise ValueError(f"Unsupported dynamic reference for {self.name}: {same}")
            self.snapshot = dict(
                name=self.name,
                q=p.d.qpos.copy(),
                v=p.d.qvel.copy(),
                previous=p.d.ctrl[p.mot.a].copy(),
                last=self.last.copy(),
                offset=delta,
                age=age,
                lag=j - self.end,
                forecast=self.inbound.copy(),
                goal=self.goal.copy(),
                finish=self.finish.copy(),
                desired=self.desired.copy(),
            )
        super().observe(p, j, state)


def actuator(seed, amplitude):
    """Reproduce only the latent actuator parameters for the training plant."""
    drives = np.random.default_rng(seed + 729193)
    drives.uniform(-0.4, 1.6)
    drives.uniform(-1.0, 1.0, 29 + 3 + 29)
    bias = drives.uniform(-1.0, 1.0, 29) * 0.0016 * amplitude
    lag = drives.uniform(0.0, 0.042) * amplitude
    return bias, lag


def sample(item):
    side, seed, level, zone = item
    p = players[side]
    key = KEYS[side] if zone is None else "get71_" + p.hand
    adapter.snapshot = None
    outcome = trial(p, key, seed, level, zone=zone, adapter=adapter, **scenario)
    snap = adapter.snapshot
    if snap is None:
        return None
    if zone is not None:
        snap = local_snapshot(snap, p.translation)
        snap["zone"] = zone
        snap["step"] = outcome.get("step") or ""
    bias, lag = actuator(seed, outcome["motor_amplitude"])
    if abs(lag - outcome["response_lag"]) > 1.0e-12:
        raise RuntimeError("Actuator model changed")
    return dict(
        **snap,
        bias=bias,
        response=lag,
        seed=seed,
        level=level,
        fell=outcome["fall"],
        stable=outcome["stable"],
        contact=outcome["contact"],
    )


def collect(args):
    global players, adapter, scenario
    if not 9 <= args.lag <= 50 or not 2 <= args.trials < 10000 or args.workers < 1 or args.seed < 0:
        raise ValueError("Invalid snapshot settings")
    if args.out.exists():
        raise FileExistsError(args.out)
    torch.set_num_threads(1)
    if args.bundle:
        from .g1_cycle_bundle import check, resolve_assets

        manifest = check(args.bundle)
        cfg = resolve_assets(args.bundle, manifest, manifest["cases"][args.case]["config"])
    else:
        cfg = json.loads(args.preset.read_text())["config"]
    opt = settings(cfg)
    if (
        not opt.motor_noise
        or getattr(opt, "landing_policy", None)
        or bool(args.zones) != bool(getattr(opt, "relative_starts", False))
    ):
        raise ValueError("Supply a randomized fixed retreat preset, or --zones for free movement")
    net, docs = Cycle.load(opt.model)
    players = [Motor(net, docs, h, lazy=True) for h in ("left", "right")]
    if getattr(opt, "contact_bank", None):
        raise ValueError("Collect post-impact states with a single motion profile")
    apply_material(players, opt)
    configure(players, opt)
    adapter = Capture(opt.policy, opt.law, opt.strength)
    adapter.load_options(opt)
    adapter.lag = args.lag
    adapter.any_motion = bool(args.zones)
    scenario = dict(
        sensor=Sensor.options(opt),
        motor_noise=opt.motor_noise,
        initial_speed=opt.initial_speed,
        joint_noise=opt.joint_noise,
        watch=opt.watch,
        drag_jitter=opt.drag_jitter,
        extent=opt.extent,
        angle=opt.yaw,
        reach=opt.reach,
        starting_noise=opt.start_noise,
        test_goals=json.loads(Path(opt.test_goals).read_text()) if opt.test_goals else None,
    )
    rng = np.random.default_rng(args.seed + 7326)
    jobs = [
        (
            side,
            args.seed + 10000 * side + j,
            float(rng.uniform(0.77, 1.89)),
            args.zones[j % len(args.zones)] if args.zones else None,
        )
        for j in range(args.trials)
        for side in range(2)
    ]
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "config.json").write_text(json.dumps(dict(args=vars(args), base=cfg), indent=2, default=str))
    with ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context("fork")) as pool:
        tasks = pool.map(sample, jobs)
        for part, i in enumerate(range(0, len(jobs), args.chunk)):
            n = min(args.chunk, len(jobs) - i)
            rows = [a for _ in range(n) if (a := next(tasks)) is not None]
            if not rows:
                continue
            arrays = {k: np.stack([r[k] for r in rows]) for k in rows[0]}
            with (args.out / f"start_{part:04d}.npz").open("xb") as stream:
                np.savez_compressed(stream, **arrays)
            print(i + n, len(rows), arrays["fell"].sum(), arrays["stable"].sum(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--bundle", type=Path)
    src.add_argument("--preset", type=Path)
    parser.add_argument("--case", default="watch6")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--trials", type=int, default=2048)
    parser.add_argument("--lag", type=int, default=9)
    parser.add_argument(
        "--zones",
        nargs="+",
        choices=["front", "middle", "deep", "loft"],
        help="Collect the actions actually selected on independent court feeds",
    )
    parser.add_argument("--chunk", type=int, default=128)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=50332755)
    collect(parser.parse_args())
