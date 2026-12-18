"""Headless diagnostics around the existing native_duel.episode entry point."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import mujoco
import numpy as np
import torch

from supermimic.badminton import native_duel
from supermimic.badminton.court_turn import CourtTurnPolicy
from supermimic.badminton.fullcourt_jump import JumpMobileMatch
from supermimic.badminton.native_duel_receive import Reception

OUT = Path(__file__).resolve().parent
RESULTS = OUT.parents[1]
SEEDS = range(921240, 921248)


class ObservedMatch(JumpMobileMatch):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.live_rows = []
        self.log_sample()

    def log_sample(self):
        d, court = self.data, self.court
        dofs = [range(w.angular - 3, w.angular) for w in court.walkers]
        self.live_rows.append((
            d.time - self.start, len(self.strokes), len(self.crossings),
            self.judge.receiver.item(), d.qpos[self.bq:self.bq + 7].copy(),
            d.qvel[self.bv:self.bv + 6].copy(), d.xpos[court.pelves].copy(),
            np.stack([d.qvel[r] for r in dofs]),
            np.asarray(court.goals).copy(), np.asarray(court.commands).copy(),
            court.arrival_time - d.time,
            np.stack([d.site_xpos[arm.site].copy() for arm in court.planner.arms]),
            d.ctrl.copy(),
        ))

    def step(self, ctrl):
        n = len(self.strokes)
        c = len(self.crossings)
        super().step(ctrl)
        if self.steps % 10 == 0 or len(self.strokes) != n or len(self.crossings) != c or self.reason:
            self.log_sample()

    def motion_report(self):
        report = super().motion_report()
        names = ("time_s", "contacts", "crossings", "receiver", "shuttle_qpos",
                 "shuttle_qvel", "pelvis_xyz", "pelvis_velocity_xyz", "goal_xy",
                 "command_body_twist", "eta_s", "racket_xyz", "applied_ctrl")
        trace = {k: np.asarray(v) for k, v in zip(names, zip(*self.live_rows), strict=True)}
        np.savez_compressed(self.court.duel_leg_trace_path.with_suffix(".live.npz"), **trace)
        return report


def save_frames(court, frames, destination, profiles, strokes):
    """Retain the original in-simulation frames without invoking GPU rendering."""
    pose, contacts, crossings = zip(*frames)
    np.savez_compressed(destination, qpos=np.stack(pose), contacts=np.asarray(contacts),
                        crossings=np.asarray(crossings), nominal_fps=50,
                        timestep=court.model.opt.timestep)


def run(seed, folder, variant, workers, replay, archive, timed):
    server = seed % 2
    parity = seed // 2 % 2
    scoreboard = [0, 0]
    scoreboard[server] = parity
    if archive:
        saved = json.loads((OUT.parent / "native_air_option/protocol.json").read_text())
        case = next(item for item in saved["development"] if item["seed"] == seed)
        server, scoreboard = case["server"], case["score"]
    with np.load(RESULTS / "native_duel/state.npz") as f:
        actors = f["actors"]
    with np.load(RESULTS / "native_duel_reception/reception.npz") as f:
        reception = Reception(f["actors"], seed, keep_service_return=False)
    turning = CourtTurnPolicy.load(RESULTS / "native_turn_pursuit/staged.json")
    # Diagnose pursuit on the actual service return as well as any later hit.
    turning.from_third = archive
    native_duel.DuelCourt.match_class = ObservedMatch
    if variant == "r3":
        from r3_adapter import enable
        enable()
    if replay:
        native_duel.write_video = save_frames
    start = perf_counter()
    result = native_duel.episode(
        (seed, "trained", actors, 10, workers, folder / f"{seed}.frames.npz" if replay else None),
        server_and_score=(server, scoreboard), turning=turning, reception=reception,
        air_option=True, leg_trace_path=folder / f"{seed}.npz",
    )
    wall = perf_counter() - start
    if timed:
        from timing import EVENTS
        result["timing"] = EVENTS.copy()
        EVENTS.clear()
    result.update(variant=variant, archive_development=archive, server=server, score_before=scoreboard, wall_s=wall,
                  sim_s_per_wall_s=result["seconds"] / wall, cuda_visible=torch.cuda.is_available(),
                  mujoco_version=mujoco.__version__)
    (folder / f"{seed}.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    print(seed, variant, result["seconds"], result["hits"], result["returns"],
          result["outcome"]["reason"], round(wall, 3), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", choices=("native", "r3"), default="native")
    parser.add_argument("--seed", nargs="+", type=int, default=list(SEEDS))
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--replay", action="store_true")
    parser.add_argument("--tag")
    parser.add_argument("--archive", action="store_true")
    parser.add_argument("--timed", action="store_true")
    args = parser.parse_args()
    if args.timed:
        from timing import enable
        enable()
    folder = OUT / (args.tag or args.variant)
    folder.mkdir(exist_ok=True)
    for seed in args.seed:
        run(seed, folder, args.variant, args.workers, args.replay, args.archive, args.timed)


if __name__ == "__main__":
    main()
