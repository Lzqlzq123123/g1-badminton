"""Run opt-in ground modes through the native physical singles episode."""
from argparse import ArgumentParser
from contextlib import contextmanager, nullcontext
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch

OUT = Path(__file__).resolve().parent
PRIOR = OUT.parent / "live_shuttle_followthrough_dev"
sys.path.insert(0, str(PRIOR))
import evaluate as archived
from candidate import LiveReturnPlanner
from stance_pair import initial_stance
from supermimic.badminton import native_duel

MODES = ("pursuit", "baseline", "integrated", "lateral", "lane", "lane_follow")


@contextmanager
def active_controls(mode, replay=False):
    if mode not in MODES:
        raise ValueError(mode)
    court = native_duel.DuelCourt
    saved = native_duel.DuelPlanner, court.match_class, court.drive, native_duel.write_video
    saved_mode = LiveReturnPlanner.mode
    try:
        court.match_class = archived.ObservedMatch
        archived.prior_install("pursuit")
        if mode != "pursuit":
            archived.install("recover_cache")
            if mode in ("lane", "lane_follow"):
                archived.reach_install("lane")
            archived.follow_install("follow" if mode in ("integrated", "lateral", "lane_follow") else "control")
            planner = native_duel.DuelPlanner

            class PointPlanner(planner):
                def __init__(self, *args, **kwargs):
                    super().__init__(*args, **kwargs)
                    # Service faults may end the point before any planner turn.
                    self.inertia_events = []

            native_duel.DuelPlanner = PointPlanner
        if mode == "lateral":
            from lateral import install_lateral
            install_lateral()
        if replay:
            native_duel.write_video = archived.save_frames
        yield
    finally:
        native_duel.DuelPlanner, court.match_class, court.drive, native_duel.write_video = saved
        LiveReturnPlanner.mode = saved_mode


def run(seed, mode, tag=None, replay=False, opening=None):
    assert not torch.cuda.is_available()
    directory = OUT / (tag or mode)
    directory.mkdir(exist_ok=True)
    server = seed % 2
    scoreboard = [0, 0]
    scoreboard[server] = seed // 2 % 2
    with np.load(archived.RESULTS / "native_duel/state.npz") as f:
        actors = f["actors"]
    with np.load(archived.RESULTS / "native_duel_reception/reception.npz") as f:
        reception = archived.Reception(f["actors"], seed, keep_service_return=False)
    turning = archived.CourtTurnPolicy.load(archived.RESULTS / "native_turn_pursuit/staged.json")
    turning.from_third = False
    frames = directory / f"{seed}.frames.npz" if replay else None
    if opening is None:
        if 929420 <= seed <= 929427:
            opening = initial_stance(seed)
        elif 930200 <= seed <= 930211:
            from service import varied_service
            opening = varied_service(seed)
        else:
            opening = nullcontext()
    start = perf_counter()
    with opening, active_controls(mode, replay):
        result = native_duel.episode(
            (seed, "trained", actors, 10, 1, frames), server_and_score=(server, scoreboard),
            turning=turning, reception=reception, air_option=True,
            leg_trace_path=directory / f"{seed}.npz",
        )
    result.update(mode=mode, server=server, score_before=scoreboard, wall_s=perf_counter()-start,
                  cuda_visible=torch.cuda.is_available())
    (directory / f"{seed}.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    print(seed, mode, result["hits"], result["returns"], result["outcome"]["reason"],
          result["seconds"], round(result["wall_s"], 3), flush=True)
    return result


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=MODES, required=True)
    parser.add_argument("--seed", nargs="+", type=int, required=True)
    parser.add_argument("--tag")
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    for seed in args.seed:
        run(seed, args.mode, args.tag, args.replay)


if __name__ == "__main__":
    main()
