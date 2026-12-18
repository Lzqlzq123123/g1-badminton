"""Evaluate registered CPU-only modes through the normal native episode."""
import argparse
import json
from contextlib import contextmanager
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch

OUT = Path(__file__).resolve().parent
sys.path[:0] = [str(OUT.parent / "live_shuttle_return_control_dev"),
               str(OUT.parent / "live_shuttle_interception_probe"),
               str(OUT.parent / "live_shuttle_recovery_dev"),
               str(OUT.parent / "live_shuttle_reach_dev")]
from candidate import install as prior_install
from probe import ObservedMatch, RESULTS, save_frames
from supermimic.badminton import native_duel
from supermimic.badminton.court_turn import CourtTurnPolicy
from supermimic.badminton.native_duel_receive import Reception
from recovery import install
from reach import install as reach_install
from followthrough import install as follow_install


@contextmanager
def selected(mode, replay):
    c = native_duel.DuelCourt
    saved = native_duel.DuelPlanner, c.match_class, c.drive, native_duel.write_video
    try:
        c.match_class = ObservedMatch
        prior_install("pursuit")
        if mode != "pursuit":
            install("recover_cache" if mode in ("reach", "block", "lane", "ready", "shape", "withdraw", "control", "follow", "inertia") else mode)
        if mode in ("reach", "block", "lane", "ready", "shape", "withdraw"):
            reach_install(mode)
        if mode in ("control", "follow", "inertia"):
            reach_install("lane")
            follow_install(mode)
        if replay:
            native_duel.write_video = save_frames
        yield
    finally:
        native_duel.DuelPlanner, c.match_class, c.drive, native_duel.write_video = saved


def run(seed, target, mode, replay):
    server = seed % 2
    scoreboard = [0, 0]
    scoreboard[server] = seed // 2 % 2
    with np.load(RESULTS / "native_duel/state.npz") as f:
        actors = f["actors"]
    with np.load(RESULTS / "native_duel_reception/reception.npz") as f:
        reception = Reception(f["actors"], seed, keep_service_return=False)
    turning = CourtTurnPolicy.load(RESULTS / "native_turn_pursuit/staged.json")
    turning.from_third = False
    start = perf_counter()
    frames = target / f"{seed}.frames.npz" if replay else None
    with selected(mode, replay):
        result = native_duel.episode(
            (seed, "trained", actors, 10, 1, frames),
            server_and_score=(server, scoreboard), turning=turning, reception=reception,
            air_option=True, leg_trace_path=target / f"{seed}.npz",
        )
    result.update(mode=mode, server=server, score_before=scoreboard, wall_s=perf_counter() - start,
                  cuda_visible=torch.cuda.is_available())
    (target / f"{seed}.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    print(seed, mode, result["hits"], result["returns"], result["seconds"],
          result["outcome"]["reason"], round(result["wall_s"], 3), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("pursuit", "budget", "handoff", "recover", "cache", "recover_cache", "reach", "block", "lane", "ready", "shape", "withdraw", "control", "follow", "inertia"), required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--seed", nargs="+", required=True, type=int)
    ap.add_argument("--replay", action="store_true")
    args = ap.parse_args()
    assert not torch.cuda.is_available()
    path = OUT / args.tag
    path.mkdir(exist_ok=True)
    for seed in args.seed:
        run(seed, path, args.mode, args.replay)


if __name__ == "__main__":
    main()
