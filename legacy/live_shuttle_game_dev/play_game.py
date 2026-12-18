"""Play and resume one native singles game with the validated ground stack."""
from argparse import ArgumentParser
from contextlib import contextmanager, nullcontext
from dataclasses import asdict
import fcntl
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch

OUT = Path(__file__).resolve().parent
PREVIOUS = OUT.parent / "live_shuttle_integrated_ground_dev"
sys.path.insert(0, str(PREVIOUS))
from integrated import active_controls, archived, native_duel
from stance_pair import ServicePhysics
from supermimic.badminton import game
from supermimic.badminton.curved_net import select_net

SEED = 934000
WORKERS = 4
LIVE_SECONDS = 35
START_SERVER = 0
NAMES = ("near", "far")
STANCE = (-.07, -.055, +.08, +.06)


def encode(data):
    return json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + "\n"


def atomic_file(path, data):
    pending = path.with_name("." + path.name + ".tmp")
    with pending.open("w") as f:
        f.write(encode(data))
        f.flush()
        os.fsync(f.fileno())
    pending.replace(path)
    flush_directory(path.parent)


def flush_directory(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


@contextmanager
def physical_stance():
    native_launch = native_duel.launch_racket_serve
    game_launch = game.launch_racket_serve

    def launch(court, server, score, workers=1):
        prior_mujoco = game.mujoco
        state = ServicePhysics(server, score, STANCE)
        game.mujoco = state
        try:
            result = native_launch(court, server, score, workers=workers)
        finally:
            game.mujoco = prior_mujoco
        assert state.forwards == 2
        result.event["game_stance"] = state.record
        result.event["game_stance"]["offsets_m"] = STANCE
        return result

    native_duel.launch_racket_serve = game.launch_racket_serve = launch
    try:
        yield
    finally:
        native_duel.launch_racket_serve, game.launch_racket_serve = native_launch, game_launch


def preflight():
    """Qualify both parity courts and both physical servers before game one."""
    reports = {}
    for profile in ("registered", "native"):
        with physical_stance() if profile == "registered" else nullcontext():
            with select_net("bwf"):
                court = native_duel.DuelCourt(jump_mode="policy", jump_motor="fast", jump_iterations=3,
                                             jump_workers=WORKERS, fast_approach=True)
                try:
                    rows = [game.unattended_service_point(court, server, score)
                            for server in (0,1) for score in (0,1)]
                finally:
                    court.close()
        reports[profile] = rows
        if all(r["reason"] == "unreturned_serve" and r["feet_inside_diagonal_boxes"]
               and r["hit"]["all_feet_supported_to_contact"] and not r["net_touch"] for r in rows):
            return profile, reports
    return None, reports


@contextmanager
def ground_controls():
    with active_controls("lane_follow", replay=True):
        original = native_duel.DuelPlanner

        class GroundPlanner(original):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self.reach_events = []

            def play_jump_turn(self, env, side, previous, rng):
                return False

        native_duel.DuelPlanner = GroundPlanner
        yield


def players():
    with np.load(archived.RESULTS / "native_duel/state.npz") as f:
        actors = f["actors"]
    with np.load(archived.RESULTS / "native_duel_reception/reception.npz") as f:
        reception_actors = f["actors"]
    return actors, reception_actors


def play(seed, board, server, directory, policy, profile):
    actors, reception_actors = policy
    reception = archived.Reception(reception_actors, seed, keep_service_return=False)
    turning = archived.CourtTurnPolicy.load(archived.RESULTS / "native_turn_pursuit/staged.json")
    turning.from_third = False
    with physical_stance() if profile == "registered" else nullcontext():
        with ground_controls():
            start = perf_counter()
            record = native_duel.episode(
                (seed, "trained", actors, LIVE_SECONDS, WORKERS, directory/"point.frames.npz"),
                server_and_score=(server, list(board)), turning=turning, reception=reception,
                leg_trace_path=directory/"point.npz",
            )
    record.update(seed=seed, mode="lane_follow_ground", opening_profile=profile, wall_s=perf_counter()-start,
                  cuda_visible=torch.cuda.is_available())
    return record


def audit_rally(score, row, point_index, seed_start=SEED):
    assert row["seed"] == seed_start + point_index - 1
    assert row["score_before"] == score.points
    assert row["server"] == score.server
    initial = row["initial_serve"]
    assert initial["server"] == NAMES[score.server] and initial["server_score"] == score.points[score.server]
    # The ground mode can have natural gait clearance, but no planned jumps.
    assert not row.get("jump_attempts") and row["feed_target"] is None
    assert row["opening_mode"] == "physical_racket_service" and not row["cuda_visible"]
    award = score.points.copy()
    winner = row["outcome"]["winner"]
    if winner is not None:
        award[winner] += 1
        score.point(winner)
    assert row["score_after"] == award
    assert row["completed_games"] == score.game_scores
    return winner


def load_score(directory):
    score = game.SinglesScore(server=START_SERVER)
    committed = sorted(directory.glob("point_[0-9][0-9][0-9]"))
    last = None
    for i, path in enumerate(committed, 1):
        if path.name != f"point_{i:03d}" or score.game_scores or (last and last["winner"] is None):
            raise RuntimeError("Unexpected gap or point after a terminal game/undecided point")
        for name in ("point.npz", "point.live.npz", "point.frames.npz"):
            if not (path/name).is_file():
                raise RuntimeError(f"Missing committed file {path/name}")
        last = json.loads((path/"point.json").read_text())
        audit_rally(score, last, i)
    return score, len(committed), last


def config():
    source = Path(__file__).resolve()
    deps = [source, PREVIOUS/"integrated.py", OUT.parent/"live_shuttle_followthrough_dev"/"followthrough.py",
            OUT.parent/"live_shuttle_reach_dev"/"reach.py", OUT.parent/"live_shuttle_recovery_dev"/"recovery.py",
            Path(native_duel.__file__), Path(game.__file__),
            archived.RESULTS/"native_duel"/"state.npz",
            archived.RESULTS/"native_duel_reception"/"reception.npz",
            archived.RESULTS/"native_turn_pursuit"/"staged.json"]
    return dict(global_seed=SEED, first_server=START_SERVER, maximum_points=59,
                point_seconds=LIVE_SECONDS, rollout_workers=WORKERS, target_games=1,
                configuration="lane_follow_ground", proposed_stance=STANCE,
                sha256={str(path): sha256(path.read_bytes()).hexdigest() for path in deps})


def persist_status(output, score, n, last):
    raw = asdict(score)
    raw.update(points_committed=n, score_on_court=last["score_after"] if last else [0, 0],
               game_finished=bool(score.game_scores), last_terminal=last["outcome"]["reason"] if last else None)
    atomic_file(output/"status.json", raw)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT/"game_934000_ground")
    parser.add_argument("--max-new-points", type=int, help="Pause between committed points after this count")
    args = parser.parse_args()
    if args.max_new_points is not None and args.max_new_points < 1:
        parser.error("--max-new-points must be positive")
    if torch.cuda.is_available():
        raise RuntimeError("Run this CPU game with CUDA_VISIBLE_DEVICES=''")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    with (output/".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        protocol_path = output/"configuration.json"
        wanted = config()
        if protocol_path.exists():
            protocol = json.loads(protocol_path.read_text())
            if encode(protocol["protocol"]) != encode(wanted):
                raise RuntimeError("Resume requires the committed run configuration and source hashes")
        else:
            kind, checks = preflight()
            protocol = dict(protocol=wanted, opening_profile=kind, preflight=checks)
            atomic_file(protocol_path, protocol)
            print("Physical serve preflight", kind, flush=True)
        if protocol["opening_profile"] is None:
            raise RuntimeError("No preregistered service formation passed physical preflight")
        score, n, last = load_score(output)
        persist_status(output, score, n, last)
        policies = players()
        while not score.game_scores and not (last and last["winner"] is None):
            if args.max_new_points == 0:
                return
            if n >= 59:
                raise RuntimeError("Native game failed to complete at the 59-point bound")
            idx = n + 1
            print(f"Starting point {idx} {score.points} server={NAMES[score.server]}", flush=True)
            with TemporaryDirectory(dir=output, prefix=f".working_{idx:03d}_") as temp:
                stage = Path(temp)/"commit"
                stage.mkdir()
                board, server = score.points.copy(), score.server
                row = play(SEED+n, board, server, stage, policies, protocol["opening_profile"])
                winner = row["outcome"]["winner"]
                awarded = board.copy()
                if winner is not None:
                    awarded[winner] += 1
                check_score = game.SinglesScore(**asdict(score))
                if winner is not None:
                    check_score.point(winner)
                row.update(point_index=idx, score_before=board, score_after=awarded,
                           server=server, completed_games=check_score.game_scores)
                audit_rally(score, row, idx)
                atomic_file(stage/"point.json", row)
                for f in stage.iterdir():
                    with f.open("rb") as file:
                        os.fsync(file.fileno())
                stage.replace(output/f"point_{idx:03d}")
                flush_directory(output)
            n, last = idx, row
            persist_status(output, score, n, last)
            print(f"Point {idx} {awarded} {NAMES[winner] if winner is not None else 'unscored'} "
                  f"{row['outcome']['reason']} hits={row['hits']} crosses={row['returns']} "
                  f"sim={row['seconds']:.4f}s wall={row['wall_s']:.2f}s", flush=True)
            if args.max_new_points is not None:
                args.max_new_points -= 1
        if score.game_scores:
            print("First native game complete", score.game_scores[-1], flush=True)
        else:
            raise RuntimeError("Unscored native terminal retained. No point awarded and game is paused.")


if __name__ == "__main__":
    main()
