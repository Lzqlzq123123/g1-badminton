"""Run or resume the registered natural game with air/ground ownership."""
from contextlib import nullcontext
from hashlib import sha256
from pathlib import Path
import sys
from time import perf_counter

import torch

OUT=Path(__file__).resolve().parent
PRE=OUT.parent/"live_shuttle_game_dev"
sys.path.insert(0,str(PRE))
import play_game as score_game
import combined
from supermimic.badminton.duel_scoring import native_outcome

SEED=936200
START_SERVER=1
# Smaller, role-relative positions are fixed before any rally in either condition.
STANCE=(-.105,+.086,+.118,-.082)
MODE="air"


def play(seed,board,server,directory,policy,profile):
    actors,receivers=policy
    arch=score_game.archived
    reception=arch.Reception(receivers,seed,keep_service_return=False)
    turning=arch.CourtTurnPolicy.load(arch.RESULTS/"native_turn_pursuit/staged.json")
    turning.from_third=False
    with score_game.physical_stance() if profile=="registered" else nullcontext():
        start=perf_counter()
        result=score_game.native_duel.episode(
            (seed,"trained",actors,score_game.LIVE_SECONDS,score_game.WORKERS,directory/"point.frames.npz"),
            server_and_score=(server,list(board)),turning=turning,reception=reception,
            air_option=True,leg_trace_path=directory/"point.npz",
        )
    result.update(mode="lane_air_ground",opening_profile=profile,wall_s=perf_counter()-start,
                  cuda_visible=torch.cuda.is_available())
    return result


def audit(score,row,index):
    assert row["seed"]==SEED+index-1
    assert row["score_before"]==score.points and row["server"]==score.server
    assert row["winner"]==row["outcome"]["winner"] and row["outcome"]==native_outcome(row)
    opening=row["initial_serve"]
    assert opening["server"]==score_game.NAMES[score.server] and opening["server_score"]==score.points[score.server]
    assert row["opening_mode"]=="physical_racket_service" and not row["cuda_visible"] and row["feed_target"] is None
    for handoff in row.get("air_ground_handoffs",[]):
        if "ground_ready_s" in handoff:
            assert handoff["motor_released_s"]<=handoff["ground_ready_s"]
            assert handoff["stable_support_s"]>=.12 and min(handoff["ground_ready_load_n"])>=1.
    for k in ("main_recovery",):
        if k in row:
            assert row[k]["physics_end_s"]==row[k]["point_end_s"]
    win=row["outcome"]["winner"]
    after=score.points.copy()
    if win is not None:
        after[win]+=1
        score.point(win)
    assert row["score_after"]==after and row["completed_games"]==score.game_scores
    return win


def configure(mode):
    global MODE
    MODE=mode
    baseline_config=score_game.config
    score_game.SEED,score_game.START_SERVER,score_game.STANCE=SEED,START_SERVER,STANCE
    score_game.audit_rally=audit

    def config():
        result=baseline_config()
        result["configuration"]="lane_air_ground" if MODE=="air" else "lane_follow_ground_control"
        for mod in (sys.modules[__name__],combined,combined.adapter,combined.generalize,combined.continuation,
                    combined.native_air_option):
            source=Path(mod.__file__).resolve()
            result["sha256"][str(source)]=sha256(source.read_bytes()).hexdigest()
        return result

    score_game.config=config
    if mode=="air":
        score_game.play=play


def main():
    args=sys.argv[1:]
    mode="ground" if "--ground-control" in args else "air"
    if "--ground-control" in args:
        args.remove("--ground-control")
    if "--output" not in args:
        args.extend(["--output",str(OUT/f"game_936200_{mode}")])
    sys.argv[1:]=args
    configure(mode)
    if mode=="air":
        with combined.controls(score_game.active_controls):
            score_game.main()
    else:
        score_game.main()


if __name__=="__main__":
    main()
