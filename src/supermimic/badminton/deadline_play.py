"""Matched native full-court trials from physical service, never from a feed."""
import argparse
import json
import multiprocessing
import sys
from concurrent.futures import ProcessPoolExecutor,as_completed
from contextlib import contextmanager
from pathlib import Path
from time import perf_counter
import numpy as np


def opening(seed):
    rng=np.random.default_rng(np.random.SeedSequence([seed,825573]))
    server=seed%2
    board=[4+(seed//2)%2,4+(seed//2)%2]
    return (server,board,tuple(rng.uniform(-.16,.16,4)),
            tuple(rng.uniform([-.16,-.15,-.075],[.16,.15,.075])))


def activation(eta,distance,up,mode):
    if mode=="rush":
        low,span,lead=.48,.46,.32
    elif mode=="full":
        low,span,lead=.15,.33,.13
    else:
        raise ValueError(mode)
    def ramp(x):
        return min(1.,max(0.,x))
    return ramp((eta-lead)/.23)*ramp((distance-low)/span)*ramp((up-.92)/.055)


def components(root):
    folder=str(Path(root).resolve()/"live_shuttle_game_air_dev")
    if folder not in sys.path:
        sys.path.insert(0,folder)
    import play_air_game
    return play_air_game.score_game,play_air_game.combined


@contextmanager
def service(ground,offsets,launch):
    """Only vary pre-settle stance and the serving motor's intended velocity."""
    from . import game
    base=game.ServiceStroke
    old=ground.STANCE
    class Service(base):
        def arm_preparation(self,data,side,flight,point,incoming,hint):
            self.desired_velocity=self.desired_velocity+np.array(launch)*[1-2*side,1-2*side,1]
            return super().arm_preparation(data,side,flight,point,incoming,hint)
    try:
        ground.STANCE=offsets
        game.ServiceStroke=Service
        with ground.physical_stance():
            yield
    finally:
        ground.STANCE=old
        game.ServiceStroke=base


def point(args,seed,board=None,server=None):
    import torch
    from . import native_duel
    if torch.cuda.is_available():
        raise RuntimeError('Native evaluation uses CPU. Start with CUDA_VISIBLE_DEVICES=""')
    ground,combined=components(args.archive)
    original,score,offsets,launch=opening(seed)
    if board is None:
        board=score
    if server is None:
        server=original
    folder=args.out/str(seed)
    folder.mkdir(parents=True,exist_ok=True)
    result=folder/'point.json'
    if result.exists():
        raise FileExistsError(result)
    actors,receivers=ground.players()
    arch=ground.archived
    reception=arch.Reception(receivers,seed,keep_service_return=False)
    turning=arch.CourtTurnPolicy.load(arch.RESULTS/"native_turn_pursuit/staged.json")
    turning.from_third=False
    controls=combined.controls(ground.active_controls) if args.air else ground.ground_controls()
    begin=perf_counter()
    extra={}
    with service(ground,offsets,launch),controls:
        record=native_duel.episode((seed,"trained",actors,args.seconds,args.workers,folder/"point.frames.npz"),
            server_and_score=(server,list(board)),turning=turning,reception=reception,
            air_option=args.air,leg_trace_path=folder/"point.npz",**extra)
    record.update(seed=seed,server=server,score_before=list(board),original_serve_id=str(seed),
        mode=args.mode,air_enabled=args.air,wall_s=perf_counter()-begin,
        service_offset_m=offsets,service_aim_delta_mps=launch,cuda_visible=False)
    assert record['opening_mode']=='physical_racket_service' and record['feed_target'] is None
    ground.atomic_file(result,record)
    return {k:record[k] for k in ('seed','hits','returns','seconds','outcome','wall_s')}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--archive',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--mode',choices=['stock'],default='stock')
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--n',type=int,default=8)
    p.add_argument('--pool',type=int,default=8)
    p.add_argument('--workers',type=int,default=1)
    p.add_argument('--seconds',type=float,default=30.)
    p.add_argument('--air',action='store_true')
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    (args.out/'config.json').write_text(json.dumps(vars(args),default=str,indent=2))
    seeds=range(args.seed,args.seed+args.n)
    with ProcessPoolExecutor(max_workers=args.pool,mp_context=multiprocessing.get_context("spawn")) as pool:
        jobs=[pool.submit(point,args,seed) for seed in seeds]
        for job in as_completed(jobs):
            print(json.dumps(job.result()),flush=True)

if __name__=='__main__':
    main()
