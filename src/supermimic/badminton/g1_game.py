"""An uninterrupted game of singles points with service changing on a win.

Each point starts from a fresh motor stance. A timeout or an interrupted
simulation ends the experiment without a winner, never a free point.
"""
from __future__ import annotations

from argparse import Namespace
import json

from .g1_service import advance


def play(args,cancel,*,runner=None,coach=None):
    if not args.service or args.cooperate or not args.actors:
        raise ValueError('Need competitive actors and motor service skills')
    if runner is None:
        from .g1_exchange import run
        runner=run
    if coach is None:
        from .g1_match import opponents
        coach=opponents(args)
    out=args.out
    out.mkdir(parents=True,exist_ok=False)
    (out/'settings.json').write_text(json.dumps(vars(args),default=str,indent=2))
    rows=[]
    server=1-args.first
    scores=(0,0)
    winner=None
    reason='interrupted'
    while not (cancel and cancel.requested):
        n=len(rows)
        opts=Namespace(**vars(args))
        opts.service_score=scores[server]
        opts.first=1-server
        opts.seed=args.seed*10000+n
        opts.out=out/f'p{n:03d}'
        result=runner(opts,cancel,coach)
        point=result['point']
        who=point['winner'] if not result['interrupted'] else None
        finished=False
        before=scores
        if who is not None:
            scores,finished=advance(scores,who)
        row=dict(n=n,seed=opts.seed,server=server,before=before,after=scores,
                 hits=result['contacts'],cross=result['net_crossings'],
                 duration=result['duration'],valid_serve=result['service']['valid'],
                 **{**point,'winner':who})
        rows.append(row)
        with (out/'points.jsonl').open('a') as f:
            print(json.dumps(row,allow_nan=False),file=f)
        print('point',n,'server',server,'shots',row['hits'],'score',scores,flush=True)
        if who is None:
            reason='interrupted' if result['interrupted'] else point['fault']
            break
        if finished:
            winner=who
            reason='won'
            break
        server=who
    summary=dict(reason=reason,attempted=len(rows),scores=list(scores),winner=winner,
                 hits=sum(r['hits'] for r in rows),cross=sum(r['cross'] for r in rows),
                 valid_serves=sum(bool(r['valid_serve']) for r in rows),
                 falls=sum(r['fault']=='fall' for r in rows),
                 post_falls=sum(any(r['post_falls']) for r in rows),
                 duration=sum(r['duration'] for r in rows))
    (out/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False))
    print('result',summary,flush=True)
    return summary


if __name__=='__main__':
    from .g1_exchange import parser
    from .motor_ppo import SaveOnStop
    with SaveOnStop() as stop:
        result=play(parser().parse_args(),stop)
        if stop.requested:
            raise SystemExit(128+stop.reason)
        if result['winner'] is None:
            raise SystemExit(2)
