"""Audit a contiguous game including the drop, the serve and every point.

The unedited score journal is an assertion, not the source of the score.
Only the motor commands and release are inputs to the physics audit.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from .g1_broadcast import annotated
from .g1_service import advance, formation


def check_point(run,report,row,n,before,server,seed):
    from .g1_tactics import adjudicate
    cfg=run['config']
    rule=run['service']
    serve=report['service']
    expected_seed=10000*seed+n
    if (run['mode']!='closed_loop_rally' or run['assisted'] or
        cfg['first']!=1-server or rule['server']!=server or
        rule['score']!=before[server] or cfg['service_score']!=before[server] or
        cfg['seed']!=expected_seed or
        any(rule.get(k)!=serve.get(k) for k in ('valid','fault','feet','landing')) or
        ('stations' in rule and formation(before[server]).tolist()!=rule['stations']) or
        ('opening' in run and run['opening']!=rule['release'])):
        raise ValueError(f'Different configuration or service at point {n}')
    physical=annotated(run,report)
    hits=physical['hits']
    reason=report['fault']
    last=hits[-1]['side'] if hits else server
    fallen=report.get('during_falls')
    final=report['final_position']
    winner=adjudicate(last,reason,final,fallen)
    if not hits and reason!='fall' and (reason!='ground' or winner!=last):
        winner=None
    if not serve['valid'] and reason not in ('end','interrupted','timeout','fall'):
        winner=1-server
        reason='service_'+serve['fault']
    after,finished=(before,False) if winner is None else advance(before,winner)
    post=[v['fell'] for v in report.get('recovery',[])]
    point=dict(opening_receiver=1-server,last=last,winner=winner,fault=reason,
               final_position=final,during_falls=fallen,post_falls=post)
    expected=dict(n=n,seed=expected_seed,server=server,before=list(before),after=list(after),
                  hits=len(hits),cross=report['net_crossings'],duration=report['duration'],
                  valid_serve=serve['valid'],**point)
    if run['point']!=point or expected!=row:
        bad=[k for k,v in expected.items() if k not in row or row[k]!=v]
        raise ValueError(f'Point {n} fails score check {bad}')
    feet=serve.get('feet')
    if hits and (not feet or len(feet)!=2):
        raise ValueError('Missing service stance')
    support=None if not feet else dict(
        without_both_feet=sum(v['without_both_feet'] for v in feet),
        min_margin_m=min(v['min_margin_m'] for v in feet),
        max_foot_shift_m=max(v['max_foot_shift_m'] for v in feet))
    return dict(expected,finished=finished,feet=support,
                shots=dict(Counter(h['category'] for h in hits)),
                max_speed_mps=max((h['outgoing_mps'] for h in report['strokes']),default=0.))


def fingerprint(*paths):
    dig=hashlib.sha256()
    for p in paths:
        dig.update(p.name.encode())
        dig.update(hashlib.sha256(p.read_bytes()).digest())
    return dig.hexdigest()


def save(path,data):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data,indent=2,allow_nan=False))
    tmp.replace(path)


def audited(folder,dest):
    """Permit an incremental audit while simulation continues in another process."""
    from .g1_audit import audit
    key=fingerprint(folder/'metrics.json',folder/'pair.npz')
    stamp=dest/'check.json'
    if stamp.exists():
        if json.loads(stamp.read_text())!=dict(source=key,audit=fingerprint(
                dest/'metrics.json',dest/'samples.npz')):
            raise ValueError(f'Changed inputs or recheck at {folder}')
        report=json.loads((dest/'metrics.json').read_text())
    else:
        report=audit(folder,dest)
        save(stamp,dict(source=key,audit=fingerprint(dest/'metrics.json',dest/'samples.npz')))
    return report,key


def review(game,out,*,partial=False):
    cfg=json.loads((game/'settings.json').read_text())
    summary=game/'summary.json'
    done=summary.exists()
    if not partial and not done:
        raise ValueError('Game in progress')
    lines=(game/'points.jsonl').read_text().splitlines()
    if not lines:
        raise ValueError('Empty journal')
    server=1-cfg['first']
    before=(0,0)
    rows=[]
    out.mkdir(exist_ok=True,parents=True)
    for i,line in enumerate(lines):
        if rows and (rows[-1]['finished'] or rows[-1]['winner'] is None):
            raise ValueError('Journal extends beyond the end of play')
        name=f'p{i:03d}'
        src=game/name
        run=json.loads((src/'metrics.json').read_text())
        point_cfg=run['config']
        for k,v in cfg.items():
            if k not in ('seed','first','service_score','out') and point_cfg[k]!=v:
                raise ValueError(f'Configuration changed at {name} ({k})')
        report,key=audited(src,out/name)
        row=check_point(run,report,json.loads(line),i,before,server,cfg['seed'])
        rows.append(dict(row,sha256=key))
        before=tuple(row['after'])
        server=row['winner']
        print(name,row['hits'],before,row['fault'],flush=True)
    winner=server if rows[-1]['finished'] else None
    total=dict(attempted=len(rows),scores=list(before),winner=winner,
               hits=sum(r['hits'] for r in rows),cross=sum(r['cross'] for r in rows),
               valid_serves=sum(r['valid_serve'] for r in rows),
               falls=sum(r['fault']=='fall' for r in rows),
               post_falls=sum(any(r['post_falls']) for r in rows),
               duration=sum(r['duration'] for r in rows))
    if done:
        original=json.loads(summary.read_text())
        if (any(v!=original[k] for k,v in total.items()) or
                (original['reason']=='won')!=(winner is not None) or
                len(list(game.glob('p[0-9][0-9][0-9]/metrics.json')))!=len(rows)):
            raise ValueError('Inconsistent game summary')
    result=dict(game=str(game.resolve()),completed=done and winner is not None,
                **total,points=rows)
    save(out/'scorecard.json',result)
    print(total,flush=True)
    return result


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--game',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--partial',action='store_true')
    a=ap.parse_args()
    review(a.game,a.out,partial=a.partial)


if __name__=='__main__':
    main()
