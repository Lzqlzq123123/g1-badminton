"""Create a portable point and stroke index for real, scored motor games."""
from __future__ import annotations

import argparse
import csv
from fractions import Fraction
import json
from pathlib import Path
import subprocess

import numpy as np


def verify(index,frames,fps):
    """Refuse edited or incomplete video clocks."""
    card=index['scorecard']
    rows=card['points']
    if (not rows or not fps==index['fps'] or not 0<fps<=240 or card['attempted']!=len(rows)
            or card['hits']!=sum(r['hits'] for r in rows)
            or card['cross']!=sum(r['cross'] for r in rows)):
        raise ValueError('Score and movie indexes disagree')
    start=0
    before=[0,0]
    for n,(s,r) in enumerate(zip(index['grid'],rows,strict=True)):
        if (r['n']!=n or s['n']!=n or r['before']!=before or s['start']!=start
                or s['decided']-start!=int(np.ceil(fps*r['duration']))
                or s['end']<=s['decided']):
            raise ValueError('Point or freeze frames are not contiguous')
        start=s['end']
        before=r['after']
    if frames!=start or before!=card['scores']:
        raise ValueError('Length or score mismatch')


def indices(rows,grid,fps):
    result=[]
    last=-1.
    for i,r in enumerate(rows,1):
        local=r['time']*fps
        if (not last<local or not 0.<=local<=grid['decided']-grid['start']+.001
                or r['number']!=i):
            raise ValueError('Unordered or misplaced contacts')
        last=local
        frame=min(grid['decided']-1,grid['start']+round(local))
        result.append(dict(r,frame=frame))
    return result


def inspect(movie):
    stream=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams',
        'v:0','-show_entries','stream=nb_frames,r_frame_rate','-of','json',str(movie)]))['streams'][0]
    return int(stream['nb_frames']),float(Fraction(stream['r_frame_rate']))


def bundle(folder,name,source,movie,audit):
    from .g1_review import measured_rows,takeoffs,footwork
    from .g1_scorecard import fingerprint,check_point
    from .g1_scorefilm import point_label
    from .g1_service import supported
    index=json.loads(source.with_suffix('.json').read_text())
    clip=folder/movie
    if clip.parent!=folder or not clip.is_file():
        raise ValueError('Place the movie alongside the review page')
    if not clip.samefile(source) and fingerprint(source)!=fingerprint(clip):
        raise ValueError('Film and source must match')
    verify(index,*inspect(clip))
    card=index['scorecard']
    root=Path(card['game'])
    settings=json.loads((root/'settings.json').read_text())
    journal=[json.loads(line) for line in (root/'points.jsonl').read_text().splitlines()]
    fps=index['fps']
    points=[]
    shots=[]
    server=1-settings['first']
    for r,grid in zip(card['points'],index['grid'],strict=True):
        n=r['n']
        src=root/f'p{n:03d}'
        chk=audit/src.name
        record=json.loads((chk/'check.json').read_text())
        if (record['source']!=r['sha256'] or
                record['source']!=fingerprint(src/'metrics.json',src/'pair.npz') or
                record['audit']!=fingerprint(chk/'metrics.json',chk/'samples.npz')):
            raise ValueError('The source or its independent audit was modified')
        info=json.loads((src/'metrics.json').read_text())
        proof=json.loads((chk/'metrics.json').read_text())
        check=check_point(info,proof,journal[n],n,tuple(r['before']),server,settings['seed'])
        if dict(check,sha256=r['sha256'])!=r:
            raise ValueError('A score row changed after filming')
        server=r['winner']
        rows=measured_rows(info,proof)
        with np.load(chk/'samples.npz') as data:
            rows=footwork(takeoffs(rows,proof,data),data)
        rows=indices(rows,grid,fps)
        if len(rows)!=r['hits'] or sum(x['net_m'] is not None for x in rows)!=r['cross']:
            raise ValueError('Unexpected ball history')
        flagged=any(not supported(s) for s in proof['service'].get('feet',[]))
        points.append(dict(r,**{k:v for k,v in grid.items() if k!='n'},rows=rows,
                           stance_warning=flagged,result=point_label(r,r['finished'])))
        shots.extend(dict(point=n+1,server=r['server'],winner=r['winner'],
                          film_seconds=round(s['frame']/fps,5),**s) for s in rows)
    csvpath=folder/'逐拍数据'/(source.stem+'_game.csv')
    csvpath.parent.mkdir(parents=True,exist_ok=True)
    with csvpath.open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for v in shots for k in v)))
        writer.writeheader()
        writer.writerows(shots)
    return dict(name=name,clip=movie,fps=fps,completed=card['completed'],points=points,
                scores=card['scores'],hits=card['hits'],cross=card['cross'],
                strict=settings.get('steady_service',False),duration=card['duration'],
                csv=str(csvpath.relative_to(folder)))


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--folder',type=Path,required=True)
    ap.add_argument('--film',nargs=4,action='append',required=True,
                    metavar=('NAME','SOURCE','MOVIE','AUDIT'))
    args=ap.parse_args()
    games=[bundle(args.folder,name,Path(path),movie,Path(audit))
           for name,path,movie,audit in args.film]
    template=Path(__file__).with_name('game_review.html').read_text()
    if template.count('/*GAMES*/')!=1:
        raise ValueError('Expected one data slot')
    payload=json.dumps(games,ensure_ascii=False,allow_nan=False,separators=(',',':'))
    dest=args.folder/'G1计分对局.html'
    temp=dest.with_suffix('.tmp')
    temp.write_text(template.replace('/*GAMES*/',payload.replace('<',r'\u003c')))
    temp.replace(dest)
    print(dest,[(g['scores'],g['hits']) for g in games])


if __name__=='__main__':
    main()
