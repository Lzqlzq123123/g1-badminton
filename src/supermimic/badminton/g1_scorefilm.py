"""A single video and frame index from a contiguous audited game."""
from __future__ import annotations

from argparse import ArgumentParser, Namespace
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
from scipy.io import wavfile

from .court_film import Render, encoder, scene, soundtrack, timeline
from .g1_scorecard import fingerprint, save, review


def layout(card,fps,freeze):
    count=round(freeze*fps)
    if count<1 or fps<=0 or 48000%fps:
        raise ValueError('Use a positive hold and an integral number of samples per frame')
    start=0
    grid=[]
    scores=[0,0]
    for n,row in enumerate(card['points']):
        if row['n']!=n or row['before']!=scores:
            raise ValueError('A game film must include all its points, in order')
        scores=row['after']
        decision=start+len(timeline(row['duration'],fps))
        end=decision+count
        grid.append(dict(n=n,start=start,decided=decision,end=end))
        start=end
    return grid


def point_label(row,terminal):
    winner=row['winner']
    if winner is None:
        return '本分未决'
    side=('蓝方','红方')[winner]
    if terminal:
        return '本局结束  /  '+side+'获胜'
    f=row['fault']
    fault={'fall':'失衡倒地','net':'触网未过','double_hit':'连击','no_serve':'发球失误',
           'ground':'落在界内' if winner==row['last'] else '回球出界'}.get(
           f,'发球失误' if f.startswith('service_') else '回合结束')
    return fault+'  /  '+side+'得分'


def film(args):
    card=review(args.game,args.audit,partial=args.partial)
    if not card['completed'] and not args.partial:
        raise ValueError('This run did not produce a complete game')
    fps=args.fps
    grid=layout(card,fps,args.freeze)
    width=args.width
    height=width*9//16
    engine=None
    handedness=None
    tracks=[]
    images=[]
    for slot,r in zip(grid,card['points'],strict=True):
        name=f"p{r['n']:03d}"
        src=args.game/name
        if fingerprint(src/'metrics.json',src/'pair.npz')!=r['sha256']:
            raise ValueError('Simulation changed after the audit')
        run=json.loads((src/'metrics.json').read_text())
        if engine is None:
            handedness=run['handedness']
            engine=Render(width,height,handedness,args.aa)
        if handedness!=run['handedness']:
            raise ValueError('Handedness switched during a game')
        opt=Namespace(source=src,labels=None,mode='physical',telemetry=args.audit/name,
                      camera=args.camera,view=args.view,width=width,aa=args.aa)
        tracks.append(soundtrack(run,[(0.,r['duration'],1.,0.)],
                            (slot['end']-slot['start'])/fps))
        images.append(opt)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=args.out.parent) as tmp:
        target=Path(tmp)/'game.mp4'
        wav=Path(tmp)/'contacts.wav'
        wavfile.write(wav,48000,np.concatenate(tracks,axis=0))
        del tracks
        cmd=encoder(width,height,fps,wav,target)
        with subprocess.Popen(cmd,stdin=subprocess.PIPE) as proc:
            for p,r,opt in zip(grid,card['points'],images,strict=True):
                draw,info,end=scene(opt,engine,score=r)
                if end!=r['duration']:
                    raise ValueError('Unexpected trajectory length')
                caption='自主对抗  /  逐分实测' if card['completed'] else '自主对抗  /  阶段记录'
                for t in timeline(end,fps):
                    proc.stdin.write(draw(t,args.view,caption=caption).tobytes())
                final=draw(end,args.view,caption=point_label(r,r['finished']),decided=True)
                freeze=final.tobytes()
                for i in range(p['end']-p['decided']):
                    proc.stdin.write(freeze)
                print('encoded',r['n'],p['end'],r['after'],flush=True)
            proc.stdin.close()
            if proc.wait():
                raise RuntimeError('Movie encoding failed')
        target.replace(args.out)
    save(args.out.with_suffix('.json'),dict(fps=fps,grid=grid,scorecard=card))


def main():
    p=ArgumentParser(description=__doc__)
    for arg in ('game','audit','out'):
        p.add_argument('--'+arg,type=Path,required=True)
    p.add_argument('--camera',type=Path)
    p.add_argument('--width',type=int,default=1920)
    p.add_argument('--fps',type=int,default=60)
    p.add_argument('--aa',type=int,default=4)
    p.add_argument('--view',default='court')
    p.add_argument('--freeze',type=float,default=.9)
    p.add_argument('--partial',action='store_true')
    film(p.parse_args())


if __name__=='__main__':
    main()
