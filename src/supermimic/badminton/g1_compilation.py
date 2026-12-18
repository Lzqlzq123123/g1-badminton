"""Render separately audited imitation attempts at real speed, with chapters."""
import argparse
import csv
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np


def chapter_map(scenes,fps,freeze):
    if (not scenes or fps<1 or freeze<0. or len({v['name'] for v in scenes})!=len(scenes)):
        raise ValueError('Expected distinct attempts, positive FPS and a nonnegative gap')
    frames=0
    chapters=[]
    for i,doc in enumerate(scenes):
        hits=np.asarray([x['time'] for x in doc['hits']])
        duration=doc['duration']
        if not (len(hits) and np.all(np.diff(hits)>0.) and 0.<=hits[0]<=hits[-1]<=duration):
            raise ValueError('Contacts outside the audited clock')
        cut=frames+int(np.ceil(duration*fps))
        end=cut+round(fps*freeze)
        chapters.append(dict(name=doc['name'],number=i+1,start=frames,cut=cut,end=end,
                             duration=duration,hits=(hits+frames/fps).tolist()))
        frames=end
    return chapters


def metadata(chapters,fps):
    items=[';FFMETADATA1','title=G1 羽毛球 · 分段引导模仿']
    for slot in chapters:
        items.extend(['[CHAPTER]',f'TIMEBASE=1/{fps}',f"START={slot['start']}",
                      f"END={slot['end']}",f"title=第 {slot['number']:02d} 段 · {len(slot['hits'])} 拍"])
    return '\n'.join(items)+'\n'


def camera_mode(lens):
    from .court_view import calibrated_view
    # The paired crop tracks both bodies and uses a shorter near plane.
    calibrated_view(lens,close=True)
    return 'pair' if lens[2,3]/np.linalg.norm(lens[2,:3])<11.04 else 'court'


def inputs(root,table,cameras):
    from .g1_guided_eval import shared_pair
    scenes=[]
    with table.open(encoding='utf-8-sig',newline='') as f:
        rows=list(csv.DictReader(f))
    for row in rows:
        src=root/row['trial']
        audit=src.with_name(src.name+'_audit')
        doc=json.loads((src/'metrics.json').read_text())
        proof=json.loads((audit/'metrics.json').read_text())
        if (doc['mode']!='actuated_guided' or not proof['same_grid'] or
                proof['max_motor_q_error']!=0 or proof['max_ball_error']!=0 or
                proof['contacts']!=doc['contacts'] or int(row['hits'])!=doc['contacts'] or
                proof['net_crossings']!=int(row['cross']) or
                row['fault']!=proof['fault'] or float(row['seconds'])!=proof['duration']):
            raise ValueError(f'Attempt is inconsistent with the report at {src}')
        lens=root/cameras[row['trial']]
        if not lens.is_file():
            raise FileNotFoundError(lens)
        with np.load(lens) as data:
            mode=camera_mode(data['camera'])
        scenes.append(dict(doc,name=src.name,camera=lens,source=src,telemetry=audit,view=mode))
    models=shared_pair(scenes)
    return scenes,models


def film(args):
    from scipy.io import wavfile
    from .court_film import Render,encoder,scene,soundtrack,timeline
    out=args.out
    if out.exists() or out.with_suffix('.json').exists():
        raise FileExistsError(out)
    scenes,models=inputs(args.root,args.table,json.loads(args.cameras.read_text()))
    fps=args.fps
    if 48000%fps or args.width%32:
        raise ValueError('Video and audio clocks must align with an even 16:9 picture')
    grid=chapter_map(scenes,fps,args.freeze)
    w,h=args.width,args.width*9//16
    tracks=[]
    for row,item in zip(scenes,grid,strict=True):
        seconds=(item['end']-item['start'])/fps
        tracks.append(soundtrack(row,[(0.,row['duration'],1.,0.)],seconds))
        item.update(hands=row['handedness'],net=row['net_crossings'],fault=row['fault'],view=row['view'])
    with TemporaryDirectory(dir=out.parent) as tmp:
        dst=Path(tmp)/'games.mp4'
        audio=Path(tmp)/'mix.wav'
        cues=Path(tmp)/'chapters.ffmeta'
        cues.write_text(metadata(grid,fps),encoding='utf8')
        wavfile.write(audio,48000,np.concatenate(tracks,axis=0))
        del tracks
        cmd=encoder(w,h,fps,audio,dst)
        at=cmd.index('-c:v')
        cmd[at:at]=['-f','ffmetadata','-i',str(cues),'-map','0:v','-map','1:a',
                    '-map_metadata','2','-map_chapters','2']
        cmd[cmd.index('-threads')+1]='4'
        with subprocess.Popen(cmd,stdin=subprocess.PIPE) as proc:
            previous=None
            for row,item in zip(scenes,grid,strict=True):
                if row['handedness']!=previous:
                    engine=Render(w,h,row['handedness'],args.aa)
                    previous=row['handedness']
                cfg=argparse.Namespace(source=row['source'],telemetry=row['telemetry'],
                    labels=None,mode='guided',camera=row['camera'],view=row['view'],width=w,aa=args.aa)
                draw,_,end=scene(cfg,engine)
                if end!=row['duration']:
                    raise ValueError('Duration differs from source')
                label=f"引导模仿  /  {item['number']:02d} · {len(grid):02d} 段"
                for t in timeline(end,fps):
                    proc.stdin.write(draw(t,cfg.view,caption=label).tobytes())
                frozen=draw(end,cfg.view,caption=f"{len(item['hits'])} 拍  /  {item['net']} 次过网",
                            decided=True).tobytes()
                for _ in range(item['end']-item['cut']):
                    proc.stdin.write(frozen)
                print('encoded',item['name'],item['end'],flush=True)
            proc.stdin.close()
            if proc.wait():
                raise RuntimeError('Video encoding failed')
        dst.replace(out)
    out.with_suffix('.json').write_text(json.dumps(dict(fps=fps,grid=grid,models=models),
                                                  indent=2,allow_nan=False,ensure_ascii=False))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('root','table','cameras','out'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--width',type=int,default=1920)
    p.add_argument('--fps',type=int,default=60)
    p.add_argument('--aa',type=int,default=4)
    p.add_argument('--freeze',type=float,default=.65)
    film(p.parse_args())
