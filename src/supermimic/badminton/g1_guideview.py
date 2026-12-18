"""Build an offline shot and movement comparison for a guided simulation reel."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess

import numpy as np


def trail(t,x,frames,ref,valid):
    from .g1_similarity import sample
    visible=(frames>=t[0])&(frames<=t[-1])
    times=frames[visible]
    sim=sample(t,x[:,:2],times)
    measured=ref[visible,:2]
    mask=valid[visible]
    if not mask.any() or not np.isfinite(sim).all() or not np.isfinite(measured[mask]).all():
        raise ValueError('Need finite positions in both tracks')
    err=np.linalg.norm(sim[mask]-measured[mask],axis=1).mean()
    path=[[round(float(m),5),*p,*q] if ok else [round(float(m),5),*p,None,None]
          for m,p,q,ok in zip(times,sim.round(4).tolist(),measured.round(4).tolist(),mask,strict=True)]
    return path,float(err)


def series(n,index,values):
    """Use only paired samples for both curves, without bridging gaps."""
    if (values.shape!=(len(index),2) or not np.isfinite(values).all() or
            np.any(index<0) or np.any(index>=n) or not (np.diff(index)>0).all()):
        raise ValueError('Invalid comparison samples')
    items=[None]*n
    for i,v in zip(index,values.round(3).tolist(),strict=True):
        items[i]=v
    p95=np.percentile(values,95,axis=0).round(3).tolist() if len(index) else None
    return dict(values=items,p95=p95,n=len(index))


def motion_series(t,robot,reference,projected,kp,wide,image,body):
    from .g1_running import compare,TICKS
    from .g1_similarity import limb_agreement
    use=wide.astype(bool)&image
    seen=use & (kp[:,10:12,2]>=.50).all(1)
    def span(x):
        return np.linalg.norm(x[seen,10,:2]-x[seen,11,:2],axis=1)
    stance=series(len(t),np.flatnonzero(seen),np.column_stack([span(projected),span(kp)]))
    check=limb_agreement(projected,kp,use)['stance']
    if check['n']!=stance['n'] or (check['n'] and not np.allclose(
            [check['robot_p95'],check['observed_p95']],stance['p95'],atol=.00051)):
        raise ValueError('Ankle measurements disagree')
    windows=compare(t,reference,robot,body)
    centers=np.searchsorted(t,windows[:,0])+TICKS//2
    pace=series(len(t),centers,windows[:,[3,2]])
    return dict(stance=stance,pace=pace)


def verify(grid,rows,frames,fps):
    first=0
    if not grid or not 0<fps<=240:
        raise ValueError('Missing chapters or movie clock')
    for i,(span,row) in enumerate(zip(grid,rows,strict=True),1):
        if (i!=span['number'] or span['start']!=first or span['name']!=row['trial'] or
                span['duration']!=row['seconds'] or len(span['hits'])!=row['hits'] or
                span['net']!=row['cross'] or span['cut']!=first+int(np.ceil(row['seconds']*fps))
                or span['end']<span['cut']):
            raise ValueError('Chapter and trace disagree')
        past=-1.
        for j,(abs_s,shot) in enumerate(zip(span['hits'],row['shots'],strict=True),1):
            t=abs_s-first/fps
            if (not 0.<=t<=row['seconds']+1.e-9 or not t>past or j!=shot['number']
                    or not abs(t-shot['time'])<=5.1e-7):
                raise ValueError('Movie and contact clocks disagree')
            shot['frame']=min(span['cut']-1,first+round(t*fps))
            past=t
        row.update(start=first,cut=span['cut'],end=span['end'],number=i)
        first=span['end']
    if frames!=first:
        raise ValueError('Last chapter is incomplete')


def build(args):
    from .g1_compilation import inputs
    from .g1_guided_eval import report
    from .g1_scoreview import inspect
    from .g1_similarity import masks,limb_pixels,sample
    from .mimic_motor import build as model
    from .video_fit import Rig
    m,_,weights=model('right')
    rig=Rig(m,weights)
    root=args.root
    conf=json.loads(args.clips.read_text())
    scenes,models=inputs(root,args.table/'rallies.csv',{k:v[0] for k,v in conf.items()})
    summary=json.loads((args.table/'summary.json').read_text())
    film=json.loads(args.index.read_text())
    grid=film['grid']
    movie=args.folder/args.movie
    if (movie.parent!=args.folder or summary['models']!=models or film['models']!=models
            or not movie.samefile(args.index.with_suffix('.mp4'))):
        raise ValueError('Mismatch between controller set, movie and report')
    frames,fps=inspect(movie)
    cue=json.loads(subprocess.check_output(['ffprobe','-v','error','-show_chapters',
                                           '-of','json',str(movie)]))['chapters']
    if fps!=film['fps']:
        raise ValueError('Wrong frame rate')
    for meta,chapter in zip(cue,grid,strict=True):
        if any(abs(float(meta[k+'_time'])-chapter[k]/fps)>.0011 for k in ('start','end')):
            raise ValueError('Bad chapter table')
    rows=[]
    for desc in scenes:
        name=desc['name']
        src=desc['source']
        row,hits,runs,comparison=report(src,desc)
        row.update(shots=hits,runs=runs,paths=[],curves=[],hands=desc['handedness'])
        video,body=conf[name]
        with np.load(root/video) as obs,np.load(src/'pair.npz') as motion:
            frames_s=(obs['frame']-obs['frame'][0])/float(obs['fps'])
            image,valid=masks(obs)
            t=motion['t']
            use=(frames_s>=t[0])&(frames_s<=t[-1])
            times=frames_s[use]
            for j,side in enumerate(('near','far')):
                with np.load(root/body/(Path(video).stem+'_'+side+'.npz')) as data:
                    x=motion['x'][:,j]
                    path,err=trail(t,x,frames_s,data['x'],valid)
                    px=sample(t,limb_pixels(rig,x,obs['camera']),times)
                    row['curves'].append(motion_series(
                        times,sample(t,x[:,:2],times),data['x'][use,:2],px,obs['kp'][use,j,5:],
                        obs['wide'][use],image[use],valid[use]))
                if abs(err-comparison['robots'][j]['video_fit']['horizontal_m']['mean'])>1.e-7:
                    raise ValueError(f'Wrong motion target for {name} {side}')
                row['paths'].append(path)
        rows.append(row)
    verify(grid,rows,frames,fps)
    totals=summary['totals']
    if any(sum(r[k] for r in rows)!=totals[k] for k in ('hits','cross','reference','air_smashes',
                                                       'bilateral_smashes','rapid_bouts','falls','post_falls')):
        raise ValueError('Invalid totals')
    doc=dict(clip=movie.name,fps=fps,rows=rows,totals=totals)
    payload=json.dumps(doc,ensure_ascii=False,separators=(',',':'),allow_nan=False).replace('<',r'\u003c')
    tpl=Path(__file__).with_name('guide_review.html').read_text(encoding='utf8')
    if tpl.count('__GUIDE_DATA__')!=1:
        raise ValueError('Missing template slot')
    dest=args.folder/'G1模仿对照.html'
    temp=dest.with_suffix('.html.part')
    temp.write_text(tpl.replace('__GUIDE_DATA__',payload),encoding='utf8')
    temp.replace(dest)
    print(dest.name,len(rows),frames,fps,totals['hits'],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for k in ('root','table','clips','index','folder'):
        parser.add_argument('--'+k,type=Path,required=True)
    parser.add_argument('--movie',required=True)
    build(parser.parse_args())
