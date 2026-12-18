"""Individual G1 movements from identified Fine-Badminton training fixtures.

Only the motor tracker for the identified player receives these positions.
The opponent does not supply data to either robot. Do not convert a training
window into a paired match or count it in the tactical decision inventory.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import zipfile

import numpy as np


# Approximate doubles corners verified at the 640 x 360 measurement scale.
# The frame-specific projection is solved again using the visible court paint.
VIEWS={
    1:([[223,144],[434,145],[496,335],[152,333]],'yellow'),
    2:([[219,144],[430,145],[493,335],[149,334]],'blue+black+yellow'),
    3:([[198,148],[440,148],[504,337],[138,337]],'yellow'),
    4:([[191,146],[448,145],[531,323],[107,325]],'white'),
    8:([[205,161],[422,159],[486,343],[159,346]],'yellow+green'),
    9:([[203,199],[436,199],[500,337],[139,337]],'neutral'),
}


def individual_sections(rows,fixture):
    """One player's observations per rally, without team or side substitutions."""
    from .fine_intent import FIXTURES,LEE,LIN
    from .video_motion import segments
    if fixture not in VIEWS:
        raise ValueError('No training view registered')
    if fixture==4:
        from .fine_intent import check_wuhan
        check_wuhan(rows)
    _,roster,_,spans,partition,*_=FIXTURES[fixture]
    if partition!='train' or len(set(roster)&{LIN,LEE})!=1:
        raise ValueError('Not an individual training fixture')
    who,=set(roster)&{LIN,LEE}
    result=[]
    for n,group in enumerate(segments(rows)):
        far=next((f for a,b,f in spans if a<=group[0]['row']<=group[-1]['row']<b),None)
        if far is None:
            continue
        near=next(k for k in roster if k!=far)
        side='far' if who==far else 'near'
        label='Upper Half' if side=='far' else 'Lower Half'
        events=[e for e in group if e['location']==label]
        if not events:
            continue
        jumps=[e for e in events if e['label']=='Jump Smash']
        center=(jumps or events)[len(jumps or events)//2]
        start=group[0]['start']
        end=group[-1]['end']+10
        if n>=1000 or start>=end:
            raise ValueError('Invalid sequence')
        result.append(dict(index=100000+fixture*1000+n,fixture=fixture,parent=n,
            row=center['row'],events=events,original_frame=start,frames=end-start,
            jump=bool(jumps),impact=center['start'],fps=25.,near=near,far=far,side=side,
            single_hand='right' if who==LEE else 'left',split='train',use='motion_only'))
    return result


def visible_range(ok,center,jump):
    """Choose a contiguous camera section. Never bridge a cut around takeoff."""
    cut=np.flatnonzero(ok)
    runs=np.split(cut,np.flatnonzero(np.diff(cut)>5)+1)
    runs=[g for g in runs if len(g)>42 and len(g)>=.79*(g[-1]-g[0]+1)]
    if jump:
        runs=[g for g in runs if g[0]<center-25 and g[-1]>center+10]
    if not runs:
        return None
    best=max(runs,key=len)
    return slice(int(best[0]),int(best[-1])+1)


def aerial_sections(rows):
    from .fine_intent import FIXTURES,LEE
    _,roster,_,spans,partition,*_=FIXTURES[1]
    if partition!='train' or LEE not in roster:
        raise ValueError('Use a verified training roster only')
    last=-1
    result=[]
    for i,e in enumerate(rows):
        if e['label']!='Jump Smash':
            continue
        far=next((name for a,b,name in spans if a<=i<b),None)
        if far is None:
            continue
        near=next(x for x in roster if x!=far)
        side='far' if far==LEE else 'near'
        label='Upper Half' if side=='far' else 'Lower Half'
        if e['location']!=label:
            continue
        k=int(e['start'])
        lo,hi=k-53,k+35
        if lo<=last:
            raise ValueError('Overlapping jump samples')
        last=hi-1
        events=[dict(row=j,start=int(v['start']),end=int(v['end']),
                     label=v['label'],location=label) for j,v in enumerate(rows)
                 if lo<=int(v['start'])<hi and v['location']==label]
        result.append(dict(index=10000+i,fixture=1,row=i,events=events,original_frame=lo,
                    frames=hi-lo,impact=k,fps=25.,near=near,far=far,side=side,
                    single_hand='right',split='train',use='motion_only'))
    return result


def capture(data,out):
    import cv2
    import torch
    from ultralytics import YOLO
    from .footwork_data import CORNERS,calibrate,check_lines,line_evidence
    from .video_extract import gray
    from .video_motion import projection
    from .video_rallies import players
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    weights=data/'source/yolo11s-pose.pt'
    detector=YOLO(str(weights))
    csvfile=data/'source/fine_badminton/match01.csv'
    with csvfile.open(encoding='utf-8-sig') as f:
        rows=list(csv.DictReader(f))
    original=data/'fine_badminton_v1/Fine-Badminton.zip'
    with zipfile.ZipFile(original) as z, tempfile.NamedTemporaryFile(suffix='.mp4') as video:
        member,=[m for m in z.namelist() if m.startswith('videos/2011 OSIM') and
                  'Chong' in m and 'Gade' in m and m.endswith('.mp4')]
        annotation,=[m for m in z.namelist() if m.startswith('annotations/2011 OSIM') and
                  'Chong' in m and 'Gade' in m and m.endswith('.csv')]
        if z.read(annotation)!=csvfile.read_bytes():
            raise ValueError('Local CSV differs from the verified video archive')
        with z.open(member) as f:
            shutil.copyfileobj(f,video,1<<20)
        video.flush()
        video.seek(0)
        info=dict(member=member,video_sha256=hashlib.file_digest(video,'sha256').hexdigest(),
                  weights_sha256=hashlib.sha256(weights.read_bytes()).hexdigest(),
                  annotations_sha256=hashlib.sha256(csvfile.read_bytes()).hexdigest())
        (out/'sources.json').write_text(json.dumps(info,indent=2))
        cap=cv2.VideoCapture(video.name)
        if (cap.get(3),cap.get(4),cap.get(5),cap.get(7))!=(1280,720,25,62401):
            raise ValueError('Different time base or camera from reviewed M01')
        # Measured M01 court paint in the fixed 640 by 360 broadcast view.
        CORNERS['m01']=[[223,144],[434,145],[496,335],[152,333]]
        for meta in aerial_sections(rows):
            cap.set(1,meta['original_frame'])
            images=[cap.read()[1] for _ in range(meta['frames'])]
            if any(a is None for a in images):
                raise IOError('Incomplete video window')
            candidates=[]
            for im in images[::8]:
                g=gray(im)
                try:
                    corners,mat,probe=calibrate(g,'m01')
                    p=projection(np.linalg.inv(mat))
                except (ValueError,IndexError,np.linalg.LinAlgError):
                    continue
                if check_lines(g,probe)[0]:
                    e=line_evidence(g,probe)
                    score=np.mean((abs(e.argmax(2)-3)<=1)&(e.max(2)>12))
                    candidates.append((score,p,corners,probe))
            if not candidates:
                print(meta['row'],'ignored camera cut')
                continue
            score,p,corners,probe=max(candidates,key=lambda x:x[0])
            active=np.array([check_lines(gray(im),probe)[0] for im in images])
            i=int(meta['side']=='far')
            kit=[None,None]
            kit[i]='yellow'
            points=players(detector,images,p,meta['near'],kit)[:,i]
            stem=out/f"point_{meta['index']:03d}"
            np.savez_compressed(stem.with_suffix('.npz'),kp=points,camera=p,
                        wide=active,frame=meta['original_frame']+np.arange(len(points)),fps=25.)
            seen=active&(points[:,11:13,2].mean(1)>.4)
            meta.update(corners=corners.tolist(),paint_score=float(score),
                        seen=int(seen.sum()),response_sha256=hashlib.sha256(stem.with_suffix('.npz').read_bytes()).hexdigest())
            stem.with_suffix('.json').write_text(json.dumps(meta,indent=2))
            print(meta['row'],meta['side'],int(active.sum()),int(seen.sum()),flush=True)
        cap.release()


def clip_clock(ticks,rate,start,count):
    """Index in display order. Variable-fps matches use ordinal annotations."""
    ts=np.sort(np.asarray(ticks,dtype=np.int64))
    if rate<=0. or count<1 or start<0 or start+count>len(ts) or ts.ndim!=1:
        raise ValueError('Invalid frame range')
    period=np.diff(ts)*50./rate
    if not np.all(np.isclose(period,1.)|np.isclose(period,2.)):
        raise ValueError('Missing frame or unverified presentation interval')
    return ts[start:start+count]


class Ordinal:
    """Read exact display frames of match 09 despite its 316 half intervals."""
    def __init__(self,path):
        import av
        self.file=av.open(str(path))
        self.stream=s=self.file.streams.video[0]
        if (s.width,s.height,s.base_rate)!=(1280,720,25):
            raise ValueError('Unverified camera format')
        s.thread_count=2
        self.rate=float(1/s.time_base)
        ts=[p.pts for p in self.file.demux(s) if p.pts is not None]
        self.ts=clip_clock(ts,self.rate,0,len(ts))

    def window(self,start,count):
        target=self.ts[start:start+count]
        if len(target)!=count or start<0:
            raise ValueError('Missing annotated frames')
        self.file.seek(int(target[0]),stream=self.stream)
        frames=[]
        for frame in self.file.decode(self.stream):
            if frame.pts<target[0]:
                continue
            if frame.pts!=target[len(frames)]:
                raise ValueError('Seek failed to recover exact presentation timestamps')
            frames.append(frame.to_ndarray(format='bgr24'))
            if len(frames)==count:
                return frames,target/self.rate
        raise ValueError('Video ended during an annotated motion')

    def release(self):
        self.file.close()


def normalize_clock(kp,wide,pts,meta):
    """Map display-frame annotations to a regular 25 Hz kinematic reference."""
    t=np.asarray(pts,float)-pts[0]
    if (len(t)!=len(kp) or len(t)!=len(wide) or len(t)<2 or
            not np.isfinite(t).all() or (np.diff(t)<=0).any()):
        raise ValueError('Misaligned pose samples')
    frame0=int(meta['original_frame'])
    u=np.arange(int(np.floor(t[-1]*25.+1.e-6))+1)/25.
    hi=np.searchsorted(t,u).clip(1,len(t)-1)
    lo=hi-1
    f=((u-t[lo])/(t[hi]-t[lo])).clip(0.,1.)
    # Avoid interpolating a confidence value across an occlusion.
    lo=np.where(f>=1.-1.e-7,hi,lo)
    hi=np.where(f<=1.e-7,lo,hi)
    w=f[:,None,None]
    out=(kp[lo]+w*(kp[hi]-kp[lo])).astype(kp.dtype)
    out[:,:,2]=np.minimum(kp[lo,:,2],kp[hi,:,2])
    def tick(old):
        offset=int(old)-frame0
        if offset<0 or offset>=len(t):
            raise ValueError('Annotation lies outside its video interval')
        return frame0+min(len(u)-1,int(np.floor(25.*t[offset]+.5000001)))
    rows=[dict(e,start=tick(e['start']),end=tick(e['end'])) for e in meta['events']]
    result=dict(meta,frames=len(u),events=rows,impact=tick(meta['impact']),
                source_frames=len(t),source_events=meta['events'],source_impact=meta['impact'],
                source_seconds=float(t[-1]))
    return out,wide[lo]&wide[hi],result


def regular_clock(fixture,fps,start,count):
    """CFR display timestamps for the reviewed 29.97 Hz annotation grid."""
    expected=30000./1001 if fixture==4 else 25.
    if not np.isclose(fps,expected,atol=1.e-6,rtol=0.):
        raise ValueError('Unreviewed time base')
    if fixture==4:
        return np.arange(start,start+count,dtype=float)/expected
    return None


def series(data,out,cache,fixtures,subset='all',ids=None):
    """Decode verified members and retain only the intended athlete's skeleton."""
    import cv2
    import torch
    from ultralytics import YOLO
    from .footwork_data import calibrate,check_lines,line_evidence
    from .video_extract import gray
    from .video_motion import projection
    from .video_rallies import players
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    if len(set(fixtures))!=len(fixtures) or not set(fixtures)<=VIEWS.keys():
        raise ValueError('Need distinct training fixtures with verified cameras')
    cache.mkdir(exist_ok=True,parents=True)
    weights=data/'source/yolo11s-pose.pt'
    model=YOLO(str(weights))
    stamp=hashlib.sha256(weights.read_bytes()).hexdigest()
    with zipfile.ZipFile(data/'fine_badminton_v1/Fine-Badminton.zip') as z:
        for i in fixtures:
            csvfile=data/f'source/fine_badminton/match{i:02}.csv'
            labels=csvfile.read_bytes()
            key,=[k for k in z.namelist() if k.startswith('annotations/') and
                  k.endswith('_dataframe.csv') and z.read(k)==labels]
            member='videos/'+Path(key).name.removesuffix('_dataframe.csv')+'.mp4'
            file=cache/f'm{i:02}.mp4'
            digest=hashlib.sha256()
            with z.open(member) as inp:
                if not file.exists():
                    with tempfile.NamedTemporaryFile(dir=cache,delete=False) as tmp:
                        shutil.copyfileobj(inp,tmp,1<<20)
                    Path(tmp.name).replace(file)
                    with file.open('rb') as f:
                        digest=hashlib.file_digest(f,'sha256')
                else:
                    for part in iter(lambda:inp.read(1<<20),b''):
                        digest.update(part)
                    with file.open('rb') as f:
                        if hashlib.file_digest(f,'sha256').digest()!=digest.digest():
                            raise ValueError('Cached video differs from labelled archive')
            info=dict(member=member,video_sha256=digest.hexdigest(),weights_sha256=stamp,
                      annotations_sha256=hashlib.sha256(labels).hexdigest())
            (out/f'sources_{i:02}.json').write_text(json.dumps(info,indent=2))
            with csvfile.open(encoding='utf-8-sig') as f:
                sections=individual_sections(list(csv.DictReader(f)),i)
            corners,kit=VIEWS[i]
            ordinal=i==9
            cap=Ordinal(file) if ordinal else cv2.VideoCapture(str(file))
            if not ordinal and (cap.get(3),cap.get(4))!=(1280,720):
                raise ValueError('Unreviewed camera scale')
            if i==4 and info['video_sha256']!='d3b2f63cc237ebb3f22944e12f95f8776e5a2a1031a1568f4a784e583c3e6d69':
                raise ValueError('Use the full reviewed Wuhan recording')
            for meta in sorted(sections,key=lambda s:not s['jump']):
                if ((subset=='jump' and not meta['jump']) or (subset=='court' and meta['jump'])
                        or (ids is not None and meta['index'] not in ids)):
                    continue
                if meta['frames']<43:
                    continue
                start=meta['original_frame']
                if ordinal:
                    # Some points start midrally, including one on the impact
                    # itself. Retain the visible run-up in the same camera.
                    if meta['jump']:
                        extra=min(start,max(0,36-(meta['impact']-start)))
                        start-=extra
                        meta.update(original_frame=start,frames=meta['frames']+extra)
                    images,pts=cap.window(start,meta['frames'])
                else:
                    pts=regular_clock(i,cap.get(5),start,meta['frames'])
                    cap.set(cv2.CAP_PROP_POS_FRAMES,start)
                    images=[cap.read()[1] for _ in range(meta['frames'])]
                if any(im is None for im in images):
                    print(meta['index'],'incomplete video',flush=True)
                    continue
                # Reject close-ups, side cameras and all windows without a
                # repeatable projection of the inner court lines.
                candidates=[]
                for im in images[::10]:
                    g=gray(im)
                    try:
                        c,mat,probe=calibrate(g,str(i),corners)
                        p=projection(np.linalg.inv(mat))
                    except (ValueError,IndexError,np.linalg.LinAlgError):
                        continue
                    if check_lines(g,probe)[0]:
                        e=line_evidence(g,probe)
                        score=np.mean((abs(e.argmax(2)-3)<=1)&(e.max(2)>12))
                        candidates.append((score,p,c,probe))
                if not candidates:
                    print(meta['index'],'camera change',flush=True)
                    continue
                score,p,c,probe=max(candidates,key=lambda x:x[0])
                active=np.array([check_lines(gray(im),probe)[0] for im in images])
                seen=np.flatnonzero(active)
                if len(seen)<43:
                    print(meta['index'],'short view',flush=True)
                    continue
                side=int(meta['side']=='far')
                colors=[None,None]
                colors[side]=kit
                kp=np.zeros((len(images),17,3),np.float32)
                kp[seen]=players(model,[images[k] for k in seen],p,meta['near'],colors)[:,side]
                stem=out/f"point_{meta['index']:03d}"
                if pts is not None:
                    kp,active,meta=normalize_clock(kp,active,pts,meta)
                np.savez_compressed(stem.with_suffix('.npz'),kp=kp,camera=p,wide=active,
                                    frame=np.arange(len(kp))+start,fps=25.,
                                    **({'source_pts':pts} if pts is not None else {}))
                good=active&(kp[:,11:13,2].mean(1)>.40)
                keep=visible_range(good,meta['impact']-start,meta['jump'])
                meta.update(corners=c.tolist(),paint_score=float(score),seen=int(good.sum()),
                            usable=keep is not None,video_sha256=info['video_sha256'],
                            response_sha256=hashlib.sha256(stem.with_suffix('.npz').read_bytes()).hexdigest())
                stem.with_suffix('.json').write_text(json.dumps(meta,indent=2))
                print(meta['index'],meta['side'],meta['jump'],len(kp),int(good.sum()),
                      'usable' if keep is not None else 'gap',flush=True)
            cap.release()


def player_hand(meta):
    """Use the same verified fixture roster at both motion-training boundaries."""
    from .fine_intent import FIXTURES,LEE,LIN
    fixture=meta['fixture']
    side=meta['side']
    if fixture not in VIEWS or side not in ('near','far'):
        raise ValueError('Invalid individual fixture or side')
    _,roster,_,_,partition,*_=FIXTURES[fixture]
    target=set(roster)&{LIN,LEE}
    if partition!='train' or len(target)!=1 or meta[side] not in target:
        raise ValueError('Player mixup')
    hand='left' if meta[side]==LIN else 'right'
    if meta['single_hand']!=hand:
        raise ValueError('Inconsistent racket hand')
    return hand


def fit_one(source,folder,steps,refine_steps,ids=None):
    from .g1_corpus import reconstructed
    from .mimic_motor import build
    from .video_body import Body,refine,metrics
    from .video_fit import fit,report
    import torch
    torch.set_num_threads(1)
    m,_,w=build()
    rig=Body(m,w,'cuda:0')
    for path in sorted(source.glob('point_*.json')):
        meta=json.loads(path.read_text())
        if ids is not None and meta['index'] not in ids:
            continue
        if meta['fixture'] not in VIEWS or meta['split']!='train' or meta['use']!='motion_only':
            raise ValueError('Incompatible source partition')
        side=meta['side']
        left=player_hand(meta)=='left'
        raw_path=path.with_suffix('.npz')
        if hashlib.sha256(raw_path.read_bytes()).hexdigest()!=meta['response_sha256']:
            raise ValueError('Pose archive changed')
        with np.load(raw_path) as f:
            raw=dict(f)
        ok=raw['wide']&(raw['kp'][:,11:13,2].mean(1)>.40)
        # Keep one contiguous piece around the jump. A lead-in camera cut
        # must not turn into a fabricated standing or airborne interval.
        center=int(meta['impact']-meta['original_frame'])
        jump=meta.get('jump',True)
        sl=visible_range(ok,center,jump)
        if sl is None:
            print(path.stem,'ignored gap at takeoff or landing',flush=True)
            continue
        frames=raw['frame'][sl]
        meta.update(original_frame=int(frames[0]),frames=len(frames),
                    events=[e for e in meta['events'] if frames[0]<=e['start']<=frames[-1]])
        if not meta['events']:
            continue
        init=fit(rig,raw['kp'][sl],raw['camera'],raw['wide'][sl],frames,
                 side=='near',left,meta['events'],steps)
        first=report(init)
        refined=refine(rig,init['x'],left,refine_steps,recover=True)
        stats=metrics(refined)
        print(path.stem,first['median_px'],first['p90_px'],stats,flush=True)
        np.savez_compressed(folder/(path.stem+'_initial.npz'),**init)
        np.savez_compressed(folder/(path.stem+'_body.npz'),**refined)
        if (not np.isfinite(refined['x']).all() or first['median_px']>14. or first['p90_px']>34.
                or stats['peak_mps']>8.5 or stats['floor']<-.018 or stats['slide_p90']>.36
                or stats['min_gap']<-.036 or (jump and stats['both_m']<.125)):
            continue
        motion=reconstructed(refined['x'],meta,side)
        meta.update(body=stats,initial=first)
        np.savez_compressed(folder/(path.stem+'_'+side+'.npz'),**motion)
        (folder/path.name).write_text(json.dumps(meta,allow_nan=False,indent=2))


def combine(sources,out):
    """Assemble a supplementary pool, keeping opponent and test poses out."""
    names=set()
    paths=[]
    report={hand:dict(ids=[],poses=0,labels=0,jumps=0) for hand in ('left','right')}
    for root in sources:
        for path in sorted(root.glob('point_*.json')):
            meta=json.loads(path.read_text())
            key=meta['index']
            fixture=meta['fixture']
            hand=player_hand(meta)
            side=meta['side']
            if (meta['split']!='train' or meta['use']!='motion_only'
                    or not 0<=meta['parent']<1000 or key!=100000+1000*fixture+meta['parent']
                    or path.stem!=f'point_{key:03d}' or key in names or not meta['events']
                    or any(e['location']!=('Lower Half' if side=='near' else 'Upper Half')
                           for e in meta['events'])
                    or any(len(meta[k])!=64 for k in ('video_sha256','response_sha256'))):
                raise ValueError(f'Invalid, held-out or duplicate motion at {path}')
            names.add(key)
            motion=root/(path.stem+'_'+side+'.npz')
            n=meta['frames']*2-1
            with np.load(motion) as data:
                x,impact=data['x'],data['impact']
                if (x.shape!=(n,35) or impact.shape!=(n,) or not np.isfinite(x).all()
                        or not np.isfinite(impact).all() or n<85):
                    raise ValueError(f'Invalid 50 Hz subject at {motion}')
            row=report[hand]
            row['ids'].append(key)
            row['poses']+=n
            row['labels']+=len(meta['events'])
            row['jumps']+=sum(e['label']=='Jump Smash' for e in meta['events'])
            meta.update(source=str(path.resolve()),sha256=hashlib.sha256(motion.read_bytes()).hexdigest())
            paths.append((path,motion,meta))
    if not paths:
        raise ValueError('No accepted individual sequences')
    out.mkdir(exist_ok=False,parents=True)
    for path,file,meta in paths:
        shutil.copyfile(file,out/file.name)
        (out/path.name).write_text(json.dumps(meta,allow_nan=False,indent=2))
    (out/'summary.json').write_text(json.dumps(report,indent=2))
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    mode=p.add_mutually_exclusive_group(required=True)
    mode.add_argument('--capture',type=Path)
    mode.add_argument('--fit',type=Path)
    mode.add_argument('--combine',type=Path,nargs='+')
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--steps',type=int,default=350)
    p.add_argument('--refine',type=int,default=745)
    p.add_argument('--ids',type=int,nargs='+',help='Restrict pose fitting to these individual training rallies')
    p.add_argument('--fixtures',type=int,nargs='+',help='Verified single-player match numbers for capture')
    p.add_argument('--cache',type=Path,help='Local cache of matching archive videos')
    p.add_argument('--subset',choices=['jump','court','all'],default='all')
    args=p.parse_args()
    if args.combine:
        print(json.dumps(combine(args.combine,args.out)))
        return
    args.out.mkdir(parents=True,exist_ok=False)
    if args.capture and args.fixtures:
        series(args.capture,args.out,args.cache or args.out/'cache',
               args.fixtures,args.subset,args.ids)
    elif args.capture:
        capture(args.capture,args.out)
    else:
        fit_one(args.fit,args.out,args.steps,args.refine,args.ids)


if __name__=='__main__':
    main()
