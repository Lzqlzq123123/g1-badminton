"""Construct a paired 50 Hz G1 motion corpus from court-camera observations.

Only training points may enter PPO or a motion bank. Keep both players of a
rally on the same side of the split and retain hashes of original detections.
The optional actuator teacher exports sampled poses only, never its commands.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator


# These IDs are local to fixture 7. Validation has already informed development.
# The test IDs were separated before running additional body reconstruction.
VALIDATION=frozenset((30,87))
TEST=frozenset((9,20,36,56,68,80,98))
WORLD_VALIDATION=frozenset((21,33))


def split(meta):
    if meta.get('fixture')==6 and meta['split']!='test':
        raise ValueError('The 2010 final is held out from controller training and selection')
    if meta['split']!='train':
        return meta['split']
    if meta.get('fixture')==5:
        # World final directions have already informed the intent prior.
        # Hold out entire source rallies for motion development only.
        if meta.get('use')!='motion_only':
            raise ValueError('World final samples are motion only')
        return 'validation' if meta.get('parent',meta['index']) in WORLD_VALIDATION else 'train'
    i=meta['index']
    return 'test' if i in TEST else ('validation' if i in VALIDATION else 'train')


def coverage(raw):
    if float(raw['fps'])!=25. or np.any(np.diff(raw['frame'])!=1):
        return 'nonuniform'
    if len(raw['frame'])<50:
        return 'short'
    if np.mean(raw['wide'])<.95:
        return 'camera'
    for i,side in enumerate(('near','far')):
        scores=raw['kp'][:,i,11:13,2].mean(1)
        seen=np.flatnonzero((scores>.40)&raw['wide'])
        if len(seen)<len(scores)*.80:
            return 'low_'+side
        if np.diff(np.r_[-1,seen,len(scores)]).max()>7:
            return 'gap_'+side
    return None


def pulses(n,times,width):
    if not len(times):
        return np.zeros(n,dtype=np.float32)
    t=np.arange(n)/50.
    dt=np.min(abs(t[:,None]-np.asarray(times)[None,:]),axis=1)
    return np.exp(-.5*(dt/width)**2).astype(np.float32)


def impacts(meta,side,n):
    name='Lower Half' if side=='near' else 'Upper Half'
    times=[(x['start']-meta['original_frame'])/meta['fps'] for x in meta['events']
           if x['location']==name]
    return pulses(n,times,.081)


def actuated(trace,hits,side):
    """Sample the measured closed-loop robot states as an imitation target."""
    from .g1_similarity import sample
    j=int(side=='far')
    t=trace['t']
    grid=np.arange(int(np.floor(t[-1]*50.+1.e-9))+1)/50.
    x=trace['x'][:,j].copy()
    x[:,3:6]=np.unwrap(x[:,3:6],axis=0)
    path=sample(t,x,grid)
    times=[row['time'] for row in hits if row['side']==j]
    return dict(x=path,impact=pulses(len(path),times,.040))


def reconstructed(x,meta,side):
    t=np.arange(len(x))
    x50=PchipInterpolator(t,x)(np.arange(2*len(t)-1)*.5)
    return dict(x=x50,impact=impacts(meta,side,len(x50)))


def body_marks(meta):
    """Motion-only annotations from a separate inspection of the wide view."""
    marks=[dict(v) for v in meta['events']]
    # M07 camera frames 23358 and 23362 show the lower player's feet
    # and their shadows separated during a Drive. No tactical relabelling.
    if (meta['index'],meta['original_frame'])==(13,23043) and split(meta)=='train':
        for event in marks:
            if (event.get('row'),event['start'],event['location'])==(216,23358,'Lower Half'):
                event['aerial']=True
    return marks


def fit_pair(args,rig,raw,meta,stem):
    from .video_fit import fit,report
    from .video_body import refine,metrics
    stats={}
    paths={}
    for j,side in enumerate(('near','far')):
        name=stem+'_'+side+'.npz'
        prior=args.body/name if args.body else None
        left=meta[side]=='lin_dan'
        if prior is not None and prior.exists():
            aligned=dict(np.load(prior))
            stats[side]=dict(body=metrics(aligned),origin=str(prior))
            if len(aligned['x'])!=len(raw['frame']):
                raise ValueError('Mismatched video and previous G1 pose duration')
        else:
            cached=args.initial/name if args.initial else None
            if cached is not None and cached.exists():
                init=dict(np.load(cached))
                if len(init['x'])!=len(raw['frame']):
                    raise ValueError('Inconsistent initial pose length')
            else:
                init=fit(rig,raw['kp'][:,j],raw['camera'],raw['wide'],raw['frame'],j==0,
                         left,body_marks(meta),args.steps)
            np.savez_compressed(args.out/'initial'/name,**init)
            first=report(init)
            if first['median_px']>14. or first['p90_px']>34.:
                raise ValueError('low pose confidence '+str(first))
            aligned=refine(rig,init['x'],left,args.refine,recover=args.recover,
                           stride_weight=args.stride_weight)
            np.savez_compressed(args.out/'body'/name,**aligned)
            stats[side]=dict(body=metrics(aligned),initial=first)
        score=stats[side]['body']
        if (not np.isfinite(aligned['x']).all() or
            not np.isfinite(list(score.values())).all() or score['floor']<-.018 or
            score['peak_mps']>8.5 or score['slide_p90']>.36 or score['min_gap']<-.036):
            raise ValueError('rejected G1 pose '+side+' '+str(score))
        paths[side]=reconstructed(aligned['x'],meta,side)
    return stats,paths


def save_pair(folder,stem,meta,paths):
    for side,items in paths.items():
        np.savez_compressed(folder/(stem+'_'+side+'.npz'),**items)
    (folder/(stem+'.json')).write_text(json.dumps(meta,indent=2,allow_nan=False))


def teacher(args):
    trial=json.loads((args.teacher/'metrics.json').read_text())
    trace=dict(np.load(args.teacher/'pair.npz'))
    meta=json.loads((args.source/'point_071.json').read_text())
    if (meta['index']!=71 or split(meta)!='train' or
        trial['mode']!='actuated_guided' or trial['contacts']!=len(meta['events'])+1 or
        trial['handedness']!=['left','right'] or abs(trial['duration']-meta['frames']/meta['fps'])>.12):
        raise ValueError('A complete point 71 actuator trial is required')
    for sub in args.source.glob('point_*.json'):
        row=json.loads(sub.read_text())
        name=sub.stem
        row['split']=split(row)
        paths={}
        for side in ('near','far'):
            if name=='point_071':
                paths[side]=actuated(trace,trial['hits'],side)
                row['actuated']=str(args.teacher)
            else:
                path=args.body/(name+'_'+side+'.npz')
                paths[side]=reconstructed(np.load(path)['x'],row,side)
        save_pair(args.out,name,row,paths)


def visible_events(meta, opening):
    """Separate a labelled launch at the broadcast cut from a later return.

    In the former case the clipped launch only initializes the shuttle.
    If the video includes a lead-in, all annotated returns must be struck.
    """
    events=meta['events']
    if not opening:
        return events
    lead=events[0]['start']-meta['original_frame']
    if lead<0:
        raise ValueError('First label predates the recording')
    # Four frames at 25 Hz cover the reviewed timing tolerance for a cut.
    return events[int(lead<=.16*meta['fps']):]


def verify_teacher(meta, trial, audit):
    """Allow only same-rally, successfully reproduced motor demonstrations."""
    events=visible_events(meta,'opening' in trial)
    hits=trial['hits']
    hands=['left' if meta[s]=='lin_dan' else 'right' for s in ('near','far')]
    ground='landing' in meta
    own=meta.get('same_side',False)
    if not isinstance(own,bool) or (own and not ground):
        raise ValueError('An own-side finish needs a reviewed landing')
    finish=meta['frames']/meta['fps']
    if ground:
        goal=np.asarray(meta['landing'],float)
        observed=np.asarray(audit.get('final_position'),float)
        if (goal.shape!=(4,) or observed.shape!=(3,) or not np.isfinite(goal).all()
                or not np.isfinite(observed).all() or goal[2]!=.013
                or not 0.<goal[3]<=finish or abs(observed[2]-.013)>.001
                or np.linalg.norm(observed[:2]-goal[:2])>.18
                or observed[0]*goal[0]<=0. or not events
                or ((goal[0]>0.)==(events[-1]['location']=='Upper Half'))!=own):
            raise ValueError('Landing differs from the reviewed source')
        finish=goal[3]
    if (split(meta)!='train' or trial['mode']!='actuated_guided' or
        trial['handedness']!=hands or trial['contacts']!=len(hits) or
        len(hits)!=len(events)+int(not ground) or trial['net_crossings']!=len(events)-int(own) or
        trial['fault']!=('ground' if ground else 'net') or abs(trial['duration']-finish)>.14):
        raise ValueError('Incompatible or incomplete actuator trial')
    for shot,ev in zip(hits[:len(events)],events,strict=True):
        dt=shot['time']-(ev['start']-meta['original_frame'])/meta['fps']
        if (abs(dt)>.18 or shot['category']!=ev['label'] or
                shot['side']!=int(ev['location']=='Upper Half')):
            raise ValueError('Stroke sequence differs from the training point')
    if (not audit['same_grid'] or not audit['max_motor_q_error']<1.e-7 or
        not audit['max_ball_error']<1.e-7 or
        any(trial[k]!=audit[k] for k in ('contacts','net_crossings','fault','duration')) or
        any(r['nonfoot_floor']['depth_m']>0. for r in audit['robots']) or
        any(r['fell'] or r['nonfoot_floor']['depth_m']>0. for r in audit.get('recovery',[]))):
        raise ValueError('Actuator trial did not pass physics audit')


def combine(folders, out, raw=None, teachers=None):
    """Assemble paired references without modifying the input archives.

    Indices are global. Frame numbers are local to each source video.
    Validate both halves before publishing an index. The network sees no raw
    shuttle, outcome labels, or commands from the actuator teacher.
    """
    from collections import Counter
    import os
    import shutil
    import tempfile
    out = Path(out)
    if out.exists():
        raise FileExistsError(out)
    manifest, hashes, splits = {}, set(), {}
    teachers=teachers or {}
    replacements={}
    for folder in folders:
        for path in sorted(Path(folder).glob('point_*.json')):
            meta = json.loads(path.read_text())
            index = meta['index']
            if path.stem != f'point_{index:03d}' or index in manifest:
                raise ValueError(f'Duplicate or inconsistent point {path}')
            if set([meta['near'],meta['far']]) != {'lin_dan','lee_chong_wei'}:
                raise ValueError(f'Unknown or repeated player {path}')
            sha = meta.get('sha256')
            if raw is not None:
                sources = [Path(src)/(path.stem+'.npz') for src in raw]
                files = [file for file in sources if file.is_file()]
                if len(files) != 1:
                    raise ValueError(f'Missing or ambiguous raw observations for {path}')
                measured = hashlib.sha256(files[0].read_bytes()).hexdigest()
                if sha and sha != measured:
                    raise ValueError(f'Changed observations for {path}')
                with np.load(files[0]) as det:
                    frames = det['frame']
                    if len(frames)!=meta['frames'] or not np.array_equal(
                            frames, np.arange(len(frames)) + meta['original_frame']):
                        raise ValueError(f'Inconsistent source time base {path}')
                sha = meta['sha256'] = measured
            if not sha or len(sha)!=64 or sha in hashes:
                raise ValueError(f'Missing or duplicate observation hash {path}')
            hashes.add(sha)
            if meta['fps']!=25. or meta['frames']<2:
                raise ValueError(f'Unexpected video time base {path}')
            group = meta['split'] = split(meta)
            if group not in ('train','validation','test') or (group!='train' and meta.get('actuated')):
                raise ValueError(f'Invalid partition {path}')
            sizes = []
            paths = [path.with_name(path.stem+'_'+side+'.npz') for side in ('near','far')]
            if index in teachers:
                folder_in=Path(teachers[index])
                trial=json.loads((folder_in/'metrics.json').read_text())
                audit=folder_in.with_name(folder_in.name+'_audit')/'metrics.json'
                verify_teacher(meta,trial,json.loads(audit.read_text()))
                meta['actuated']=str(folder_in)
                meta['audit_sha256']=hashlib.sha256(audit.read_bytes()).hexdigest()
                with np.load(folder_in/'pair.npz') as trace:
                    data={k:trace[k] for k in ('x','t')}
                if abs(data['t'][-1]-trial['duration'])>1.e-8:
                    raise ValueError('Inconsistent motor trace time')
                for side,item in zip(('near','far'),paths,strict=True):
                    replacements[item]=actuated(data,trial['hits'],side)
            for item in paths:
                if not item.exists():
                    raise ValueError(f'Incomplete pair {item}')
                from contextlib import nullcontext
                with (nullcontext(replacements[item]) if item in replacements else np.load(item)) as z:
                    x, impact = z['x'], z['impact']
                    if (x.ndim!=2 or x.shape[1]!=35 or not np.isfinite(x).all()
                        or impact.shape!=(len(x),) or not (np.isfinite(impact) &
                        (impact>=0.) & (impact<=1.)).all()):
                        raise ValueError(f'Invalid G1 reference {item}')
                    sizes.append(len(x))
            if (sizes[0]!=sizes[1] or abs(sizes[0]-(2*meta['frames']-1)) >
                    (6 if meta.get('actuated') else 0)):
                raise ValueError(f'Unpaired G1 duration {path}')
            totals = splits.setdefault(group,dict(ids=[],source_frames=0,poses_per_hand=0,
                    labels=0,by_hand=dict(left=0,right=0),types=Counter()))
            totals['ids'].append(index)
            totals['source_frames']+=meta['frames']
            totals['poses_per_hand']+=sizes[0]
            for event in meta['events']:
                side = {'Lower Half':'near','Upper Half':'far'}[event['location']]
                hand = 'left' if meta[side]=='lin_dan' else 'right'
                totals['by_hand'][hand]+=1
                totals['labels']+=1
                totals['types'][event['label']]+=1
            manifest[index] = meta,path,paths
    if not manifest:
        raise ValueError('No paired G1 references')
    if set(teachers).difference(manifest):
        raise ValueError('Teacher references an unknown point')
    last = {}
    for meta,path,_ in sorted(manifest.values(),key=lambda a:a[0]['original_frame']):
        fixture=meta.get('fixture',7)
        if meta['original_frame']<last.get(fixture, -1):
            raise ValueError(f'Overlapping video samples {path}')
        last[fixture]=meta['original_frame']+meta['frames']
    for row in splits.values():
        row['ids'].sort()
        row['video_seconds']=row['source_frames']/25.
    out.parent.mkdir(parents=True,exist_ok=True)
    stage = Path(tempfile.mkdtemp(dir=out.parent,prefix='.'+out.name+'.'))
    try:
        index = {}
        for i,(meta,path,paths) in sorted(manifest.items()):
            index[i] = dict(origin=str(path),sha256=meta['sha256'],split=meta['split'],
                            fixture=meta.get('fixture',7),parent=meta.get('parent',i))
            for item in paths:
                if item in replacements:
                    np.savez_compressed(stage/item.name,**replacements[item])
                else:
                    os.link(item,stage/item.name)
            (stage/path.name).write_text(json.dumps(meta,indent=2,allow_nan=False))
        report = dict(fixture=next(iter(last)) if len(last)==1 else None,fixtures=sorted(last),
                      source_hz=25,reference_hz=50,splits=splits,points=index)
        (stage/'bank.json').write_text(json.dumps(report,indent=2,allow_nan=False))
        stage.rename(out)
    finally:
        if stage.exists():
            shutil.rmtree(stage)
    return splits


def main():
    p=argparse.ArgumentParser(description=__doc__)
    mode=p.add_mutually_exclusive_group(required=True)
    mode.add_argument('--source',type=Path)
    mode.add_argument('--combine',type=Path,nargs='+')
    p.add_argument('--raw',type=Path,nargs='+')
    p.add_argument('--teacher',type=Path)
    p.add_argument('--actuated',nargs=2,metavar=('POINT_ID','TRIAL'),action='append',default=[])
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--body',type=Path)
    p.add_argument('--initial',type=Path)
    p.add_argument('--recover',action='store_true')
    p.add_argument('--ids',type=int,nargs='+')
    p.add_argument('--steps',type=int,default=290)
    p.add_argument('--refine',type=int,default=525)
    p.add_argument('--stride-weight',type=float,default=0.,
                   help='Soften depth jitter and penalise sliding at planted feet')
    p.add_argument('--device',default='cuda:0')
    args=p.parse_args()
    if not np.isfinite(args.stride_weight) or args.stride_weight<0.:
        p.error('Expected a nonnegative stride weight')
    teachers={int(i):Path(folder) for i,folder in args.actuated}
    if len(teachers)!=len(args.actuated) or (teachers and not args.combine):
        p.error('Specify unique --actuated IDs with --combine')
    if args.combine:
        print(json.dumps(combine(args.combine,args.out,args.raw,teachers),indent=2))
        return
    args.out.mkdir(parents=True,exist_ok=False)
    if args.teacher:
        if not args.body:
            p.error('Please specify the original --body folder')
        teacher(args)
        return
    import torch
    from .mimic_motor import build
    from .video_body import Body
    torch.set_num_threads(1)
    m,_,w=build()
    rig=Body(m,w,args.device)
    for name in ('initial','body'):
        (args.out/name).mkdir()
    ids=args.ids or sorted(int(f.stem[6:]) for f in args.source.glob('point_*.json'))
    if len(set(ids))!=len(ids):
        raise ValueError('Repeated point ID')
    for i in ids:
        name=f'point_{i:03d}'
        annotation=args.source/(name+'.json')
        file=annotation.with_suffix('.npz')
        meta=json.loads(annotation.read_text())
        if i!=meta['index']:
            raise ValueError('Inconsistent point index')
        meta['split']=split(meta)
        meta['reviewed_aerial_frames']=[e['start'] for e in body_marks(meta) if e.get('aerial')]
        meta['sha256']=hashlib.sha256(file.read_bytes()).hexdigest()
        raw=dict(np.load(file))
        reason=coverage(raw)
        result=dict(index=i,split=meta['split'],frames=len(raw['frame']),shots=len(meta['events']),
                    recover=args.recover,steps=args.steps,refine_steps=args.refine,
                    stride_weight=args.stride_weight,
                    sha256=meta['sha256'],rejected=reason)
        if reason is None:
            try:
                stats,paths=fit_pair(args,rig,raw,meta,name)
                result['stats']=stats
                save_pair(args.out,name,meta,paths)
            except (ValueError,IndexError,np.linalg.LinAlgError) as exc:
                result['rejected']=str(exc)
        message=json.dumps(result,allow_nan=False)
        print(message,flush=True)
        with (args.out/'manifest.jsonl').open('a') as log:
            print(message,file=log)


if __name__=='__main__':
    main()
