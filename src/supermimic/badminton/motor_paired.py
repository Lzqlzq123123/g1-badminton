"""Make 50 Hz PPO goals from audited, coupled robot demonstrations.

The native scene is simulated at 2 kHz with variable motor knots. Poses
and velocities are measured during actual contact. PD labels are interval
averages for distillation, not a claim that a 50 Hz replay is exact.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .g1_corpus import split


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def command_windows(ticks,u,end):
    """Integrate the zero-order hold, including knots crossing two windows."""
    ticks=np.asarray(ticks)
    u=np.asarray(u)
    if (ticks.ndim!=1 or not np.issubdtype(ticks.dtype,np.integer) or not len(ticks)
            or ticks[0]!=0 or np.any(ticks[1:]<=ticks[:-1]) or ticks[-1]>end
            or int(end)!=end or end<40 or u.shape!=(len(ticks),29) or not np.isfinite(u).all()):
        raise ValueError('Invalid motor recording')
    # A knot exactly on physics_end is logged before the stop check.
    # It is never applied to the simulation, so its integral is zero.
    edges=np.arange(int(end)//40+1)*40
    areas=u.astype(float)*np.diff(np.r_[ticks,end])[:,None]
    sums=np.vstack((np.zeros(29),np.cumsum(areas,axis=0)))
    j=np.searchsorted(ticks,edges,side='right')-1
    integrals=sums[j]+u[j]*(edges-ticks[j])[:,None]
    return np.diff(integrals,axis=0)/40.


def observations(t,q,v,end,hits):
    """Use only exact 20 ms samples from the independent 2 ms motor audit."""
    n=int(end)//40+1
    k=np.arange(n)*10
    clock=np.arange(n)/50.
    if (n<3 or len(t)<=k[-1] or q.shape!=(len(t),36) or v.shape!=(len(t),35)
            or not np.isfinite(q).all() or not np.isfinite(v).all()
            or not np.allclose(t,np.arange(len(t))*.002,atol=1.e-8,rtol=0.)
            or not np.allclose(np.linalg.norm(q[:,3:7],axis=1),1.,atol=1.e-6)):
        raise ValueError('Invalid sensor stream or incomplete control window')
    q,v=q[k],v[k]
    angles=Rotation.from_quat(q[:,3:7],scalar_first=True).as_euler('xyz')
    x=np.column_stack([q[:,:3],np.unwrap(angles,axis=0),q[:,7:]])
    impact=np.zeros(n)
    for contact in hits:
        if not 0.<=contact<=end*.0005+.0005:
            raise ValueError('Impact outside the measured point')
        impact=np.maximum(impact,np.exp(-.5*((clock-contact)/.056)**2))
    return dict(q=q,v=v,x=x,t=clock,impact=impact)


def check(meta,info,proof):
    if split(meta)!='train':
        raise ValueError('Validation and test rallies cannot supervise the motor')
    hands={'lee_chong_wei':'right','lin_dan':'left'}
    if ({meta['near'],meta['far']}!=set(hands) or
            info['handedness']!=[hands[meta[s]] for s in ('near','far')]):
        raise ValueError('Court orientation or player mapping mismatch')
    if (info['mode']!='actuated_guided' or proof['contacts']!=len(info['hits'])
            or proof['net_crossings']!=len(info['nets']) or not proof['same_grid']
            or proof['duration']!=info['duration'] or proof['fault']!=info['fault']
            or any(proof[k]!=0. for k in ('max_motor_q_error','max_ball_error','recovery_error'))
            or len(proof['recovery'])!=2 or any(r['fell'] for r in proof['recovery'])
            or [r['hand'] for r in proof['robots']]!=info['handedness']
            or any(r['max_external']!=0. or not r['min_root_height_m']>.34 for r in proof['robots'])):
        raise ValueError('Expected a physically reproduced, unassisted motor trajectory')


def save_side(out,rec,side,obs,commands):
    n=len(obs['q'])
    if commands.shape!=(n-1,29):
        raise ValueError('Sensor and control durations differ')
    pose=out/'poses'/f"point_{rec['index']:03d}_{side}.npz"
    path=out/'labels'/pose.name
    np.savez_compressed(pose,x=obs['x'],impact=obs['impact'])
    # A single observed command is a zero-order label; the feedback
    # Jacobian of a fitted plan is not the one used during this contact.
    np.savez_compressed(path,q=obs['q'],v=obs['v'],fit_q=obs['q'],t=obs['t'],
                        steps=np.full(n-1,40),ctrl=commands,K=np.zeros((n-1,29,70),'f'))
    hand=rec['handedness'][('near','far').index(side)]
    entry=dict(clip=rec['index'],hand=hand,side=side,split='train',stamp=pose.stem,
               sha256=digest(pose),planned=n,actual=n,complete=True,
               source=rec['trial'],clock_hz=50,label='interval_mean_pd',feedback=False)
    path.with_suffix('.json').write_text(json.dumps(entry,indent=2,ensure_ascii=False))
    return dict(hand=hand,ticks=n-1,labels_sha256=digest(path),
                high_root_frames=int(np.sum(obs['q'][:,2]>1.)),
                peak_horizontal_mps=np.linalg.norm(obs['v'][:,:2],axis=1).max().item())


def compile_pair(out,trial,video):
    audit=trial.with_name(trial.name+'_audit')
    meta=json.loads(video.read_text())
    info=json.loads((trial/'metrics.json').read_text())
    proof=json.loads((audit/'metrics.json').read_text())
    check(meta,info,proof)
    fixture=meta.get('fixture',7)
    idx=7000000+fixture*100000+meta['index']
    path=out/'poses'/f'point_{idx:03d}.json'
    if path.exists():
        raise ValueError('Duplicate video source')
    rec=dict(index=idx,split='train',near=meta['near'],far=meta['far'],fixture=fixture,
             source_index=meta['index'],parent=meta.get('parent',meta['index']),
             use='motion_only',trial=str(trial.resolve()),video=str(video.resolve()),
             handedness=info['handedness'],motor_contacts=len(info['hits']),
             video_events=len(meta['events']),kind='guided_robot_demonstration',fps=50,
             hashes={str(f.resolve()):digest(f) for f in
                     (video,trial/'metrics.json',trial/'pair.npz',audit/'metrics.json',audit/'samples.npz')})
    with np.load(trial/'pair.npz') as data,np.load(audit/'samples.npz') as samples:
        end=int(data['physics_end'])
        if abs(end/2000-proof['duration'])>.00051:
            raise ValueError('Wrong native physics duration')
        for j,side in enumerate(('near','far')):
            hits=[h['time'] for h in info['hits'] if h['side']==j]
            obs=observations(*(samples[f'{key}_{j}'] for key in ('t','q','v')),end,hits)
            if not np.allclose(obs['q'][0],data[f'initial_{j}'][:36],atol=1.e-9,rtol=0.):
                raise ValueError('Different starting poses in motor recording and audit')
            commands=command_windows(data[f'motor_ticks_{j}'],data[f'motor_{j}'],end)
            side_stats=save_side(out,rec,side,obs,commands)
            rec[side+'_trace']=side_stats
    path.write_text(json.dumps(rec,indent=2,ensure_ascii=False,allow_nan=False))
    return rec


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--example',nargs=2,type=Path,action='append',required=True,metavar=('TRIAL','VIDEO'))
    ap.add_argument('--out',type=Path,required=True)
    args=ap.parse_args()
    args.out.mkdir(exist_ok=False,parents=True)
    for name in ('poses','labels'):
        (args.out/name).mkdir()
    rows=[]
    for trial,video in args.example:
        rec=compile_pair(args.out,trial,video)
        print(rec['index'],trial.name,rec['motor_contacts'],rec['near_trace']['ticks'],flush=True)
        rows.append(rec)
    summary=dict(points=len(rows),contacts=sum(r['motor_contacts'] for r in rows),
                 windows_per_hand=sum(r['near_trace']['ticks'] for r in rows),
                 ids=[r['index'] for r in rows])
    (args.out/'manifest.json').write_text(json.dumps(summary,indent=2))
    print(summary)


if __name__=='__main__':
    main()
