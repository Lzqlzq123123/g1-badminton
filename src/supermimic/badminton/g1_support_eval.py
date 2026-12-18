"""Isolated G1 balance checks initialized from independently audited contacts.

This measures recovery without another incoming shot, never the rally score.
The warm start is reset for all variants. A full match remains the final test.
"""

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np

from .g1_aim import Balance
from .g1_exchange import Athlete,update_balance
from .g1_landing import Landing
from .g1_support import install


def sample(folder, label, weights, ramp, preview=None, hold=125):
    name,number = label.split('/')
    j = int(number)
    src = folder/name
    doc = json.loads((src/'metrics.json').read_text())
    a = doc['config']
    i = [k for k,h in enumerate(doc['hits']) if h['side']==j][-1]
    hit = doc['hits'][i]
    request = doc['requests'][i]
    end = doc['aim'][i]['last']
    if request['who'] != j or abs(hit['time']-.01*end) > .03:
        raise ValueError('Inconsistent contact')
    skill = Path(a[['near','far'][j]][request['skill']])
    rest = Path(a[['near','far'][j]][0])
    tick = max(end+1,int(np.ceil(hit['time']*100)))
    with np.load(folder/(name+'_audit')/'samples.npz') as samples:
        t = samples[f't_{j}']
        index = np.argmin(abs(t-.01*tick))
        if abs(t[index]-.01*tick)>1e-6:
            raise ValueError('Missing post-contact frame')
        q,v = [samples[f'{s}_{j}'][index].copy() for s in ('q','v')]
    paths = [Path(x) for x in a[['near','far'][j]]]
    p = Athlete([rest,skill]+[x for x in paths if x not in (skill,rest)],6.)
    if a.get('pupils'):
        from .g1_pupil import Pupil
        net = Pupil.load(Path(a['pupils'][j]),p.hand)
        plan = p.book[1]
        plan['ctrl'],plan['K'] = net.infer(plan['q'],plan['v'])
    lead = p.docs[1]['lead']
    rows = []
    for w in weights:
        p.stance = p.starts[1].copy()
        p.step = p.free = 0
        p.last_stroke = -1
        p.nom[:] = p.home
        p.speed[:] = 0
        p.K[:] = p.book[0]['rest_gain']
        p.u[:] = p.book[0]['standing']
        p.prepare(lead,1)
        mujoco.mj_resetData(p.m,p.d)
        p.d.qpos[:] = q
        p.d.qvel[:] = v
        p.step = lead+tick-end
        b = Balance(p,a['preview'],a['commit'],a['balance_loops'],a['recover'])
        update_balance(b,0,len(p.u))
        if w:
            install(b,w,ramp)
        landing = Landing(a['landing'],a['landing_trigger'],a['landing_mpc'],all_strokes=True)
        dummy = [dict(who=0,stroke='return')]
        landing.observe(1,dummy,[b])
        tilt = 0.
        lateral = 0.
        fell = False
        for frame in range(p.step,p.free+hold):
            landing.observe(1,dummy,[b])
            if preview and frame>=p.free-preview[0]:
                b.horizon,b.commit,b.loops = preview
            b.observe(frame*20,False)
            p.control(frame*20)
            mujoco.mj_step(p.m,p.d,nstep=20)
            alpha = 2*np.arcsin(np.clip(np.linalg.norm(p.d.qpos[4:6]),0.,1.))
            if frame>=p.free:
                tilt=max(tilt,alpha)
                lateral=max(lateral,np.linalg.norm(p.d.qpos[:2]-p.stance))
            if alpha>1.38 or p.d.qpos[2]<.33:
                fell=True
                break
        result = dict(trial=label,skill=skill.name,weight=w,ramp=ramp,preview=preview,
                      fall=fell,frames_after=frame+1-p.free,tilt=round(float(np.degrees(tilt)),2),
                      max_distance=round(float(lateral),4),
                      final_speed=round(float(np.linalg.norm(p.d.qvel[:3])),4))
        print(json.dumps(result),flush=True)
        rows.append(result)
    return rows


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--cases',nargs='+',required=True)
    parser.add_argument('--weights',nargs='+',type=float,required=True)
    parser.add_argument('--ramp',type=int,default=17)
    parser.add_argument('--preview',type=int,nargs=3)
    parser.add_argument('--hold',type=int,default=125)
    args=parser.parse_args()
    for item in args.cases:
        sample(args.source,item,args.weights,args.ramp,args.preview,args.hold)
