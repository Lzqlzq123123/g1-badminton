"""Paired motor-input tests for wrist control on measured racket contacts.

At a given lead, take a second copy of the motor plant. Keep the three
racket-wrist servo targets constant in that copy. Other motors get exactly
their recorded commands up to the original contact. A 30 ms grace period
holds all last pre-contact commands, avoiding feedback from the old impact.
The comparison is local to one shot; the real rally is never spliced.
"""
import argparse
import copy
import json
from pathlib import Path

import numpy as np


def arm(hand):
    if hand not in ('left','right'):
        raise ValueError('Unknown racket arm')
    return 15 if hand=='left' else 22


def groups(normal_speeds,hand):
    """Project J_i * dq_i onto the string normal, including signed braking."""
    v=np.asarray(normal_speeds)
    if v.shape!=(35,) or not np.isfinite(v).all():
        raise ValueError('Expected 35 Cartesian contributions')
    j=6+arm(hand)
    return dict(root=float(v[:6].sum()),waist=float(v[18:21].sum()),
                shoulder=float(v[j:j+3].sum()),elbow=float(v[j+3]),
                wrist=float(v[j+4:j+7].sum()),
                other=float(v[6:18].sum()+v[21:j].sum()+v[j+7:].sum()))


def windows(rows,dt,lead):
    ticks=round(lead/dt)
    if ticks<2 or abs(lead-dt*ticks)>1.e-10:
        raise ValueError('Use an integer number of physics ticks')
    result=[]
    prev=-1
    for row in rows:
        last=int(np.ceil(row['time']/dt-1.e-10))
        start=last-ticks
        result.append((start,last) if start>prev else None)
        prev=last
    return result


def outcome(shot):
    from .video_pair import Air
    if shot is None:
        return dict(hit=False,cross=False)
    t=shot['time']
    p=np.asarray(shot['point'])
    v=np.asarray(shot['outgoing'])
    a=Air(t,p,v)
    net=a.net()
    end,reason=a.fault()
    cross=net is not None and net<end-1.e-8
    point=a.state(end)[:3]
    inside=cross and reason=='ground' and abs(point[1])<=2.59 and abs(point[0])<=6.7
    n=shot['normal']
    return dict(hit=True,cross=bool(cross),time=t,speed_kph=float(np.linalg.norm(v)*3.6),
                angle_deg=float(np.degrees(np.arctan2(n[2],np.linalg.norm(n[:2])))),
                velocity=v.tolist(),projected_in=bool(inside),end=point.tolist())


def repeat(player,air,first,last,hold):
    import mujoco
    from .g1_rally import Player
    # Keep warm starts, actuator commands and previous swept-plane sample.
    p=copy.copy(player)
    p.d=copy.copy(player.d)
    p.collision=mujoco.MjData(p.m)
    start=arm(p.hand)+4
    wrist=p.mot.a[start:start+3]
    frozen=p.d.ctrl[wrist].copy()
    stop=air.fault()[0] if hasattr(air,'fault') else np.inf
    for k in range(first,last+round(.03/p.dt)+1):
        t=k*p.dt
        if t>=stop:
            break
        if first<k<=last:
            p.control(k)
        if hold:
            p.d.ctrl[wrist]=frozen
        event=Player.intercept(p,t,air,air.state(t))
        if event is not None:
            return event
        mujoco.mj_step(p.m,p.d)
        if any(w.number for w in p.d.warning):
            raise ArithmeticError('Unstable local wrist test')
    return None


def decompose(p,hit):
    from .g1_rally import CORK,reaction
    n=hit['normal']
    J,_,_=reaction(p.m,p.collision,p.site,n,hit['point']-CORK*n)
    parts=groups((n@J)*p.collision.qvel,p.hand)
    if abs(sum(parts.values())-n@hit['face'])>1.e-8:
        raise ArithmeticError('The contact Jacobian does not reproduce face velocity')
    return parts


def probe(trace,info,lead):
    from .g1_audit import Operator
    from .g1_rally import Player,simulate

    class Sensor(Operator):
        def __init__(self,j):
            super().__init__(info['handedness'][j],trace,j)
            self.events={}
            self.starts={}
            self.branch={}
            for i,(r,w) in enumerate(zip(info['hits'],windows(info['hits'],self.dt,lead),strict=True)):
                if r['side']==j and w:
                    self.starts[w[0]]=(i,w[1])

        def control(self,k):
            if self.step<len(self.ticks) and self.ticks[self.step]==k:
                self.d.ctrl[self.mot.a]=self.command[self.step]
                self.step+=1

        def intercept(self,t,air,ball):
            k=round(t/self.dt)
            if k in self.starts:
                i,end=self.starts[k]
                check=repeat(self,air,k,end,False)
                before=info['hits'][i]
                if (check is None or abs(before['time']-check['time'])>1.e-9 or
                        np.linalg.norm(before['outgoing']-check['outgoing'])>1.e-7):
                    raise ArithmeticError(f'Unchanged branch failed at contact {i+1}')
                self.branch[i]=outcome(repeat(self,air,k,end,True))
            item=Player.intercept(self,t,air,ball)
            if item:
                item['contributions']=decompose(self,item)
            return item

    players=[Sensor(0),Sensor(1)]
    fresh,run=simulate(players,trace['serve'])
    if any(not np.array_equal(trace[k],fresh[k]) for k in ('t','q','ball')):
        raise ArithmeticError('Wrist instrumentation changed the reference rollout')
    rows=[]
    for i,(h,old) in enumerate(zip(run['hits'],info['hits'],strict=True)):
        if h['side']!=old['side'] or abs(h['time']-old['time'])>1.e-9:
            raise ValueError('Input trace and hits disagree')
        p=players[h['side']]
        control=outcome(h)
        held=p.branch.get(i)
        rows.append(dict(number=i+1,side=h['side'],hand=p.hand,original=control,held=held,
                         normal_mps=h['contributions']))
    tested=[r for r in rows if r['held'] is not None]
    def score(k):
        return {f:sum(bool(r[k].get(f)) for r in tested) for f in ('hit','cross','projected_in')}
    return dict(lead_s=lead,grace_s=.03,contacts=len(rows),tested=len(tested),
                original=score('original'),held=score('held'),rows=rows)


def joined(contacts,report):
    rows=[]
    for r,item in zip(contacts,report['rows'],strict=True):
        ref=item['original']
        if (item['number']!=r['number'] or r['side']!=item['side'] or
                abs(ref['time']-r['time'])>1.e-6 or abs(ref['speed_kph']-r['speed'])>.006):
            raise ValueError('The wrist report belongs to a different stroke')
        held=item['held'] or {}
        values={k+'_mps':round(v,5) for k,v in item['normal_mps'].items()}
        rows.append(dict(r,**values,normal_speed_mps=round(sum(item['normal_mps'].values()),5),
                         normal_angle_deg=round(ref['angle_deg'],3),projected_cross=ref['cross'],
                         wrist_lead_ms=round(report['lead_s']*1000,1),
                         wrist_grace_ms=round(report['grace_s']*1000,1),
                         held_hit=held.get('hit'),held_cross=held.get('cross'),
                         held_kph=round(held['speed_kph'],3) if held.get('hit') else None,
                         held_angle_deg=round(held['angle_deg'],3) if held.get('hit') else None))
    return rows


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--source',required=True,type=Path)
    ap.add_argument('--out',required=True,type=Path)
    ap.add_argument('--lead',default=.14,type=float)
    args=ap.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    info=json.loads((args.source/'metrics.json').read_text())
    with np.load(args.source/'pair.npz') as data:
        result=probe(dict(data),info,args.lead)
    result['source']=str(args.source)
    out=args.out
    path=out.with_suffix('.tmp')
    path.write_text(json.dumps(result,allow_nan=False,ensure_ascii=False,indent=2))
    path.replace(out)
    print({k:v for k,v in result.items() if k!='rows'})


if __name__=='__main__':
    main()
