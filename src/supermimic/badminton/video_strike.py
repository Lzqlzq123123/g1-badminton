"""Recover feasible G1 strike targets from sparse monocular measurements.

There is no source-video shuttle trajectory in the simulator. The offline
planner computes racket poses and desired velocities using a shooting method.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline
import torch

from .video_body import Body
from .video_flight import DRAG, face_velocity, flight, shoot, unit

OFFSET = .017  # cork radius + half thickness at the center of the racket


def strike_indices(left):
    start = np.where(left, 21, 28)
    return np.concatenate([np.tile([18,19,20],(len(start),1)),start[:,None]+np.arange(7)],1)


def sensitivity(v,dt):
    eps = 1.e-5
    trial = v[:,None]+np.vstack([np.eye(3),-np.eye(3)])*eps
    def jac(values):
        return np.swapaxes((values[:,:3]-values[:,3:])/(2*eps),1,2)
    return tuple(jac(a) for a in flight(trial,dt[:,None]))


def ballistics(p,t,initial_position=None,landing=None,*,same_side=False):
    """Return exact boundary solution and the linearized changes at each event."""
    if np.any(p[1:,0]*p[:-1,0]>=0.):
        raise ValueError('Contacts must alternate ends of the court')
    xyz=p
    extra={}
    if same_side and (landing is None or len(p)<2):
        raise ValueError('A reviewed short return requires a measured landing')
    if landing is not None:
        landing=np.asarray(landing,float)
        if (landing.shape!=(4,) or not np.isfinite(landing).all() or landing[2]!=.013 or
                landing[0]*p[-1,0]*(-1. if same_side else 1.)>=0. or landing[-1]<=t[-1]):
            raise ValueError('Invalid measured landing')
        xyz=np.vstack([p,landing[:3]])
        t=np.r_[t,landing[-1]]
        extra['landing']=landing
    dt = np.diff(t)
    first = shoot(np.diff(xyz,axis=0),dt)
    _, arrival = flight(first,dt)
    incoming = np.vstack([np.zeros(3),arrival])[:len(p)]
    opening = {}
    if initial_position is not None:
        v0=shoot(p[0]-initial_position,t[0],steps=80)
        incoming[0]=flight(v0,t[0],steps=80)[1]
        opening['opening']=np.r_[initial_position,v0]
    if landing is None:
        # The reviewed net-fault clips have one final unlabelled attempt.
        last = shoot(np.array([-p[-1,0],-.04*np.sign(p[-1,1]),1.28-p[-1,2]]), .40)
        v = np.vstack([first,last])
    else:
        v=first
    n,w = face_velocity(incoming,v)
    jx,jv = sensitivity(first,dt)
    inv = np.linalg.inv(jx)
    # A failed final lift still has a launch velocity and racket target,
    # but there is no net-crossing point or derivative for that flight.
    if same_side:
        first,xyz,dt=first[:-1],xyz[:-1],dt[:-1]
        extra['same_side']=np.asarray(True)
    # Estimate the crossing time, then apply Newton corrections in the axial direction.
    speed = np.linalg.norm(first,axis=1)
    ratio = xyz[:-1,0]/(xyz[:-1,0]-xyz[1:,0])
    tc = np.expm1(np.log1p(speed*dt*DRAG)*ratio)/(speed*DRAG)
    for _ in range(6):
        change,u = flight(first,tc)
        at = xyz[:-1]+change
        tc = (tc-at[:,0]/u[:,0]).clip(0.,dt)
    slope = (u/u[:,:1])[:,:,None]
    plane = np.eye(3)-slope*np.eye(3)[0]
    partial = sensitivity(first,tc)[0]@inv[:len(first)]
    J = plane@np.concatenate([np.eye(3)-partial,partial],axis=2)
    return dict(v=v, incoming=incoming, dv=inv, dincoming=jv@inv,
                n=n, face_v=w, plane=at, dplane=J, crossing=tc, **opening,**extra)


def reference(meta, body, name, raw, *, times=None, step=None):
    if times is None:
        times = raw['frame']/meta['fps']
    index = raw['sides']
    if (np.diff(index)==0).any():
        raise ValueError("Not alternating strokes")
    q, left = [], []
    for which,side in enumerate(('near','far')):
        x = np.load(body/f'{name}_{side}.npz')['x']
        frames = np.arange(len(x))/meta['fps']
        if step is not None:
            from .video_stance import stance_path
            x = x.astype(float)
            x[:,0] += stance_path(frames,times,index,step,which)
        q.append(CubicSpline(frames, x)(times))
        left.append(meta[side]=='lin_dan')
    return np.array(q)[index,np.arange(len(index))], np.array(left)[index], times


def contact_prior(x,raw):
    """Retain lateral lanes and the type of stroke while adapting the reach."""
    base = x[:,:3]
    obs = raw['xyz']
    forward = -np.sign(base[:,0])
    p = base + .74*(obs-raw['centers'])
    overhead = obs[:,2]>2.28
    advance = forward*(p[:,0]-base[:,0])
    p[:,0] = base[:,0] + forward*np.where(overhead,.21,advance.clip(.19,.73))
    p[:,2] = np.minimum(x[:,2]+1.135,.83*obs[:,2]+.13).clip(.45,2.3)
    p[overhead,2] = base[overhead,2]+1.11
    # The shorter G1's smash begins lower; the defender must reach the shuttle
    # higher to keep the same tempo with a full-height net.
    p[1:,2] = np.maximum(p[1:,2],np.where(overhead[:-1],1.13,.48))
    p[:,1] = p[:,1].clip(-2.43,2.43)
    if 'initial_position' not in raw:
        p[0,2] = 1.06
    return p


def arm_state(r,base,inds,hand,params,sign):
    x = base.scatter(1,inds,params)
    xyz,rot = r.fk(x)
    face = torch.where(hand[:,None,None],rot[:,22],rot[:,29])
    wrist = torch.where(hand[:,None],xyz[:,22],xyz[:,29])
    spot = wrist+face@r.spot
    n = -sign[:,None]*face[:,:,0]
    gap = torch.where(hand,r.gap(xyz,rot,True).min(1).values,r.gap(xyz,rot,False).min(1).values)
    return spot+OFFSET*n,n,gap


def prepare(r,x,left):
    inds = torch.as_tensor(strike_indices(left),device=r.device)
    hand = torch.as_tensor(left,device=r.device)
    base = r.t(x)
    lo,hi = r.bounds[inds-6].unbind(-1)
    return base,inds,hand,lo+.036,hi-.036


def multistart(r,x,left,p,normal,samples=80,iterations=420):
    torch.manual_seed(375191)
    base,inds,hand,lo,hi = prepare(r,x,left)
    n = len(x)
    reps = samples*n
    def tile(a):
        return a.repeat(samples,*([1]*(a.ndim-1)))
    base,inds,hand,lo,hi = map(tile,(base,inds,hand,lo,hi))
    target = tile(r.t(p))
    direction = tile(r.t(normal))
    seed = base.gather(1,inds)
    q = seed.clone()
    side = (hand.float()-.5)*2.
    upper = target[:,2]-base[:,2]>.61
    q[:,3] = torch.where(upper,-2.65,-.75)
    q[:,4] = side*.37
    q[:,5] *= .3
    q[:,6] = 1.24
    q[:,7] = -.2*side
    q[:,8] = torch.where(upper,1.32,1.08)
    q[:,9] = 0.
    scale = r.t([.32,.24,.24,.75,.5,.9,.65,1.,1.,1.])
    q += torch.randn_like(q)*scale
    q[:reps//4] = seed[:reps//4]+.44*torch.randn_like(q[:reps//4])
    q[-reps//3:] = (lo+torch.rand_like(q)*(hi-lo))[-reps//3:]
    q = q.clamp(lo,hi)
    sign = torch.where((torch.arange(reps,device=r.device)//n)%2==0, 1., -1.)
    delta = torch.zeros_like(q,requires_grad=True)
    opt = torch.optim.Adam([delta],lr=.064)
    prior = r.t([.63,.40,.42,1.12,.87,1.24,1.04,1.65,1.32,1.54])
    step = r.t([.65,.4,.45,1.,1.,1.15,1.,1.2,1.2,1.4])
    for it in range(iterations):
        alpha = it/iterations
        opt.param_groups[0]['lr'] = .063*(.018+.982*np.cos(1.5708*alpha)**2)
        opt.zero_grad(set_to_none=True)
        u = q+delta*step
        joints = u.clamp(lo,hi)
        pos,norm,gap = arm_state(r,base,inds,hand,joints,sign)
        stay = ((joints-seed)/prior).square().mean(1)
        dist = ((pos-target)/r.t([.22,.20,.16])).square().sum(1)
        face = (norm-direction).square().sum(1)
        near = (((.023-gap).relu())/.017).square()
        boundary = ((u-joints)/.22).square().sum(1)
        extension = ((.09-torch.minimum(joints-lo,hi-joints)).relu()/.14).square().mean(1)
        cost = dist + (.23+alpha*.24)*stay + (14.+alpha**2*110.)*face + 1.8*near + extension
        (cost+boundary).sum().backward()
        opt.step()
    best = cost.detach().view(samples,n).argmin(0)*n+torch.arange(n,device=r.device)
    return joints[best].detach(),sign[best]


def local_ballistics(approx,delta):
    if 'landing' in approx:
        delta=torch.cat([delta,torch.zeros_like(delta[:1])])
    pair = torch.cat([delta[:-1],delta[1:]],1)
    dx = delta[1:]-delta[:-1]
    def mul(j,d):
        return (j@d.unsqueeze(-1)).squeeze(-1)
    count=len(approx['v'])
    start = approx['v']+torch.cat([mul(approx['dv'],dx),torch.zeros_like(delta[:1])])[:count]
    end = approx['incoming']+torch.cat([torch.zeros_like(delta[:1]),mul(approx['dincoming'],dx)])[:count]
    net = approx['plane']+mul(approx['dplane'],pair[:len(approx['plane'])])
    normal = torch.nn.functional.normalize(start-end,dim=1)
    speed = ((start+.72*end)*normal).sum(1)/1.72
    return normal,speed,net


def solve(r,x,left,raw,t,samples=92,*,reach=None):
    target = contact_prior(x,raw)
    if reach is not None:
        target[:,0] += reach
    feed = raw.get('initial_position')
    same_side=bool(raw.get('same_side',False))
    init = ballistics(target,t,feed,raw.get('landing'),same_side=same_side)
    seed,sign = multistart(r,x,left,target,init['n'],samples)
    base,inds,hand,lo,hi = prepare(r,x,left)
    p = r.t(target)
    prior = base.gather(1,inds)
    base_scale = r.t([.63,.45,.42,1.14,.95,1.11,.95,1.6,1.6,1.9])
    pose_scale = r.t([.75,.56,.48,.97,.78,.94,.91,.91,1.,1.10])
    pos_scale = r.t([.21,.20,.135])
    delta = torch.zeros_like(seed,requires_grad=True)
    opt = torch.optim.Adam([delta],lr=.011)
    desired_z = r.t(raw['net'][:,2].clip(1.62,4.8))
    desired_lane = r.t(raw['net'][:,1])
    max_face = r.t(np.where(raw['xyz'][:,2]>2.28,28.,21.))
    # Sequential linearization of the drag dynamics keeps every pose coupled
    # to the next player's interception and the true net plane crossing.
    for stage in range(15):
        with torch.no_grad():
            initial = (seed+delta*pose_scale).clamp(lo,hi)
            origin,_,_ = arm_state(r,base,inds,hand,initial,sign)
            model = ballistics(origin.cpu().numpy().astype(float),t,feed,raw.get('landing'),same_side=same_side)
            approx = {k:r.t(v) for k,v in model.items()}
        alpha = stage/14.
        for it in range(68):
            opt.param_groups[0]['lr'] = .011*(.028+.972*(1.-(stage+it/68)/15.)**1.45)
            opt.zero_grad(set_to_none=True)
            v = seed+delta*pose_scale
            u = v.clamp(lo,hi)
            pos,norm,gap = arm_state(r,base,inds,hand,u,sign)
            aim,speed,plane = local_ballistics(approx,pos-origin)
            retarget = ((pos-p)/pos_scale).square().sum(1)
            pose = ((u-prior)/base_scale).square().mean(1)
            face = ((norm-aim)/(.050-.046*alpha)).square().sum(1)
            near = ((.017-gap).relu()/.007).square()
            easy = ((speed-max_face).relu()/1.15).square()
            z = plane[:,2]
            arc = ((z-desired_z)/(.19+desired_z*.07)).square()+((plane[:,1]-desired_lane)/.40).square()
            margin = ((1.602-z).relu()/.020).square()
            bad = ((v-u)/.10).square().sum(1)
            # Stay on the same half, with clearance from the plane of the net.
            room = ((.62-pos[:,0].abs()).relu()/.055).square()
            room += ((pos[:,1].abs()-2.51).relu()/.045).square()
            if feed is None:
                room[0] += ((pos[0,2]-1.12).relu()/.018).square()
            loss = (retarget+.57*pose+face+near+easy+bad+room).sum()+(.60*arc+3.*margin).sum()
            loss.backward()
            opt.step()
        if stage in (0,7,14):
            print('stage',stage,'net',float(model['plane'][:,2].min()),'loss',float(loss.detach()),
                  'normal',float((aim-norm).detach().norm(dim=1).max()),flush=True)
    full = base.scatter(1,inds,u.detach()).cpu().numpy().astype(float)
    return full,sign.cpu().numpy(),target


def main():
    from .mimic_motor import build
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('source','flight','body','out'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--index',type=int,default=71)
    p.add_argument('--samples',type=int,default=88)
    p.add_argument('--stance-cap',type=float,default=0.,help='Maximum approach step in metres for deep drives')
    p.add_argument('--frame-slack',type=float,default=.7,help='Fraction of one frame available for strike timing')
    p.add_argument('--swing-cap',type=float,default=34.,help='Planning estimate of available racket speed in m/s')
    p.add_argument('--device',default='cuda:0')
    args = p.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(1)
    name = f'point_{args.index:03d}'
    raw = np.load(args.flight/(name+'.npz'))
    meta = json.loads((args.source/(name+'.json')).read_text())
    if meta['split']!='train':
        raise ValueError("Need a training clip")
    x,left,t = reference(meta,args.body,name,raw)
    adaptation = {}
    reach = None
    if args.stance_cap:
        from .video_stance import reshape
        planned,step,reach = reshape(t,contact_prior(x,raw),raw.get('landing'),meta['fps'],
                                     args.stance_cap,args.frame_slack,args.swing_cap)
        adaptation = dict(source_t=t,source_pose=x,stride_x=step,extra_reach=reach)
        x,left,t = reference(meta,args.body,name,raw,times=planned,step=step)
    m,d,w = build()
    r = Body(m,w,args.device)
    full,sign,target = solve(r,x,left,raw,t,args.samples,reach=reach)
    base,inds,hand,_,_ = prepare(r,full,left)
    point,normal,gap = arm_state(r,base,inds,hand,base.gather(1,inds),r.t(sign))
    point = point.cpu().numpy().astype(float)
    model = ballistics(point,t,raw.get('initial_position'),raw.get('landing'),
                       same_side=bool(raw.get('same_side',False)))
    err = np.linalg.norm(normal.cpu().numpy()-model['n'],axis=1)
    print('errors',err.round(5),'gap',gap.detach().cpu().numpy().round(3),flush=True)
    np.savez_compressed(args.out/(name+'.npz'),q=full,original=x,sign=sign,left=left,t=t,goal=target,
                        point=point,err=err,gap=gap.cpu().numpy(),**adaptation,**model)


if __name__=='__main__':
    main()
