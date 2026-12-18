"""Fit contact-aware whole-body G1 references before imitation learning."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import binary_closing, median_filter
from scipy.spatial.transform import Rotation
import torch

from .video_fit import Rig


def dot(a, b):
    return (a*b).sum(-1)


def segments_sq(a, b, c, d):
    """Squared distance of 3-D capsules' centre lines, including sphere limits."""
    u, v, w = b-a, d-c, a-c
    # The envelope theorem permits differentiating at fixed closest parameters.
    with torch.no_grad():
        aa = dot(u,u).clamp_min(1.e-12)
        bb = dot(u,v)
        cc = dot(v,v).clamp_min(1.e-12)
        dd, ee = dot(u,w), dot(v,w)
        det = aa*cc-bb*bb
        s = ((bb*ee-cc*dd)/det.clamp_min(1.e-12)).clamp(0.,1.)
        s = torch.where(det<1.e-7*aa*cc, torch.zeros_like(s), s)
        t = ((ee+bb*s)/cc).clamp(0.,1.)
        s = ((bb*t-dd)/aa).clamp(0.,1.)
    return (w+s[...,None]*u-t[...,None]*v).square().sum(-1)


def stance(foot, floor, fps=25.):
    """Two-foot contact estimates with short phase hysteresis and free flight."""
    v = np.linalg.norm(np.gradient(foot[:, :, :2], axis=0)*fps, axis=2)
    v = median_filter(v, (3,1))
    cost = (v/1.4)**2+(np.maximum(0.,floor)/.029)**2
    # A weak transition cost removes one-frame switches at heel strike.
    weights = np.array([[1,0],[0,1],[1,1],[0,0]])
    cost3 = np.minimum(cost, 24)-1.25
    score = cost3@weights.T
    score[:, 3] = np.where(floor.min(1)>.029,-3.,np.where(v.min(1)>2.4,2.7,18.))
    swap = np.abs(weights[:, None]-weights[None, :]).sum(2)*1.25
    track = np.zeros_like(score, dtype=int)
    for k in range(1,len(score)):
        options = score[k-1,:,None]+swap
        track[k] = options.argmin(0)
        score[k] += options.min(0)
    result = np.zeros(len(score), int)
    result[-1] = score[-1].argmin()
    for k in range(len(result)-2,-1,-1):
        result[k] = track[k+1,result[k+1]]
    plant = weights[result].astype(bool)
    plant |= binary_closing(plant, np.ones((2,1),bool))
    plant[floor.min(1)>.046] = False
    # A blurred ankle at a long lunge is often above the painted floor in
    # the fit for several tenths of a second. Require a plausible support
    # in those windows unless both feet are clearly high in the shot.
    edges = np.flatnonzero(np.diff(np.r_[False,~plant.any(1),False]))
    for a, b in zip(edges[::2],edges[1::2]):
        if b-a <= 4 or floor[a:b].min(1).max() > .105:
            continue
        middle = (a+b)//2
        half = (b-a-3)//2
        region = slice(middle-half-1,middle+half+1)
        leg = cost[region].mean(0).argmin()
        plant[region,leg] = True
    return plant


class Body(Rig):
    """Native body inertia and capsule geometry in the joint tree's order."""

    def __init__(self, m, w, device='cpu'):
        super().__init__(m,w,device)
        self.mass = self.t(m.body_mass[1:31])
        self.local_com = self.t(m.body_ipos[1:31])
        self.foot_point = self.t([.029,0.,-.035])
        owner, a, b, radius = [], [], [], []
        for i in range(m.ngeom):
            j = m.geom_bodyid[i]
            if not 1<=j<=30 or not m.geom_contype[i] or 'foot' in m.geom(i).name:
                continue
            assert m.geom_type[i] in [2,3]
            axis = Rotation.from_quat(m.geom_quat[i],scalar_first=True).as_matrix()[:,2]
            h = m.geom_size[i,1] if m.geom_type[i]==3 else 0.
            owner.append(j-1)
            a.append(m.geom_pos[i]-axis*h)
            b.append(m.geom_pos[i]+axis*h)
            radius.append(m.geom_size[i,0])
        for idx in (6,12):
            owner.append(idx)
            a.append([-.042,0.,-.025])
            b.append([.098,0.,-.025])
            radius.append(.044)
        self.owner = torch.tensor(owner,device=device)
        self.a,self.b,self.r = self.t(np.stack(a)),self.t(np.stack(b)),self.t(radius)
        mask = set(map(int,m.exclude_signature))
        def paired(a,b):
            i,j=sorted([a+1,b+1])
            if i==j or m.body_parentid[j]==i or (i<<16|j) in mask:
                return False
            if (2<=a<=6 and 2<=b<=6) or (8<=a<=12 and 8<=b<=12):
                return False
            if (a in (0,15) and b in (6,12)) or (a in (6,12) and b in (0,15)):
                return False
            return True
        edges = [(i,j) for i,k in enumerate(owner) for j,h in enumerate(owner[:i]) if paired(k,h)]
        self.i,self.j = torch.tensor(edges,device=device).T
        self.gap_idx = [torch.tensor([i for i,k in enumerate(owner) if k not in (hand,hand-1)],
                                    device=device) for hand in (29,22)]
        self.stick = self.t([.075,0.,0.])

    def center(self,xyz,rot):
        com = xyz+(rot@self.local_com[...,None]).squeeze(-1)
        return (com*self.mass[None,:,None]).sum(1)/self.mass.sum()

    def feet(self,xyz,rot):
        return xyz[:,self.ankles]+rot[:,self.ankles]@self.foot_point

    def gap(self,xyz,rot,left):
        """Clearance between robot links, shaft, rim and floor.

        The rim is bounded by its circumscribed sphere during optimization.
        The independent MuJoCo check uses its actual ellipsoid.
        """
        origin = xyz.index_select(1,self.owner)
        r = rot.index_select(1,self.owner)
        a = origin+(r@self.a[...,None]).squeeze(-1)
        b = origin+(r@self.b[...,None]).squeeze(-1)
        i,j = self.i,self.j
        link = segments_sq(a.index_select(1,i), b.index_select(1,i),
                           a.index_select(1,j), b.index_select(1,j))
        link = torch.sqrt(link+1.e-10)-self.r[i]-self.r[j]
        idx = 22 if left else 29
        base = xyz[:,idx]+rot[:,idx]@self.stick
        spot = xyz[:,idx]+rot[:,idx]@self.spot
        top = torch.lerp(base,spot,.77)
        pick = self.gap_idx[int(left)]
        c,d = a.index_select(1,pick), b.index_select(1,pick)
        shaft = segments_sq(base[:,None],top[:,None],c,d)
        head = segments_sq(spot[:,None],spot[:,None],c,d)
        shaft = torch.sqrt(shaft+1.e-10)-self.r[pick]-.009
        head = torch.sqrt(head+1.e-10)-self.r[pick]-.135
        return torch.cat([link,shaft,head,spot[:,2:3]-.135],1)


def phases(planted):
    """Group consecutive contact frames without coupling separate footsteps."""
    index = np.zeros_like(planted, dtype=int)
    for j, on in enumerate(planted.T):
        edges = np.flatnonzero(np.diff(np.r_[False,on,False]))
        for a,b in zip(edges[::2],edges[1::2]):
            index[a:b,j] = (a+b-1)//2
    return index


def target_clearance(planted, initial):
    # Short flight between grounded foot plants needs room for a passing toe.
    from scipy.ndimage import distance_transform_edt
    out = initial.copy()
    for j in range(2):
        dist = distance_transform_edt(~planted[:,j])
        out[:,j] = np.minimum(.31,np.maximum(out[:,j],np.minimum(.095,dist*.034)))
    out[planted] = .0003
    return out


def clear_elbows(x):
    """Seed both elbows outside the ribs without lowering overhead arms."""
    y=x.clone()
    for j,s in ((21,1.),(28,-1.)):
        y[:,j+1]=s*(x[:,j+1]*s).clamp(.19,1.6)
        y[:,j+2]=x[:,j+2].clamp(-1.22,1.22)
        y[:,j+3]=x[:,j+3].clamp(-.72,1.93)
    return y


def recovering_clip(unconstrained,lo,hi):
    """A hard forward bound plus an inward derivative outside the interval."""
    clipped=unconstrained.clamp(lo,hi)
    return clipped,((unconstrained-clipped)/.08).square().sum(1).mean()


def stride_penalty(q,fps=25.):
    """Regularize horizontal back-projection spikes in single-view footage.

    Use soft limits on frame-to-frame speed and acceleration. Keep genuine
    sprints and leave vertical motion, swing speed and frame times intact.
    """
    speed=(q[1:,:2]-q[:-1,:2])*fps
    change=speed[1:]-speed[:-1]
    return ((speed.norm(dim=1)-6.15).relu().square().mean()*2.6+
            (change.norm(dim=1)-18./fps).relu().square().mean()*2.1)


def refine(r, array, left, iterations=750,recover=False,stride_weight=0.):
    """Solve for a joint trajectory with stationary support and finite contact.

    Gravity acts on the estimated COM in the flight intervals, without forcing
    a jump on a frame where no jump was observed.
    """
    x = r.t(array)
    xyz,rot = r.fk(x)
    foot = r.feet(xyz,rot)
    clearance = r.clearance(xyz,rot)
    plant = stance(foot.cpu().numpy(),clearance.cpu().numpy())
    on = r.t(plant)
    off = 1.-on
    bottom = r.t(target_clearance(plant,clearance.cpu().numpy()))
    mids = torch.as_tensor(phases(plant),device=r.device)
    jid = torch.arange(2,device=r.device)
    anchor = foot[mids,jid]
    edge = on[1:]*on[:-1]
    aerial = off.prod(1)
    arm = 21 if left else 28
    sign = 1 if left else -1
    start = x.clone()
    # Initialize the unobserved wrist about a grip that clears the torso.
    start[:,arm+1] = sign*(sign*start[:,arm+1]).clamp_min(.12)
    start[:,arm+2] *= .70
    start[:,arm+4] = -.34*sign
    start[:,arm+5] = .63
    start[:,arm+6] = .0
    start[:,[22,29]] += r.t([.09,-.09])
    start[:,[11,17]] *= .35
    start[:,[10,16]] *= .76
    start[:,18:21] *= .78
    start[:,[4,3]] *= .90
    if recover:
        start=clear_elbows(start)
    lo,hi = r.bounds.unbind(1)
    gain = r.t([.19,.19,.09,.45,.42,.55]+[.72,.62,.68,.97,.74,.36]*2+
               [.76,.50,.50]+[1.25,1.,1.,.98,.86,.95,.98]*2)
    # Different scales for the regularization and the numerical preconditioner.
    sig = r.t([.12,.11,.085,.25,.28,.35]+[.39,.32,.27,.5,.47,.4]*2+
              [.46,.31,.29]+[.52,.43,.58,.44,.8,.9,.7]*2)
    max_delta = r.t([.24,.24,.11,.16,.16,.23]+[.41,.28,.36,.46,.39,.24]*2+
                    [.29,.21,.18]+[.58,.46,.55,.56,.58,.56,.57]*2)
    delta = torch.zeros_like(x,requires_grad=True)
    up = r.t([0.,0.,1.])
    def bounded():
        q = start + gain*delta
        if recover:
            angles,barrier=recovering_clip(q[:,6:],lo+.006,hi-.006)
        else:
            angles,barrier=q[:,6:].clamp(lo+.006,hi-.006),0.
        return torch.cat([q[:,:6],angles],1),barrier
    def score(weights):
        q,barrier = bounded()
        pos,R = r.fk(q)
        z = r.clearance(pos,R)
        feet = r.feet(pos,R)
        support = feet[mids,jid]
        slip = (((feet[:,:,:2]-support[:,:,:2])/.015).square().sum(2)*on).sum(1).mean()
        slip += (((feet[1:,:,:2]-feet[:-1,:,:2])/.008).square().sum(2)*edge).sum(1).mean()
        place = (((feet[:,:,:2]-anchor[:,:,:2])/.13).square().sum(2)*on).sum(1).mean()
        tilt = (R[:,r.ankles,:,2]-up).square().sum(2)
        flat = (tilt*on).sum(1).mean()
        ground = ((z-.0003).square()*on).sum(1).mean()/.006**2
        lift = (((z-bottom)/.050).square()*off).sum(1).mean()
        swing = (((.023-z).relu()/.007).square()*off).sum(1).mean()
        fv = (feet[1:]-feet[:-1])*25.
        swing += .35*((fv.norm(dim=2)-7.).relu()).square().sum(1).mean()
        swing += .12*(fv[1:]-fv[:-1]).square().sum(2).mean()
        penetration = ((.001-z).relu()/.004).square().sum(1).mean()
        clear = r.gap(pos,R,left)
        collision = ((.007-clear).relu()/.009).square().sum(1).mean()
        vel = q[1:]-q[:-1]
        acc = vel[1:]-vel[:-1]
        smooth = ((vel/max_delta).square()).mean()*1.45
        smooth += ((acc/(max_delta*.32)).square()).mean()*2.1
        smooth += ((vel.abs()/max_delta-.91).relu().square()).sum(1).mean()*3.
        if stride_weight:
            smooth += stride_weight*stride_penalty(q)
        # Ground reaction direction, using the active sole as an approximate
        # centre of pressure. The unrestricted multi-contact fraction is low.
        com = r.center(pos,R)
        force = (com[2:]+com[:-2]-2.*com[1:-1])*625.+9.81*up
        count = on.sum(1,keepdim=True)
        cop = (feet*on[...,None]).sum(1)/count.clamp_min(1.)
        offset = (com-cop)[1:-1]
        tangent = force[:,:2]-force[:,2:]*offset[:,:2]/offset[:,2:].clamp_min(.36)
        sway = (tangent.square().sum(1)*(.15+.85*(count[1:-1,0]==1.).float())
                *(1.-aerial[1:-1])).mean()
        air = (force.square().sum(1)*aerial[1:-1]).mean()
        force_loss = .052*sway+.70*air+.12*((-force[:,2]).relu().square()).mean()
        force_loss += .007*(force[:,2] - 9.81).square().mean()
        force_loss += .18*((force[:,:2].norm(dim=1)-force[:,2]*.78).relu().square()).mean()
        force_loss += .22*(force[:,2]-27.).relu().square().mean()
        force_loss += .05*(force[:,:2].norm(dim=1)-12.).relu().square().mean()
        pose = ((q-x)/sig).square()
        fidelity = pose[:,:3].sum(1).mean()+.42*pose[:,3:6].sum(1).mean()
        fidelity += 1.7*pose[:,6:].mean()
        fidelity += .38*((pos[:,r.ankles,:2]-xyz[:,r.ankles,:2])/.16).square().mean()
        # Keep the racket away from the body in the waiting periods, while
        # retaining the detected arm motion for the subsequent stroke solve.
        spot,_ = r.target(pos,R,left)
        ready = ((.80-spot[:,2]).relu()/.24).square().mean()
        ready += ((spot[:,2]-1.78).relu()/.23).square().mean()
        return (fidelity + smooth + force_loss + .24*place + .94*lift + .25*ready + swing +
                weights[0]*(ground+penetration+7.*flat)+weights[1]*(1.+.45*stride_weight)*slip+
                weights[2]*collision+barrier)
    optimize(delta, score, iterations, initial=.032, stages=((.19,.075,.20),(.62,.37,.78),
             (2.1,1.05,2.1),(4.5,2.4,6.)))
    with torch.no_grad():
        q,_ = bounded()
        pos,R = r.fk(q)
        z = r.clearance(pos,R)
        spot,n = r.target(pos,R,left)
        metrics = dict(x=q, support=z, planted=on, feet=r.feet(pos,R), gap=r.gap(pos,R,left).min(1).values,
                       contact=spot, normal=n, com=r.center(pos,R))
        return {k:v.detach().cpu().numpy() for k,v in metrics.items()}


def optimize(delta, score, iterations, initial, stages):
    """First-order trajectory fitting with a progressively stiffer contact model."""
    opt = torch.optim.Adam([delta],lr=initial)
    for i in range(iterations):
        fraction = i/iterations
        stage = min(len(stages)-1,int(fraction*len(stages)))
        opt.param_groups[0]['lr'] = initial*(.013+.987*np.cos(np.pi*fraction*.50)**2)
        opt.zero_grad(set_to_none=True)
        loss = score(stages[stage])
        loss.backward()
        opt.step()
        if i%200==0 or i==iterations-1:
            print('loss',i,float(loss.detach()),flush=True)
    if not torch.isfinite(delta).all():
        raise RuntimeError("Invalid fitted G1 pose")


def metrics(a, fps=25):
    x,f,on = a['x'],a['feet'],a['planted']>.5
    v = np.linalg.norm(np.diff(f[:,:,:2],axis=0)*fps,axis=-1)
    gv = v[on[:-1]&on[1:]]
    feet = a['support']
    speed = np.linalg.norm(np.gradient(x[:,:2],axis=0)*fps,axis=1)
    return dict(peak_mps=float(speed.max()), p95_mps=float(np.quantile(speed,.95)),
                both_m=float(feet.min(1).max()), floor=float(feet.min()),
                plant_frames=int(on.sum()), air_frames=int((~on.any(1)).sum()),
                slide_mps=float(np.median(gv)), slide_p90=float(np.quantile(gv,.90)),
                min_gap=float(a['gap'].min()), overlaps=int((a['gap']<-.002).sum()))


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--source',type=Path,required=True)
    ap.add_argument('--fit',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--ids',type=int,nargs='+',default=[71])
    ap.add_argument('--steps',type=int,default=880)
    ap.add_argument('--device',default='cuda:0')
    ap.add_argument('--recover',action='store_true')
    cfg=ap.parse_args()
    torch.set_num_threads(1)
    cfg.out.mkdir(parents=True,exist_ok=False)
    from .mimic_motor import build
    m,d,w=build()
    rig=Body(m,w,cfg.device)
    for i in cfg.ids:
        key=f'point_{i:03d}'
        labels=json.loads((cfg.source/(key+'.json')).read_text())
        assert labels['split']=='train'
        for side in ('near','far'):
            stem=key+'_'+side
            x=np.load(cfg.fit/(stem+'.npz'))['x']
            out=refine(rig,x,labels[side]=='lin_dan',cfg.steps,recover=cfg.recover)
            np.savez_compressed(cfg.out/(stem+'.npz'),**out)
            stats=metrics(out)
            (cfg.out/(stem+'.json')).write_text(json.dumps(stats,indent=2))
            print(stem,json.dumps(stats),flush=True)


if __name__=='__main__':
    main()
