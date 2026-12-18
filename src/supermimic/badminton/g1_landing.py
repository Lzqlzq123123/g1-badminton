"""Touchdown correction from two measured horizontal centre-of-mass errors.

Only upcoming reference poses and velocities change. No forces, resets or
state overrides are used on the live court.
"""
import mujoco
import numpy as np


def centre(model,q,v):
    data=mujoco.MjData(model)
    data.qpos[:]=q
    data.qvel[:]=v
    mujoco.mj_fwdPosition(model,data)
    mujoco.mj_fwdVelocity(model,data)
    mujoco.mj_subtreeVel(model,data)
    root=model.body('near/pelvis').id
    return np.r_[data.subtree_com[root,:2],data.subtree_linvel[root,:2]]


def landing_path(position,velocity,n,gain,projection):
    """Planar support offset, held through touchdown, then eased to zero."""
    if n<48 or not 0.<=gain<=2. or not 0.<=projection<=.8:
        raise ValueError('Invalid recovery window')
    delta=gain*(np.asarray(position)+projection*np.asarray(velocity))
    if delta.shape!=(2,) or not np.isfinite(delta).all():
        raise ValueError('Invalid CoM observations')
    delta=delta*(.14/max(.14,np.linalg.norm(delta)))
    t=np.arange(n)*.01
    hold=min(.285,.28*t[-1])
    end=t[-1]-.05
    phase=np.clip((t-hold)/(end-hold),0.,1.)[:,None]
    weight=1.-phase**3*(10.-15.*phase+6.*phase**2)
    derivative=-30.*phase**2*(1.-phase)**2/(end-hold)
    return weight*delta,derivative*delta


def shift(balance,position,velocity,gain,projection):
    p=balance.p
    window=slice(p.step,p.free)
    dx,dv=landing_path(position,velocity,p.free-p.step,gain,projection)
    p.nom[window,:2]+=dx
    p.speed[window,:2]+=dv
    balance.obj.X[window,:2]=p.nom[window,:2]
    balance.obj.X[window,36:38]=p.speed[window,:2]
    return dx[0]


def place(balance,gain,projection,threshold=0.):
    p=balance.p
    current=centre(p.m,p.d.qpos,p.d.qvel)
    goal=centre(p.m,p.nom[p.step],p.speed[p.step])
    delta=current-goal
    displacement=np.linalg.norm(delta[:2]+projection*delta[2:])
    applied=np.zeros(2)
    if displacement>=threshold:
        applied=shift(balance,delta[:2],delta[2:],gain,projection)
    return dict(position=delta[:2].tolist(),velocity=delta[2:].tolist(),
                displacement=float(displacement),shift=applied.tolist())


class Landing:
    """One support check per eligible impact, with temporary MPC settings."""
    def __init__(self,projection,threshold,preview=None,*,all_strokes=False):
        self.all_strokes=all_strokes
        if not 0.<projection<=.8 or not 0.<=threshold<.14:
            raise ValueError('Invalid landing correction')
        if preview is not None:
            horizon,commit,loops=preview
            if not (1<=commit<=horizon<=150 and 1<=loops<=20):
                raise ValueError('Invalid landing MPC settings')
        self.projection=projection
        self.threshold=threshold
        self.preview=preview
        self.count=0
        self.active={}

    def observe(self,count,requests,balances,*,issued='sequential'):
        for side,(stop,previous) in list(self.active.items()):
            b=balances[side]
            if b.p.step>=stop:
                b.horizon,b.commit,b.loops=previous
                del self.active[side]
        if self.count==count:
            return
        self.count=count
        # Legacy callers supply a list with one request per contact. Live
        # matches pass the index for this flight or None for a passive touch.
        index=count-1 if issued=='sequential' else issued
        if index is None or not 0<=index<len(requests):
            return
        shot=requests[index]
        if not self.all_strokes and shot['stroke']!='Jump Smash':
            return
        side=shot['who']
        b=balances[side]
        if b.p.free-b.p.step<48:
            return
        data=place(b,1.,self.projection,self.threshold)
        if self.preview and np.linalg.norm(data['shift'])>0.:
            previous=self.active[side][1] if side in self.active else (b.horizon,b.commit,b.loops)
            self.active[side]=(b.p.free,previous)
            b.horizon,b.commit,b.loops=self.preview
            data['preview']=self.preview
        shot['landing']=data
