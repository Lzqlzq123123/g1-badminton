"""CPU execution of the Warp swing policy against native MuJoCo sensors."""
from __future__ import annotations

from copy import deepcopy

import mujoco
import numpy as np
import torch

class Anchored(torch.nn.Module):
    """Wider action space with an unchanged (frozen) deterministic prior."""
    def __init__(self,base,ratio):
        super().__init__()
        self.base=base.requires_grad_(False)
        self.delta=deepcopy(base).requires_grad_(True)
        torch.nn.init.zeros_(self.delta[-1].weight)
        torch.nn.init.zeros_(self.delta[-1].bias)
        self.register_buffer('ratio',ratio)

    def forward(self,x):
        # The previous command is part of the observation in normalized
        # units. Convert it to the old coordinates for the frozen teacher.
        previous=(x[:,128:157]/self.ratio).clamp(-1.,1.)
        original=torch.cat((x[:,:128],previous,x[:,157:]),1)
        prior=self.base(original)
        scaled=torch.atanh((prior.tanh()*self.ratio).clamp(-.999999,.999999))
        return torch.where(self.ratio==1.,prior,scaled)+self.delta(x)


@torch.no_grad()
def expand(model,old_scale,new_scale):
    old,new=[torch.as_tensor(x,device=model.logstd.device,dtype=model.logstd.dtype)
             for x in (old_scale,new_scale)]
    if (old.shape!=(29,) or new.shape!=(29,) or isinstance(model.actor,Anchored)
        or not (torch.isfinite(new)&(new>=old)&(old>0.)).all()):
        raise ValueError('Expected a plain policy and 29 positive, non-decreasing action scales')
    ratio=old/new
    model.actor=Anchored(model.actor,ratio)
    model.logstd.add_(ratio.log())
    return model


def restore(state):
    from .motor_ppo import Residual
    c=state['config']
    model=Residual(c['width'])
    if c.get('anchor'):
        expand(model,torch.ones(29),torch.ones(29))
    model.load_state_dict(state['policy'])
    return model


def hit_report(requests,hits):
    """Keep intent and measurement separate, including unfulfilled requests."""
    used=set()
    rows=[]
    for request in requests:
        best=min(((abs(hit['time']-request['last']*.01),i) for i,hit in enumerate(hits)
                  if hit['side']==request['side'] and i not in used),default=(np.inf,None))
        gap,index=best
        error=None
        if gap<=.045:
            used.add(index)
            error=float(np.linalg.norm(np.subtract(hits[index]['outgoing'],request['outgoing'])))
        rows.append(dict(request,velocity_error=error,contact=index if error is not None else None))
    return rows


def vector(a):
    return torch.as_tensor(a,dtype=torch.float32).reshape(1,-1)


class SwingActor:
    """One fixed policy instance per arm. All swing history is point-local."""
    def __init__(self,player,actor,scale,lead,extra):
        self.p=player
        self.d=mujoco.MjData(player.m)
        self.actor=actor.eval()
        self.scale=np.asarray(scale,dtype=float)
        self.lead=lead
        self.extra=extra

    @classmethod
    def load(cls,p,file):
        state=torch.load(file,weights_only=True,map_location='cpu')
        c=state['config']
        if c.get('bridge_version')==1:
            from .g1_bridge_native import BridgeActor
            return BridgeActor(p,state)
        if c['hand']!=p.hand:
            raise ValueError('Policy is for a different racket hand')
        if c['width']!=189 or np.shape(c['action_scale'])!=(29,):
            raise ValueError('Expected a swing policy with 189 observations and 29 motors')
        model=restore(state)
        return cls(p,model.actor,c['action_scale'],c['lead'],c['extra'])

    def pose(self,q,sign):
        d=self.d
        d.qpos[:]=q
        mujoco.mj_fwdPosition(self.p.m,d)
        axis=d.site_xmat[self.p.site].reshape(3,3)[:,2]*sign
        return vector(d.site_xpos[self.p.site]+.017*axis),vector(axis)

    def start(self,begin,end,aim):
        if end-begin!=self.lead:
            raise ValueError('Swing lead must match the learned observation window')
        return Stroke(self,begin,end,aim)


class Stroke:
    def __init__(self,policy,begin,end,aim):
        self.policy=policy
        self.begin,self.end=begin,end
        p=policy.p
        self.sign=p.plan['hits'][end,0]
        if not abs(self.sign)==1.:
            raise ValueError('Missing racket orientation')
        self.nominal,self.normal=policy.pose(p.nom[end],self.sign)
        self.aim=tuple(map(vector,(aim.position,aim.incoming,aim.outgoing)))
        self.previous=torch.zeros((1,29))
        self.count=0

    @torch.inference_mode()
    def step(self,j,measured):
        from .g1_swing_warp import inputs
        policy=self.policy
        p=policy.p
        if j!=p.step or j!=self.begin+self.count or j>=self.end+policy.extra:
            raise ValueError('Stale or duplicate policy tick')
        spot,axis=policy.pose(p.d.qpos,self.sign)
        x,_=inputs(vector(p.d.qpos),vector(p.d.qvel),vector(p.nom[j]),vector(p.speed[j]),
                   self.previous,spot,axis,self.nominal,self.normal,*self.aim,
                   vector(measured),self.end-j)
        self.previous=policy.actor(x).tanh()
        delta=self.previous[0].numpy()*policy.scale
        if not np.isfinite(delta).all():
            raise FloatingPointError('Invalid neural swing')
        # Player.control adds the regular feedback and enforces servo limits.
        # This method never changes q, v, a shuttle state or another motor tick.
        p.u[j]+=delta
        self.count+=1
        return delta
