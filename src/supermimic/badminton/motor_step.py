"""Video-derived step timing for the residual G1 PPO controller.

The reward is evaluated from motor-driven foot geometry in MuJoCo Warp.
It never modifies state, contacts, actions, or the reference clip.
"""
from __future__ import annotations

import torch


def goals(centres,sole,last):
    """Identify a travelling foot relative to its grounded partner at 50 Hz."""
    n=len(centres)
    t=torch.arange(n,device=centres.device)
    if (not n or centres.shape!=(n,2,3) or sole.shape!=(n,2) or last.shape!=(n,)
            or last.dtype!=torch.long or (last<t).any() or (last>=n).any()
            or (last[last]!=last).any() or (last[1:]<last[:-1]).any()
            or not torch.isfinite(centres).all() or not torch.isfinite(sole).all()):
        raise ValueError('Need chronologically grouped foot references at 50 Hz')
    boundaries=torch.cat((t[:1]==0,last[1:]!=last[:-1]))
    first=torch.where(boundaries,t,0).cummax(0).values
    # A central interval reduces jitter in the monocular ankle estimate.
    i=torch.maximum(t-4,first)
    j=torch.minimum(t+4,last)
    shift=centres[j,:,:2]-centres[i,:,:2]
    velocity=50.*shift/(j-i).clamp_min(1)[:,None,None]
    speed=velocity.norm(dim=-1)
    distance=shift.norm(dim=-1)
    fade=torch.minimum(t-first,last-t).clamp(max=2)*.5
    support=(1.-(sole.flip(1)-.012)/.042).clamp(0.,1.)
    relative=((speed-speed.flip(1)-.34)/1.31).clamp(0.,1.)
    gate=((distance-.15)/.25).clamp(0.,1.)*support*relative*fade[:,None]
    # Soft minimum for a long step. Stop rewarding ever higher knees.
    height=torch.maximum(sole.clamp(0.,.146),(.024+.119*distance).clamp_max(.103))
    return torch.cat((gate[...,None],height[...,None],velocity),dim=-1)


def credit(q,centres,previous,sole,ref,goal):
    """Match swing phase, support and velocity without rewarding a stationary hop."""
    speed=50.*(centres[:,:,:2]-previous[:,:,:2])
    lag=(speed-goal[:,:,2:]).square().sum(-1)
    height=sole-goal[:,:,1]
    raised=1./(1.+(height/.048).square())
    tracking=1./(1.+lag/1.42**2)
    slow=1./(1.+speed.square().sum(-1)/.64**2)
    planted=slow.flip(1)/(1.+(sole.flip(1)/.027).square())
    travel=1./(1.+(q[:,:2]-ref[:,:2]).square().sum(-1)/.46**2)
    # High speed close to the floor carries a scuff cost even if foot
    # translation would otherwise match the desired path.
    scuff=(1.-slow)/(1.+(sole.clamp_min(0.)/.019).square())
    step=(.44*raised+.33*tracking+.23*planted)*(.35+.65*planted)
    return (goal[:,:,0]*(travel[:,None]*step-.22*scuff)).sum(1)


class Anchor:
    """KL from the frozen controller with shared exploration variance.

    Re-evaluate the running residual on a subsample of this rollout. The
    variance is detached to avoid making exploration noisier for credit.
    """
    def __init__(self,observations,weight,teacher=None):
        if (observations.ndim!=2 or not len(observations) or not 0.<weight<=.1):
            raise ValueError('Need a rollout and a positive KL coefficient')
        self.x=observations.detach()
        self.weight=weight
        self.teacher=teacher
        self.values=[]

    def __call__(self,model):
        idx=torch.randint(len(self.x),(min(len(self.x),2048),),device=self.x.device)
        delta=model.run(self.x[idx])
        scale=model.logstd.detach().clamp(-2.7,-.55).exp()
        divergence=.5*(delta/scale).square().sum(1).mean()
        self.values.append(divergence.detach())
        loss=self.weight*divergence
        return loss if self.teacher is None else loss+self.teacher(model)

    def mean_kl(self):
        return float(torch.stack(self.values).mean())
