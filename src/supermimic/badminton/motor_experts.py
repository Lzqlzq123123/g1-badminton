"""Preview-routed whole-body corrections and focused on-policy practice."""
from __future__ import annotations

import torch
from torch import nn

from .motor_face import WIDTH as FACE_WIDTH


class GatedCorrection(nn.Module):
    """Mix 29-joint residuals using foot, jump and racket previews.

    The gate sees the command window expressed in the robot frame. All
    branches also receive full proprioception and the previous action.
    No event IDs, player IDs or future measured states are used.
    """
    preview=6*21+8+FACE_WIDTH

    def __init__(self,width,count):
        super().__init__()
        if not 2<=count<=8 or width<self.preview:
            raise ValueError('Use 2 to 8 experts and the full preview')
        self.count=count
        self.router=nn.Sequential(nn.Linear(self.preview,128),nn.SiLU(),nn.Linear(128,count))
        self.trunk=nn.Sequential(nn.Linear(width,512),nn.SiLU(),nn.Linear(512,256),nn.SiLU())
        self.readout=nn.Linear(256,count*29)
        nn.init.zeros_(self.readout.weight)
        nn.init.zeros_(self.readout.bias)

    def route(self,x):
        return self.router(x[...,-self.preview:]).softmax(-1)

    def forward(self,x):
        corrections=self.readout(self.trunk(x)).unflatten(-1,(self.count,29))
        return (self.route(x).unsqueeze(-1)*corrections).sum(-2)


def practice_mask(age,iteration,fraction,period):
    """Stagger short practice across a subset of worlds, leaving the rest long."""
    if not 0.<=fraction<=1. or period<1:
        raise ValueError('Invalid practice fraction or number of rollouts')
    row=torch.arange(len(age),device=age.device)
    return (row<round(fraction*len(age))) & ((row%period)==iteration%period) & (age>0)


@torch.no_grad()
def finish_rollout(env,iteration,fraction,period,reward,values,done,bootstrap,gamma):
    """Bootstrap through the real final state before changing practice starts."""
    from .deadline import advantage
    gae=advantage(reward,values,done,bootstrap,gamma=gamma)
    if fraction:
        env.reset(practice_mask(env.age,iteration,fraction,period),practice=True)
    return gae


def burst_stats(v,target,fallen):
    """Per-tick tracking counts within the sampled rollouts, including failures."""
    speed=target[:,:2].norm(dim=-1)
    fast=speed>=2.5
    along=(v[:,:2]*target[:,:2]).sum(1)/speed.clamp_min(.1)
    along=torch.where(fast & ~fallen,along,0.)
    return torch.stack([torch.ones_like(speed).sum(),fast.sum(),
                        (fast & (along>=.8*speed)).sum(),along.sum(),(fast*speed).sum()])


def summarize(rows):
    n,fast,success,along,goal=rows.double().sum(0).tolist()
    return dict(fast_frames=int(fast),training_fast_fraction=fast/n,
                training_fast_match=success/fast if fast else None,
                training_along_ratio=along/goal if goal else None)
