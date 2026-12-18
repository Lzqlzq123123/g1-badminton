"""Bounded adaptation of running and braking on a frozen 29-joint controller."""
from __future__ import annotations

import torch
from torch import nn

from .motor_face import WIDTH


def running_features(x):
    """Recover court-plane velocity from the pelvis-local preview and gravity.

    The first four requested velocity differences come from the same clip at
    0, 100, 220, 400 ms. The current speed keeps the controller active while
    braking even when the upcoming target has already stopped.
    """
    window=x[..., -WIDTH-8-126:-WIDTH-8].unflatten(-1,(6,21))[...,:4,:]
    down=x[...,None,1:4]
    def flat(v):
        return v-down*(down*v).sum(-1,keepdim=True)
    moving=flat(x[...,None,4:7]/.45)
    change=flat(window[...,3:6]/.46)
    requested=change+moving
    speed=torch.cat((moving,requested),-2).square().sum(-1).amax(-1,keepdim=True).sqrt()
    gate=((speed-.84)/1.53).clamp(0.,1.)
    jump=x[..., -WIDTH-5:-WIDTH-4]
    keep=(1.-3.*(jump.clamp_min(0.).sqrt()-.04)).clamp(0.,1.)
    cues=torch.cat((requested*.36,change*.38),-1).flatten(-2).clamp(-3.,3.)
    return gate*keep,cues


class Run(nn.Module):
    def __init__(self,width):
        super().__init__()
        if width<68+126+8+WIDTH:
            raise ValueError('Full stride and racket preview required')
        self.net=nn.Sequential(nn.Linear(width+24,320),nn.ELU(),nn.Linear(320,192),
                               nn.ELU(),nn.Linear(192,128),nn.ELU(),nn.Linear(128,29))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        self.register_buffer('scale',torch.tensor(
            [.38,.27,.31,.38,.3,.23]*2+[.27,.18,.22]+[.12]*14),persistent=False)

    def forward(self,x):
        gate,cues=running_features(x)
        raw=self.net(torch.cat((x,cues),-1))
        return gate*self.scale*(raw/self.scale).tanh()
