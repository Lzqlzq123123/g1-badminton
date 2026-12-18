"""Continuous placement and timing conditional on a tactical action.

The policy requests changes to the other player's interception opportunity.
It cannot set a shuttle state. The training surrogate linearizes the inverse
flight, while the full simulation must solve and execute a motor command.
"""
from __future__ import annotations

import math

import torch
from torch import nn


def adjust_velocity(velocity,inverse,arrival,offset,change):
    """Differentiate x_end = x_start + flight(v, t) in position and time."""
    delta=change[:,:3]-offset-arrival*change[:,3:4]
    return velocity+torch.bmm(inverse,delta.unsqueeze(-1)).squeeze(-1)


class Placement(nn.Module):
    """Gaussian action in pre-tanh space with separate weights per opponent."""
    def __init__(self,width,actions,scale=1.):
        super().__init__()
        if not 0.<scale<=2.:
            raise ValueError('Invalid placement range')
        self.register_buffer('choices',torch.arange(actions),persistent=False)
        self.register_buffer('bounds',scale*torch.tensor([.17,.155,.122,.066]),persistent=False)
        self.heads=nn.ModuleList()
        for _ in range(2):
            head=nn.Sequential(nn.Linear(width+actions,128),nn.SiLU(),
                               nn.Linear(128,96),nn.SiLU(),nn.Linear(96,4))
            nn.init.orthogonal_(head[-1].weight,.022)
            nn.init.zeros_(head[-1].bias)
            self.heads.append(head)
        self.log_std=nn.Parameter(torch.full((2,4),-.95))

    def forward(self,x,side,action):
        features=torch.cat((x,(action[:,None]==self.choices).to(x.dtype)),dim=1)
        a,b=(head(features) for head in self.heads)
        mean=1.2*torch.tanh(torch.where(side[:,None].bool(),b,a)/1.2)
        return mean,self.log_std[side].clamp(-2.1,-.42)

    def displacement(self,raw):
        return raw.tanh()*self.bounds

    @staticmethod
    def density(mean,log_std,z):
        # Store the sampled latent action. The transform's Jacobian cancels
        # exactly in PPO's old/new density ratio for the same observation.
        normalized=(z-mean)*torch.exp(-log_std)
        return (-.5*(normalized.square()+math.log(2.*math.pi))-log_std).sum(-1)

    @torch.no_grad()
    def sample(self,x,side,action):
        mean,s=self(x,side,action)
        z=mean+s.exp()*torch.randn_like(mean)
        return z,self.density(mean,s,z)

    def statistics(self,x,side,action,raw):
        mean,s=self(x,side,action)
        entropy=(s+.5*(1.+math.log(2.*math.pi))).sum(-1)
        return self.density(mean,s,raw),entropy,mean.square().sum(-1)
