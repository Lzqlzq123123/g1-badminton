"""Geometry of candidate returns and training feedback from measured rallies.

Only the public last impact and the hitter's planned destination enter the
actor. Scoring uses the actual receiver selected *after* flight integration.
"""
import torch
from torch import nn


def table(book):
    """One bank per side, current stroke and last observed opposing stroke."""
    side=torch.arange(2,device=book.root.device)
    receiver=(1-side)[:,None,None]
    target=book.root[receiver,book.dest]
    old=book.root.flip(0)
    delta=target[:,:,None]-old[:,None,:,None]
    d=delta.norm(dim=-1)
    run=torch.stack([d/3.,delta[...,0]/3.,delta[...,1]/2.,
                     (d>=2.35).float(),(d<.65).float()],-1)
    run=torch.cat([run,torch.zeros_like(run[:,:,:1])],2)
    y=target[...,1]
    t=book.duration
    f=book.family
    shot=torch.stack([target[...,0].abs()/5.,y/2.,y.abs()/2.,t-1.,
                      (t<.67).float(),(t>1.28).float(),book.velocity.norm(dim=-1)/35.,
                      (f==1).float(),(f==2).float(),(f==4).float(),(f==5).float()],-1)
    return torch.cat([run,shot[:,:,None].expand(-1,-1,run.shape[2],-1,-1)],-1).clamp(-3.,3.)


def lookup(routes,x,side):
    s=routes.shape[1]
    # Mirror the two categories produced by Catalogue.encode. No simulator
    # movement, recovery phase or availability mask is read at action time.
    current=x[:,13:13+s].argmax(1)
    known,index=x[:,13+s:13+2*s].max(1)
    return routes[side,current,torch.where(known>0.,index,s)]


class Geometry(nn.Module):
    def __init__(self,width,actions,features):
        super().__init__()
        n=(width-28)//2
        if (width!=28+2*n or n<1 or features.shape!=(2,n,n+1,actions,16)
                or not torch.isfinite(features).all()):
            raise ValueError('Incompatible shot features')
        self.register_buffer('routes',features.detach().clone())
        self.heads=nn.ModuleList()
        for _ in range(2):
            head=nn.Sequential(nn.Linear(width,64),nn.SiLU(),nn.Linear(64,16))
            nn.init.zeros_(head[-1].bias)
            nn.init.zeros_(head[-1].weight)
            self.heads.append(head)

    def forward(self,x,side):
        coeff=torch.where(side.bool()[:,None],self.heads[1](x),self.heads[0](x))
        bias=torch.bmm(lookup(self.routes,x,side),coeff[:,:,None]).squeeze(2)
        return 3.*(bias/3.).tanh()


def pressure(goal,actual,side,d,dt,skip):
    """Correct under- or over-representation of long runs and quick replies.

    The first 16 cells in g1_patterns are time x displacement. Each marginal
    is a two-class log frequency ratio with a separate target for each hitter.
    """
    rates=torch.stack([goal[:,:16],actual[:,:16]]).reshape(2,2,4,4)
    freq=torch.stack([rates[:,:,:,3].sum(-1),rates[:,:,0,:].sum(-1)],-1).clamp(0.,1.)
    binary=torch.cat([1.-freq,freq],-1)
    ratio=torch.log((binary[0]+.012)/(binary[1]+.012)).clamp(-2.,2.5)
    far=(d>=2.35).long()*2
    fast=(dt<.67).long()*2+1
    score=ratio[side,far]+.82*ratio[side,fast]
    return torch.where(skip,0.,score.clamp(-3.,3.))
