"""Duration of active footwork between receptions in the tactical simulator.

The receiver supplies a slot only after shuttle integration. For reduced
self-play its nominal hip track estimates activity. This is training data,
never a replacement for measurements on the native 29-motor court.
"""
from __future__ import annotations

import json

import numpy as np
import torch


def profile(xy,lead):
    """Cumulative time on approach and through each tick of the recovery."""
    if (xy.ndim!=2 or xy.shape[1]!=2 or len(xy)<25 or
            not 0<lead<len(xy) or not np.isfinite(xy).all()):
        raise ValueError('Expected at least 240 ms of a solved 100 Hz reference')
    i=np.clip(np.arange(len(xy)-1)-12,0,len(xy)-25)
    speed=np.linalg.norm(xy[i+24]-xy[i],axis=1)/.24
    # Net translation avoids paying for in-place foot shaking. Keep separate
    # channels for time in motion, ground covered, and short fast runs.
    level=np.stack([np.clip((speed-.25)/.72,0.,1.),np.clip(speed/2.65,0.,1.),
                    np.clip((speed-1.5)/1.18,0.,1.)],1)
    return np.cumsum(level,axis=0)[lead-1:]*.01


def read(path):
    meta=json.loads((path/'metrics.json').read_text())
    with np.load(path/'control.npz') as data:
        if not np.all(data['steps']==20) or len(data['q'])!=meta['lead']+meta['follow']+1:
            raise ValueError('Expected one complete 100 Hz skill')
        return data['q'][:,:2],meta['lead']


class Coverage:
    def __init__(self,plans,device):
        if len(plans)!=2 or len(plans[0])!=len(plans[1]) or not plans[0]:
            raise ValueError('Provide the two equally sized receiving books')
        self.slots=len(plans[0])
        self.seconds=torch.tensor([[j*.01 for _,j in row]for row in plans],
                                    device=device,dtype=torch.float32)
        self.max_tick=max(len(x)-j-1 for row in plans for x,j in row)
        totals=np.empty((2,self.slots,self.max_tick+1,3))
        for i,row in enumerate(plans):
            for k,(xy,lead) in enumerate(row):
                curve=profile(xy,lead)
                totals[i,k]=curve[np.minimum(np.arange(self.max_tick+1),len(curve)-1)]
        self.approach=torch.tensor(totals[:,:,0],dtype=torch.float32,device=device)
        self.recovery=torch.tensor(totals-totals[:,:,:1],dtype=torch.float32,device=device)

    def credit(self,side,previous,age,flight,done):
        player=1-side
        slot=flight[:,0].long()
        elapsed=age+flight[:,1]
        valid=((previous>=0)&(previous<self.slots)&(slot>=0)&(slot<self.slots)&(~done)
               &torch.isfinite(elapsed)&(flight[:,1]>0.)&(age>0.))
        slot=slot.clamp(0,self.slots-1)
        old=previous.clamp(0,self.slots-1)
        lead=self.seconds[player,slot]
        valid=valid&(elapsed>=lead-1.e-5)
        elapsed=torch.where(valid,elapsed,1.)
        # At the new run-up the previous recovery is superseded. After its
        # end, the unused seconds count in the denominator as standing time.
        tick=((elapsed-lead)*100.).clamp(0.,float(self.max_tick))
        k=tick.long()
        a=self.recovery[player,old,k]
        b=self.recovery[player,old,(k+1).clamp_max(self.max_tick)]
        total=self.approach[player,slot]+torch.lerp(a,b,(tick-k)[:,None])
        fraction=(total/elapsed[:,None]).clamp(0.,1.)*valid[:,None]
        reward=.46*fraction[:,0]+.30*fraction[:,1]+.24*fraction[:,2]
        stats=torch.cat([valid.float().sum().view(1),fraction.sum(0)])
        return reward,stats
