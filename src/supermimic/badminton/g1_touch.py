"""Soft forecourt exchanges in the tactical simulator and on the live court."""
from __future__ import annotations

import numpy as np
import torch


def net_mask(p,v,end_x,seconds):
    """A short placement must also pass the native swing speed check.

    The same expression operates on the NumPy action catalogue and the
    Torch batch of observed flights. It never reads the requested family.
    """
    return ((abs(p[...,0])<2.55)&(abs(end_x)<2.55)&(seconds<=1.08)
            &((v*v).sum(-1)<81.)&(v[...,2]<5.))


def short_intervals(old,start,end,fast):
    """Offer two low timings, preserving the original third release.

    'fast' solves for a positive local net margin. Exact eligibility is
    subsequently evaluated using the flight integrator on every option.
    """
    if old.shape[-1]!=3:
        raise ValueError('Expected three durations per receiver')
    front=(abs(start[...,0])<2.55)&(abs(end[...,0])<2.55)&(start[...,2]<=1.43)
    t=old.copy()
    t[...,0]=np.where(front,fast+.019,t[...,0])
    t[...,1]=np.where(front,fast+.085,t[...,1])
    return t


def net_credit(soft,flight,done):
    """Reward controllable net replies at the observed exit speed.

    Flight columns 9 and 12 are depth at unreturned landing and clearance
    above the net, including the cork radius. Faults earn no rally credit.
    """
    depth=flight[:,9].abs()
    clearance=flight[:,12]
    weight=torch.exp(-((clearance-.094)/.16).square()
                     -((depth-1.92).clamp_min(0.)/.94).square())
    kept=soft & (~done) & (flight[:,8]>.5) & (clearance>0.)
    return torch.where(kept,weight,0.)


def tight_mask(flight):
    """Same projected depth and net margin test as the full-court evaluator."""
    if flight.ndim!=2 or flight.shape[1]<13:
        raise ValueError('The flight profile must include net clearance')
    x,y,z=flight[:,9:12].unbind(-1)
    height=flight[:,12]
    return ((flight[:,8]>.5)&(height>0.)&(height<=.20)&(x.abs()>0.)&(x.abs()<=1.98)
            &(y.abs()<=2.59)&(z<=.0131))
