"""Shape planar position commands of an imitation policy, without retiming clips.

The fitted target, reward and observed states remain the original unfiltered
data. This offline preview is for a known motion request, never an observation
of a future shuttle flight or an opponent trajectory.
"""
from __future__ import annotations

from copy import copy

import numpy as np
from scipy.linalg import solveh_banded
import torch


def request(xy,seconds,lead):
    """Robust minimum-acceleration fit at 50 Hz with optional bounded feedforward."""
    y=np.asarray(xy,dtype=np.float64)
    if (y.ndim!=2 or y.shape[1]!=2 or len(y)<3 or not np.isfinite(y).all()
            or not 0.<=seconds<=.16 or not 0.<=lead<=.16):
        raise ValueError('Expected finite 50 Hz XY targets and response times in [0,.16]')
    z=y.copy()
    if seconds:
        # Minimise weighted position error plus tau^4 times squared acceleration.
        # Use the same robust weights on both axes to preserve court symmetry.
        strength=(50.*seconds)**4
        d=np.zeros((3,len(y)))
        d[0,:-2]+=strength
        d[0,1:-1]+=4.*strength
        d[0,2:]+=strength
        d[1,:-2]-=2.*strength
        d[1,1:-1]-=2.*strength
        d[2,:-2]=strength
        for _ in range(4):
            weights=(1.+np.sum(((z-y)/.126)**2,axis=1))**-.5
            system=d.copy()
            system[0]+=weights
            z=solveh_banded(system,y*weights[:,None],lower=True)
    if lead:
        k=np.arange(len(y))
        # Average velocity over the next 100 ms. Shrink the lead at the last
        # stance and when the athlete is making only a small adjustment.
        forward=(z[np.minimum(k+5,len(y)-1)]-z)*10.
        speed=np.linalg.norm(forward,axis=1,keepdims=True)
        gate=np.clip((speed-.46)/1.33,0.,1.)
        z=z+gate*(.34*np.tanh(lead*speed/.34)/np.maximum(speed,.46))*forward
    return z


def condition(motion,seconds,lead):
    """Create a separate motion request and preserve original geometry for scoring."""
    q=motion.q
    ends=motion.ref.motion_ends.detach().cpu().tolist()
    if not ends or ends[-1]!=len(q) or any(b-a<3 for a,b in zip([0]+ends,ends)):
        raise ValueError('Incorrect motion boundaries')
    pos=q[:,:2].detach().cpu().double().numpy()
    paths=[request(pos[a:b],seconds,lead) for a,b in zip([0]+ends,ends)]
    target=torch.as_tensor(np.concatenate(paths),dtype=q.dtype,device=q.device)
    velocity=torch.as_tensor(np.concatenate([np.gradient(p,axis=0)*50. for p in paths]),
                             dtype=q.dtype,device=q.device)
    motion.command_q=q.clone()
    motion.command_q[:,:2]=target
    motion.command_v=motion.v.clone()
    motion.command_v[:,:2]=velocity
    motion.command_ref=copy(motion.ref)
    motion.command_ref.root_pos_w=motion.command_q[:,:3]
    motion.command_ref.root_lin_vel_w=motion.command_v[:,:3]
    if hasattr(motion,'markers'):
        markers=motion.markers.clone()
        markers[:,:2]=target
        markers[:,3:5]=velocity
        for offset in (6,9,12):
            markers[:,offset:offset+2]+=target-q[:,:2]
        motion.command_markers=markers
