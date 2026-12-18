"""Optional feedback re-planning when a short shooting window diverges."""
from __future__ import annotations

import numpy as np


def departure(ref,trial):
    """Largest short-term pelvis, height or lean deviation in metre equivalents.

    Extrapolate *relative* planar drift one braking interval into the future.
    The 0.24 s term is a predictor, never a force applied to the robot.
    """
    if ref.ndim!=2 or ref.shape[1]!=71 or trial.shape!=ref.shape or len(ref)<2:
        raise ValueError('Incompatible G1 trajectories')
    dx=trial-ref
    planar=np.linalg.norm(dx[:,:2]+.24*dx[:,36:38],axis=1)
    cosine=np.abs((trial[:,3:7]*ref[:,3:7]).sum(1)).clip(0.,1.)
    rotation=.52*np.sqrt(1.-cosine**2)
    return float(np.max([planar,rotation,np.abs(dx[:,2])]))


def rescue(ref,first,limit,alternative):
    """Compare two nonlinear rollouts from the same initial state and clock."""
    before=departure(ref,first['X'])
    if before<limit:
        return first,None
    second=alternative()
    after=departure(ref,second['X'])
    cheaper=second['cost']<first['cost']*.973 and after<=before*1.03
    safer=after<before*.72 and second['cost']<first['cost']*1.09
    accepted=bool(cheaper or safer)
    report=dict(original_m=before,alternative_m=after,original_cost=float(first['cost']),
                alternative_cost=float(second['cost']),accepted=accepted)
    return (second if accepted else first),report


class DriftCost:
    """Penalize projected drift relative to a moving reference, in tangent coordinates.

    The lookahead matches departure(). Hip velocity is relative to the requested
    stride. A planned sprint with correct braking incurs no extra penalty.
    """
    def __init__(self,weight):
        if not 0.<weight<=150.:
            raise ValueError('Invalid drift cost')
        self.precision=weight**2

    def __call__(self,delta,H=None,grad=None):
        z=delta[...,:2]+.24*delta[...,35:37]
        w=np.full(z.shape[-2],self.precision)
        w[-1]*=5.
        if H is not None:
            for s,a in ((0,1.),(35,.24)):
                grad[:,s:s+2]+=a*w[:,None]*z
                for t,b in ((0,1.),(35,.24)):
                    H[:,s,t]+=a*b*w
                    H[:,s+1,t+1]+=a*b*w
        return w*np.sum(z*z,axis=-1)


def protect(ref,actual,threshold):
    """Guard a strike when the pelvis is already falling behind or overshooting."""
    if not threshold:
        return False
    delta=actual-ref
    return bool(max(np.linalg.norm(delta[:2]+.24*delta[36:38]),abs(delta[2]))>=threshold)
