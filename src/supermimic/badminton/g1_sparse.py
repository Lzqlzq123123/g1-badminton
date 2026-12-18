"""Temporally sparse Jacobians for short feedback corrections.

The nominal trajectory must be an existing, continuous forward shoot with
the same actuator commands and recoil. Derivatives give a search direction
only. All candidates and accepted controls keep every MuJoCo substep.
"""
import numpy as np


def select(states,impulse,steps,stride):
    n = len(steps)
    if (stride not in (1,2,3,4) or not n or states.shape!=(n+1,71)
            or impulse.shape!=(n,35) or steps.shape!=(n,)):
        raise ValueError('Expected a contiguous G1 balance window and stride 1 to 4')
    keep = np.zeros(n,bool)
    keep[::stride] = True
    keep[:2] = True
    keep[-1] = True
    # Keep neighbors of discontinuities. Check base velocity increments
    # over the substepped solve to detect hard foot landings and slips.
    dv = np.diff(states[:,36:42],axis=0)
    change = (np.max(abs(dv[:,:3]),axis=1)>.19)|(np.max(abs(dv[:,3:]),axis=1)>.8)
    change |= (impulse!=0).any(axis=1)
    change[1:] |= np.diff(steps)!=0
    change[:-1] |= np.diff(steps)!=0
    keep |= change
    keep[1:] |= change[:-1]
    keep[:-1] |= change[1:]
    return np.flatnonzero(keep)


def interpolate(idx,values,n):
    if (not len(idx) or idx[0]!=0 or idx[-1]!=n-1 or np.any(np.diff(idx)<=0)
            or len(values)!=len(idx) or values.ndim!=3):
        raise ValueError('Need ordered local models on both ends')
    if len(idx)==n:
        return values
    result = np.empty((n,*values.shape[1:]),dtype=values.dtype)
    result[idx] = values
    missing = np.ones(n,bool)
    missing[idx] = False
    tick = np.flatnonzero(missing)
    right = np.searchsorted(idx,tick)
    left = right-1
    alpha = ((tick-idx[left])/(idx[right]-idx[left]))[:,None,None]
    result[tick] = values[left]*(1.-alpha)+values[right]*alpha
    return result


def linearize(model,states,actions,impulse,steps,stride):
    idx = select(states,impulse,steps,stride)
    dynamics,_ = model.linearize(states[idx,:36],states[idx,36:]+impulse[idx],
                                  actions[idx],steps[idx],1)
    # The nominal state at i+1 comes from this exact continuous shoot.
    # Resetting warm starts would introduce an artificial shooting gap.
    return interpolate(idx,dynamics,len(steps)),np.zeros((len(steps),70))
