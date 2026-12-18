"""Predictive lateral clearance during opposite-leg travel, in the G1 pelvis frame."""
from __future__ import annotations

import ctypes
import numpy as np

from .g1_fit import native,pointer


class Passage:
    def __init__(self,model,weight):
        if not np.isfinite(weight) or not 0.<weight<=12.:
            raise ValueError('Expected a positive foot-passage weight at most 12')
        self.gain=weight/.032
        self.model=model
        self.feet=np.ascontiguousarray(model.mot.foot_capsules,dtype=np.float64)
        if self.feet.shape!=(2,7):
            raise ValueError('Expected two G1 feet')
        self.lib=native('g1_passage')

    def __call__(self,X,H=None,grad=None):
        if X.ndim<2 or X.shape[-1]!=71 or not X.size or (H is None)!=(grad is None):
            raise ValueError('Invalid motor states or partial derivatives')
        x=np.ascontiguousarray(X,dtype=float)
        cost=np.empty(X.shape[:-1])
        n=cost.size
        h=g=None
        if H is not None:
            if (H.shape!=(n,99,99) or grad.shape!=(n,99)
                    or not H.flags.writeable or not grad.flags.writeable):
                raise ValueError('Invalid derivative storage')
            h,g=pointer(H),pointer(grad)
        code=self.lib.g1_passage(pointer(self.model.m),n,min(self.model.threads,n),
                                  pointer(self.feet),ctypes.c_double(self.gain),
                                  pointer(x),pointer(cost),h,g)
        if code or not np.isfinite(cost).all():
            raise ValueError(f'Foot clearance evaluation failed ({code})')
        return cost

    def risk(self,X):
        return float(np.sqrt(self(X).max())/self.gain)


def enable(objective,player,sensor,begin):
    # Restrict the cost to movements with a predicted crossover. Avoid
    # discouraging genuine cross-steps at large longitudinal separation.
    w=slice(begin,player.free)
    x=np.column_stack((player.nom[w],player.speed[w]))
    # A negative left-right gap of 7 cm even before allowing for the
    # forward separation represents a clear reversal of the foot order.
    active=sensor.risk(x)>.234
    objective.passage_cost=sensor if active else None
    return active
