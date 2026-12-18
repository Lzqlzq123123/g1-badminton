"""Track the mass centre of the free G1, including the racket.

Pelvis velocity during a swing contains a substantial countermovement. A
20 ms change in whole-body COM instead measures the total linear impulse
divided by mass. It is available from MuJoCo's forward kinematics without
injecting root forces or using an external position controller.
"""
from __future__ import annotations

import numpy as np
import torch


def goals(centre,phase,root_z=None):
    """Filter a single 50 Hz clip before concatenation, without end wrapping."""
    from scipy.ndimage import gaussian_filter1d
    centre=np.asarray(centre,dtype=float)
    phase=np.asarray(phase,dtype=float)
    if (centre.ndim!=2 or centre.shape[1]!=3 or len(centre)<2 or
            phase.shape!=(len(centre),8) or not np.isfinite(centre).all()
            or not np.isfinite(phase).all()):
        raise ValueError('Expected one COM trajectory and one jump plan')
    # Extend with the local secant rather than inventing a stop at the trim.
    n=min(len(centre)-1,5)
    tail=np.arange(1,11)[:,None]/n
    x=np.vstack([centre[0]-tail[::-1]*(centre[n]-centre[0]),centre,
                 centre[-1]+tail*(centre[-1]-centre[-1-n])])
    smooth=gaussian_filter1d(x,2.,axis=0)
    position=smooth[10:-10].copy()
    velocity=(smooth[10:-10]-smooth[9:-11])*50.
    weight=np.clip((phase[:,3]-.035)/.65,0.,1.)
    # Convert the ballistic pelvis target to COM height in the original pose.
    offset=0. if root_z is None else centre[:,2]-np.asarray(root_z)
    position[:,2]+=weight*(phase[:,4]+offset-position[:,2])
    velocity[:,2]+=weight*(phase[:,5]-velocity[:,2])
    speed=np.linalg.norm(velocity[:,:2],axis=1)
    stride=np.clip((speed-.4)/2.,0.,1.)
    velocity[:,:2]*=np.minimum(1.,5.3/np.maximum(speed,.001))[:,None]
    return np.column_stack((position,velocity,stride,phase[:,:3],phase[:,6])).astype('f')


def credit(centre,previous,feet,goal):
    """Value displacement, braking and upward impulse on measured states."""
    v=(centre-previous)*50.
    error=centre-goal[:,:3]
    dv=v-goal[:,3:6]
    pace,push,air,land,clear=goal[:,6:].unbind(-1)

    def match(x,width):
        return 1./(1.+(x/width).square())

    # Reward closing a horizontal gap as well as matching instantaneous
    # speed. Standing still while the target runs cannot receive both.
    direction=goal[:,3:5]
    axis=direction/direction.norm(dim=1,keepdim=True).clamp_min(.6)
    along=(dv[:,:2]*axis).sum(1)
    chase=match((error[:,:2]+.26*dv[:,:2]).norm(dim=1),.27)
    close=match(error[:,:2].norm(dim=1),.24)
    speed=match(dv[:,:2].norm(dim=1),.73)
    stride=(.41+pace)*(.38*chase+.29*speed+.19*close+
                       .32*match(along,.71)-.084*along.abs().clamp_max(5.))
    # Clearance is a training proxy. The independent evaluator also
    # requires measured contact loads and sustained bilateral stance.
    sole=feet[:,:2]
    support=match(sole.abs().amax(1),.029)
    rising=match(dv[:,2],.63)
    elevation=match(error[:,2],.096)
    tuck=match(sole.amin(1)-clear,.071)
    jump=push*(.69*rising+.21*support+.27*rising*support)+air*(
        .38*elevation+.21*rising+.36*tuck*elevation)+land*(.41*rising+.28*elevation)
    return stride+jump*(.36+.37*close+.27*chase)
