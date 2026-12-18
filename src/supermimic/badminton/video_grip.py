"""Local task-space tracking with the original G1 joint axes and racket."""
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from .mimic_motor import build
from .video_strike import strike_indices, OFFSET


def cartesian(x):
    return np.r_[x[:3], Rotation.from_euler('xyz',x[3:6]).as_quat(scalar_first=True), x[6:]]


def angular_rates(x):
    s,c = np.sin(x[3]),np.cos(x[3])
    b,d = np.sin(x[4]),np.cos(x[4])
    return np.array([[1.,0.,-b],[0.,c,s*d],[0.,-s,c*d]])


class Grip:
    def __init__(self,left):
        self.left = left
        self.m,self.d,self.mot = build('left' if left else 'right')
        self.site = self.m.site('near/sweet_spot').id
        self.index = strike_indices(np.array([left]))[0]
        self.lower,self.upper = self.m.jnt_range[self.index-5].T
        # Nominal no-load speeds in the local g1_constants actuator definitions.
        self.limit = np.array([32.,37.,37.,37.,37.,37.,37.,37.,22.,22.])
        self.preferred = np.array([6.,4.6,5.3,15.,13.,15.,18.,16.,18.5,16.5])

    def at(self,x,sign):
        self.d.qpos[:] = cartesian(x)
        mujoco.mj_fwdPosition(self.m,self.d)
        n = sign*self.d.site_xmat[self.site].reshape(3,3)[:,2]
        return self.d.site_xpos[self.site]+OFFSET*n,n

    def jacobian(self,x,sign):
        p,n = self.at(x,sign)
        jac,ang = np.empty((2,3,35))
        mujoco.mj_jacSite(self.m,self.d,jac,ang,self.site)
        for mat in (jac,ang):
            mat[:,3:6] = mat[:,3:6]@angular_rates(x)
        dn = np.cross(ang.T,n).T
        return p,n,jac+OFFSET*dn,dn

    def aim(self,x,target,direction,sign,tolerance=1.e-11):
        """Closed-form differential updates. Only waist and the playing arm move."""
        u = x.copy()
        cols = self.index
        for iteration in range(65):
            pos,n,H,N = self.jacobian(u,sign)
            err = np.r_[target-pos,direction-n]
            if np.max(np.abs(err)) < tolerance:
                return u
            a = np.vstack([H,N])[:,cols]
            margin = np.minimum(u[cols]-self.lower,self.upper-u[cols])
            weight = np.clip(margin/.20,.025,1.)*np.array([.25,.25,.25,.8,.8,.8,1.,1.,1.,1.])
            step = np.linalg.lstsq(a*weight,err,rcond=1.e-7)[0]*weight
            if iteration>=35:
                # A small remaining task error can keep asking a joint
                # already at its stop to move farther. Remove only those
                # outward directions and solve again on the free axes.
                for _ in range(len(cols)):
                    active=((u[cols]>=self.upper-.0010001)&(step>0.)) | (
                            (u[cols]<=self.lower+.0010001)&(step<0.))
                    if not np.any(active & (weight>0.)):
                        break
                    weight[active]=0.
                    step=np.linalg.lstsq(a*weight,err,rcond=1.e-7)[0]*weight
            du = step/max(1.,np.max(abs(step))/.16)
            u[cols] = (u[cols]+du).clip(self.lower+.001,self.upper-.001)
        raise ValueError(f'Racket pose not reachable, error {np.linalg.norm(err):.4g} m/rad')

    def swing(self,x,v,n,speed,lead=.026):
        """Minimum-weight joint rates subject to one scalar string speed."""
        _,_,J,_ = self.jacobian(x,1.)
        # The offset rotates perpendicularly to the normal, hence does not
        # change its projected speed even when striking with the other face.
        a = n@J
        desired = v.copy()
        i = self.index
        desired[i] = 0.
        missing = speed-a@desired
        leverage = a[i]
        limits = np.minimum(self.limit*.94,
            (np.minimum(x[i]-self.lower,self.upper-x[i])-.002).clip(0.)/lead)
        if np.abs(leverage)@limits < abs(missing)-1.e-8:
            raise ValueError(f'Insufficient angular travel at {speed:.3f} m/s')
        lo,hi = -1.e6,1.e6
        for _ in range(75):
            mid = .5*(lo+hi)
            q = (leverage*mid*self.preferred**2).clip(-limits,limits)
            if leverage@q < missing:
                lo = mid
            else:
                hi = mid
        desired[i] = q
        return desired
