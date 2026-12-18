"""Ground-speed objective at the pressure centre of each planted sole.

The reference is a forward simulation. A trial cannot avoid the penalty by
simply lifting the offending foot. Only the cost receives the support map.
"""
import mujoco
import numpy as np

from .g1_fit import native,pointer


def supports(model,plan):
    m=model.m
    d=mujoco.MjData(m)
    floor=m.geom('floor').id
    feet=model.mot.foot_capsules
    bodies=m.geom_bodyid[feet[:,0]]
    lookup={int(g):j for j,foot in enumerate(feet)for g in foot}
    n=len(plan['q'])
    table=np.zeros((n,2,5))
    w=np.zeros(6)
    for i in range(n):
        d.qpos[:]=plan['q'][i]
        d.qvel[:]=plan['v'][i]
        d.ctrl[model.mot.a]=plan['ctrl'][min(i,n-2)]
        if 'warm' in plan:
            d.qacc_warmstart[:]=plan['warm'][i]
        else:
            d.qacc_warmstart[:]=0.
        mujoco.mj_forward(m,d)
        load=np.zeros(2)
        moment=np.zeros((2,3))
        for k,contact in enumerate(d.contact):
            a,b=map(int,contact.geom)
            other=b if a==floor else a if b==floor else -1
            if other not in lookup or contact.efc_address<0:
                continue
            foot=lookup[other]
            mujoco.mj_contactForce(m,d,k,w)
            force=max(0.,w[0])
            load[foot]+=force
            moment[foot]+=force*contact.pos
        for j in np.flatnonzero(load>10.):
            body=bodies[j]
            centre=moment[j]/load[j]
            table[i,j,0]=min(3.,load[j]/330.)
            table[i,j,1:4]=d.xmat[body].reshape(3,3).T@(centre-d.xpos[body])
            table[i,j,4]=centre[2]
    return table


def plant_supports(model,plan,window):
    """Use support impulses over the substeps and prepare upcoming landings.

    Dynamics are re-integrated for one interval at a time from the reference
    states. The weighted point is expressed in ankle coordinates. Its height
    target always comes from the current pose, including during the approach.
    """
    if not 0.<window<=.08:
        raise ValueError('Expected a landing preview in (0, 80] ms')
    m=model.m
    d=mujoco.MjData(m)
    floor=m.geom('floor').id
    feet=model.mot.foot_capsules
    bodies=m.geom_bodyid[feet[:,0]]
    lookup={int(g):j for j,foot in enumerate(feet) for g in foot}
    n=len(plan['q'])
    steps=np.asarray(plan['steps'])
    if (steps.shape!=(n-1,) or np.any(steps<1) or np.any(steps>100)
            or np.any(steps!=np.round(steps))):
        raise ValueError('Invalid shooting intervals')
    dt=m.opt.timestep
    stamps=np.r_[0.,np.cumsum(steps)*dt]
    wrench=np.zeros(6)
    # Integrate the load and its first moment, so a sharp heel impact between
    # two control ticks is still charged to the foot approaching the ground.
    values=np.zeros((n,2,4))
    height=np.zeros((n,2,4))
    for i in range(n):
        d.qpos[:]=plan['q'][i]
        d.qvel[:]=plan['v'][i]
        d.ctrl[model.mot.a]=plan['ctrl'][min(i,n-2)]
        d.qacc_warmstart[:]=plan['warm'][i] if 'warm' in plan else 0.
        if i<n-1 and 'recoil' in plan:
            d.qvel[:]+=plan['recoil'][i]
        count=int(steps[i]) if i<n-1 else 1
        for k in range(count):
            mujoco.mj_step(m,d)
            # mj_step leaves contacts and body transforms at the input pose.
            if not k:
                height[i,:,:3]=d.xmat[bodies,6:9]
                height[i,:,3]=d.xpos[bodies,2]
            for a,c in enumerate(d.contact):
                x,y=map(int,c.geom)
                other=y if x==floor else x if y==floor else -1
                if other not in lookup or c.efc_address<0:
                    continue
                j=lookup[other]
                mujoco.mj_contactForce(m,d,a,wrench)
                weight=max(0.,wrench[0])/count
                b=bodies[j]
                point=d.xmat[b].reshape(3,3).T@(c.pos-d.xpos[b])
                values[i,j,:3]+=weight*point
                values[i,j,3]+=weight
    table=np.zeros((n,2,5))
    for i,t in enumerate(stamps):
        limit=np.searchsorted(stamps,t+window)
        taper=(1.-(stamps[i:limit]-t)/window)**2
        for j in range(2):
            # Avoid blending a loaded heel with a future toe push-off.
            choices=taper*values[i:limit,j,3]
            best=choices.argmax()
            load=choices[best]
            if load<=10.:
                continue
            moment=values[i+best,j]
            point=moment[:3]/moment[3]
            z=height[i,j,:3]@point+height[i,j,3]
            if z>.075:
                continue
            table[i,j,0]=min(4.,load/330.)
            table[i,j,1:4]=point
            table[i,j,4]=z
    return table


class Traction:
    def __init__(self,model,table,speed,height,previous=None,*,landing=0.):
        if (table.ndim!=3 or table.shape[1:]!=(2,5) or not np.isfinite(table).all()
                or (table[:,:,0]<0.).any() or not 0.<=speed<=10. or not 0.<=height<=10.
                or not 0.<=landing<=10.):
            raise ValueError('Invalid G1 support schedule or penalty')
        self.model=model
        self.table=np.ascontiguousarray(table,dtype=np.float64)
        bodies=model.m.geom_bodyid[model.mot.foot_capsules[:,0]]
        self.settings=np.array([speed,height,*bodies,landing],dtype=np.float64)
        self.previous=previous
        self.kernel=native('g1_traction').g1_traction

    def __call__(self,start,X,H=None,grad=None):
        if (start<0 or X.ndim<2 or X.shape[-1]!=71 or not X.size
                or start+X.shape[-2]>len(self.table) or (H is None)!=(grad is None)):
            raise ValueError('Invalid G1 support window')
        x=np.ascontiguousarray(X,dtype=np.float64)
        out=np.empty(X.shape[:-1])
        n=out.size
        if H is not None and (H.shape!=(n,99,99) or grad.shape!=(n,99)
                              or not H.flags.writeable or not grad.flags.writeable):
            raise ValueError('Malformed G1 quadratic')
        code=self.kernel(pointer(self.model.m),n,x.shape[-2],min(self.model.threads,n),
                pointer(self.settings),pointer(self.table[start:]),pointer(x),pointer(out),
                pointer(H)if H is not None else None,pointer(grad)if grad is not None else None)
        if code or not np.isfinite(out).all():
            raise ValueError('Invalid G1 ground-speed evaluation')
        if self.previous is not None:
            out+=self.previous(start,X,H,grad)
        return out


class SoleLift(Traction):
    """Penalize inadequate sole height during planned single-support strides."""
    def __init__(self,model,table,weight,previous=None):
        if (table.ndim!=2 or table.shape[1:]!=(2,) or not np.isfinite(table).all()
                or np.any((table<0.)|(table>.18)) or not 0.<weight<=10.
                or model.mot.foot_capsules.shape!=(2,7)):
            raise ValueError('Invalid swing height schedule or weight')
        self.model=model
        self.table=np.ascontiguousarray(table,dtype=np.float64)
        self.settings=np.array([weight,*model.mot.foot_capsules.ravel()],dtype=np.float64)
        self.previous=previous
        self.kernel=native('g1_traction').g1_sole_lift
