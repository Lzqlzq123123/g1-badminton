"""Receding horizon G1 trajectory optimization with MuJoCo in the loop."""
from __future__ import annotations
import argparse
import ctypes as ct
import json
from pathlib import Path
import time
import mujoco
import numpy as np

from .g1_fit import native,pointer


def contiguous(*arrays):
    return [np.ascontiguousarray(x,dtype=np.float64) for x in arrays]


def root_riccati(F,g,H,grad):
    """Eliminate controls by QR without squaring stiff dynamics Jacobians.

    Each value is represented as ||S x + r||² up to a constant. Keeping
    the stage residual alongside the future residual avoids cancellation
    from forming a Schur complement at a hard contact.
    """
    from scipy.linalg import solve_triangular
    n,nx,nz=F.shape
    nu=nz-nx
    order=np.r_[nx:nz,:nx]
    out=np.empty((n,nu,nx+1))
    try:
        L=np.linalg.cholesky(H[-1,:nx,:nx])
        S=L.T
        r=solve_triangular(L,grad[-1,:nx],lower=True)
        factors=np.linalg.cholesky(H[:-1])
        for i in range(n-1,-1,-1):
            L=factors[i]
            stage=solve_triangular(L,grad[i],lower=True)
            # Match the pivot rows to the control columns. With state rows
            # first a very stiff B can cancel a small state component in
            # the Householder update even if the stage cost is diagonal.
            a=np.vstack([L.T[order],S@F[i]])
            b=np.r_[stage[order],S@g[i]+r]
            R=np.linalg.qr(np.column_stack([a[:,order],b]),mode='r')
            out[i]=solve_triangular(R[:nu,:nu],-R[:nu,nu:])
            S=R[nu:nz,nu:nz]
            r=R[nu:nz,-1]
    except (np.linalg.LinAlgError,ValueError) as exc:
        raise ArithmeticError('Invalid quadratic costs or singular control directions') from exc
    if not np.isfinite(out).all():
        raise ArithmeticError('Nonfinite square-root controller')
    return out[:,:,:nx].copy(),out[:,:,-1].copy()


def riccati(F,g,H,grad):
    n,nx,nz=F.shape
    nu=nz-nx
    if nu<1 or g.shape!=(n,nx) or H.shape!=(n+1,nz,nz) or grad.shape!=(n+1,nz):
        raise ValueError('Malformed local quadratic model')
    gain=np.empty((n,nu,nx))
    shift=np.empty((n,nu))
    data=contiguous(F,g,H,grad,gain,shift)
    failure=native('g1_ddp').g1_riccati(n,nx,nu,*map(pointer,data))
    if failure or not np.isfinite(gain).all() or not np.isfinite(shift).all():
        return root_riccati(*data[:4])
    return gain,shift


class Model:
    def __init__(self,m,mot,threads=10,*,contact_segments=False):
        if (m.nq,m.nv,m.nu,m.na)!=(36,35,29,0) or threads<1:
            raise ValueError('Expected a G1 with 29 actuators')
        self.lib=native('g1_ddp')
        self.lib.g1_diff.restype=None
        self.m,self.mot=m,mot
        self.threads=threads
        self.contact_segments=contact_segments
        self.act=mot.a.astype(float)
        self.kp=m.actuator_gainprm[mot.a,0]
        self.kd=-m.actuator_biasprm[mot.a,2]
        self.limit=m.actuator_forcerange[mot.a,1]
        self.span=self.limit/self.kp
        self.site=m.site('near/sweet_spot').id

    def diff(self,x,y):
        if x.shape!=y.shape or x.shape[-1]!=71:
            raise ValueError('Expected G1 state vectors')
        out=np.empty((*x.shape[:-1],70))
        arrays=contiguous(x,y,out)
        self.lib.g1_diff(pointer(self.m),x.size//71,*map(pointer,arrays))
        return out

    def linearize(self,q,v,u,steps,pieces=1,eps=5.e-7):
        n=len(q)
        arrays=contiguous(q,v,u,steps)
        if [a.shape for a in arrays]!=[(n,36),(n,35),(n,29),(n,)] or n<1:
            raise ValueError('Malformed linearization window')
        if not (1<=pieces<=100 and np.all((steps>=1)&(steps==np.round(steps))&(steps<=100))):
            raise ValueError('Invalid physics substeps')
        F=np.empty((n,70,99))
        end=np.empty((n,71))
        sections=-pieces if self.contact_segments else pieces
        code=self.lib.g1_dynamics(pointer(self.m),n,self.threads,sections,pointer(self.act),
                                   *map(pointer,arrays),ct.c_double(eps),pointer(F),pointer(end))
        if code or not np.isfinite(end).all():
            raise FloatingPointError(f'Bad linearization at knot {code-1}')
        # A capsule touching the floor can enter or leave the active set
        # inside the FD perturbation. Exponentiating that one derivative
        # for a full interval creates an artificial instability. Probe the
        # two adjacent contact modes only when the local gain is implausible.
        # Keep the unperturbed final state for the shooting defect.
        for dh in (-.00016,.00016,.003):
            bad=np.flatnonzero(np.max(np.abs(F),axis=(1,2))>580.)
            if not len(bad):
                break
            subset=[a[bad] for a in arrays]
            subset[0][:,2]+=dh
            part=np.empty((len(bad),70,99))
            scratch=np.empty((len(bad),71))
            self.lib.g1_dynamics(pointer(self.m),len(bad),min(self.threads,len(bad)),
                -2 if self.contact_segments else 2,
                pointer(self.act),*map(pointer,subset),ct.c_double(1.e-7),pointer(part),pointer(scratch))
            better=np.max(abs(part),axis=(1,2))<np.max(abs(F[bad]),axis=(1,2))
            F[bad[better]]=part[better]
        return F,end

    def shoot(self,state,warm,X,U,steps,K,shift,alpha,cap=.75,recoil=None):
        n,batch=len(steps),len(alpha)
        separate=(1 if U.ndim==3 else 0)|(2 if X.ndim==3 else 0)
        if recoil is None:
            recoil=np.zeros((n,35))
        arrays=contiguous(self.act,state,warm,X,U,steps,K,shift,alpha,self.span*cap,recoil)
        shapes=[(29,),(71,),(35,),(batch,n+1,71) if separate&2 else (n+1,71),
                (batch,n,29) if separate&1 else (n,29),(n,),(n,29,70),(n,29),
                (batch,),(29,),(n,35)]
        if [a.shape for a in arrays]!=shapes or not 0<batch<=256 or n<1:
            raise ValueError('Malformed shooting window')
        if not np.all((arrays[5]>=1)&(arrays[5]<=100)&(arrays[5]==np.round(arrays[5]))):
            raise ValueError('Invalid physics substeps')
        out=[np.empty((batch,n+1,71)),np.empty((batch,n,29)),np.empty((batch,n+1,35))]
        failed=self.lib.g1_shoot(pointer(self.m),n,batch,min(batch,self.threads),int(separate),
                                *map(pointer,[*arrays,*out]))
        if failed or not np.isfinite(out[0]).all():
            raise FloatingPointError(f'Unstable physics in rollout {failed-1}')
        return out

def cross(a):
    x,y,z=a
    return np.array([[0.,-z,y],[z,0.,-x],[-y,x,0.]])


def hit_terms(model,d,x,hit):
    """Cartesian error and differential at the loaded string centre."""
    sign=hit[0]
    n=hit[4:7]
    m=model.m
    d.qpos[:]=x[:36]
    d.qvel[:]=x[36:]
    mujoco.mj_kinematics(m,d)
    mujoco.mj_comPos(m,d)
    mujoco.mj_comVel(m,d)
    site=model.site
    body=m.site_bodyid[site]
    rot=d.xmat[body].reshape(3,3)
    centre=d.xpos[body]+rot@m.site_pos[site]
    normal=sign*rot[:,2]
    J,W,dJ=np.empty((3,3,35))
    mujoco.mj_jac(m,d,J,W,centre,body)
    mujoco.mj_jacDot(m,d,dJ,None,centre,body)
    dJ[:,3:6]-=J[:,3:6]@cross(d.qvel[3:6])
    delta=np.r_[centre+.017*normal-hit[1:4],normal-n,n@J@d.qvel-hit[7]]
    deriv=np.zeros((7,70))
    deriv[3:6,:35]=-cross(normal)@W
    deriv[:3,:35]=J+.017*deriv[3:6,:35]
    deriv[6,:35]=n@dJ
    deriv[6,35:]=n@J
    return delta,deriv


class BodyCost:
    """Optional soft costs for limits and contact quality in the motor rollouts."""
    def __init__(self,model,joint,ground,self_contact,slip,rim=0.,limb=0.,shaft=0.,sweep=0.):
        if not 0.<=shaft<=12. or not 0.<=sweep<=12.:
            raise ValueError('Invalid racket shaft clearance weight')
        self.shaft=shaft
        self.sweep=sweep
        self.weights=np.array([joint,ground,self_contact,slip,rim],dtype=np.float64)
        if not (np.isfinite(self.weights)&(self.weights>=0.)).all():
            raise ValueError('Invalid body cost')
        self.model=model
        self.floor=model.m.geom('floor').id
        self.lib=native('g1_body_cost')
        if not np.isfinite(limb) or limb<0.:
            raise ValueError('Invalid ground clearance')
        self.margins=None
        if limb:
            m=model.m
            active=((m.geom_contype!=0)|(m.geom_conaffinity!=0))&(m.geom_bodyid!=0)
            active&=np.isin(m.geom_type,(mujoco.mjtGeom.mjGEOM_CAPSULE,
                                         mujoco.mjtGeom.mjGEOM_SPHERE))
            active[model.mot.foot_capsules]=False
            self.margins=np.where(active,float(limb),0.)
            # These ankle linkages pass within 39 mm of the court in a
            # normal plant. Preserve a small collision margin for the brace
            # without imposing the hand/shaft clearance on every stance.
            for leg in ('left','right'):
                brace=m.geom(f'near/{leg}_linkage_brace_collision').id
                self.margins[brace]=min(self.margins[brace],.014)

    def __call__(self,X,H=None,grad=None):
        if X.ndim<2 or X.shape[-1]!=71 or X.size==0 or (H is None)!=(grad is None):
            raise ValueError('Expected 71 state entries and paired cost derivatives')
        y=np.empty(X.shape[:-1])
        n=y.size
        h=g=None
        if H is not None:
            if (H.shape!=(n,99,99) or grad.shape!=(n,99) or
                    not H.flags.writeable or not grad.flags.writeable):
                raise ValueError('Malformed body quadratic')
            h,g=pointer(H),pointer(grad)
        x=np.ascontiguousarray(X,dtype=float)
        args=(pointer(self.model.m),n,min(n,self.model.threads),
              self.floor,pointer(self.weights),pointer(x),pointer(y),h,g)
        if self.shaft:
            margins=None if self.margins is None else pointer(self.margins)
            code=self.lib.g1_body_shaft(*args,margins,ct.c_double(self.shaft))
        elif self.margins is None:
            code=self.lib.g1_body_cost(*args)
        else:
            code=self.lib.g1_body_clearance(*args,pointer(self.margins))
        if not code and self.sweep:
            code=self.lib.g1_body_sweep(pointer(self.model.m),n,X.shape[-2],
                    min(n,self.model.threads),pointer(x),ct.c_double(self.sweep),pointer(y),h,g)
        if code or not np.isfinite(y).all():
            raise ValueError('Invalid body evaluation')
        return y


def stride_marks(points):
    """Weight the ankle separation vector by observed swing amplitude.

    Normalize per camera and side. The same pixel distance on opposite
    halves of the court corresponds to quite different physical strides.
    """
    if (points.ndim!=3 or points.shape[1:]!=(12,3)
            or not np.isfinite(points).all()):
        raise ValueError('Expected twelve projected training landmarks')
    out=points.astype(float,copy=True)
    out[:,:10,2]=0.
    seen=(out[:,10:,2]>=.5).all(1)
    out[~seen,10:,2]=0.
    if seen.any():
        step=np.linalg.norm(out[seen,11,:2]-out[seen,10,:2],axis=1)
        width=max(1.,float(np.quantile(step,.95)))
        out[seen,10:,2]*=np.clip(step[:,None]/width,0.,1.)
    return out


class VisualCost:
    """Robust position or relative limb loss on the original video clock."""
    def __init__(self,model,camera,marks,weight,*,relative=False,previous=None):
        self.relative=relative
        self.previous=previous
        if (camera.shape!=(3,4) or marks.ndim!=3 or marks.shape[1:]!=(12,3)
            or not np.isfinite(camera).all() or not np.isfinite(marks).all()
            or not np.isfinite(weight) or weight<=0.):
            raise ValueError('Malformed landmark information')
        self.model=model
        self.lib=native()
        self.camera=np.ascontiguousarray(camera[:,[1,0,2,3]],dtype=float)
        self.camera[:,1]*=-1.
        self.marks=np.ascontiguousarray(marks,dtype=float)
        self.weight=weight

    def __call__(self,start,X,H=None,grad=None):
        if (X.ndim not in (2,3) or X.shape[-1]!=71 or X.size==0 or
            start<0 or start+X.shape[-2]>len(self.marks) or (grad is None)!=(H is None)):
            raise ValueError('Invalid or out-of-clip pose batch')
        x=np.ascontiguousarray(X,dtype=float)
        y=np.empty(x.shape[:-1])
        n=X.shape[-2]
        h=g=None
        if H is not None:
            if (H.shape!=(y.size,99,99) or grad.shape!=(y.size,99)
                or not H.flags.writeable or not grad.flags.writeable):
                raise ValueError('Malformed camera quadratic')
            h,g=pointer(H),pointer(grad)
        code=self.lib.g1_projected_cost(pointer(self.model.m),n,y.size//n,
              min(y.size,self.model.threads),pointer(x),pointer(self.camera),
              pointer(self.marks[start:]),ct.c_double(self.weight),pointer(y),h,g,int(self.relative))
        if code or not np.isfinite(y).all():
            raise ValueError('Invalid camera residual')
        if self.previous is not None:
            y+=self.previous(start,X,H,grad)
        return y


class Objective:
    def __init__(self,model,plan,effort=.27,terminal=9.,racket=1.,recoil=False,
                 pose=1.,rate=1.):
        m=model.m
        self.model,self.plan=model,plan
        self.body_cost=None
        self.passage_cost=None
        self.visual_cost=None
        self.drift_cost=None
        self.terminal=terminal
        self.racket=racket
        self.d=d=mujoco.MjData(m)
        self.t=plan['t']
        self.steps=np.diff(np.rint(self.t/m.opt.timestep)).astype(int)
        self.X=np.column_stack([plan['q'],plan['v']])
        tau=plan['tau'][:,6:].copy()
        tau[0]=tau[1];tau[-1]=tau[-2]
        seed=plan['q'][:,7:]+(tau+model.kd*plan['v'][:,6:])/model.kp
        self.U=.5*(seed[1:]+seed[:-1])
        self.hits=plan['hits']
        std=np.r_[[.035,.035,.025,.079,.079,.115],[.135]*12,[.106]*3,[.171]*14,
                  [.315,.315,.29,.94,.94,1.17],[2.1]*12,[2.2]*3,[2.88]*14]
        std[:35]/=pose
        std[35:]/=rate
        self.Q=1./std**2
        self.R=1./(effort*model.span)**2
        self.impact=np.r_[[.011]*3,[.017]*3,[.32]]
        self.recoil=np.zeros((len(self.t)-1,35))
        if recoil:
            from .g1_rally import reaction,CORK
            for i in np.flatnonzero(self.hits[:,0]):
                hit=self.hits[i]
                d.qpos[:]=plan['q'][i]
                mujoco.mj_fwdPosition(m,d)
                normal=hit[4:7]
                point=(plan['nominal_contact'][i] if 'nominal_contact' in plan
                       else hit[1:4]-CORK*normal)
                _,response,_=reaction(m,d,model.site,normal,point)
                self.recoil[i]=-response*float(plan['impulse'][i])

    def value(self,start,X,U):
        model=self.model
        n=X.shape[-2]
        end=start+n
        dx=model.diff(np.broadcast_to(self.X[start:end],X.shape),X)
        du=U-self.U[start:end-1]
        val=(dx**2@self.Q)
        loss=val.sum(-1)+(self.terminal-1.)*val[:,-1]+(du**2@self.R).sum(-1)
        if self.drift_cost is not None:
            loss+=self.drift_cost(dx).sum(-1)
        if self.body_cost is not None:
            loss+=self.body_cost(X).sum(-1)
        if self.passage_cost is not None:
            loss+=self.passage_cost(X).sum(-1)
        if self.visual_cost is not None:
            loss+=self.visual_cost(start,X).sum(-1)
        if self.racket>0.:
            for k in np.flatnonzero(self.hits[start:end,0]):
                for j,x in enumerate(X[:,k]):
                    delta,_=hit_terms(model,self.d,x,self.hits[start+k])
                    loss[j]+=np.square(delta/self.impact*self.racket).sum()
        return loss

    def quadratic(self,start,X,U,reg):
        n=len(X)
        end=start+n
        dx=self.model.diff(self.X[start:end],X)
        du=U-self.U[start:end-1]
        H=np.zeros((n,99,99))
        grad=np.zeros((n,99))
        i=np.arange(99)
        H[:,i,i]=np.r_[self.Q,self.R]
        grad[:,:70]=dx*self.Q
        grad[:-1,70:]=du*self.R
        H[-1]*=self.terminal
        grad[-1]*=self.terminal
        if self.drift_cost is not None:
            self.drift_cost(dx,H,grad)
        if self.body_cost is not None:
            self.body_cost(X,H,grad)
        if self.passage_cost is not None:
            self.passage_cost(X,H,grad)
        if self.visual_cost is not None:
            self.visual_cost(start,X,H,grad)
        if reg:
            H[:,:70,:70]+=np.diag(self.Q)*(.1*reg)
            H[:,70:,70:]+=np.diag(self.R)*reg
        if self.racket>0.:
            for j in np.flatnonzero(self.hits[start:end,0]):
                delta,J=hit_terms(self.model,self.d,X[j],self.hits[start+j])
                weight=(self.racket/self.impact)**2
                H[j,:70,:70]+=J.T@(J*weight[:,None])
                grad[j,:70]+=J.T@(weight*delta)
        return H,grad

def landing_reference(landing,approach,start,end):
    """Blend *optimization targets* across a free part of a stroke.

    The early motor solution supplies the load and launch, and a known
    recovery gives downstream targets. The optimizer must still find a
    continuous forward trajectory. No blended state can enter the plant.
    """
    t=landing['t']
    if not t[0]<=start<end<=min(t[-1],approach['t'][-1]):
        raise ValueError('Incomplete or unordered landing reference')
    a,b=np.searchsorted(t,[start,end])
    if (b-a<3 or not np.array_equal(t[:b+1],approach['t'][:b+1])
            or not np.array_equal(landing['steps'][:b],approach['steps'][:b])
            or not np.array_equal(landing['hits'][:b+1],approach['hits'][:b+1])
            or np.any(landing['hits'][a:b+1,0])
            or not np.array_equal(landing['recoil'][:b],approach['recoil'][:b])):
        raise ValueError('Landing must use the same clock and preserve all stroke requests')
    result=dict(landing)
    w=np.clip((t[:b]-start)/(end-start),0.,1.)
    w=w*w*(3.-2.*w)
    for key in ('q','v','ctrl','K'):
        src=approach[key][:b].copy()
        dst=landing[key].copy()
        if key=='q':
            # q and -q are identical rotations. Take the short arc.
            flip=(src[:,3:7]*dst[:b,3:7]).sum(axis=1)<0.
            src[flip&(w>0.),3:7]*=-1.
        weight=w.reshape((b,)+(1,)*(dst.ndim-1))
        dst[:b]=src+weight*(dst[:b]-src)
        if key=='q':
            mask=np.flatnonzero(w>0.)
            dst[mask,3:7]/=np.linalg.norm(dst[mask,3:7],axis=1,keepdims=True)
        if not np.isfinite(dst).all():
            raise ValueError('Nonfinite landing reference')
        result[key]=dst
    return result


def refine_prior(model,prior,effort=.20,terminal=10.,racket=1.,pose=1.,rate=1.):
    """Use an existing response as a prior without changing earlier impact tasks."""
    n=len(prior['t'])-1
    if prior['ctrl'].shape!=(n,29) or prior['recoil'].shape!=(n,35):
        raise ValueError('Invalid prior grid')
    obj=Objective(model,dict(prior,tau=np.zeros_like(prior['v'])),
                  effort,terminal,racket,False,pose,rate)
    obj.U=prior['ctrl'].copy()
    obj.recoil=prior['recoil'].copy()
    return obj


def centered_targets(model,prior,events,side):
    """Use the fitted joint pose to refresh inertia, preserving the task grid."""
    from .g1_fit import stroke_speed
    from .g1_rally import MASS
    plan=dict(prior,hits=prior['hits'].copy(),
              impulse=np.zeros_like(prior['t']),nominal_contact=np.zeros((len(prior['t']),3)))
    d=mujoco.MjData(model.m)
    active=np.flatnonzero(plan['hits'][:,0])
    chosen=[e for e in events if e['side']==side]
    if len(active)!=len(chosen):
        raise ValueError('The number of impact times differs')
    for i,e in zip(active,chosen,strict=True):
        if abs(plan['t'][i]-e['time'])>model.m.opt.timestep*.51 or i==len(plan['t'])-1:
            raise ValueError('New strike schedule does not match the motor grid')
        d.qpos[:]=plan['q'][i]
        mujoco.mj_fwdPosition(model.m,d)
        axis=np.asarray(e['normal'])
        plan['hits'][i,1:4]=e['point']
        plan['hits'][i,4:7]=axis
        plan['impulse'][i]=MASS*(np.subtract(e['outgoing'],e['incoming'])@axis)
        # The initial fit uses the centre of the intended string plane.
        # Estimating leverage at the old location plus a transverse offset
        # of several decimetres would predict an unphysical face speed.
        center=d.site_xpos[model.site]
        # Use the same lever arm for the response and the initial speed
        # estimate. At runtime the swept contact supplies the actual offset.
        plan['nominal_contact'][i]=center
        plan['hits'][i,7]=stroke_speed(model.m,d,model.site,e,centered=True)
    return plan


def controller_prior(model,prior,events,side,effort=.20,terminal=10.,racket=1.,
                     pose=1.,rate=1.,arm=1.7):
    """Solve a fresh return around a dynamically feasible whole-body trajectory."""
    if prior['ctrl'].shape!=(len(prior['t'])-1,29) or arm<=0.:
        raise ValueError('Invalid reference controller')
    plan=centered_targets(model,prior,events,side)
    plan['tau']=np.zeros_like(prior['v'])
    obj=Objective(model,plan,effort,terminal,racket,True,pose,rate)
    obj.U=prior['ctrl'].copy()
    hand=model.m.body('near/racket').parentid[0]
    j=15 if hand==model.m.body('near/left_wrist_yaw_link').id else 22
    obj.R[j:j+7]/=arm**2
    return obj


def compensate(model,reference,command,corrected,K,cap):
    """Change feedforward commands and leave the feedback law in place."""
    dx=model.diff(reference,corrected)
    feedback=np.einsum('tux,tx->tu',K,dx)
    bound=model.span*cap
    return command-np.clip(feedback,-bound,bound)


def shift_window(X,U,previous,committed):
    """Use the remaining optimized arc as a linearization guess only."""
    overlap=len(previous['U'])-committed
    if (not 0<committed<=len(previous['U']) or overlap>len(U)
            or len(previous['X'])!=len(previous['U'])+1 or len(X)!=len(U)+1):
        raise ValueError('Incompatible planning horizon')
    q,u=X.copy(),U.copy()
    q[:overlap+1]=previous['X'][committed:]
    u[:overlap]=previous['U'][committed:]
    return q,u


def bridge(X,U,K,overlap):
    """Warm-start from the previous solution and a nominal, upright extension.

    Any discontinuity at the join is a dynamics defect for the Riccati
    recursion. This guess is never returned to the plant without shooting.
    """
    if K is None or len(X)!=len(U)+1 or len(K)!=len(U):
        raise ValueError('A nominal controller is required at every knot')
    if overlap is None:
        return X,U,K
    past,offset=overlap
    total=len(past['U'])
    if not (0<offset<=total and len(past['X'])==total+1 and len(past['K'])==total):
        raise ValueError('Invalid previous feedback horizon')
    n=min(total-offset,len(U))
    x,u,k=X.copy(),U.copy(),K.copy()
    x[:n+1]=past['X'][offset:offset+n+1]
    u[:n]=past['U'][offset:offset+n]
    k[:n]=past['K'][offset:offset+n]
    return x,u,k


class TailCost:
    """Ramp up full-body tracking over the end of a moving horizon."""
    def __init__(self,obj,weight,seconds,previous=None):
        if not (0.<=weight<=20. and 0.<seconds<=2.):
            raise ValueError('Invalid final tracking weight or time')
        self.model,self.X,self.t=obj.model,obj.X,obj.t
        self.weight=obj.Q*weight**2
        self.seconds=seconds
        self.previous=previous

    def __call__(self,start,X,H=None,grad=None):
        n=X.shape[-2]
        s=slice(start,start+n)
        t=self.t[s]
        w=np.clip(1.-(t[-1]-t)/self.seconds,0.,1.)
        weight=(w*w*(3.-2.*w))[:,None]*self.weight
        dx=self.model.diff(np.broadcast_to(self.X[s],X.shape),X)
        cost=(weight*dx**2).sum(-1)
        if H is not None:
            i=np.arange(70)
            H[:,i,i]+=weight
            grad[:,:70]+=weight*dx
        if self.previous is not None:
            cost+=self.previous(start,X,H,grad)
        return cost


def balance_search(evaluate,baseline):
    """Shorten an MPC line search when the measured costs bracket a clear minimum.

    The baseline must come from a feasible rollout of the measured state.
    Every returned candidate was simulated on the original integration grid.
    """
    best=None
    for stage,a in enumerate(([1.,.5],[.75,.35,.22,.13],[.07,.03,.012])):
        costs,series=evaluate(np.asarray(a))
        valid=np.where(np.isfinite(costs),costs,np.inf)
        j=int(np.argmin(valid))
        if valid[j]<(baseline if best is None else best[1]):
            best=a[j],float(valid[j]),tuple(x[j].copy() for x in series)
        if stage==0:
            # For a quadratic with a full Newton optimum the half step
            # accounts for 75 percent of the possible improvement.
            if (best and best[0]==1. and np.isfinite(costs[1])
                    and baseline-costs[1]<=.82*(baseline-costs[0])):
                break
        elif best and best[0]>.13:
            break
    return best


def window(obj,start,state,warm,horizon=46,loops=3,pieces=1,reg=.8,cap=.6,
           initial_gain=None,overlap=None,use_bridge=False,short_search=False,linear_stride=1,
           close_gaps=0):
    model=obj.model
    end=min(start+horizon,len(obj.t)-1)
    steps=obj.steps[start:end]
    X,U=obj.X[start:end+1],obj.U[start:end]
    recoil=obj.recoil[start:end]
    best=None
    history=[]
    if use_bridge and initial_gain is None:
        raise ValueError('Bridging needs a solved controller')
    if initial_gain is not None:
        gain=initial_gain[start:end]
        if use_bridge:
            X,U,gain=bridge(X,U,gain,overlap)
        x,u,w=model.shoot(state,warm,X,U,steps,gain,np.zeros_like(U),[0.],cap,recoil)
        score=float(obj.value(start,x,u)[0])
        best=dict(cost=score,X=x[0],U=u[0],warm=w[0],K=gain)
        history.append([round(score,4),0.])
        # Even a good controller may topple when initialized out of phase
        # with the stance. Linearize the bridge first, not a falling tail.
        if not use_bridge:
            X,U=best['X'],best['U']
    if overlap is not None and not use_bridge:
        X,U=shift_window(X,U,*overlap)
    if close_gaps:
        from .g1_defect import initialize
        X,U=initialize(obj,start,state,warm,X,U,steps,recoil,cap,pieces,reg,close_gaps)
    for it in range(loops):
        if (linear_stride!=1 and pieces==1 and best is not None
                and X is best['X'] and U is best['U']):
            from .g1_sparse import linearize
            F,gap=linearize(model,X,U,recoil,steps,linear_stride)
        else:
            F,pred=model.linearize(X[:-1,:36],X[:-1,36:]+recoil,U,steps,pieces)
            gap=model.diff(X[1:],pred)
        H,grad=obj.quadratic(start,X,U,reg if it else 0.)
        K,k=riccati(F,gap,H,grad)
        if short_search and best is not None:
            def evaluate(alphas):
                states,commands,accel=model.shoot(state,warm,X,U,steps,K,k,alphas,cap,recoil)
                return obj.value(start,states,commands),(states,commands,accel)
            update=balance_search(evaluate,best['cost'])
            if update is None:
                history.append([round(best['cost'],4),0.])
                if it:
                    break
                reg=min(500.,reg*8.)
                continue
            amount,score,(X,U,accel)=update
            history.append([round(score,4),amount])
            best=dict(cost=score,X=X,U=U,warm=accel,K=K)
            if it:
                reg=max(.02,reg*(.5 if amount>=.35 else 1.5))
            continue
        alpha=np.array([1.,.75,.5,.35,.22,.13,.07,.03,.012,0.])
        x,u,w=model.shoot(state,warm,X,U,steps,K,k,alpha,cap,recoil)
        costs=obj.value(start,x,u)
        j=np.argmin(costs)
        score=float(costs[j])
        history.append([round(score,4),float(alpha[j])])
        if best is None or score<best['cost']:
            best=dict(cost=score,X=x[j].copy(),U=u[j].copy(),warm=w[j].copy(),K=K)
            X,U=best['X'],best['U']
            if it:
                reg=max(.02,reg*(.5 if alpha[j]>=.35 else 1.5))
        else:
            reg=min(500.,reg*8.)
        if j==len(alpha)-1 and it>=1:
            break
    return best,history


def contact_prefix(t,hits,prior,until,old_source,new_source):
    """Keep the requested face speed paired with the executed striking pose.

    g1_fit.stroke_speed depends on effective mass, even for identical
    incoming and outgoing shuttle velocities. Do not carry the new estimate
    back across a previously integrated impact.
    """
    k=int(np.searchsorted(t,until+1.e-10,side='right'))-1
    if (Path(old_source).resolve()!=Path(new_source).resolve() or
            not np.array_equal(hits[:k,:7],prior['hits'][:k,:7]) or
            not np.isfinite(prior['hits'][:k]).all()):
        raise ValueError('Changed flight, impact position, racket normal or face')
    valid=np.flatnonzero(hits[:k,0])
    out=hits.copy()
    out[valid,7]=prior['hits'][valid,7]
    return out


def inherit_impulses(t,steps,hits,recoil,prior,until):
    """Preserve prior impact responses when replacing only a future target.

    Re-solving an inverse trajectory changes the joint posture used to
    estimate racket recoil. None of those new estimates can affect an
    already integrated prefix. Reject changed times, targets or impulses
    outside the observed impact ticks. Live play always recomputes impacts.
    """
    k=int(np.searchsorted(t,until+1.e-10,side='right'))-1
    if (not 0<k<len(t) or not np.array_equal(t[:k+1],prior['t'][:k+1])
            or not np.array_equal(steps[:k],prior['steps'][:k])
            or not np.array_equal(hits[:k],prior['hits'][:k])):
        raise ValueError('Prefix has different hit requests or physics clock')
    old=prior['recoil'][:k]
    if (old.shape!=(k,35) or not np.isfinite(old).all() or
            not np.array_equal(np.any(old!=0.,axis=1),hits[:k,0]!=0.) or
            not np.array_equal(np.any(recoil[:k]!=0.,axis=1),hits[:k,0]!=0.)):
        raise ValueError('Unmatched momentum changes in prefix')
    result=recoil.copy()
    result[:k]=old
    return result


def prefix_index(t,recoil,prior,until):
    """Resume optimization from the last accepted integration frame."""
    k=int(np.searchsorted(t,until+1.e-10,side='right'))-1
    if (not 0<k<len(t) or len(prior['t'])<=k or
            not np.array_equal(t[:k+1],prior['t'][:k+1]) or
            not np.allclose(recoil[:k],prior['recoil'][:k],atol=1.e-10,rtol=0.)):
        raise ValueError('Incompatible previous trajectory or contact impulses')
    return k


def landing_horizons(t,load,horizon,recovery):
    """See touchdown and braking *before* choosing the push-off.

    The inverse solve suggests an interval without ground reaction. This
    only changes how many future controls the optimizer considers. Actual
    support and impact still come from MuJoCo. Keep the end monotone so
    that an uncommitted trajectory can be carried into the next solve.
    """
    if (t.ndim!=1 or len(t)<2 or not np.isfinite(t).all() or (np.diff(t)<=0).any()
            or np.shape(load)!=(len(t),2,4,3) or not np.isfinite(load).all()
            or not 0.<=recovery<=1. or horizon<1):
        raise ValueError('Expected times, a finite two-foot load and a valid recovery interval')
    starts=np.arange(len(t)-1)
    ends=np.minimum(starts+horizon,len(t)-1)
    force=load[:,:,:,2].sum((1,2))
    edges=np.diff(np.r_[False,force<36.,False].astype(int))
    for a,b in zip(np.flatnonzero(edges==1),np.flatnonzero(edges==-1),strict=True):
        if b>=len(t) or t[b]-t[a]<.16-1.e-8:
            continue
        end=min(int(np.searchsorted(t,t[b]+recovery-1.e-9)),len(t)-1)
        ends[ends>=a]=np.maximum(ends[ends>=a],end)
    return ends-starts


class RunGuard:
    """Retry an unstable *offline* run from an accepted shooting boundary.

    Lower pace and relative pose penalties locally. Never insert states,
    re-time an impact, relax joint limits or resample a foot contact. The
    result has one continuous set of controls including the prefix.
    """
    def __init__(self,obj,prefix):
        from copy import copy
        from .g1_running import PaceCost,WindowVelocity
        self.obj=copy(obj)
        self.intervals=[]
        self.shapes=[]
        self.prefix=prefix
        owner=self.obj
        key='visual_cost'
        while True:
            term=getattr(owner,key,None)
            if term is None:
                if not hasattr(self,'weight'):
                    raise ValueError('The run guard needs a video pace objective')
                break
            new=copy(term)
            setattr(owner,key,new)
            if isinstance(new,WindowVelocity):
                new.weights=term.weights.copy()
                self.intervals.append((new,term.weights))
            if isinstance(new,PaceCost):
                self.nominal=term.weight
                self.weight=new.weight=term.weight.copy()
            if isinstance(new,VisualCost) and new.relative:
                new.marks=term.marks.copy()
                self.shapes.append((new.marks[:,:,2],term.marks[:,:,2]))
            owner,key=new,'previous'
        self.events=[]
        self.until=-np.inf
        self.attempt=0

    def rewind(self,index,boundaries,meters,radians):
        t=self.obj.t
        seconds=float(t[index])
        if seconds>self.until:
            self.attempt=0
            self.until=seconds+.62
        # Move the start progressively earlier so that a bad take-off
        # or plant is not frozen into all subsequent attempts.
        if self.attempt>=4 or len(self.events)>=24:
            return None
        length=(.97,1.48,2.14,3.05)[self.attempt]
        scale=(.43,.16,.035,0.)[self.attempt]
        self.attempt+=1
        anchor=max((k for k in boundaries if self.prefix<=k and t[k]<=seconds-length),
                   default=self.prefix)
        self.until=max(self.until,seconds+.62)
        fade=np.clip((self.until+.3-t[anchor:])/.3,0.,1.)[:,None]
        np.minimum(self.weight[anchor:],self.nominal[anchor:]*(1.-(1.-scale)*fade),
                   out=self.weight[anchor:])
        for scores,base in self.shapes:
            # Relative residuals are scaled by the weaker endpoint's
            # confidence and then squared. Leave hidden points hidden.
            target=base[anchor:]*np.sqrt(1.-(1.-scale)*fade)
            np.minimum(scores[anchor:],target,out=scores[anchor:])
        for layer,base in self.intervals:
            # Relieve only those 240 ms terms that can participate in
            # the retry. Earlier accepted windows retain their weights.
            active=layer.ends[:,0]>=anchor
            i=layer.ends[active,0]-anchor
            target=base[active]*(1.-(1.-scale)*fade[i,0])
            layer.weights[active]=np.minimum(layer.weights[active],target)
        self.events.append(dict(failed_s=seconds,attempt=self.attempt,
                                resume_s=float(t[anchor]),pace_cost_scale=scale,
                                max_m=round(meters,4),max_att=round(radians,4)))
        return anchor


def run(obj,commit=15,log=3,stop=None,prior=None,until=None,carry=False,
        touchdown_preview=0.,guard=False,**params):
    start=time.perf_counter()
    model=obj.model
    n=len(obj.t)-1
    if stop is not None:
        n=min(n,int(np.searchsorted(obj.t,stop)))
    X=np.empty((n+1,71))
    U=np.zeros((n,29))
    K=np.zeros((n,29,70))
    W=np.zeros((n+1,35))
    X[0]=obj.X[0]
    history=[]
    j=0
    if prior is not None:
        j=prefix_index(obj.t[:n+1],obj.recoil,prior,until)
        X[:j+1,:36]=prior['q'][:j+1]
        X[:j+1,36:]=prior['v'][:j+1]
        W[:j+1]=prior['warm'][:j+1]
        U[:j]=prior['ctrl'][:j]
        K[:j]=prior['K'][:j]
        print('resume',float(obj.t[j]),flush=True)
    if guard:
        if params.get('initial_gain') is None or not params.get('use_bridge'):
            raise ValueError('The run guard requires a solved feedback prior and --bridge')
        repair=RunGuard(obj,j)
        obj=repair.obj
        boundaries=[j]
    overlap=None
    horizons=None
    if touchdown_preview:
        horizons=landing_horizons(obj.t,obj.plan.get('load'),params.get('horizon',46),
                                  touchdown_preview)
    while j<n:
        if horizons is not None:
            params['horizon']=int(horizons[j])
        retry=guard and obj.t[j]<repair.until
        opts=params
        if retry:
            opts=dict(params,horizon=max(97,params.get('horizon',46)),
                      loops=params.get('loops',3)+2)
        best,line=window(obj,j,X[j],W[j],overlap=overlap,**opts)
        b=min(max(1,commit//2) if retry else commit,len(best['U']),n-j)
        if b<=0:
            raise ValueError('Bad forecast horizon')
        if carry and b<len(best['U']):
            overlap=(best,b)
        X[j:j+b+1]=best['X'][:b+1]
        W[j:j+b+1]=best['warm'][:b+1]
        U[j:j+b]=best['U'][:b]
        K[j:j+b]=best['K'][:b]
        residual=model.diff(obj.X[j:j+b+1],X[j:j+b+1])
        err=np.linalg.norm(residual[:,:3],axis=1)
        lean=np.linalg.norm(residual[:,3:6],axis=1)
        disp=float(err.max())
        angle=float(lean.max())
        if guard:
            drop=obj.X[j:j+b+1,2]-X[j:j+b+1,2]
            bad=np.flatnonzero((err>.155)|(lean>.315)|(drop>.117)|(X[j:j+b+1,2]<.32))
            if len(bad):
                anchor=repair.rewind(j+int(bad[0]),boundaries,disp,angle)
                if anchor is None:
                    print('No stable continuation found, keeping accepted prefix',flush=True)
                    break
                print(json.dumps(dict(rewind=repair.events[-1])),flush=True)
                keep=boundaries.index(anchor)
                del history[keep:]
                del boundaries[keep+1:]
                j=anchor
                overlap=None
                continue
            boundaries.append(j+b)
        strikes=[]
        for t in np.flatnonzero(obj.hits[j+1:j+b+1,0])+j+1:
            delta,_=hit_terms(model,obj.d,X[t],obj.hits[t])
            strikes.append([round(float(obj.t[t]),4),round(float(np.linalg.norm(delta[:3])),5),
                            round(float(np.linalg.norm(delta[3:6])*180./np.pi),3),round(float(delta[6]),3)])
        j+=b
        row=dict(t=float(obj.t[j]),wall=round(time.perf_counter()-start,2),
                 max_m=round(disp,4),max_att=round(angle,4),cost=line,shots=strikes)
        if horizons is not None:
            row['horizon']=params['horizon']
        if retry:
            row['repair_pass']=repair.attempt
        history.append(row)
        failed=disp>.43 or angle>1.45 or np.min(X[j-b:j+1,2])<.32
        if len(history)%log==0 or strikes or failed or j>=n:
            print(json.dumps(row,allow_nan=False),flush=True)
        if failed:
            break
    if guard and history:
        history[-1]['repairs']=repair.events
    result=dict(t=obj.t[:j+1],q=X[:j+1,:36],v=X[:j+1,36:],ctrl=U[:j],
                K=K[:j],steps=obj.steps[:j],warm=W[:j+1],recoil=obj.recoil[:j],
                hits=obj.hits[:j+1])
    return result,history


def read_plan(folder):
    from .g1_rally import MASS
    p=dict(np.load(folder/'plan.npz'))
    info=json.loads((folder/'metrics.json').read_text())
    source=json.loads((Path(info['source'])/'metrics.json').read_text())
    idx=int(info['side']=='far')
    events=[e for e in source['hits'] if e['side']==idx]
    p['impulse']=np.zeros(len(p['t']))
    for i,e in zip(np.flatnonzero(p['hits'][:,0]),events):
        dv=np.subtract(e['outgoing'],e['incoming'])
        p['impulse'][i]=MASS*(dv@np.asarray(e['normal']))
    return p,info


def main():
    from .mimic_motor import build
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plan',type=Path,required=True)
    mode=p.add_mutually_exclusive_group()
    mode.add_argument('--refine',action='store_true',help='Keep the same nominal impulse history')
    p.add_argument('--approach-prior',type=Path,help='An alternate solved motor prefix for --refine')
    p.add_argument('--handover',nargs=2,type=float,metavar=('START','END'),
                   help='When to transition the optimization reference to the landing')
    mode.add_argument('--retarget',type=Path,
                   help='Use a prior motor controller as --plan and new strike targets here')
    p.add_argument('--arm',type=float,default=1.7)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--threads',type=int,default=12)
    p.add_argument('--stop',type=float)
    p.add_argument('--body-cost',nargs=4,type=float,metavar=('LIMIT','GROUND','SELF','SLIP'))
    p.add_argument('--rim',type=float,default=0.,help='Minimum racket clearance cost in metres')
    p.add_argument('--limb',type=float,default=0.,help='Non-foot capsule clearance in metres')
    p.add_argument('--foot-passage',type=float,default=0.,help='Discourage close leg crossovers')
    p.add_argument('--shaft-guard',type=float,default=0.,help='Keep shaft clear of body before contact')
    p.add_argument('--shaft-sweep',type=float,default=0.,help='Check seven subintervals per control step')
    p.add_argument('--tuck-prior',type=float,default=0.,
                   help='Use the prior swing to plan free-arm clearance at native substeps')
    p.add_argument('--shaft-detour',type=float,default=0.,
                   help='Fit soft arm waypoints around detected shaft crossings')
    p.add_argument('--video',type=Path)
    p.add_argument('--soft-landing',type=float,default=0.,
                   help='Penalize excess downward velocity of the sole near touchdown')
    p.add_argument('--plant-window',type=float,default=0.,
                   help='Prepare the sole for imminent loading, in seconds (up to 0.08).')
    p.add_argument('--traction',nargs=2,type=float,metavar=('SPEED','HEIGHT'),
                   help='Penalise motion of loaded sole contact points during refinement.')
    p.add_argument('--run-match',type=Path,
                   help='A training-rally running audit for forward controller refinement')
    p.add_argument('--pace',type=float,nargs=2,metavar=('POSITION','VELOCITY'),default=(1.,1.))
    p.add_argument('--interval-pace',type=float,default=0.,
                   help='Directional speed error on complete 240 ms video windows')
    p.add_argument('--run-gain',type=float,default=1.)
    p.add_argument('--integrated',action='store_true',
                   help='Fit a common pelvis path to overlapping camera displacement intervals')
    p.add_argument('--visual',type=float,default=0.)
    p.add_argument('--limb-shape',type=float,default=0.,
                   help='Match projected joint-to-joint vectors and stance width')
    p.add_argument('--stride-shape',type=float,default=0.,
                   help='Increase relative ankle tracking on wider steps in the same camera')
    p.add_argument('--step-weight',type=float,default=0.,
                   help='Forward cost on the swing clearance requested by the inverse plan')
    p.add_argument('--prefix',type=Path)
    p.add_argument('--inherit-impulses',action='store_true',
                   help='Preserve the prefix impact response before switching inverse plans')
    p.add_argument('--until',type=float)
    p.add_argument('--horizon',type=int,default=46)
    p.add_argument('--touchdown-preview',type=float,default=0.,
                   help='Extra seconds beyond predicted landing in the jump horizon')
    p.add_argument('--commit',type=int,default=15)
    p.add_argument('--carry',action='store_true',
                   help='Keep the last predicted tail as the next initial guess')
    p.add_argument('--bridge',action='store_true',
                   help='Carry the previous controller into an upright reference extension')
    p.add_argument('--guard',action='store_true',
                   help='Retry unstable video pace refinements from earlier integration states')
    p.add_argument('--anchor',nargs=2,type=float,metavar=('WEIGHT','SECONDS'),
                   help='Strengthen body tracking at the end of each preview')
    p.add_argument('--loops',type=int,default=3)
    p.add_argument('--log',type=int,default=3)
    p.add_argument('--pieces',type=int,default=1)
    p.add_argument('--contact-segments',action='store_true',
                   help='Linearize separately before and after each contact switch')
    p.add_argument('--effort',type=float,default=.27)
    p.add_argument('--terminal',type=float,default=9.)
    p.add_argument('--pose',type=float,default=1.)
    p.add_argument('--rate',type=float,default=1.)
    p.add_argument('--close-gaps',type=int,choices=range(11),default=0,
                   help='Feasibility-driven solver initialization before continuous simulation')
    p.add_argument('--drift-cost',type=float,default=0.,
                   help='Weight on forward projected horizontal tracking error')
    p.add_argument('--racket',type=float,default=1.)
    p.add_argument('--reg',type=float,default=.8)
    p.add_argument('--cap',type=float,default=.60)
    p.add_argument('--recoil',action='store_true')
    p.add_argument('--centered',action='store_true',
                   help='Refresh the nominal inertia after the inverse fit')
    args=p.parse_args()
    if (args.integrated or args.guard or args.interval_pace) and not args.run_match:
        p.error('Pace controls require a training running report')
    args.out.mkdir(exist_ok=False,parents=True)
    if args.retarget or args.refine:
        meta=json.loads((args.plan/'metrics.json').read_text())
        if (args.plan/'finish.npz').exists():
            from .g1_finish import join
            with np.load(Path(meta['original'])/'control.npz') as prefix, np.load(args.plan/'finish.npz') as tail:
                plan=join(dict(prefix),dict(tail))
        else:
            plan=dict(np.load(args.plan/'control.npz'))
    else:
        plan,meta=read_plan(args.plan)
    if args.approach_prior or args.handover:
        if (not args.refine or not args.approach_prior or not args.handover or not args.bridge
                or args.run_match or (args.until and args.until>args.handover[0])):
            p.error('Use both --approach-prior and --handover with --refine --bridge before the join')
        spec=json.loads((args.approach_prior/'metrics.json').read_text())
        if spec['side']!=meta['side'] or spec['hand']!=meta['hand']:
            raise ValueError('Incompatible approach controller')
        with np.load(args.approach_prior/'control.npz') as entry:
            plan=landing_reference(plan,entry,*args.handover)
    m,_,mot=build(meta['hand'])
    model=Model(m,mot,args.threads,contact_segments=args.contact_segments)
    if args.refine:
        obj=refine_prior(model,plan,args.effort,args.terminal,args.racket,args.pose,args.rate)
    elif args.retarget:
        goal=json.loads((args.retarget/'metrics.json').read_text())
        j=int(meta['side']=='far')
        if goal['handedness'][j]!=meta['hand']:
            raise ValueError('The controller uses a different racket hand')
        obj=controller_prior(model,plan,goal['hits'],j,args.effort,args.terminal,args.racket,
                             args.pose,args.rate,args.arm)
    else:
        centered=args.centered or meta.get('settings',{}).get('centered',False)
        if centered:
            source=json.loads((Path(meta['source'])/'metrics.json').read_text())
            plan=centered_targets(model,plan,source['hits'],int(meta['side']=='far'))
        obj=Objective(model,plan,args.effort,args.terminal,args.racket,args.recoil or centered,
                      args.pose,args.rate)
    if args.body_cost is not None or args.rim or args.limb or args.shaft_guard or args.shaft_sweep:
        obj.body_cost=BodyCost(model,*(args.body_cost or [0.]*4),rim=args.rim,
                               limb=args.limb,shaft=args.shaft_guard,sweep=args.shaft_sweep)
    if args.foot_passage:
        from .g1_passage import Passage
        obj.passage_cost=Passage(model,args.foot_passage)
    if args.visual or args.limb_shape or args.stride_shape:
        from .g1_fit import camera_targets
        from .g1_corpus import split
        if not args.video or split(json.loads(args.video.with_suffix('.json').read_text()))!='train':
            raise ValueError('Use a training camera only')
        video=np.load(args.video)
        points=camera_targets(video,obj.t,int(meta['side']=='far'))
        if args.visual:
            obj.visual_cost=VisualCost(model,video['camera'],points,args.visual)
        if args.limb_shape:
            obj.visual_cost=VisualCost(model,video['camera'],points,args.limb_shape,
                                       relative=True,previous=obj.visual_cost)
        if args.stride_shape:
            obj.visual_cost=VisualCost(model,video['camera'],stride_marks(points),args.stride_shape,
                                       relative=True,previous=obj.visual_cost)
    if args.run_match:
        from .g1_running import refine_cost
        report=json.loads(args.run_match.read_text())
        info=json.loads((args.run_match.parent.parent/report['trial']/'metrics.json').read_text())
        side=int(meta['side']=='far')
        if (not args.refine or info['mode']!='actuated_guided' or
                Path(info['plans'][side]).resolve()!=args.plan.resolve()):
            raise ValueError('Match the training audit to the original --refine controller')
        obj.visual_cost=refine_cost(obj,meta,report,*args.pace,args.run_gain,
                                    integrated=args.integrated,interval=args.interval_pace)
    if (args.plant_window or args.soft_landing) and not args.traction:
        p.error('Plant preview and landing damping need --traction')
    if args.traction:
        if not args.refine:
            p.error('--traction requires a prior control plan (--refine)')
        from .g1_traction import Traction,supports,plant_supports
        support=(plant_supports(model,plan,args.plant_window) if args.plant_window
                 else supports(model,plan))
        obj.visual_cost=Traction(model,support,*args.traction,previous=obj.visual_cost,
                                 landing=args.soft_landing)
    if args.step_weight:
        if ('clearance' not in plan or 'on' not in plan or
                plan['clearance'].shape!=(len(obj.t),2) or
                np.any(plan['on'][plan['clearance']>0.]>.5)):
            p.error('--step-weight needs a matching --clearance inverse plan')
        from .g1_traction import SoleLift
        obj.visual_cost=SoleLift(model,plan['clearance'],args.step_weight,previous=obj.visual_cost)
    if args.anchor:
        obj.visual_cost=TailCost(obj,*args.anchor,previous=obj.visual_cost)
    if args.shaft_detour:
        from .g1_clearance import Guide
        obj.visual_cost=Guide(model,meta['hand'],obj.t,obj.X,obj.hits,args.shaft_detour,
                              other=obj.visual_cost)
        args.detours=obj.visual_cost.report
        print('shaft detours',args.detours,flush=True)
    if args.tuck_prior:
        if not args.refine:
            p.error('--tuck-prior requires a solved controller and --refine')
        from .g1_tuck import FreeArm
        obj.visual_cost=FreeArm(model,meta['hand'],obj.t,obj.X,plan,args.tuck_prior,
                                other=obj.visual_cost)
        args.tuck_events=obj.visual_cost.report
        print('free arm',args.tuck_events,flush=True)
    if args.drift_cost:
        from .g1_recovery import DriftCost
        obj.drift_cost=DriftCost(args.drift_cost)
    prior=None
    if args.inherit_impulses and (not args.prefix or not args.recoil):
        p.error('Inheriting past impacts requires --prefix and --recoil')
    if args.prefix:
        prior=dict(np.load(args.prefix/'control.npz'))
        previous=json.loads((args.prefix/'metrics.json').read_text())
        if previous['hand']!=meta['hand'] or previous['side']!=meta['side'] or not args.until:
            raise ValueError('Incompatible controller or unspecified prefix duration')
        if args.inherit_impulses:
            init=json.loads((Path(previous['config']['plan'])/'metrics.json').read_text())
            obj.hits=contact_prefix(obj.t,obj.hits,prior,args.until,init['source'],meta['source'])
            obj.recoil=inherit_impulses(obj.t,obj.steps,obj.hits,obj.recoil,prior,args.until)
    result,history=run(obj,args.commit,args.log,args.stop,prior,args.until,
                       horizon=args.horizon,loops=args.loops,carry=args.carry or args.bridge,
                       use_bridge=args.bridge,guard=args.guard,
                       touchdown_preview=args.touchdown_preview,
                       initial_gain=plan['K'] if args.retarget or args.refine else None,
                       pieces=args.pieces,reg=args.reg,cap=args.cap,close_gaps=args.close_gaps)
    if prior is not None:
        history=[h for h in previous['history'] if h['t']<=args.until]+history
    np.savez_compressed(args.out/'control.npz',**result)
    doc=dict(history=history,config=vars(args),hand=meta['hand'],side=meta['side'],
             time=float(result['t'][-1]),events=[s for h in history for s in h['shots']])
    (args.out/'metrics.json').write_text(json.dumps(doc,default=str,allow_nan=False,indent=2))


if __name__=='__main__':
    main()
