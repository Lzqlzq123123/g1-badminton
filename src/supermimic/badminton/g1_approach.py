"""Adjust run-up and braking references for a measured incoming shuttle.

One steering decision is made when the incoming flight is detected. The
foot contacts and root motion result from motor commands in free dynamics.
"""
from __future__ import annotations

import numpy as np


def profile(height,hit,saved):
    """Unit translation and time derivative on the skill's 100 Hz clock."""
    n=len(height)
    # Clear any earlier transition, leave time to settle and reserve the
    # impact interval for the arm. Avoid requesting a turn during a leap.
    start,stop=max(saved,5),n-15
    before,after=hit-10,hit+13
    if height[hit]>.845:
        a=b=hit
        while a>0 and height[a]>.826:
            a-=1
        while b<n-1 and height[b]>.826:
            b+=1
        before=min(before,a-8)
        after=max(after,b+9)
    shortest=.01*min(before-start,stop-after)
    if shortest<.32:
        return np.zeros((n,2)),0.
    # The extrema of a quintic smoothstep and its derivative imply bounds
    # of 1.875 D/T on speed and 5.774 D/T² on acceleration.
    radius=min(.29,.55*shortest/1.875,2.40*shortest**2/5.774)
    t=np.arange(n)
    u=np.minimum((t-start)/(before-start),(stop-t)/(stop-after)).clip(0.,1.)
    slope=np.where(t<before,100./(before-start),-100./(stop-after))
    w=u**3*(10.+u*(-15.+6.*u))
    speed=30.*u**2*(1.-u)**2*slope
    return np.column_stack([w,speed]),radius


def response(dynamics,cost,target):
    """Map XY interception offsets to tangent states and motor commands.

    Each column solves a unit displacement in one direction with the same
    linearized dynamics. Both begin from zero position and velocity change.
    """
    from .g1_ddp import riccati
    n,nx,nz=dynamics.shape
    if (nx>=nz or cost.shape!=(n+1,nz,nz) or target.shape!=(n+1,nz,2)
            or not np.isfinite(target).all()):
        raise ValueError('Expected two sensitivity columns and a quadratic cost per knot')
    x=np.zeros((n+1,nx,2))
    u=np.zeros((n,nz-nx,2))
    for axis in range(2):
        gradient=-(cost@target[:,:,axis,None])[:,:,0]
        gain,k=riccati(dynamics,np.zeros((n,nx)),cost,gradient)
        for i in range(n):
            u[i,:,axis]=gain[i]@x[i,:,axis]+k[i]
            x[i+1,:,axis]=dynamics[i,:,:nx]@x[i,:,axis]+dynamics[i,:,nx:]@u[i,:,axis]
    if not np.isfinite(x).all() or not np.isfinite(u).all():
        raise FloatingPointError('Non-finite stride response')
    return x,u


def basis(model,plan,pieces=2):
    """Offline linearization of a *single* support/strike/recovery skill."""
    from .g1_ddp import refine_prior
    hit,=np.flatnonzero(plan['hits'][:,0])
    n=len(plan['ctrl'])
    if not np.all(plan['steps']==20) or model.m.opt.timestep!=.0005:
        raise ValueError('Expected a 100 Hz command on 2 kHz MuJoCo')
    shape,radius=profile(plan['q'][:-1,2],hit,0)
    if not radius:
        return None
    obj=refine_prior(model,plan,.21,28.,2.35,1.2,1.25)
    F,_=model.linearize(plan['q'][:-1],plan['v'][:-1]+plan['recoil'],obj.U,obj.steps,pieces)
    H,_=obj.quadratic(0,obj.X,obj.U,.3)
    H[-14:,:70,:70]+=np.diag(4.*obj.Q)
    task=np.zeros((n+1,99,2))
    task[:-1,:2]=shape[:,0,None,None]*np.eye(2)
    task[:-1,35:37]=shape[:,1,None,None]*np.eye(2)
    return response(F,H,task)


def tangent(pose,speed,command,coefficients,change):
    """Move the nominal 29 joint commands and their local balance reference."""
    from scipy.spatial.transform import Rotation
    n=len(pose)
    dx,du=coefficients
    if (dx.shape!=(n+1,70,2) or du.shape!=(n,29,2)
            or not np.isfinite(dx).all() or not np.isfinite(du).all()):
        raise ValueError('Inconsistent motor sensitivity')
    z=dx[:-1]@change
    rotation=Rotation.from_quat(pose[:,3:7],scalar_first=True)
    r=rotation*Rotation.from_rotvec(z[:,3:6])
    pose[:,3:7]=r.as_quat(scalar_first=True)
    pose[:,:3]+=z[:,:3]
    pose[:,7:]+=z[:,6:35]
    speed+=z[:,35:]
    command+=du@change


def reach(player,begin,contact,end,offset,fraction,coefficients=None):
    """Bias only the unexecuted XY reference. Leave reach in Z to the arm."""
    delta=np.asarray(offset,dtype=float)
    if (not player.step<=begin<contact<end<=len(player.nom) or
            not 0.<=fraction<=1. or delta.shape!=(3,) or
            not np.isfinite(delta).all() or not player.plan['hits'][contact,0]):
        raise ValueError('Expected an upcoming stroke with a finite displacement')
    section=slice(begin,end)
    shape,radius=profile(player.nom[section,2],contact-begin,player.saved)
    norm=np.linalg.norm(delta[:2])
    change=delta[:2]*min(fraction,radius/max(norm,1.e-12))
    if np.any(change):
        if coefficients is None:
            player.nom[section,:2]+=shape[:,:1]*change
            player.speed[section,:2]+=shape[:,1:]*change
        else:
            tangent(player.nom[section],player.speed[section],player.u[section],
                    coefficients,change)
        player.plan['hits'][contact,1:3]+=change
    return change

def screen(reference,rollouts,errors):
    """Choose the best predicted swing that can also brake in the dry run.

    No change is candidate zero. Retain it on a tie, on an unstable set or
    when the gain in racket precision is too small to justify retargeting.
    """
    if (reference.ndim!=2 or reference.shape[1]!=71 or rollouts.ndim!=3
            or rollouts.shape[1:]!=reference.shape or errors.shape!=(len(rollouts),)
            or not len(errors) or not np.isfinite(errors).all()):
        raise ValueError('Expected one finite contact error for every rollout')
    diff=rollouts[:,:,:3]-reference[None,:,:3]
    angle=abs(np.sum(rollouts[:,:,3:7]*reference[None,:,3:7],axis=2))
    stop=np.linalg.norm(diff[:,-1],axis=1)
    velocity=np.linalg.norm(rollouts[:,-1,36:39]-reference[-1,36:39],axis=1)
    drift=np.linalg.norm(diff[:,:,:2],axis=2).max(1)
    ok=((rollouts[:,:,2].min(1)>.41)&(abs(diff[:,:,2]).max(1)<.13)
        &(angle.min(1)>.93)&(stop<.104)&(velocity<.56)&(drift<.32))
    score=errors+.18*stop+.022*velocity
    score[1:]+=.003
    return (int(np.argmin(np.where(ok,score,np.inf))) if ok.any() else 0),ok


def preview(model,player,begin,contact,end,offset,fraction,coefficients=None):
    """Test alternative footwork in scratch worlds from the same measured state.

    The unknown outgoing impulse is excluded. The dry rollouts compare
    reachable racket positions and stability before the live hitting-arm
    solve. Only future reference states and commands can be committed.
    """
    import mujoco
    from types import SimpleNamespace
    first=player.step
    n=end-first
    if not 0<=first<=begin<contact<end or n>=len(player.nom)-first:
        raise ValueError('Invalid stride preview window')
    # The scale sweep includes the unchanged feedback and a small step for
    # late calls. Try the linearized joint response as well as XY steering.
    options=[(0.,None)]
    for basis_ in ([coefficients,None] if coefficients is not None else [None]):
        options.extend((k,basis_) for k in (1.,.69,.39))
    _,limit=profile(player.nom[begin:end,2],contact-begin,player.saved)
    fraction=min(fraction,limit/max(np.linalg.norm(np.asarray(offset)[:2]),1.e-12))
    rob=slice(first,end+1)
    ctrl=slice(first,end)
    raw=np.column_stack([player.nom[rob],player.speed[rob]])
    X=np.repeat(raw[None],len(options),axis=0)
    U=np.repeat(player.u[ctrl][None],len(options),axis=0)
    moves=[]
    for k,(ratio,coeff) in enumerate(options):
        item=SimpleNamespace(nom=X[k,:,:36],speed=X[k,:,36:],u=U[k],
            plan={'hits':player.plan['hits'][rob].copy()},step=0,saved=player.saved)
        delta=reach(item,begin-first,contact-first,n,offset,ratio*fraction,coeff)
        moves.append(delta)
    if not np.any(moves):
        return moves[0],dict(choice=0,errors=[],stable=[])
    actual=np.r_[player.d.qpos,player.d.qvel]
    result,_,_=model.shoot(actual,player.d.qacc_warmstart,X,U,np.full(n,20),
                    player.K[ctrl]*player.scale,np.zeros((n,29)),np.zeros(len(X)),player.cap)
    d=mujoco.MjData(model.m)
    goal=player.plan['hits'][contact]
    target=goal[1:4]+np.asarray(offset)
    error=[]
    for x in result[:,contact-first]:
        d.qpos[:]=x[:36]
        mujoco.mj_fwdPosition(model.m,d)
        axis=d.site_xmat[model.site].reshape(3,3)[:,2]
        tip=d.site_xpos[model.site]+.017*goal[0]*axis
        error.append(np.linalg.norm(tip-target))
    index,stable=screen(raw,result,np.asarray(error))
    if index:
        # The current simulator state is never overwritten from a forecast.
        chosen,b=options[index]
        reach(player,begin,contact,end,offset,chosen*fraction,b)
    return moves[index],dict(choice=index,errors=np.round(error,6).tolist(),
                             stable=stable.tolist())
