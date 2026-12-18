"""Constrained continuous G1 motion around measured badminton contact knots."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.interpolate import CubicHermiteSpline

from .video_dynamics import Inertia
from .video_grip import Grip


def mesh(stop,hits,fps):
    """Regular subintervals with a knot precisely at every racket impact."""
    edges=np.r_[0.,hits,stop]
    count=np.maximum(1,np.rint(np.diff(edges)*fps).astype(int))
    t=np.r_[np.concatenate([np.linspace(a,b,n,endpoint=False)
                 for a,b,n in zip(edges[:-1],edges[1:],count,strict=True)]),stop]
    return t,np.cumsum(count)[:-1]


def derive(x,h):
    """Local derivatives on a nonuniform time mesh."""
    w=h[:,None]
    slope=(x[1:]-x[:-1])/w
    span=w[1:]+w[:-1]
    v=(slope[1:]*w[:-1]+slope[:-1]*w[1:])/span
    a=(slope[1:]-slope[:-1])*(2./span)
    return torch.cat([slope[:1],v,slope[-1:]]), torch.cat([a[:1],a,a[-1:]])


def pins(t,idx,q,jac,want,left):
    """Smooth affine projection on pose and the single normal-speed equality.

    Keeps tangential racket motion and all leg joint channels trainable.
    """
    tensor=lambda a:torch.as_tensor(a,device=q.device,dtype=q.dtype)
    lead=21 if left else 28
    mask=np.zeros(35)
    mask[:6]=1.
    mask[18:21]=1.
    mask[lead:lead+7]=1.
    active=tensor(mask)
    radii=np.zeros(35)
    radii[18:21]=[.24,.19,.22]
    radii[lead:lead+7]=[1.,.97,.94,1.,.88,.7,.7]
    gradient=jac*tensor(radii)
    mask_active=tensor((radii>0).astype(float))
    rates=tensor([10.]*18+[32.,37.,37.]+[37.,37.,37.,37.,37.,22.,22.]*2)*.937
    # Reciprocal work direction of the arm task-space Jacobian.
    correction=gradient/(jac*gradient).sum(1,keepdim=True).clamp_min(1.e-8)
    coeff=np.zeros((len(t),len(idx)))
    rate=np.zeros_like(coeff)
    for j,i in enumerate(idx):
        dt=t-t[i]
        width=min(.205,.48*np.min(abs(t[idx[idx!=i]]-t[i]),initial=1.))
        c=np.maximum(0.,1.-(dt/width)**2)
        coeff[:,j]=c**5
        rate[:,j]=dt*c**9
        s=slice(i-1,i+2)
        slope=np.gradient(rate[s,j],t[s])[1]
        rate[:,j]/=slope
        coeff[:,j]-=np.gradient(coeff[s,j],t[s])[1]*rate[:,j]
    coeff,rate=tensor(coeff),tensor(rate)
    index=torch.as_tensor(idx,device=q.device)
    h=tensor(np.diff(t))
    def bound(x):
        x=x+coeff@((q-x.index_select(0,index))*active)
        v=derive(x,h)[0].index_select(0,index)
        adjusted=v+(want-(jac*v).sum(1))[:,None]*correction
        # Redistribute normal work when a single wrist is saturated. The
        # derivative of the redistribution is included in the pose solve.
        for _ in range(4):
            adjusted=adjusted+(adjusted.clamp(-rates,rates)-adjusted)*mask_active
            diff=(want-(jac*adjusted).sum(1))[:,None]
            room=(adjusted*(gradient*diff).sign()<rates-1.e-5)
            free=gradient*room
            adjusted=adjusted+diff*free/(jac*free).sum(1,keepdim=True).clamp_min(1.e-7)
        return x+rate@(adjusted-v)
    return bound


def ground_loading(r,pos,rot,f,m,tau,stance):
    """Split the inferred support wrench over the available G1 soles.

    Approximate the pressure centre by clipping it to each footprint. Wrench
    residuals remain visible as errors, never external forces on the model.
    """
    feet=r.feet(pos,rot)
    root=pos[:,:1]
    off=feet-root
    with torch.no_grad():
        z=f[:,2].clamp_min(70.)
        h=root[:,0,2]
        ideal=torch.stack([(-m[:,1]-h*f[:,0])/z,(m[:,0]-h*f[:,1])/z],1)
        line=off[:,0,:2]-off[:,1,:2]
        alpha=((ideal-off[:,1,:2])*line).sum(1)/line.square().sum(1).clamp_min(.001)
        left=torch.where(stance[:,1]>0.,alpha.clamp(0.,1.),1.)*stance[:,0]
        weights=torch.stack([left,stance[:,1]*(1.-left)],1)
        basis=rot[:,r.ankles,:2,:2]
        hlocal=((ideal[:,None,:]-off[:,:,:2]).unsqueeze(-1)*basis).sum(2)
        local=torch.stack([hlocal[...,0].clamp(-.074,.073),hlocal[...,1].clamp(-.031,.031)],2)
    cop=feet+(rot[:,r.ankles,:,:2]@local.unsqueeze(-1)).squeeze(-1)
    support=f[:,None]*weights[...,None]
    residual=m-torch.linalg.cross(cop-root,support).sum(1)
    lever=cop[:,:,None]-pos[:,1:13].reshape(-1,2,6,3)
    axes=(rot[:,1:13]@r.jaxes[:12,:,None]).squeeze(-1)
    torque=torch.linalg.cross(lever,support[:,:,None]).reshape(-1,12,3)
    leg=tau[:,:12]-(axes*torque).sum(-1)
    return torch.cat([leg,tau[:,12:]],1),residual,feet


def objective(r,prior,left,h,plant):
    lo,hi=r.bounds.unbind(1)
    gain=r.t([.11,.11,.07,.21,.21,.22]+[.40,.33,.30,.45,.45,.33]*2+
             [.34,.25,.27]+[.50,.41,.42,.50,.55,.52,.55]*2)
    on=plant
    edge=on[1:]*on[:-1]
    air=(1.-on).prod(1)
    rate=torch.cat([r.t([5.8,5.8,3.5,7.,7.,9.]),r.rate])
    # All rates use video time. No phase is stretched at playback.
    def cost(x,progress,diagnostic=False):
        xyz,rot=r.fk(x)
        v,a=derive(x,h)
        force,moment,free=r.required(xyz,rot,x,v,a,left)
        joints,residual,feet=ground_loading(r,xyz,rot,force,moment,free,on)
        torque=joints/r.tmax
        z=r.clearance(xyz,rot)
        collision=r.gap(xyz,rot,left)
        margin=torch.minimum(x[:,6:]-lo,hi-x[:,6:])
        if diagnostic:
            return dict(x=x,v=v,a=a,force=force,moment=residual,tau=joints,ratio=torque,
                        support=z,gap=collision.min(1).values,limit=margin.min(1).values,
                        speed=(v/rate).abs().amax(1),on=on,feet=feet)
        fidelity=((x-prior)/gain).square()
        same=fidelity[:,:3].sum(1).mean()+.36*fidelity[:,3:6].sum(1).mean()+2.6*fidelity[:,6:].mean()
        derivative=.26*(v/rate).square().sum(1).mean()
        derivative+=.33*(a/(rate*6.)).square().sum(1).mean()
        derivative+=.24*((a[1:]-a[:-1])/(rate*3.)).square().sum(1).mean()
        # Keep an interpolation margin at the extrema of angle and speed.
        limits=((.010-margin).relu()/.009).square().sum(1).mean()
        limits+=((v[:,6:].abs()/r.rate-.92).relu()/.042).square().sum(1).mean()
        geom=((.006-collision).relu()/.006).square().sum(1).mean()
        floor=((.0008-z).relu()/.0025).square().sum(1).mean()
        touch=(((z-.0006)/.006).square()*on).sum(1).mean()
        tangent=(feet[1:,:,:2]-feet[:-1,:,:2])/h[:,None,None]
        slip=((tangent/.24).square().sum(2)*edge).sum(1).mean()
        clearance=(((.018-z).relu()/.018).square()*(1.-on)).sum(1).mean()
        # Limit tangential support impulses and leave the COM ballistic in flight.
        N=force[:,2]
        shear=(force[:,:2].norm(dim=1)-.8*N).relu()/135.
        balance=(shear.square()+((-N).relu()/130.).square()+((N-1100.).relu()/180.).square()).mean()
        balance+=((residual/105.).square().sum(1)).mean()
        balance+=((force/125.).square().sum(1)*air).mean()
        # Prioritize actuated torque violations. Leg values include an estimated
        # support wrench. Arm and waist values use unconstrained inverse dynamics.
        over=(torque.abs()-.91).relu()
        load=.68*over[:,:12].square().sum(1).mean()+over[:,12:].square().sum(1).mean()
        load+=.013*torque.square().sum(1).mean()
        extreme=(torque[:,12:].abs()-1.).relu().square().sum(1).mean()
        blend=.1+.9*progress
        return same+derivative+(.16+.84*progress)*(.30*slip+touch+.38*clearance)+(
                .25+.84*progress)*balance+(.24+3.3*progress)*load+blend*(28.*geom+9.*floor+5.*limits)+(
                progress.square()*16.)*extreme
    return cost,gain


def fit_path(r,t,pose,plant,idx,jac,target,left,steps):
    original=r.t(pose)
    n=len(t)
    h=r.t(np.diff(t))
    cost,gain=objective(r,original,left,h,r.t(plant))
    pin=pins(t,idx,original[idx],r.t(jac),r.t(target),left)
    # Suppress alternating-gradient modes of second derivatives. Mirror
    # boundaries avoid the FFT treating the end of the rally as its start.
    half=torch.arange(n+1,device=r.device)
    window=1./(1.+(1.-torch.cos(torch.pi*half/n))*38.)
    u=torch.zeros_like(original,requires_grad=True)
    def curve():
        y=torch.fft.rfft(torch.cat([u,u.flip(0)]),dim=0)
        z=torch.fft.irfft(y*window[:,None],n=2*n,dim=0)[:n]
        return pin(original+gain*z)
    loop(r,u,curve,cost,steps)
    with torch.no_grad():
        result=cost(curve(),1.,True)
    return {k:v.detach().cpu().numpy() for k,v in result.items()}


def loop(r,u,curve,cost,steps):
    device=r.device
    cuda=str(device).startswith('cuda')
    lr=r.t(.038)
    progress=r.t(0.)
    opt=torch.optim.Adam([u],lr=lr,capturable=cuda,fused=cuda,betas=(.90,.98))
    def step():
        opt.zero_grad(set_to_none=True)
        loss=cost(curve(),progress)
        loss.backward()
        opt.step()
        return loss.detach()
    graph=None
    if cuda:
        stream=torch.cuda.Stream(device=device)
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(4):
                loss=step()
            graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph,stream=stream):
                loss=step()
        torch.cuda.current_stream().wait_stream(stream)
    for j in range(steps):
        f=j/steps
        progress.fill_(min(1.,f*1.33))
        lr.fill_(.041*(.010+.99*(np.cos(f*np.pi*.5)**2)))
        if graph is not None:
            graph.replay()
        else:
            loss=step()
        if j%250==0 or j==steps-1:
            print('refine',j,float(loss),flush=True)
            if not torch.isfinite(loss):
                raise ValueError("Unstable trajectory optimization")


def polish(args,side,r,trace,meta):
    left=meta['handedness'][side]=='left'
    g=Grip(left)
    selected=[hit for hit in meta['hits'] if hit['side']==side]
    t,idx=mesh(meta['duration'],np.array([hit['time'] for hit in selected]),args.fps)
    original=CubicHermiteSpline(trace['t'],trace['x'][:,side],trace['dx'][:,side])
    q=original(t)
    jac=[]
    target=[]
    for j,hit in zip(idx,selected,strict=True):
        n=np.array(hit['normal'])
        J=g.jacobian(q[j],1.)[2]
        jac.append(n@J)
        target.append(n@hit['face'])
    hand=('near','far')[side]
    contacts=np.load(args.body/f'point_{args.index:03d}_{hand}.npz')['planted']
    phase=contacts[np.rint(t*25.).astype(int).clip(0,len(contacts)-1)]
    out=fit_path(r,t,q,phase,idx,np.stack(jac),np.array(target),left,args.steps)
    out.update(t=t,idx=idx,jac=jac,target=target)
    np.savez_compressed(args.out/(hand+'.npz'),**out)
    report=dict(side=hand,frames=len(t),max_rate_ratio=float(out['speed'].max()),
                min_limit=float(out['limit'].min()),min_gap=float(out['gap'].min()),
                overlap=int((out['gap']<-.0001).sum()),min_floor=float(out['support'].min()),
                upper_p99=float(np.quantile(abs(out['ratio'][:,12:]),.99)),
                upper_max=float(abs(out['ratio'][:,12:]).max()),
                upper_excess=float((abs(out['ratio'][:,12:]).max(1)>1.).mean()),
                normal_speed_error=float(np.abs(np.sum(out['v'][idx]*jac,axis=1)-target).max()))
    print(json.dumps(report),flush=True)
    (args.out/(hand+'.json')).write_text(json.dumps(report,indent=2))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('pair','body','out'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--index',type=int,default=71)
    p.add_argument('--fps',type=int,default=90)
    p.add_argument('--device',default='cuda:0')
    p.add_argument('--steps',type=int,default=1850)
    args=p.parse_args()
    args.out.mkdir(exist_ok=False,parents=True)
    torch.set_num_threads(1)
    g=Grip(False)
    r=Inertia(g.m,g.mot,args.device)
    trace=np.load(args.pair/'pair.npz')
    meta=json.loads((args.pair/'metrics.json').read_text())
    for side in (0,1):
        polish(args,side,r,trace,meta)


if __name__=='__main__':
    main()
