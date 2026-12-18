"""Distil local G1 whole-body policies from physically solved training strokes.

A pose window generates BOTH a 29-dimensional target and the feedback map
from 70 measured tangent errors to motor corrections. The reference may be
selected by an incoming shuttle, but the regressor gets no rally clock,
skill ID, absolute court position, or teacher controls as input. This is
skill-specific imitation. Interpolation in a known skill and transfer to
another stroke must be reported separately.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from torch import nn

OFFSETS=(0,1,4,12)
# Time offsets index reference poses, never observations of future play.
TEMPORAL=OFFSETS+(-1,-5,-12,24)
WIDTH=29*71
NOISE=np.r_[np.full(3,.012),np.full(3,.025),np.full(29,.035),
            np.full(3,.15),np.full(3,.28),np.full(29,.48)]


def context(q,v,*,temporal=False):
    if (q.ndim!=2 or q.shape[1]!=36 or v.shape!=(len(q),35) or len(q)<2
            or not np.isfinite(q).all() or not np.isfinite(v).all()):
        raise ValueError('Invalid 100 Hz reference')
    offsets=TEMPORAL if temporal else OFFSETS
    grid=np.clip(np.arange(len(q)-1)[:,None]+offsets,0,len(q)-1)
    pose=q[grid]
    pose[:,:,:2]-=pose[:,:1,:2].copy()
    # Canonical hemisphere is also well-defined close to 180 degrees.
    quat=pose[:,:,3:7]
    main=np.take_along_axis(quat,abs(quat).argmax(-1,keepdims=True),axis=-1)
    quat*=np.where(main<0.,-1.,1.)
    return np.concatenate([pose,v[grid]],-1).reshape(len(q)-1,-1)


def pack(q,u,K):
    return np.column_stack([u-q[:-1,7:],(K*NOISE).reshape(len(u),-1)])


def unpack(q,output):
    return q[:-1,7:]+output[:,:29],output[:,29:].reshape(len(output),29,70)/NOISE


def source(folder,hand):
    doc=json.loads((folder/'metrics.json').read_text())
    if doc['hand']!=hand:
        raise ValueError('Cannot transfer a controller to the opposite hand')
    if 'teacher_rally' in doc:
        from .g1_program import labels
        return labels(folder,doc)
    if doc.get('training'):
        meta=json.loads(Path(doc['training']['meta']).read_text())
        if meta['split']!='train':
            raise ValueError('Expected a training stroke')
    with np.load(folder/'control.npz') as data:
        if not np.all(data['steps']==20) or not np.allclose(np.diff(data['t']),.01):
            raise ValueError('Require 100 Hz on the native court')
        return dict(data)


class Pupil(nn.Module):
    """Learned features and a multi-output linear least squares readout."""
    def __init__(self,inputs,width,*,temporal=False):
        super().__init__()
        self.width=width
        self.inputs=inputs
        self.temporal=temporal
        if temporal and inputs!=len(TEMPORAL)*71:
            raise ValueError('Temporal policy requires a two-sided pose window')
        for name,n in [('x',inputs),('y',WIDTH)]:
            self.register_buffer(name+'_mean',torch.zeros(n))
            self.register_buffer(name+'_std',torch.ones(n))
        self.layers=nn.ModuleList([nn.Sequential(nn.Linear(inputs if j==0 else width,width),
                                      nn.LayerNorm(width),nn.SiLU()) for j in range(3)])
        self.head=nn.Linear((6 if temporal else 3)*width,WIDTH,bias=False)

    @torch.no_grad()
    def normalize(self,x,y):
        for name,a in [('x',x),('y',y)]:
            getattr(self,name+'_mean').copy_(a.mean(0))
            getattr(self,name+'_std').copy_(a.std(0,unbiased=False).clamp_min(
                                          .012 if name=='x' else .0003))

    def features(self,x):
        h=((x-self.x_mean)/self.x_std).clamp(-12.,12.)
        outputs=[]
        for layer in self.layers:
            h=layer(h)
            outputs.append(h)
        if self.temporal:
            # Pairwise interactions between progressively deeper features
            # add readout capacity without doubling all three hidden layers.
            a,b,c=outputs
            outputs.extend((a*b,b*c,c*a))
        return torch.cat(outputs,-1)

    def forward(self,x):
        return self.head(self.features(x))

    @torch.no_grad()
    def refit(self,x,y,ridge):
        """Fit the last layer in double precision after nonlinear training."""
        if ridge<=0.:
            raise ValueError('Readout regularization must be positive')
        F=self.features(x).double()
        Y=(y.double()-self.y_mean)/self.y_std
        dual=len(F)<=F.shape[1]
        G=F@F.T if dual else F.T@F
        G.diagonal().add_(ridge)
        L=torch.linalg.cholesky(G)
        w=F.T@torch.cholesky_solve(Y,L) if dual else torch.cholesky_solve(F.T@Y,L)
        self.head.weight.copy_(w.T)

    @torch.no_grad()
    def interpolate(self,x,y):
        """Minimum norm readout for a fixed training library via QR of F.T.

        Adjacent frames in a quiet stance can have nearly identical features
        but different feedback. Forming F @ F.T squares the condition number.
        Do not use this option to estimate performance on new references.
        """
        if (x.dtype!=torch.float64 or y.dtype!=torch.float64 or
                self.head.weight.dtype!=torch.float64 or
                not 0<len(x)<=self.head.in_features or y.shape!=(len(x),WIDTH)):
            raise ValueError('Need a wide double-precision feature matrix')
        features=self.features(x)
        target=(y-self.y_mean)/self.y_std
        try:
            weight=torch.linalg.lstsq(features,target,driver='gels').solution
        except torch.linalg.LinAlgError as exc:
            raise ValueError('Dependent motion features') from exc
        error=(features@weight-target).abs().max()
        if not torch.isfinite(error) or error>1.e-5:
            raise ValueError(f'Inconsistent regression targets, normalized error {float(error):g}')
        self.head.weight.copy_(weight.T)

    @torch.no_grad()
    def infer(self,q,v):
        x=torch.as_tensor(context(q,v,temporal=self.temporal),
                          device=self.x_mean.device,dtype=self.x_mean.dtype)
        pred=(self(x)*self.y_std+self.y_mean).double().cpu().numpy()
        if not np.isfinite(pred).all():
            raise FloatingPointError('Nonfinite motor prediction')
        return unpack(q,pred)

    @classmethod
    def load(cls,file,hand,device='cpu',expected=None):
        state=torch.load(file,map_location=device,weights_only=True)
        if state['format']!=1 or state['hand']!=hand:
            raise ValueError('Mismatched G1 pupil')
        if expected is not None and any(state.get(k)!=v for k,v in expected.items()):
            raise ValueError('Mismatched training split or feature architecture')
        dtype=state['policy']['x_mean'].dtype
        if dtype not in (torch.float32,torch.float64):
            raise ValueError('Unsupported G1 pupil precision')
        net=cls(state['inputs'],state['width'],temporal=state.get('temporal',False))
        net=net.to(device=device,dtype=dtype)
        net.load_state_dict(state['policy'])
        return net.eval()


def install(book,net):
    """Build feedback maps before play without changing the reference motion."""
    for plan in book:
        plan['ctrl'],plan['K']=net.infer(plan['q'],plan['v'])


def install_pair(book,base,net,extra):
    """Freeze the original skill outputs when adding an independent regressor."""
    if not 0<base<len(book):
        raise ValueError('Expected both base and additional motion windows')
    install(book[:base],net)
    install(book[base:],extra)


def compact_state(net):
    """Store promoted float32 tensors losslessly. Preserve the double readout.

    Only shrink a layer that round-trips exactly. The normalization buffers
    retain the inference dtype used by the original checkpoint reader.
    """
    state=net.state_dict()
    for key,value in state.items():
        if key.startswith('layers.') and value.dtype==torch.float64:
            small=value.float()
            if torch.equal(value,small.double()):
                state[key]=small
    return state


def dataset(clips,device,dtype=torch.float32,*,temporal=False):
    def cat(values):
        return torch.as_tensor(np.concatenate(values),dtype=dtype,device=device)
    x=cat([context(d['q'],d['v'],temporal=temporal) for d in clips])
    y=cat([pack(d['q'],d['ctrl'],d['K']) for d in clips])
    return x,y


def train(args):
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    if args.readout_from and args.steps:
        raise ValueError('Use --steps 0 for a fixed feature refit')
    if not args.readout_from and args.steps<1:
        raise ValueError('Train the feature extractor or supply a checkpoint')
    out=args.out
    clips=[source(f,args.hand) for f in args.skills]
    temporal=getattr(args,'temporal',False)
    X,Y=dataset(clips,args.device,temporal=temporal)
    if args.stride:
        if args.stride<3:
            raise ValueError('Hold one reference row out of at least three')
        train=torch.arange(len(X),device=X.device)%args.stride!=args.stride//2
    else:
        train=torch.ones(len(X),dtype=torch.bool,device=X.device)
    x,y=X[train],Y[train]
    sources=[str(k) for k in args.skills]
    if args.readout_from:
        expected=dict(sources=sources,rows=len(X),fitted=len(x),width=args.width,inputs=x.shape[1])
        if args.stride:
            expected['stride']=args.stride
        net=Pupil.load(args.readout_from,args.hand,x.device,expected)
    else:
        net=Pupil(x.shape[1],args.width,temporal=temporal).to(x.device)
        net.normalize(x,y)
    target=(y-net.y_mean)/net.y_std
    config=dict(format=1,hand=args.hand,width=args.width,inputs=x.shape[1],rows=len(X),
                fitted=len(x),sources=sources,stride=args.stride,
                parameters=sum(p.numel() for p in net.parameters()))
    if temporal:
        config.update(temporal=True,offsets=list(TEMPORAL))
    out.mkdir(parents=True,exist_ok=False)
    (out/'config.json').write_text(json.dumps(dict(config,args=vars(args)),default=str,indent=2))
    print(json.dumps(config),flush=True)
    opt=torch.optim.AdamW(net.parameters(),lr=args.lr,weight_decay=.003,fused=x.is_cuda)
    lr=torch.optim.lr_scheduler.CosineAnnealingLR(opt,args.steps,eta_min=args.lr*.06)
    t0=monotonic()
    def report(j,which):
        with torch.no_grad():
            err=net(X)*net.y_std+net.y_mean-Y
            def stats(z):
                return dict(command_mrad=float(z[:,:29].square().mean().sqrt()*1000),
                            max_command_mrad=float(z[:,:29].abs().max()*1000),
                            feedback_mrad=float(z[:,29:].square().mean().mul(70).sqrt()*1000))
            row=dict(step=j,phase=which,elapsed_s=monotonic()-t0,train=stats(err[train]))
            if args.stride:
                row['omitted']=stats(err[~train])
            print(json.dumps(row,allow_nan=False),flush=True)
            with (out/'train.jsonl').open('a') as file:
                print(json.dumps(row),file=file)
    def save(j,name):
        path=out/(name+'.pt')
        policy=compact_state(net) if getattr(args,'compact',False) else net.state_dict()
        torch.save(dict(config,step=j,policy=policy),path.with_suffix('.tmp'))
        path.with_suffix('.tmp').replace(path)
    for j in range(1,args.steps+1):
        idx=torch.randint(len(x),(args.batch,),device=x.device)
        err=net(x[idx])-target[idx]
        loss=err[:,:29].square().mean()+.37*err[:,29:].square().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),2.)
        opt.step()
        lr.step()
        if j==1 or j%args.log==0 or j==args.steps:
            report(j,'adam')
        if j%args.every==0 or j==args.steps:
            save(j,f'pupil_{j:05d}')
    net.eval()
    del opt,lr
    if args.precise_readout or args.qr_readout or net.x_mean.dtype==torch.float64:
        # Keep both ends of the regression in the same precision. Casting
        # features only after the forward pass loses near-rest differences.
        net.double()
        X,Y=dataset(clips,args.device,torch.float64,temporal=temporal)
        x,y=X[train],Y[train]
    if args.qr_readout:
        net.interpolate(x,y)
        report(args.steps,'qr')
    else:
        net.refit(x,y,args.ridge)
        report(args.steps,'ridge')
    save(args.steps,'pupil')


def perturbations(batch,n,hit,span,amplitude,seed):
    """Common random action disturbances to compare feedback and no feedback."""
    out=np.zeros((batch,n,29))
    rng=np.random.default_rng(seed)
    for offset in (-25,-8,4):
        a=max(0,hit+offset)
        out[1:,a:a+4]=rng.uniform(-1.,1.,(batch-1,1,29))*span*amplitude
    return out


def stress(hand,skills,file,out,batch=9,amplitude=.016,seed=112,calibrate=0):
    """A motor-only native test. No predicted or actual shuttle impulses."""
    import mujoco
    from .mimic_motor import build
    from .g1_ddp import Model
    torch.set_num_threads(1)
    net=Pupil.load(file,hand)
    m,d,mot=build(hand)
    model=Model(m,mot,threads=6)
    results=[]
    for i,folder in enumerate(skills):
        clip=source(folder,hand)
        ref=np.column_stack([clip['q'],clip['v']])
        hit,=np.flatnonzero(clip['hits'][:,0])
        point=clip['hits'][hit,1:4]
        noise=perturbations(batch,len(ref)-1,hit,model.span,amplitude,seed+i)
        u,g=net.infer(clip['q'],clip['v'])
        options=[('pupil',u,g),('teacher',clip['ctrl'],clip['K']),
                 ('pupil_gain',clip['ctrl'],g),('pupil_motor',u,clip['K']),
                 ('open',u,np.zeros_like(g))]
        if calibrate:
            from .g1_calibrate import adapt
            options=[]
            for initial in ('network','pd'):
                data=dict(q=clip['q'],v=clip['v'],ctrl=u,hits=clip['hits'])
                history=adapt([data],model,calibrate,initial)
                print(initial,folder.name,'dynamics',history[0][0],history[0][-1])
                options.append((initial,data['ctrl'],data['K']))
        for name,ctrl,K in options:
            x,_,_=model.shoot(ref[0],np.zeros(35),ref,ctrl+noise,clip['steps'],
                              K,np.zeros_like(ctrl),np.zeros(batch),.60)
            err=np.linalg.norm(x[:,:,:3]-ref[None,:,:3],axis=-1)
            ori=abs((x[:,:,3:7]*ref[None,:,3:7]).sum(-1))
            fell=(x[:,:,2].min(1)<.33)|(ori.min(1)<.73)
            for j in range(batch):
                d.qpos[:]=x[j,hit,:36]
                mujoco.mj_fwdPosition(m,d)
                tip=float(np.linalg.norm(d.site_xpos[model.site]-point))
                ok=not fell[j] and err[j,-1]<.18 and tip<.125
                row=dict(skill=folder.name,controller=name,case=j,fell=bool(fell[j]),
                         tracked=bool(ok),mean_root_m=float(err[j].mean()),end_root_m=float(err[j,-1]),
                         spot_m=tip)
                results.append(row)
            print(folder.name,name,'tracked',sum(v['tracked'] for v in results[-batch:]),
                  'avg_error_m',round(float(err.mean()),5),flush=True)
    report=dict(model=str(file),hand=hand,batch=batch,amplitude=amplitude,seed=seed,
                calibrate=calibrate,rows=results)
    out.mkdir(exist_ok=False,parents=True)
    (out/'metrics.json').write_text(json.dumps(report,indent=2,allow_nan=False))
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--skills',type=Path,nargs='+',required=True)
    p.add_argument('--hand',choices=['left','right'],required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--device',default='cuda:0')
    p.add_argument('--steps',type=int,default=3400)
    p.add_argument('--width',type=int,default=512)
    p.add_argument('--batch',type=int,default=512)
    p.add_argument('--every',type=int,default=1700)
    p.add_argument('--log',type=int,default=250)
    p.add_argument('--seed',type=int,default=321)
    p.add_argument('--lr',type=float,default=.0012)
    p.add_argument('--ridge',type=float,default=1.e-6)
    p.add_argument('--qr-readout',action='store_true',
                   help='Use an unregularized double QR readout for a fixed motion library')
    p.add_argument('--temporal',action='store_true',
                   help='Include approach and recovery poses and layer interactions')
    p.add_argument('--compact',action='store_true',
                   help='Store exactly representable hidden weights in single precision')
    p.add_argument('--precise-readout',action='store_true',
                   help='Use float64 features, labels and weights in the final fit and at inference')
    p.add_argument('--readout-from',type=Path,
                   help='Reuse learned features from the same split with --steps 0')
    p.add_argument('--stride',type=int,default=0)
    p.add_argument('--stress',type=Path,help='Test this saved model on the native motor plant')
    p.add_argument('--trials',type=int,default=9)
    p.add_argument('--calibrate',type=int,default=0)
    p.add_argument('--noise',type=float,default=.016)
    args=p.parse_args()
    if args.stress:
        stress(args.hand,args.skills,args.stress,args.out,args.trials,args.noise,args.seed,args.calibrate)
    else:
        train(args)


if __name__=='__main__':
    main()
