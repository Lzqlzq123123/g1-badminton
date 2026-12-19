"""Short-horizon return training on thousands of articulated G1s.

All 29 motors, the racket and the court are simulated by MuJoCo Warp. A
point shuttle is swept against the true moving elliptical strings. This
training task ends at the first hit or a miss. The impulse uses the nominal
effective mass of the current stroke. Recoil, recovery and subsequent
rallies are tested in the independent native simulator.
"""
import argparse
import json
from pathlib import Path
from time import monotonic

import numpy as np
import torch
import warp as wp

from .video_flight import DRAG


@wp.kernel
def _sweep(ball:wp.array2d(dtype=float),previous:wp.array2d(dtype=wp.vec3),
           rotations:wp.array2d(dtype=wp.mat33),current:wp.array2d(dtype=wp.vec3),
           orient:wp.array2d(dtype=wp.mat33),site:int,mass:wp.array(dtype=float),
           dt:float,record:wp.array2d(dtype=float),drag:float):
    i=wp.tid()
    if record[i,0]>.5:
        return
    p=wp.vec3(ball[i,0],ball[i,1],ball[i,2])
    v=wp.vec3(ball[i,3],ball[i,4],ball[i,5])
    gravity=wp.vec3(0.,0.,-9.81)
    a=gravity-drag*wp.length(v)*v
    mid=v+.5*dt*a
    pn=p+dt*mid
    vn=v+dt*(gravity-drag*wp.length(mid)*mid)
    ball[i,0]=pn[0]
    ball[i,1]=pn[1]
    ball[i,2]=pn[2]
    ball[i,3]=vn[0]
    ball[i,4]=vn[1]
    ball[i,5]=vn[2]
    old=previous[i,0]
    R=rotations[i,0]
    c=current[i,site]
    T=orient[i,site]
    previous[i,0]=c
    rotations[i,0]=T
    l0=wp.transpose(R)*(p-old)
    l1=wp.transpose(T)*(pn-c)
    sign=wp.where(l0[2]>=0.,1.,-1.)
    if sign*l0[2]<.017 or sign*l1[2]>=.017:
        return
    t=(l0[2]-sign*.017)/(l0[2]-l1[2])
    local=l0+(l1-l0)*t
    offset=(local[0]/.135)*(local[0]/.135)+(local[1]/.101)*(local[1]/.101)
    if offset>1.:
        return
    local[2]=sign*.004
    n=wp.normalize(((1.-t)*R+t*T)*wp.vec3(0.,0.,sign))
    face=(c-old+(T-R)*local)/dt
    inc=v+t*(vn-v)
    approach=wp.dot(face-inc,n)
    if approach<=0.:
        return
    out=inc+n*(1.72*approach/(1.+.005/mass[i]))
    at=p+t*(pn-p)
    record[i,0]=1.
    for j in range(3):
        record[i,1+j]=at[j]
        record[i,4+j]=out[j]
    record[i,7]=wp.sqrt(offset)
    record[i,8]=approach


def sweep_cpu(ball,a,b,R,T,dt,mass):
    """One testable sweep, compiled from the same Warp kernel as CUDA."""
    wp.init()
    n=len(a)
    def array(x,dtype=wp.float32):
        return wp.array(np.ascontiguousarray(x,dtype=np.float32),dtype=dtype,device='cpu')
    out=wp.zeros((n,9),dtype=wp.float32,device='cpu')
    wp.launch(_sweep,dim=n,device='cpu',inputs=[
        array(ball),array(a[:,None],wp.vec3),array(R[:,None],wp.mat33),
        array(b[:,None],wp.vec3),array(T[:,None],wp.mat33),0,array(np.full(n,mass)),
        dt,out,float(DRAG)])
    return out.numpy()


def integrate(p,v,interval,steps=30):
    """Free flight, also used backwards to generate an initial feed."""
    dt=interval/steps
    g=torch.zeros_like(v)
    g[:,2]=-9.81
    def a(x):
        return g-DRAG*x.norm(dim=1,keepdim=True)*x
    for _ in range(steps):
        k=a(v)
        u=v+.5*dt*k
        l=a(u)
        w=v+.5*dt*l
        m=a(w)
        z=v+dt*m
        p=p+(dt/6.)*(v+2.*u+2.*w+z)
        v=v+(dt/6.)*(k+2.*l+2.*m+a(z))
    return p,v


def placement_reward(goal,actual,interval,valid):
    """Credit for delivering the requested flight at the receiving instant."""
    states=torch.cat((goal,actual),0)
    times=torch.cat((interval,interval),0)
    ideal,measured=integrate(states[:,:3],states[:,3:],times,steps=48)[0].chunk(2)
    gap=(ideal-measured).square().sum(1)
    score=.39/(1.+gap/.63**2)+.48/(1.+gap/.18**2)+.13/(1.+gap/.065**2)
    return torch.where(valid,score,0.)


def tangent(q,v,r,s):
    """Body-frame orientation, world translation and joint velocities."""
    a,b=r[:,3:4],r[:,4:7]
    c,d=q[:,3:4],q[:,4:7]
    vec=a*d-c*b-torch.linalg.cross(b,d)
    scalar=a*c+(b*d).sum(1,keepdim=True)
    vec=torch.where(scalar<0.,-vec,vec)
    mag=vec.norm(dim=1,keepdim=True).clamp_min(1.e-9)
    axis=vec*(2.*torch.atan2(mag,scalar.abs())/mag)
    return torch.cat([q[:,:3]-r[:,:3],axis,q[:,7:]-r[:,7:],v-s],1)


def inputs(q,v,ref,speed,previous,spot,axis,nominal,normal,start,arrival,desired,ball,t):
    """State, observed flight, target and swing phase. No policy labels."""
    dx=tangent(q,v,ref,speed)
    error=torch.cat([dx[:,:3]*13.,dx[:,3:6]*7.,dx[:,6:35]*4.,
                     dx[:,35:41]*.8,dx[:,41:]*.25],1)
    aim=desired-arrival
    angle=aim/aim.norm(dim=1,keepdim=True).clamp_min(.01)
    phase=torch.full_like(q[:,:1],float(t)*.1)
    x=torch.cat([error,ref[:,7:],speed[:,6:]*.10,previous,(spot-nominal)*12.,
                 axis,normal,(angle-normal)*7.,angle,(start-nominal)*10.,
                 (ball[:,:3]-spot)*.7,ball[:,3:]*.15,arrival*.18,desired*.06,
                 phase,phase.square()],1)
    return x.clamp(-5.,5.),dx


class Strokes:
    """Controller data only. No full rally or future shuttle trajectory."""
    def __init__(self,args,m,d,device):
        import mujoco
        from .g1_pupil import source,Pupil,install
        from .g1_rally import reaction
        clips=[source(p,args.hand) for p in args.skills]
        if args.pupil:
            install(clips,Pupil.load(args.pupil,args.hand))
        self.site=site=m.site('near/sweet_spot').id
        self.n=len(clips)
        self.T=args.lead+args.extra
        records=[]
        for clip,folder in zip(clips,args.skills,strict=True):
            meta=json.loads((folder/'metrics.json').read_text())
            i=meta['lead']
            idx=slice(i-args.lead,i+args.extra+1)
            if i<args.lead or meta['follow']<=args.extra:
                raise ValueError('Requested window exceeds the primitive')
            nominal=[]
            normals=[]
            for q in clip['q'][idx]:
                d.qpos[:]=q
                mujoco.mj_fwdPosition(m,d)
                n=d.site_xmat[site].reshape(3,3)[:,2]*clip['hits'][i,0]
                nominal.append(d.site_xpos[site].copy()+.017*n)
                normals.append(n.copy())
            d.qpos[:]=clip['q'][i]
            mujoco.mj_fwdPosition(m,d)
            expected=np.array(meta['point'])
            face=clip['hits'][i,4:7]
            _,_,response=reaction(m,d,site,face,expected-.013*face)
            records.append(dict(q=clip['q'][idx],v=clip['v'][idx],u=clip['ctrl'][idx],K=clip['K'][idx],
                    mass=1./float(face@response),sign=clip['hits'][i,0],normals=normals,nominal=nominal,
                    centre=expected,inc=meta['incoming'],out=meta['outgoing']))
        for name in records[0]:
            setattr(self,name,torch.as_tensor(np.stack([r[name] for r in records]),
                                               dtype=torch.float32,device=device))


class Swings:
    def __init__(self,args,bank_factory=Strokes):
        import mujoco_warp as mw
        from .mimic_motor import build
        self.args=args
        self.n=n=args.worlds
        self.device=dev=torch.device('cuda:0')
        wp.init()
        self.stream=wp.stream_from_torch(torch.cuda.current_stream(dev))
        self.dt=.01/args.substeps
        self.m,self.d,mot=m,d,w=build(args.hand,self.dt)
        m.opt.iterations=60
        m.opt.tolerance=1.e-6
        self.bank=b=bank_factory(args,m,d,dev)
        if getattr(b, 'material', None) is not None:
            # The bank starts and settles in nominal support. Only the plant
            # and the calibrated motor residual change on this surface.
            ids=w.foot_capsules.ravel()
            m.geom_solref[ids,0],m.geom_friction[ids,0]=b.material
        self.feeds=None
        self.measured=getattr(args,'measured',False)
        if self.measured and not getattr(args,'feeds',None):
            raise ValueError('Measured initial poses require measured incoming flights')
        if getattr(args,'feeds',None):
            from .g1_feeds import Feeds
            self.feeds=Feeds.load(args.feeds,args.skills,args.hand,args.lead,dev,measured=self.measured)
            if not 0.<args.share<=1. or not 0.<=args.blend<=1.:
                raise ValueError('Invalid flight mixture or curriculum')
        self.steps=b.T
        self.side=torch.full((n,),int(args.hand=='right'),device=dev,dtype=torch.long)
        self.foot_capsules=w.foot_capsules
        self.act=torch.as_tensor(w.a,dtype=torch.long,device=dev)
        self.span=torch.as_tensor(m.actuator_forcerange[w.a,1]/m.actuator_gainprm[w.a,0],
                                  device=dev,dtype=torch.float32)
        scale=torch.full((29,),.024,device=dev)
        scale[12:15]=.067
        j=15 if args.hand=='left' else 22
        scale[j:j+7]=args.arm
        self.scale=scale*self.span
        self.record=torch.zeros((n,9),device=dev)
        self.ball=torch.zeros((n,6),device=dev)
        self.mass=torch.full((n,),.1,device=dev)
        self.last=torch.zeros((n,29),device=dev)
        self.old=wp.zeros((n,1),dtype=wp.vec3,device='cuda:0')
        self.rot=wp.zeros((n,1),dtype=wp.mat33,device='cuda:0')
        with wp.ScopedStream(self.stream):
            self.model=mw.put_model(m)
            if getattr(args, 'surface_noise', 0.0):
                from .g1_cycle_ground import install
                install(self, args.surface_noise)
            self.data=data=mw.put_data(m,d,nworld=n,nconmax=getattr(args,'nconmax',96),njmax=getattr(args,'njmax',768))
            mw.forward(self.model,data)
            mw.step(self.model,data)
            mw.fwd_kinematics(self.model,data)
        def field(key):
            return wp.to_torch(getattr(data,key))
        self.q,self.v,self.ctrl=field('qpos'),field('qvel'),field('ctrl')
        self.spot=field('site_xpos')[:,b.site]
        self.matrix=field('site_xmat')[:,b.site]
        self.clear=(field('qacc_warmstart'),field('time'))
        self.overflow=field('overflow')
        self.mask=int(mw.OverflowType.ALL)^int(mw.OverflowType.ITERATIONS|mw.OverflowType.LS_ITERATIONS)
        # Only use flight stops in the single-shot assay. There is no
        # scripted receiver claiming an interception in these worlds.
        self.empty=torch.zeros((2,1,3),device=dev)
        self.empty_lead=torch.full((2,1),10.,device=dev)
        self.busy=torch.ones(n,device=dev)
        stride=args.collision
        if args.substeps%stride:
            raise ValueError('Sweep period must divide the 10 ms action')
        sweep_args=[wp.from_torch(self.ball),self.old,self.rot,data.site_xpos,data.site_xmat,
                    b.site,wp.from_torch(self.mass),self.dt*stride,wp.from_torch(self.record),float(DRAG)]
        self.capture_stream=wp.Stream('cuda:0')
        wp.launch(_sweep,dim=n,inputs=sweep_args,stream=self.stream)
        torch.cuda.synchronize()
        with wp.ScopedStream(self.capture_stream):
            with wp.ScopedCapture(device='cuda:0',stream=self.capture_stream,force_module_load=False) as cap:
                for _ in range(args.substeps//stride):
                    for _ in range(stride):
                        mw.step(self.model,data)
                    mw.fwd_kinematics(self.model,data)
                    wp.launch(_sweep,dim=n,inputs=sweep_args)
            self.graph=cap.graph
        self.reset(0.,args.seed)
        self.width=self.observe(0)[0].shape[1]

    def sample_indices(self,rng):
        return torch.randint(self.bank.n,(self.n,),generator=rng,device=self.device)

    def initial_control(self,ix):
        return self.bank.u[ix,0]

    @torch.no_grad()
    def reset(self,amplitude,seed):
        import mujoco_warp as mw
        b=self.bank
        rng=torch.Generator(device=self.device)
        rng.manual_seed(seed)
        self.idx=ix=self.sample_indices(rng)
        if self.feeds is not None:
            self.sample=self.feeds.draw(self.n,rng)
            mask=torch.rand((self.n,),device=self.device,generator=rng)<self.args.share
            self.requested=mask
            self.idx=ix=torch.where(mask,self.sample[:,0].long(),ix)
        def noise(n):
            return (torch.rand((self.n,n),generator=rng,device=self.device)*2.-1.)*amplitude
        self.q.copy_(b.q[ix,0])
        self.v.copy_(b.v[ix,0])
        if self.measured:
            # A single reset from the approach, before the first command.
            # Keep the nominal motion as the target for feedback. Every
            # later state comes exclusively from the batched physics step.
            self.q.copy_(torch.where(mask[:,None],self.sample[:,14:50],self.q))
            self.v.copy_(torch.where(mask[:,None],self.sample[:,50:85],self.v))
        self.q[:,7:]+=.0017*noise(29)
        self.v[:,6:]+=.045*noise(29)
        self.q[:,:2]+=.004*noise(2)
        self.v[:,:3]+=.04*noise(3)
        for a in self.clear:
            a.zero_()
        self.ctrl[:,self.act]=self.initial_control(ix)
        self.mass.copy_(b.mass[ix])
        self.record.zero_()
        self.last.zero_()
        self.start=b.centre[ix]+.054*noise(3)
        self.arrival=b.inc[ix]+.65*noise(3)
        self.desired=b.out[ix]+noise(3)*(.62+.055*b.out[ix].abs())
        if self.feeds is not None:
            # Switch the task before generating the feed. The contact still
            # has to be earned by the simulated 29 motors.
            mix=mask[:,None].float()*self.args.blend
            self.start=torch.lerp(self.start,self.sample[:,1:4]+noise(3)*.035,mix)
            self.arrival=torch.lerp(self.arrival,self.sample[:,4:7]+noise(3)*.30,mix)
            self.desired=torch.lerp(self.desired,self.sample[:,7:10]+noise(3)*.54,mix)
        p,v=integrate(self.start,self.arrival,-.01*self.args.lead,steps=10)
        self.ball.copy_(torch.cat([p,v],1))
        with wp.ScopedStream(self.stream):
            mw.fwd_kinematics(self.model,self.data)
        wp.to_torch(self.old)[:,0].copy_(self.spot)
        wp.to_torch(self.rot)[:,0].copy_(self.matrix)
        self.min_gap=torch.full((self.n,),3.,device=self.device)
        self.broken=torch.zeros(self.n,dtype=torch.bool,device=self.device)

    def observe(self,k):
        ix=self.idx
        b=self.bank
        axis=self.matrix[:,:,2]*b.sign[ix,None]
        return inputs(self.q,self.v,b.q[ix,k],b.v[ix,k],self.last,self.spot+.017*axis,axis,
                b.nominal[ix,self.args.lead],b.normals[ix,self.args.lead],self.start,self.arrival,
                self.desired,self.ball,self.args.lead-k)

    def command(self,k,dx,a):
        b,ix=self.bank,self.idx
        feedback=torch.bmm(b.K[ix,k],dx[:,:,None])[:,:,0]
        correction=feedback.clamp(-.6*self.span,.6*self.span)
        return b.u[ix,k]+correction+self.scale*a

    @torch.no_grad()
    def advance(self,k,dx,raw):
        b,ix=self.bank,self.idx
        was=self.record[:,0]>.5
        a=raw.tanh()
        self.ctrl[:,self.act]=self.command(k,dx,a)
        wp.capture_launch(self.graph,stream=self.stream)
        self.broken|=(self.overflow&self.mask).ne(0)
        axis=self.matrix[:,:,2]*b.sign[ix,None]
        pose=self.spot+.017*axis
        self.min_gap=torch.minimum(self.min_gap,(self.ball[:,:3]-pose).norm(dim=1))
        hit=self.record[:,0]>.5
        new=hit&~was
        # The terminal reward uses the measured outgoing velocity. Mask
        # post-contact actions, including the rest of a synchronous batch.
        event=k+1==self.steps
        phase=max(0.,1.-abs(self.args.lead-k-1)/6.)
        centre=(pose-b.nominal[ix,k+1])-(self.start-b.centre[ix])*phase
        normal=(axis-b.normals[ix,k+1])-(torch.nn.functional.normalize(
                self.desired-self.arrival,dim=1)-b.normals[ix,self.args.lead])*phase
        r=.026*phase/(1.+(centre/.039).square().sum(-1))
        r+=.032*phase/(1.+(normal/.045).square().sum(-1))
        r-=.005*a.square().mean(1)+.004*(a-self.last).square().mean(1)
        out=self.record[:,4:7]
        err=(out-self.desired).norm(dim=1)
        closeness=1./(1.+(err/2.2).square())
        r+=new.float()*(.45+1.45*closeness+.31/(1.+(err/.55).square())-.07*self.record[:,7])
        if event:
            r=torch.where(hit,r,-.48-.36*(self.min_gap/.12).clamp_max(1.))
        self.last=a
        return torch.where(was,0.,r),hit|event,~was,new

    @torch.no_grad()
    def score(self):
        from .g1_arcs import arcs
        hit=self.record[:,0]>.5
        f=arcs(self.record[:,1:7].contiguous(),self.side,self.empty,self.empty_lead,self.busy,.1)
        clear=(f[:,8]>.5)&hit
        self.cleared=clear
        depth=f[:,9]*(1.-2.*self.side)
        inside=clear&(depth>0.)&(depth<=6.7)&(f[:,10].abs()<=2.59)
        error=(self.record[:,4:7]-self.desired).norm(dim=1)
        if self.broken.any() or not self.record.isfinite().all() or not self.q.isfinite().all():
            raise ArithmeticError(f'Invalid Warp rollout: overflow={int(self.broken.sum())}, finite q={bool(self.q.isfinite().all())}, finite hits={bool(self.record.isfinite().all())}')
        stats=torch.stack([hit.float(),clear.float(),inside.float(),(hit&(error<1.)).float(),
                           (error*hit).sum().expand_as(error)/hit.sum().clamp_min(1.),
                           self.min_gap]).mean(1)
        reward=.43*clear.float()+.37*inside.float()
        if self.feeds is not None and getattr(self.args,'placement',0.):
            goal=torch.cat((self.start,self.desired),1)
            reward+=self.args.placement*placement_reward(goal,self.record[:,1:7],
                                    self.sample[:,13:14],self.requested&clear)
        return reward,stats


NAMES=('hit','cross','land_in','within_1mps','speed_vector_error','min_gap')


@torch.no_grad()
def roll(env,model,noise,seed,learn=False):
    from .deadline import advantage,log_probability
    env.reset(noise,seed)
    batch=[]
    for k in range(env.steps):
        obs,dx=env.observe(k)
        if model is None:
            u=torch.zeros_like(env.last)
            value=logp=u[:,0]
        else:
            mean,std,value=model(obs)
            u=mean+std*torch.randn_like(mean) if learn else mean
            logp=log_probability(u,mean,std)
        r,done,valid,new=env.advance(k,dx,u)
        batch.append((obs,u,logp,value,r,done,valid,new))
    bonus,stats=env.score()
    if not learn:
        return None,stats
    x,u,p,v,r,d,mask,hit=(torch.stack(a) for a in zip(*batch))
    r+=hit.float()*bonus[None]
    gae=advantage(r,v,d,torch.zeros_like(v[0]),gamma=.992,lam=.965)
    alive=mask.flatten()
    return tuple(a.flatten(0,1)[alive] for a in (x,u,p,v,gae)),stats


def validate_parent(c,args,width,scale):
    """Transfer across skill libraries only when the motor interface is unchanged.

    inputs() contains continuous nominal poses, never the skill id. A transfer
    starts a fresh optimizer and fresh counts even if the seeds coincide.
    """
    if (c['hand']!=args.hand or c['width']!=width or
            (c['lead'],c['extra'])!=(args.lead,args.extra)):
        raise ValueError('Wrong swing model')
    if args.transfer:
        if (width!=189 or bool(c.get('anchor'))!=args.anchor or
                np.shape(c['action_scale'])!=(29,) or not np.allclose(c['action_scale'],scale)):
            raise ValueError('Transfer requires the same observation, head and motor scale')
    elif c['skills']!=list(map(str,args.skills)):
        raise ValueError('Use --transfer to change the skill library')


def train(args,stop):
    from .motor_ppo import Residual
    from .g1_swing_actor import expand,restore
    from .deadline import update
    args.out.mkdir(exist_ok=False,parents=True)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('high')
    torch.manual_seed(args.seed)
    env=Swings(args)
    start=0
    new_head=False
    if args.resume or args.transfer:
        state=torch.load(args.resume or args.transfer,map_location='cpu',weights_only=True)
        c=state['config']
        validate_parent(c,args,env.width,env.scale.tolist())
        model=restore(state).to(env.device)
        new_head=args.anchor and not c.get('anchor')
        args.anchor=bool(args.anchor or c.get('anchor'))
        if new_head:
            expand(model,c['action_scale'],env.scale)
        elif not np.allclose(c['action_scale'],env.scale.tolist()):
            raise ValueError('Use --anchor to expand the scale of a plain policy')
        if args.resume:
            start=state['iteration']
        if args.resume and args.seed==c['seed']:
            torch.cuda.set_rng_state(state['rng'].cpu())
    elif args.anchor:
        raise ValueError('--anchor requires a checkpoint')
    else:
        model=Residual(env.width).to(env.device)
    optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=args.lr,fused=True)
    if args.resume and not new_head:
        optimizer.load_state_dict(state['optimizer'])
        for group in optimizer.param_groups:
            group['lr']=args.lr
    if args.tighten:
        with torch.no_grad():
            model.logstd.sub_(args.tighten).clamp_(min=-2.66)
    cfg=json.loads(json.dumps(vars(args),default=str))
    cfg.update(initial=start,device=torch.cuda.get_device_name(),width=env.width,
               horizon=env.steps,action_scale=env.scale.tolist(),effective_mass=env.bank.mass.tolist())
    (args.out/'config.json').write_text(json.dumps(cfg,indent=2))
    if env.feeds:
        (args.out/'sources.json').write_text(json.dumps(env.feeds.refs))
    def evaluate(name,policy,level,step):
        scores=roll(env,policy,level,args.test_seed)[1].tolist()
        row=dict(phase=name,amplitude=level,iteration=step,feed_seed=args.test_seed,
                 **dict(zip(NAMES,scores,strict=True)))
        message=json.dumps(row,allow_nan=False)
        with (args.out/'evaluation.jsonl').open('a') as f:
            print(message,file=f)
        print(message,flush=True)
        return scores
    def save(path,j):
        state=dict(config=cfg,iteration=j,policy=model.state_dict(),optimizer=optimizer.state_dict(),
                   actions=actions,feeds=feeds,rng=torch.cuda.get_rng_state())
        torch.save(state,path.with_suffix('.tmp'))
        path.with_suffix('.tmp').replace(path)
    evaluate('nominal',None,0.,start)
    evaluate('baseline',None,args.evaluate,start)
    if args.transfer:
        evaluate('transferred',model,args.evaluate,start)
    t0=monotonic()
    actions=state['actions'] if args.resume else 0
    feeds=state['feeds'] if args.resume else 0
    new_actions=0
    full_blend=args.blend
    for j in range(1,args.iterations+1):
        iteration=start+j
        strength=args.min_noise+(args.max_noise-args.min_noise)*min(1.,j/max(1,args.ramp))
        if env.feeds:
            args.blend=full_blend*min(1.,.25+.75*j/max(1,args.blend_ramp))
        batch,stats=roll(env,model,strength,args.seed+iteration,True)
        trained_blend,args.blend=args.blend,full_blend
        record=update(model,optimizer,*batch,epochs=args.epochs,batch_size=args.batch,max_kl=.021)
        count=len(batch[0])
        actions+=count
        new_actions+=count
        feeds+=args.worlds
        interrupt=stop.requested
        if j==1 or j%args.log==0 or j==args.iterations or interrupt:
            dt=monotonic()-t0
            row=dict(iteration=iteration,feeds=feeds,actions=actions,noise=strength,elapsed=dt,
                     actions_s=int(new_actions/dt),**dict(zip(NAMES,stats.tolist(),strict=True)),**record)
            if env.feeds:
                row['blend']=trained_blend
            message=json.dumps(row,allow_nan=False)
            print(message,flush=True)
            with (args.out/'train.jsonl').open('a') as file:
                print(message,file=file)
        if j%args.check==0 or j==args.iterations or interrupt:
            evaluate('policy',model,args.evaluate,iteration)
        if j%args.every==0 or j==args.iterations or interrupt:
            save(args.out/f'swing_{iteration:05d}.pt',iteration)
            if interrupt:
                raise SystemExit(128+stop.reason)


def main():
    from .motor_ppo import SaveOnStop
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--skills',type=Path,nargs='+',required=True)
    p.add_argument('--pupil',type=Path)
    p.add_argument('--hand',choices=['left','right'],required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--worlds',type=int,default=4096)
    p.add_argument('--lead',type=int,default=17)
    p.add_argument('--extra',type=int,default=3)
    p.add_argument('--substeps',type=int,default=20)
    p.add_argument('--collision',type=int,default=2)
    p.add_argument('--arm',type=float,default=.22)
    p.add_argument('--iterations',type=int,default=600)
    p.add_argument('--min-noise',type=float,default=.33)
    p.add_argument('--max-noise',type=float,default=1.)
    p.add_argument('--evaluate',type=float,default=1.)
    p.add_argument('--ramp',type=int,default=360)
    p.add_argument('--batch',type=int,default=8192)
    p.add_argument('--lr',type=float,default=.00038)
    p.add_argument('--epochs',type=int,default=3)
    p.add_argument('--log',type=int,default=10)
    p.add_argument('--every',type=int,default=150)
    p.add_argument('--check',type=int,default=50)
    p.add_argument('--seed',type=int,default=147)
    p.add_argument('--test-seed',type=int,default=91846)
    parent=p.add_mutually_exclusive_group()
    parent.add_argument('--resume',type=Path)
    parent.add_argument('--transfer',type=Path,help='Start fresh from compatible weights on new skills')
    p.add_argument('--anchor',action='store_true',help='Keep the previous actor fixed and train an additional head')
    p.add_argument('--placement',type=float,default=0.,help='Extra credit for the predicted receiving position')
    p.add_argument('--tighten',type=float,default=0.,help='Start this phase with less log action noise')
    p.add_argument('--feeds',type=Path,nargs='+',help='Free play metrics.json documents')
    p.add_argument('--measured',action='store_true',
                   help='Reset with the full audited state at the start of each sampled swing')
    p.add_argument('--share',type=float,default=.86)
    p.add_argument('--blend',type=float,default=1.)
    p.add_argument('--blend-ramp',type=int,default=320)
    with SaveOnStop() as stop:
        train(p.parse_args(),stop)


if __name__=='__main__':
    main()
