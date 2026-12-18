"""Timing conditioned G1 approach policy shared by native play and Warp training."""
import torch
from torch import nn

def body_frame(offset, velocity, yaw, heading):
    c,s=yaw.cos(),yaw.sin()
    def local(x):
        return torch.stack((c*x[:,0]+s*x[:,1],c*x[:,1]-s*x[:,0]),dim=1)
    d=heading-yaw
    return local(offset),local(velocity),torch.atan2(d.sin(),d.cos())


def commands(err,vel,angle,eta,action):
    """Use a velocity lead to start braking before reaching the intercept."""
    a=action.tanh()
    # Smooth transitions between a timed rush, a plant, and a quiet recovery.
    rate=1.35/(eta[:,None]-.18).clamp(.26,.79)
    target=(err-.145*vel)*rate
    target=target+a[:,:2]*1.32
    f=target[:,0].clamp(-1.85,2.9)
    y=target[:,1].clamp(-2.05,2.05)
    norm=((f/2.9)**2+(y/2.05)**2).sqrt().clamp_min(1.)
    turn=(3.1*angle+2.25*a[:,2]).clamp(-3.3,3.3)
    command=torch.stack((f/norm,y/norm,turn),1)
    scales=action.new_tensor([.18,.14,.15,.22,.12,.10]*2+[.18,.11,.11])
    return command,.74+.061*a[:,3],scales*a[:,4:]


def perception(q,dq,pose,root_vel,clearance,feet,prev,offset,heading,eta):
    yaw=torch.atan2(pose[:,1,0],pose[:,0,0])
    err,vel,angle=body_frame(offset,root_vel[:,:2],yaw,heading)
    # Foot positions are measured in the body frame with respect to the root.
    d=torch.bmm(feet,pose).flatten(1)
    urgent=err/(eta[:,None]+.04).clamp_min(.22)
    obs=torch.cat((err,vel,urgent.clamp(-3.,3.),angle.sin()[:,None],angle.cos()[:,None],
        eta[:,None],pose[:,2,:],root_vel[:,2:3],root_vel[:,3:]*.25,q,dq*.05,
        (clearance*12.).clamp(-1.,3.),d*2.,prev),1)
    return obs.clamp(-6.,6.),err,vel,angle


class Arrival(nn.Module):
    def __init__(self,n):
        super().__init__()
        def net(out):
            return nn.Sequential(nn.Linear(n,192),nn.ELU(),nn.Linear(192,128),nn.ELU(),
                                 nn.Linear(128,64),nn.ELU(),nn.Linear(64,out))
        self.actor=net(19)
        self.critic=net(1)
        nn.init.orthogonal_(self.actor[-1].weight,.018)
        nn.init.zeros_(self.actor[-1].bias)
        self.logstd=nn.Parameter(torch.tensor([-.72]*3+[-1.1]+[-1.34]*15))
    def forward(self,x):
        return self.actor(x),self.logstd.clamp(-2.75,-.3).exp(),self.critic(x).squeeze(1)


def advantage(reward,value,terminal,bootstrap,gamma=.985,lam=.945):
    a=torch.empty_like(reward)
    next_value=bootstrap
    gae=torch.zeros_like(bootstrap)
    for i in range(len(a)-1,-1,-1):
        gae=reward[i]-value[i]+(~terminal[i])*gamma*(next_value+lam*gae)
        a[i]=gae
        next_value=value[i]
    return a


def log_probability(u,mu,std):
    # PPO ratios use the same raw sample for both policies, so the common
    # tanh Jacobian and normalizing constant cancel.
    return (-.5*((u-mu)/std)**2-std.log()).sum(-1)


def update(model,opt,x,u,old,v,gae,epochs=4,batch_size=8192,clip=.19,max_kl=.028,
           auxiliary=None):
    returns=gae+v
    adv=(gae-gae.mean())/(gae.std(unbiased=False)+1e-6)
    logs=[]
    for epoch in range(epochs):
        acc=[]
        for ix in torch.randperm(len(x),device=x.device).split(batch_size):
            mu,std,pred=model(x[ix])
            dlog=(log_probability(u[ix],mu,std)-old[ix]).clamp(-14.,14.)
            ratio=dlog.exp()
            actor=-torch.minimum(adv[ix]*ratio,adv[ix]*ratio.clamp(1-clip,1+clip)).mean()
            critic=(pred-returns[ix]).square().mean()
            loss=actor+.35*critic-.001*std.log().sum()
            if auxiliary is not None:
                loss=loss+auxiliary(model)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            grad=nn.utils.clip_grad_norm_(model.parameters(),1.)
            opt.step()
            with torch.no_grad():
                acc.append(torch.stack((actor,critic,(ratio-1.-dlog).mean().clamp_min(0),
                    ((ratio-1).abs()>clip).float().mean(),grad,std.mean())))
        logs.extend(acc)
        if float(torch.stack(acc)[:,2].mean())>max_kl:
            break
    scores=torch.stack(logs).mean(0)
    if not scores.isfinite().all():
        raise RuntimeError("nonfinite policy update")
    return dict(updates=len(logs),**dict(zip(("actor","critic","kl","clipped","grad","std"),
                                          scores.tolist(),strict=True)))

def pursuit(root,velocity,noise,difficulty):
    """Mix lateral, forward and braking runs; recover from moving starts."""
    angle=6.283185*noise[:,0]
    narrow=1.5708+1.20*(noise[:,0]-.5)+3.14159*(noise[:,2]<.5)
    angle=torch.where(noise[:,1]<.36,narrow,angle)
    u=torch.stack((angle.cos(),angle.sin()),1)
    reverse=(velocity.norm(dim=1)>.29)&(noise[:,1]>.54)
    u=torch.where(reverse[:,None],torch.nn.functional.normalize(-velocity+.19*u,dim=1),u)
    radius=.20+(1.05+1.20*difficulty)*noise[:,3]
    # Some cues require an immediate split step instead of another long chase.
    radius=torch.where(noise[:,7]<.14,(radius*.42).clamp_min(.16),radius)
    target=root+u*radius[:,None]
    target[:,0].clamp_(-6.2,-.65)
    target[:,1].clamp_(-2.25,2.25)
    delta=target-root
    eta=.61+.44*noise[:,4]+(.4-.14*difficulty)*delta.norm(dim=1)+.10*reverse
    return target,eta.clamp(.60,1.86)


def settlement(offset,velocity,eta):
    """Reward closing early, then stopping inside a playable striking window."""
    dist=offset.norm(dim=1)
    speed=velocity.norm(dim=1)
    residual=(offset-.28*velocity).norm(dim=1)
    lead=torch.exp(-3.1*residual.square())
    late=((.49-eta)*2.7).clamp(0.,1.)
    along=(offset*velocity).sum(1)/dist.clamp_min(.12)
    # A fall or large miss must not be less expensive than finishing the run.
    return (.045*along.clamp(-2.,2.)*(1.-late)
           +(.045+.16*late)*lead-.027*residual.clamp(max=2.8)
           -(.018+.09*late)*(speed-.54).relu()*(lead+.2)
           -.042*late*(speed-.64).relu()**2)
