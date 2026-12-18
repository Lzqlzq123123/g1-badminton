"""Adversarial imitation of the interaction between a shot and the receiver.

The discriminator is used only after a return, for PPO training. Its two
outputs correspond to the two *hitters*. The actor cannot access it, the
training examples, the receiving plan or any future position at play time.
"""
import hashlib

import numpy as np
import torch
from torch import nn

from .athletes import FAMILIES
from .g1_flow import coordinates,sample


def features(track,hitter,age,flight,family):
    """A-B-A exchanges aligned to receiver A's court, preserving handedness."""
    path,dist,total,chord,speed=coordinates(track,age,flight)
    sign=torch.where(track[:,0,:1]>0.,-1.,1.)
    facing=hitter*sign
    # Coarse measurements reduce the incentive to recognise the knots of
    # the motor controller from an exact pose rather than the pace of play.
    geometry=torch.stack([path[:,0],path[:,2],path[:,4]],1)
    xy=torch.cat([geometry.flatten(1),facing],1)
    xy[:,::2]+=track.new_tensor([3.5,3.5,3.5,-3.5])
    clocks=torch.stack([age,flight],1)
    travel=torch.stack([chord,total,(total-chord)*2.,dist[:,0]+dist[:,1],
                        dist[:,2]+dist[:,3]],1)
    values=torch.cat([xy/1.32,(clocks-.93)/.44,(speed-1.25)/1.13,
                      (travel-1.45)/1.21],1).clamp(-3.,3.)
    label=(family[:,None]==torch.arange(len(FAMILIES),device=family.device)).to(values.dtype)
    return torch.cat([values,label],1)


def demonstrations(bank):
    from .fine_intent import LABELS
    from .g1_patterns import intervals,clips,NAMES
    rows=[]
    for doc,bodies in clips(bank):
        by_tick={round((e['start']-doc['original_frame'])*50/doc['fps']):e for e in doc['events']}
        for side,age,flight,body,i,mid,j in intervals(doc,bodies):
            event=by_tick[mid]
            which=('Lower Half','Upper Half').index(event['location'])
            family=LABELS.get(event['label'])
            if NAMES[side]!=doc[('near','far')[which]]:
                raise ValueError('Shot and player identity disagree')
            if family not in FAMILIES or mid>=len(bodies[which]):
                continue
            q=sample(np.arange(len(body)),body,i,mid,j)
            rows.append((q,bodies[which][mid,:2],age,flight,FAMILIES.index(family),side))
    if not rows:
        raise ValueError('No identified training exchanges')
    q,h,a,t,f,s=zip(*rows,strict=True)
    def floats(xs):
        return torch.tensor(np.stack(xs),dtype=torch.float32)
    return features(floats(q),floats(h),floats(a),floats(t),torch.tensor(f)),torch.tensor(s)


def centered(raw,who,ok):
    """Leave win/loss independent of the per-player mean style score."""
    raw=raw.tanh()
    weight=torch.stack([ok&(who==0),ok&(who==1)],1).to(raw.dtype)
    mean=(weight.T@raw)/weight.sum(0).clamp_min(1.)
    return torch.where(ok,.5*(raw-mean[who]),0.)


class Discriminator:
    """Regularized least squares on paired video and recent policy exchanges."""
    def __init__(self,x,who,seed=471,device='cpu'):
        if (x.ndim!=2 or len(x)!=len(who) or who.shape!=(len(x),)
                or not torch.isfinite(x).all() or set(who.tolist())!={0,1}):
            raise ValueError('Expected finite trajectories for each player')
        self.identity=hashlib.sha256(x.cpu().numpy().tobytes()+who.cpu().numpy().tobytes()).hexdigest()
        self.target=x.to(device)
        self.who=who.to(device)
        self.generator=torch.Generator(device=device).manual_seed(seed+1)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            self.net=nn.Sequential(nn.Linear(x.shape[1],64),nn.SiLU(),nn.Linear(64,48),
                                   nn.SiLU(),nn.Linear(48,2)).to(device)
        self.optimizer=torch.optim.AdamW(self.net.parameters(),lr=.0017,weight_decay=.009)
        self.log=[]

    def values(self,x,who):
        return self.net(x).gather(1,who[:,None]).flatten()

    @torch.no_grad()
    def score(self,side,x,ok):
        self.log.append((x.detach(),side,ok))
        return centered(self.values(x,side),side,ok)

    def fit(self,updates=2,batch=768):
        x,side,ok=(torch.cat(parts) for parts in zip(*self.log,strict=True))
        self.log.clear()
        keep=ok.nonzero().flatten()
        if not len(keep):
            return dict(duel_samples=0)
        def select(n):
            return torch.randint(n,(batch,),device=x.device,generator=self.generator)
        def jitter(x):
            # Contact family and actor are categorical. Movements and reaction
            # times have uncertainty in video and in the reduced simulator.
            noise=torch.randn(x.shape,device=x.device,generator=self.generator)
            noise[:,-len(FAMILIES):]=0.
            return x+.14*noise
        for _ in range(updates):
            a=select(len(self.target))
            b=keep[select(len(keep))]
            real=jitter(self.target[a]).requires_grad_()
            pos=self.values(real,self.who[a])
            neg=self.values(jitter(x[b]),side[b])
            grad=torch.autograd.grad(pos.sum(),real,create_graph=True)[0]
            loss=.5*((pos-1.).square()+(neg+1.).square()).mean()+.087*grad.square().sum(1).mean()
            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(self.net.parameters(),2.)
            self.optimizer.step()
        return dict(duel_real=float(pos.detach().mean()),duel_fake=float(neg.detach().mean()),
                    duel_samples=len(keep),duel_loss=float(loss.detach()))

    def save(self):
        from copy import deepcopy
        return deepcopy(dict(version=1,identity=self.identity,net=self.net.state_dict(),
                    optimizer=self.optimizer.state_dict(),rng=self.generator.get_state()))

    def restore(self,state):
        if state.get('version')!=1 or state['identity']!=self.identity:
            raise ValueError('The interaction training set changed')
        self.net.load_state_dict(state['net'])
        self.optimizer.load_state_dict(state['optimizer'])
        self.generator.set_state(state['rng'].cpu())
