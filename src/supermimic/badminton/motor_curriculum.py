"""Clip-local reset curriculum and a displacement reward for 50 Hz G1 PPO.

Only the distribution of initial conditions changes. PPO still optimizes
fresh transitions. Error statistics never enter the actor observation.
"""
import torch


def difficulty(q,v,target,velocity,quality,activity,fallen):
    """Give a missed intercept or fall more weight than a small pose error."""
    def error(x):
        return x/(1.+x)
    speed=velocity[:,:2].norm(dim=1)
    drift=(q[:,:2]-target[:,:2]).square().sum(1)
    delta=(v[:,:2]-velocity[:,:2]).square().sum(1)
    miss=quality[:,1].square()
    movement=(.12+.8*((speed-.65)/2.1).clamp(0.,1.))*error(delta/.98)
    score=movement+.65*error(drift/.09)+activity.clamp(0.,1.)*.86*error(miss/.0441)
    return torch.where(fallen,3.1,score)


class Priority:
    """Sample valid poses before high-error windows of the same rally."""
    def __init__(self,last,valid):
        if (last.ndim!=1 or valid.ndim!=1 or not len(valid) or
                not ((valid>=0)&(valid<len(last))).all()):
            raise ValueError('Invalid clip boundaries or starting frames')
        self.last,self.valid=last,valid
        # A 0.12 to 0.72 second approach covers the plant before a fast
        # change of direction. Never clamp to an unrelated next rally.
        look=valid[:,None]+torch.arange(6,37,device=valid.device)
        self.future=look<=last[valid,None]
        self.indices=look.masked_fill(~self.future,0)
        self.sums=torch.zeros(len(last),device=last.device)
        self.counts=torch.zeros_like(self.sums)
        self.distribution()

    def observe(self,frame,score):
        self.sums.scatter_add_(0,frame,score)
        self.counts.scatter_add_(0,frame,torch.ones_like(score))

    def distribution(self):
        # Shrink rare observations, keep a nonzero exploration floor.
        error=self.sums/(self.counts+3.)
        ahead=error[self.indices]*self.future
        urgency=.75*ahead.amax(1)+.25*ahead.mean(1)
        weights=.12+urgency.clamp(0.,2.).square()
        self.probability=weights/weights.sum()
        self.cdf=self.probability.cumsum(0)
        self.cdf[-1]=1.

    def refresh(self):
        self.sums.mul_(.962)
        self.counts.mul_(.962)
        self.distribution()

    def draw(self,n):
        x=torch.rand(n,device=self.valid.device)
        k=torch.searchsorted(self.cdf,x)
        return self.valid[k.clamp_max(len(self.valid)-1)]

    def state(self):
        return dict(last=self.last,valid=self.valid,sums=self.sums,counts=self.counts)

    def restore(self,state):
        if (not torch.equal(self.last,state['last'])
                or not torch.equal(self.valid,state['valid'])):
            raise ValueError('Prioritized starts refer to another motion bank')
        self.sums.copy_(state['sums'])
        self.counts.copy_(state['counts'])
        self.distribution()

    def effective(self):
        return 1./(self.probability.square().sum()*len(self.valid))


def interval_credit(velocity,target):
    """Reward sustained pace along the intended direction, including turns."""
    speed=target.norm(dim=1)
    direction=target/speed.clamp_min(.05)[:,None]
    along=(velocity*direction).sum(1)
    transverse=(velocity-direction*along[:,None]).square().sum(1)
    match=1./(1.+((along-speed)/.77).square()+transverse/.64**2)
    progress=(along/speed.clamp_min(1.)).clamp(-.6,1.)/(1.+transverse/.95**2)
    gate=((speed-1.16)/1.34).clamp(0.,1.)
    return gate*(.53*match+.47*progress)


class Interval:
    """A world-local rolling 240 ms displacement, measured before reset."""
    def __init__(self,q):
        self.positions=q.new_zeros((12,len(q),2))
        self.index=0

    def begin(self,q):
        self.positions[self.index].copy_(q[:,:2])
        self.index=(self.index+1)%len(self.positions)

    def finish(self,q,reference,k,age):
        n=len(self.positions)
        velocity=(q[:,:2]-self.positions[self.index])*(50./n)
        old=torch.where(age>=n,k-n,k)
        target=(reference[k,:2]-reference[old,:2])*(50./n)
        return torch.where(age>=n,interval_credit(velocity,target),0.)
