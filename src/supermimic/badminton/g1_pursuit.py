"""Match the pace of individual returns without a binary discriminator.

Integrating the absolute difference of two 1-D CDFs gives Wasserstein-1
distance. Use ramps between equally spaced thresholds so that small
improvements within a bin still affect the policy's reward. Evaluate the
potential before updating the per-hitter running distribution. Only the
training critic receives this delayed statistic after a legal exchange.
"""
import torch

from .g1_flow import coordinates, data, Flow, means, reference


def survival(path,age,flight,bins=12):
    _,_,total,chord,speed = coordinates(path,age,flight)
    # Physical ranges of the five-point measurements, normalized to [0,1].
    # Retain recovery, split and approach speeds as separate coordinates.
    metrics = torch.cat((speed/4., ((flight-.25)/1.55)[:,None],
                         (total/5.)[:,None], (chord/4.)[:,None]),dim=1)
    k = torch.arange(bins,device=path.device,dtype=path.dtype)
    return (metrics[:,:,None]*bins-k).clamp(0.,1.).flatten(1)


class Pursuit(Flow):
    def __init__(self,target,alpha=.026,*,clock=1.):
        super().__init__(target,alpha)
        if not 0.<clock<=8. or target.ndim!=2 or target.shape[1]%7:
            raise ValueError('Expected seven sets of bins and clock in (0,8]')
        # The running estimates remain unweighted. Only reweight the
        # derivative for the fifth metric, time to the next impact.
        self.importance = torch.ones_like(target)
        self.importance.view(2,7,-1)[:,4] = clock

    @classmethod
    def from_bank(cls,bank,device,*,clock=1.):
        hitter,path,a,t = data(reference(bank))
        return cls(means(hitter,survival(path,a,t)).to(device),clock=clock)

    def distance(self):
        return (self.actual-self.target).abs().mean(1)

    @torch.no_grad()
    def reward(self,side,path,age,flight,ok):
        x = survival(path,age,flight)
        weight = torch.stack([ok&(side==0),ok&(side==1)],1).to(x.dtype)
        size = weight.sum(0)[:,None]
        observed = weight.T@x/size.clamp_min(1.)
        # Smooth the sign at equilibrium so sampling noise has little effect.
        potential = ((self.target-self.actual)/.061).tanh()*self.importance
        score = (x@potential.T).gather(1,side[:,None]).flatten()
        mean = (self.actual*potential).sum(1)
        value = ((score-mean[side])*(6.8/x.shape[1])).clamp(-1.,1.)
        value = torch.where(ok & self.seen[side,0],value,0.)
        update = torch.where(self.seen,torch.lerp(self.actual,observed,self.rate),observed)
        self.actual.copy_(torch.where(size>0,update,self.actual))
        self.seen.logical_or_(size>0)
        return value
