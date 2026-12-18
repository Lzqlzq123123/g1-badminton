"""Two distinct learning objectives for playing points and rally practice."""
import torch


def blend(point,rally,side,share):
    """Normalise per player *and* objective before mixing policy gradients.

    The two value functions still regress their original returns. Scaling
    footwork rewards cannot turn off the adversarial advantage by accident.
    Only used on a complete PPO batch, never on a single live court.
    """
    if not 0.<share<=1.:
        raise ValueError('Point weight must be positive and at most one')
    values=torch.stack([point,rally],1)
    mask=torch.stack([side==0,side==1],1).to(values.dtype)
    count=mask.sum(0).clamp_min(1.)[:,None]
    mean=mask.T@values/count
    delta=values-mean[side]
    var=mask.T@delta.square()/count
    z=delta*var[side].clamp_min(1.e-8).rsqrt()
    return share*z[:,0]+(1.-share)*z[:,1]


def force_move(root,side,previous,flight,done):
    """Reward moving the opponent on a defended shot, based on actual flight."""
    receiver=flight[:,0].long()
    dt=flight[:,1]
    skip=done|(previous<0)|(receiver<0)|(dt<=0.)|(~torch.isfinite(dt))
    last=root[1-side,previous.clamp_min(0)]
    next_pose=root[1-side,receiver.clamp_min(0)]
    d=(next_pose-last).norm(dim=1)
    reach=((d-.42)/2.5).clamp(0.,1.)
    speed=((1.48-dt)/.88).clamp(0.,1.)
    return torch.where(skip,0.,reach*(.65+.35*speed))

class PointRate:
    """Adjust the actor loss using completed points per action, ignoring caps.

    An EMA of defended versus terminal decisions changes *future* updates,
    not match rules, samples, terminals, or saved rewards. No access to a
    human trajectory or to the other policy's action at deployment.
    """
    def __init__(self,share,target,state=None):
        if not .12<=share<=.72 or not 0.<target<1.:
            raise ValueError('Invalid initial point weight or end rate')
        self.target=target
        self.share=share
        self.average=target
        self.integral=share
        if state is not None:
            if target!=state['target']:
                raise ValueError('Expected the original point target on resume')
            self.share,self.average,self.integral=(float(state[k]) for k in ('share','average','integral'))
            if not .12<=self.integral<=.72 or not .12<=self.share<=.72 or not 0.<=self.average<=1.:
                raise ValueError('Invalid point controller state')

    def state(self):
        return dict(target=self.target,share=self.share,average=self.average,integral=self.integral)

    def update(self,observed):
        import math
        if not 0.<=observed<=1.:
            raise ValueError('Expected a probability')
        self.average+=.18*(observed-self.average)
        error=math.tanh(.85*math.log((self.target+.01)/(self.average+.01)))
        self.integral=min(.72,max(.12,self.integral+.0033*error))
        self.share=min(.72,max(.12,self.integral+.071*error))
