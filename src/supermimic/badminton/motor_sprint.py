"""Directional sprint and braking objectives for free-root G1 PPO."""
import torch


def goals(q,centres,last):
    """Compute clip-local short and lookahead speeds in metres per second."""
    n=len(q)
    t=torch.arange(n,device=q.device)
    if (q.shape!=(n,36) or centres.shape!=(n,2,3) or last.shape!=(n,) or
            not n or (last<t).any() or (last>=n).any() or
            (last[last]!=last).any() or (last[1:]<last[:-1]).any()):
        raise ValueError('Expected chronological 50 Hz clips with inclusive end frames')
    first=torch.where(torch.cat([t[:1]==0,last[1:]!=last[:-1]]),t,0).cummax(0).values
    def mean_speed(a,b):
        a=torch.maximum(a,first)
        b=torch.minimum(b,last)
        return 50.*(q[b,:2]-q[a,:2])/(b-a).clamp_min(1)[:,None]
    current=mean_speed(t-3,t+3)
    future=mean_speed(t,t+10)
    recent=mean_speed(t-12,t)
    speed=torch.maximum(current.norm(dim=1),
        .89*torch.maximum(future.norm(dim=1),recent.norm(dim=1)))
    gate=((speed-1.41)/1.39).clamp(0.,1.)
    legs=centres[:,0]-centres[:,1]
    return torch.cat([current,future,gate[:,None],legs,centres[:,:,2]],1)


def credit(q,v,centres,ref,goal):
    """Reward timely displacement, opposing braking impulse and leg separation.

    At high speed the velocity reward must still distinguish a half-speed
    runner from one about to reach the target. Near a stop the objective
    smoothly returns to absolute error and suppresses overshooting.
    """
    target=goal[:,:2]
    speed=target.norm(dim=1)
    direction=target/speed.clamp_min(.4)[:,None]
    along=(v[:,:2]*direction).sum(1)
    error=v[:,:2]-target
    side=error-(error*direction).sum(1,keepdim=True)*direction
    tol=speed.clamp(1.2,4.)
    lag=((speed-along)/tol).clamp(-1.5,1.5)
    timing=(1.-lag.abs()).clamp(min=-.45)
    gate=goal[:,4]
    match=lambda a:1./(1.+a)
    lateral=match(side.square().sum(1)/.69**2)
    close=match(error.square().sum(1)/.84**2)
    # This term supplies positive feedback during acceleration as well as
    # negative acceleration before a forward lunge or direction reversal.
    pace=.43*timing+.35*torch.sigmoid((along-.76*speed)/.22)
    weight=(speed/1.66).clamp(max=1.)
    bonus=weight*(pace*(.53+.47*lateral)+.24*close)+(1.-weight)*close
    delta=q[:,:2]-ref[:,:2]
    drift=delta+.18*(v[:,:2]-goal[:,2:4])
    placement=match(drift.square().sum(1)/.37**2)
    lead=match((delta+.15*error).square().sum(1)/.47**2)
    span=centres[:,0]-centres[:,1]
    rhythm=match((span-goal[:,5:8]).square().sum(1)/.29**2)
    feet=match((centres[:,:,2]-goal[:,8:]).square().sum(1)/.095**2)
    return gate*(bonus*(.66+.34*lead)+.24*placement+.15*rhythm+.08*feet
                 -.13*delta.square().sum(1).clamp(max=1.96))


def anticipation(q,last,seconds):
    """Bounded translation of the motor request toward its next 240 ms of travel.

    The input is the requested motion, never a future measured state. Slow
    adjustments and the final stance of each clip have zero lead. Neither the
    scoring trajectory nor any state of the simulated body is changed.
    """
    if not 0.<=seconds<=.16 or q.ndim!=2 or q.shape[1]!=36 or last.shape!=(len(q),):
        raise ValueError('Expected a 50 Hz plan and 0 to 160 ms of anticipation')
    t=torch.arange(len(q),device=q.device)
    if (not len(q) or (last<t).any() or (last>=len(q)).any()
            or (last[last]!=last).any() or (last[1:]<last[:-1]).any()):
        raise ValueError('Inconsistent clip boundaries')
    # Keep the fixed denominator near the end so the cue fades to zero.
    future=(q[torch.minimum(t+12,last),:2]-q[:,:2])/.24
    speed=future.norm(dim=1,keepdim=True)
    gate=((speed-.5)/1.5).clamp(0.,1.)
    magnitude=.30*torch.tanh((seconds/.30)*speed)
    return gate*magnitude*future/speed.clamp_min(.5)
