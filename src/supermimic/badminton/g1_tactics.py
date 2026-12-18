"""Learn and evaluate placement in a two-sided, alternating badminton game."""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

from .video_pair import HALF_LENGTH,HALF_WIDTH
from .fine_intent import is_smash


def adjudicate(side,fault,position,fallen=None):
    """Winner of a native exchange. A time limit is never a win."""
    if fault in ('interrupted','timeout','end'):
        return None
    if fault=='fall':
        a,b=fallen
        return None if a==b else int(a)
    if fault in ('net','double_hit','no_serve'):
        return 1-side
    if fault!='ground' or side not in (0,1):
        raise ValueError('Unknown terminal event')
    x,y=position[:2]
    inside=0.<x*(1.-2.*side)<=HALF_LENGTH and abs(y)<=HALF_WIDTH
    return side if inside else 1-side


def point_score(flight,side):
    """Return +1 to a winner, -1 to a loser and zero for ongoing play."""
    depth=flight[:,9]*(1.-2.*side)
    inside=(depth>0.)&(depth<=HALF_LENGTH)&(flight[:,10].abs()<=HALF_WIDTH)
    won=inside&(flight[:,8]>.5)
    done=flight[:,0]<0.
    return torch.where(done,2.*won.float()-1.,0.),done


def alternate_advantage(r,v,done,bootstrap,gamma=.975,lam=.94):
    """The next value belongs to the opponent, including at rollout truncation."""
    a=torch.empty_like(r)
    future=torch.zeros_like(bootstrap)
    for j in range(len(r)-1,-1,-1):
        future=r[j]-v[j]-gamma*(~done[j])*(bootstrap+lam*future)
        a[j]=future
        bootstrap=v[j]
    return a


def shared_advantage(r,v,done,bootstrap,gamma=.92,lam=.94):
    """Shared exercise objective. Both players benefit from long rallies."""
    a=torch.empty_like(r)
    future=torch.zeros_like(bootstrap)
    for j in range(len(r)-1,-1,-1):
        future=r[j]-v[j]+gamma*(~done[j])*(bootstrap+lam*future)
        a[j]=future
        bootstrap=v[j]
    return a


def transitions(home,finish):
    """After a stroke only footwork starting at its exit stance is possible."""
    base=np.concatenate([finish,home[:,:1]],axis=1)
    allowed=np.linalg.norm(base[:,:,None,:]-home[:,None,:,:],axis=-1)<1.e-6
    if not allowed.any(-1).all() or not (allowed[0,-1]==allowed[1,-1]).all():
        raise ValueError('Both sides need paired opening slots and reachable exits')
    return allowed


def frames(side,own,other):
    sign=(2.*side-1.)[:,None]
    return sign*own[:,:2].flip(1),-sign*other[:,:2].flip(1)


def target_prior(logits,preference,family,zone,valid):
    """Project the human joint intent distribution onto playable options.

    The marginal weight for a family is independent of its number of
    available tempos. Within a family use the observed receiver zone.
    """
    available=valid[...,None]&(family[...,None]==torch.arange(7,device=logits.device))
    score=torch.gather(preference.flatten(1),1,family*9+zone)
    same=available.transpose(1,2)
    # Split the mass of a repeated (family, zone) over its tempo options.
    copies=((family[:,:,None]==family[:,None,:])&(zone[:,:,None]==zone[:,None,:])
            &valid[:,None,:]).sum(2).clamp_min(1)
    score=score-copies.float().log()
    mass=score[:,None,:].masked_fill(~same,-1.e4).logsumexp(-1)
    action=score+(logits-mass).gather(1,family)
    return action.masked_fill(~valid,-1.e4).log_softmax(1)


def launch(incoming,desired,noise,mass=.095):
    """A reduced normal impulse with errors in face orientation and speed."""
    n=torch.nn.functional.normalize(desired-incoming,dim=-1)
    ratio=1.72/(1.+.005/mass)
    speed=((desired-incoming)*n).sum(-1)/ratio+(incoming*n).sum(-1)
    actual=torch.nn.functional.normalize(n+noise[:,:3],dim=-1)
    approach=(speed*(1.+noise[:,3])-(incoming*actual).sum(-1)).clamp_min(0.)
    return incoming+actual*(ratio*approach[:,None])


def intervals(stroke,depth,receiver,lead,lift=0.,rhythm=False):
    """Duration requests in seconds. The flight integrator decides arrival."""
    if stroke=='Net Shot' and receiver<2.1:
        if rhythm:
            return (.595,.844,max(1.02,lead+.14))
        return (.595,.655,max(.83,lead+.065))
    if is_smash(stroke) and depth>3.7:
        base=.43*(receiver+depth)/7.52
        return (base*.975,base,base*1.12)
    if depth<2.6 and receiver<2.6:
        if rhythm:
            return (.71,.893,max(1.055,lead+.124))
        return (.83,max(1.12,lead+.07),max(1.33,lead+.21))
    if receiver>4.:
        if rhythm:
            return (1.13,max(1.31,lead+.065),max(1.565,lead+.179))
        return (1.24,max(1.49,lead+.08),max(1.62,lead+.16))
    if receiver<2.6:
        if rhythm:
            return (.817,max(1.01,lead+.046),max(1.315,lead+.167))
        return (.97,max(1.28,lead+.07),max(1.44,lead+.22))
    if rhythm:
        return (.747,1.08,max(1.468,lift))
    return (.97,1.245,max(1.52,lift))


def blocks(points,leads,duration):
    """Return quick midcourt defence options, in the same order as the targets."""
    points,leads,duration=map(np.asarray,(points,leads,duration))
    if points.shape!=(len(leads),3) or duration.shape!=(3*len(leads),):
        raise ValueError('Three tempo choices per receiving position are required')
    depth=abs(points[:,0])
    quick=(depth>=2.65)&(depth<4.)&(leads<=.40)
    return np.repeat(quick,3)&(duration>=np.repeat(leads,3)+.01)


def quick_durations(start,end):
    """Shortest low return satisfying net and speed limits for a receiving cell."""
    from .video_flight import shoot,flight,DRAG
    p,q=np.broadcast_arrays(np.asarray(start,float),np.asarray(end,float))
    if (p.shape[-1]!=3 or not np.isfinite(p+q).all() or
            np.any(p[...,0]*q[...,0]>=0.)):
        raise ValueError('Expect finite opposite-side contact points')
    lo=np.full(p.shape[:-1],.42)
    hi=np.full_like(lo,1.45)
    for _ in range(11):
        dt=(lo+hi)*.5
        v=shoot(q-p,dt,steps=24)
        speed=np.linalg.norm(v,axis=-1)
        rate=speed*DRAG
        frac=p[...,0]/(p[...,0]-q[...,0])
        t=np.expm1(np.log1p(rate*dt)*frac)/rate
        for _ in range(4):
            dx,u=flight(v,t,steps=20)
            x=p+dx
            t=(t-x[...,0]/u[...,0]).clip(0.,dt)
        ok=(x[...,2]>1.587+.026*(x[...,1]/3.05)**2)&(speed<28.25)
        lo,hi=np.where(ok,lo,dt),np.where(ok,dt,hi)
    return hi


def proposals(skills,strokes,points,leads,roots,profiles,lift=0.,quick=False,rhythm=False,
              strict_net=False):
    """Precondition *intent* using local inverse ballistics.

    Tables store requested velocities and their position derivatives, never
    integrated flights or successful destinations. Arm feasibility here is
    a nominal screen. Native evaluation solves again for the measured state.
    """
    from .video_flight import shoot,net_intersection,flight
    from .spatial_tactics import rank_position
    from .athletes import FAMILIES
    n=len(skills[0])
    which=np.repeat(np.arange(n),3)
    shape=(2,n,n*3)
    dst=np.broadcast_to(which,shape).copy()
    duration=np.empty(shape)
    for side in range(2):
        for src in range(n):
            for j in range(n):
                times=intervals(strokes[side][src],abs(points[side,src,0]),
                                abs(points[1-side,j,0]),leads[1-side,j],lift,rhythm)
                duration[side,src,j*3:j*3+3]=times
    x=points[:,:,None,:]
    target=np.broadcast_to(points[::-1,None,which,:],(*shape,3))
    if quick or strict_net:
        fast=quick_durations(x,target[:,:,::3])
    if quick:
        # Preserve the two higher options. A block, drive or net exchange
        # can be attempted even if the receiver is still recovering.
        change=(leads[::-1,None,:]<=.70)&np.array(
            [[not is_smash(stroke) for stroke in row] for row in strokes])[:,:,None]
        duration[:,:,::3]=np.where(change,fast,duration[:,:,::3])
    if strict_net:
        from .g1_touch import short_intervals
        duration=short_intervals(duration.reshape(2,n,n,3),x,target[:,:,::3],fast).reshape(shape)
    delta=target-x
    v=shoot(delta,duration,steps=56)
    shift=.0002*np.eye(3)
    slope=(flight(v[...,None,:]+shift,duration[...,None],steps=56)[0]-delta[...,None,:])/.0002
    correction=np.linalg.inv(slope.swapaxes(-1,-2))
    cross=net_intersection(np.broadcast_to(x,v.shape),v,duration)
    clearance=cross[...,2]-1.537-.026*(cross[...,1]/3.05)**2
    speed=np.linalg.norm(v,axis=-1)
    eligible=(clearance>.028)&(speed<52.)&(np.abs(cross[...,1])<3.)
    family=np.full(shape,FAMILIES.index('drive'))
    family[v[...,2]>5.]=FAMILIES.index('lift')
    family[(x[...,2]>1.43)&(v[...,2]>6.)]=FAMILIES.index('clear')
    if strict_net:
        from .g1_touch import net_mask
        close=net_mask(x,v,target[...,0],duration)
    else:
        close=(abs(x[...,0])<2.65)&(abs(target[...,0])<2.65)&(duration<=1.08)
    family[close]=FAMILIES.index('net')
    family[(x[...,2]>1.43)&(abs(target[...,0])<2.65)&
           (duration<=1.18)]=FAMILIES.index('drop')
    family[(x[...,2]>1.43)&(speed>25.)&(v[...,2]<-.3)]=FAMILIES.index('smash')
    for i in range(2):
        for j in range(n):
            if is_smash(strokes[i][j]):
                # Let the policy select a block on either wing. Net and
                # midcourt racket feasibility still apply to every choice.
                quick=blocks(points[1-i],leads[1-i],duration[i,j])
                eligible[i,j]&=(family[i,j]==FAMILIES.index('smash'))&quick
            if not eligible[i,j].any():
                raise ValueError(f'No playable shot for {skills[i][j]}')
    zone=np.empty(shape,dtype=np.int64)
    for side,model in enumerate(profiles):
        knots=model.court_knots.detach().cpu().numpy()
        for j in range(n):
            xy=(1.-2.*side)*roots[1-side,j,:2][::-1]
            u,vv=np.clip((np.asarray(rank_position(xy,knots))*3.).astype(int),0,2)
            zone[side,:,j*3:j*3+3]=3*u+vv
    arrival=flight(v,duration,steps=56)[1]
    return dict(dest=dst,duration=duration,velocity=v,arrival=arrival,correction=correction,zone=zone,
                family=family,legal=eligible,clearance=clearance)


class Catalogue:
    """Same features, learned priors and discrete options for both simulators."""
    def __init__(self,pools,intent,device='cpu',lead=17,lift=0.,quick=False,
                 rhythm=None,timing=1.,overlap=0,projection_limit=0.,strict_net=False):
        from .intent_rl import IntentPolicy,HANDS
        import json
        self.device=torch.device(device)
        self.slots=n=len(pools[0])
        self.actions=n*3
        self.response=None
        self.response_bias=0.
        self.response_credit=0.
        self.strict_net=strict_net
        self.choice=None
        self.sequence=None
        if n!=len(pools[1]):
            raise ValueError('Symmetric number of skill slots required')
        self.names=[[p.name for p in pool] for pool in pools]
        self.savings=None
        if overlap:
            from .g1_transition import overlap_table
            savings=[]
            for pool in pools:
                plans=[]
                for path in pool:
                    with np.load(path/'control.npz') as file:
                        plans.append({key:file[key] for key in ('q','hits','v')})
                savings.append(overlap_table(plans,lead,overlap,projection_limit))
            self.savings=torch.tensor(np.array(savings)*.01,dtype=torch.float32,device=self.device)
        self.profiles=[]
        self.lead=lead
        points,leads,follow,strokes,root,home,motion,heading,finish=[[] for _ in range(9)]
        travel=[]
        for side,pool in enumerate(pools):
            hand=('left','right')[side]
            key,=[k for k,h in HANDS.items() if h==hand]
            profile=IntentPolicy.load(intent/(key+'.pt'),device=device)
            if profile.athlete!=key:
                raise ValueError('Player checkpoint and racket hand disagree')
            self.profiles.append(profile)
            for p in pool:
                meta=json.loads((p/'metrics.json').read_text())
                if (meta['hand']!=hand or meta['side']!=('near','far')[side] or
                        meta['lead']<lead):
                    raise ValueError('Mismatched court side, handedness or lead time')
                dt=meta['lead']
                points.append(meta['point'])
                leads.append(dt*.01)
                follow.append(meta['follow']*.01)
                kind=meta.get('training',{}).get('category','return')
                if abs(meta['home'][0])<2.6 and abs(meta['point'][0])<2.1:
                    kind='Net Shot'
                strokes.append(kind)
                with np.load(p/'control.npz') as clip:
                    q,v=clip['q'],clip['v']
                    root.append(q[dt,:2])
                    travel.append(np.linalg.norm(np.diff(q[:dt+1,:2],axis=0),axis=1).sum())
                    home.append(q[0,:2])
                    finish.append(meta.get('finish_home',meta['home']))
                    heading.append(clip['hits'][dt,4:8])
                    # Public poses and velocities visible before the swing.
                    sampled=np.column_stack([q[:,:2],v[:,:2]])
                    trajectory=sampled[np.clip(dt+np.arange(-lead,241),0,len(q)-1)]
                    trajectory[meta['follow']+lead:]=np.r_[finish[-1],0.,0.]
                    motion.append(trajectory)
        def pair(v):
            return np.asarray(v).reshape((2,n,*np.shape(v[0])))
        points,leads,follow,root,home,heading,motion=map(pair,(points,leads,follow,root,home,heading,motion))
        self.strokes=pair(strokes).tolist()
        allowed=transitions(home,pair(finish))
        self.initial=torch.as_tensor(np.flatnonzero(allowed[0,-1]),device=self.device)
        self.timing=timing if rhythm is not None else None
        sub=proposals(self.names,self.strokes,points,leads,root,self.profiles,lift,quick,
                      rhythm is not None,strict_net)
        if rhythm is not None:
            from .g1_rhythm import project
            if not 0.<=timing<=3.:
                raise ValueError('Invalid timing prior')
            tempo,react=project(rhythm,sub['family'],sub['duration'])
            sub.update(tempo=tempo,react=react)
        self.stats=dict(support=sub['legal'].sum(-1).tolist())
        tensors=dict(points=points,leads=leads,follow=follow,root=root,home=home,allowed=allowed,
                     heading=heading,motion=motion,travel=pair(travel),**sub)
        for k,a in tensors.items():
            x=torch.as_tensor(np.ascontiguousarray(a),device=self.device)
            setattr(self,k,x.float() if x.is_floating_point() else x)

    def bind_choice(self,state,weight):
        """Share the frozen observation prior between training and the motor court."""
        if state is None and weight==0.:
            self.choice=None
            return
        if state is None or not 0.<weight<=1.:
            raise ValueError('Provide a paired skeleton prior and its mixture weight')
        from .g1_choice import Prior
        self.choice=Prior(self,state,weight)

    def bind_sequence(self,state,weight):
        if state is None and weight==0.:
            self.sequence=None
            return
        if state is None or not 0.<weight<=1.:
            raise ValueError('Provide a sequence checkpoint and a positive weight up to one')
        from .g1_sequence import restore
        self.sequence=restore(state,self.device)
        self.sequence_weight=weight
        self.sequence_partial=bool(state.get('partial',False))

    @torch.no_grad()
    def encode(self,side,slot,ball,own,opp,age,previous,last,prior=1.,*,history=None):
        a,b=frames(side,own,opp)
        contexts=[]
        f,z=[],[]
        for model in self.profiles:
            c=model.encode_batch(a,b,previous,torch.full_like(previous,-1))
            family,zones,_=model(c)
            contexts.append(c)
            f.append(family)
            z.append(zones)
        pair=(side,slot)
        def select(data):
            x,y=data
            return torch.where(side.view(-1,*([1]*(x.ndim-1)))==1,y,x)
        ctx=select(contexts)
        fam=self.family[pair]
        # A steep incoming fast shot limits the options of a defensive return.
        valid=self.legal[pair]
        intent=target_prior(select(f),select(z),fam,self.zone[pair],valid)
        if self.choice is not None:
            intent=self.choice(pair,own,opp,age,previous,intent)
        if self.timing:
            from .g1_rhythm import apply
            intent+=self.timing*apply(self.tempo,self.react,side,slot,previous,age,fam)
        logp=(prior*intent).masked_fill(~valid,-1.e4).log_softmax(1)
        if self.sequence is not None:
            if history is None:
                raise ValueError('Missing observed shot history')
            if getattr(self,'sequence_partial',False):
                from .g1_transfer import partial_tilt as tilt
            else:
                from .g1_sequence import tilt
            logp=tilt(logp,self.sequence(history,side),fam,self.sequence_weight)
        if self.response is not None and self.response_bias:
            from .g1_response import preference,adjust
            likelihood=preference(self.response,ball,self.points[pair],self.heading[pair],
                                  self.velocity[pair],self.correction[pair])
            logp=adjust(logp,likelihood,self.response_bias)
        basis=torch.arange(self.slots,device=side.device)
        d=ball[:,:3]-self.points[pair]
        feature=torch.cat([ctx[:,:13],(basis==slot[:,None]).float(),(basis==last[:,None]).float(),
                           d*8.,ball[:,3:]*.13,own[:,:2]*.27,own[:,2:]*.38,
                           opp[:,:2]*.27,opp[:,2:]*.38,age[:,None]-.9],1).clamp(-4.,4.)
        return feature,logp

    @property
    def width(self):
        return 28+2*self.slots


class Competitor(nn.Module):
    def __init__(self,width,actions):
        super().__init__()
        self.encoder=nn.Sequential(nn.Linear(width,128),nn.SiLU(),nn.Linear(128,96),nn.SiLU())
        self.head=nn.Linear(96,actions)
        self.value=nn.Linear(96,1)
        nn.init.orthogonal_(self.head.weight,.01)
        nn.init.zeros_(self.head.bias)

    def forward(self,x):
        y=self.encoder(x)
        return 3.*(self.head(y)/3.).tanh(),self.value(y).squeeze(-1)


class Rivals(nn.Module):
    def __init__(self,width,actions,features=None):
        super().__init__()
        self.players=nn.ModuleList(Competitor(width,actions) for _ in range(2))
        self.geometry=None
        if features is not None:
            from .g1_routes import Geometry
            self.geometry=Geometry(width,actions,features)

    @classmethod
    def restore(cls,width,actions,state):
        model=cls(width,actions,state.get('geometry.routes'))
        model.load_state_dict(state)
        return model

    def forward(self,x,side,prior):
        a,b=(player(x) for player in self.players)
        right=side.bool()
        if self.geometry is not None:
            prior=prior+self.geometry(x,side)
        return (prior+torch.where(right[:,None],b[0],a[0])).log_softmax(-1),torch.where(right,b[1],a[1])


def reward(score,crossed,bonus):
    # An intercepted shot and an outright in-bounds winner both count as
    # successful returns. An out ball always loses, even when over the tape.
    legal=crossed&(score>=0.)
    return score+legal.float()*(.13+.08*bonus.clamp(0.,1.))-.06*(~crossed)


def activity_credit(base,done,travel,air,changed,activity):
    """Only credit a returned shuttle. The recipient is measured by flight."""
    shift=(travel/1.40).clamp(0.,1.)
    score=.055+shift+.53*air+.18*changed.float()
    return (~done).float()*torch.lerp(base,score,float(activity))


def pace_credit(done,travel,dt,changed):
    """Only a returned shot with footwork on at least one side earns credit."""
    fast=((1.48-dt)/.79).clamp(0.,1.)
    moving=(travel/.95).clamp(0.,1.)
    return (~done).float()*moving*(.15+.71*fast+.28*changed.float())


def relative_style(score,side,done):
    """Zero the style average per player on the continuing rallies.

    The mean log density ratio of a mismatched distribution is negative.
    Giving terminal shots zero without centring the continuing shots can
    reward ending the rally to avoid future style costs. Keep the difference
    between alternatives but leave the value of continuing to the rally loss.
    """
    active=~done
    left=active&(side==0)
    right=active&(side==1)
    def mean(keep):
        return torch.where(keep,score,0.).sum()/keep.sum().clamp_min(1)
    return torch.where(active,score-torch.where(left,mean(left),mean(right)),0.)


def movement_credit(feedback,root,side,other,flight,done,emphasis=0.):
    """Use the receiver actually reached by the simulated shuttle.

    Only the reduced PPO environment uses the fulfilled skill's nominal
    contact pose. Full-body validation measures both pelvis poses in MuJoCo.
    """
    receiver=flight[:,0].long()
    skip=done|(other<0)|(receiver<0)
    prev=root[1-side,other.clamp_min(0)]
    curr=root[1-side,receiver.clamp_min(0)]
    value=feedback.credit(side,flight[:,1],prev,curr,skip)
    if emphasis:
        from .g1_routes import pressure
        value=value+emphasis*pressure(feedback.goal,feedback.actual,side,
                                     (curr-prev).norm(dim=-1),flight[:,1],skip)
    return value


class Style:
    """Match each player's family mix on shots that actually found a receiver.

    The logarithmic density ratio gives credit to underrepresented shots.
    A moving estimate over all worlds prevents one point or a rare category
    from dominating. No target sequence is prescribed for an individual rally.
    """
    def __init__(self,rhythm,device,rate=.026):
        if rhythm is None or not 0.<rate<=1.:
            raise ValueError('Style feedback requires measured training frequencies')
        samples=torch.as_tensor(rhythm['samples'],dtype=torch.float32,device=device)
        count=samples[:,:,:,1].sum(1)+.5
        self.goal=count/count.sum(1,keepdim=True)
        self.actual=self.goal.clone()
        self.rate=rate
        self.bins=torch.arange(14,device=device)

    def credit(self,side,family,done):
        index=side*7+family
        count=((index[:,None]==self.bins)&(~done[:,None])).float().sum(0).reshape(2,7)
        size=count.sum(1,keepdim=True)
        current=torch.where(size>0.,count/size.clamp_min(1.),self.actual)
        self.actual.lerp_(current,self.rate)
        log=((self.goal+.004)/(self.actual+.004)).log().clamp(-1.35,2.)
        return torch.where(done,0.,log[side,family])


def chase_credit(root,side,other,flight,done):
    """Measure the distance between two actual receptions by the same player.

    Within the tactical simulator this is a difference of nominal hip
    positions, not path length, target distance, or a measurement of the
    full robot. A short return is valuable only when the receiver reaches it.
    """
    receiver=flight[:,0].long()
    keep=(other>=0)&(receiver>=0)&(~done)
    prev=root[1-side,other.clamp_min(0)]
    curr=root[1-side,receiver.clamp_min(0)]
    d=(curr-prev).norm(dim=1)*keep
    # A moving receiver is useful for rally practice. Saturate after a
    # large change of court area, so long lobs cannot dominate simply by
    # alternating between the two furthest available poses.
    span=((d-.28)/2.26).clamp(0.,1.)
    speed=((1.65-flight[:,1])/.96).clamp(0.,1.)
    reward=(.74+.26*speed)*span
    stats=torch.stack([keep.float().sum(),d.sum(),(d>=2.35).float().sum(),
                       ((flight[:,1]<.67)&keep).float().sum()])
    return reward,stats


def public_history(points,side,position):
    """Use the same nearest visible impact estimate as the court observer."""
    return (points[side]-position[:,None]).square().sum(-1).argmin(-1)


def public_pose(state,scale):
    """Perturb the nominal visible hips without perturbing the simulated plant."""
    if not 0.<=scale<=3.:
        raise ValueError('Expected a pose perturbation between 0 and 3')
    if not scale:
        return state
    # Short handovers after a sprint have higher tracking error than rest.
    moving=state[:,2:].norm(dim=1,keepdim=True)
    level=(.22+.78*(moving/.8).clamp(max=1.))*scale
    noise=torch.randn_like(state)
    noise[:,:2]*=.041
    noise[:,2:]*=.105
    return state+level*noise


class Game:
    """Reduced physics self-play. The full G1 plant is used in the native court.

    A state covers one incoming shot. Each row changes sides only after a
    return. The receiver's actual remaining recovery time affects whether
    they reach the incoming shuttle, but is never exposed to the actor.
    """
    def __init__(self,book,worlds,spread=1.,prior=1.,reach=.19,activity=0.,pace=0.,
                 style=None,weight=0.,movement=None,movement_weight=0.,
                 depth_style=None,depth_weight=0.,center_style=False,net_touch=0.,
                 public=False,pose_noise=0.,tight_weight=0.,chase=0.):
        self.book=book
        self.device=book.device
        self.n=worlds
        self.spread=spread
        self.prior=prior
        self.reach=reach
        if not 0.<=activity<=1.:
            raise ValueError('Invalid movement reward coefficient')
        self.activity=activity
        if not 0.<=pace<=3.:
            raise ValueError('Invalid pace reward coefficient')
        self.pace=pace
        self.style=style
        self.weight=weight
        self.movement=movement
        self.movement_weight=movement_weight
        self.depth_style=depth_style
        self.depth_weight=depth_weight
        self.center_style=center_style
        self.net_touch=net_touch
        self.public=public
        self.pose_noise=pose_noise
        if not 0.<=tight_weight<=4. or (tight_weight and not net_touch):
            raise ValueError('Tight placement requires net practice and a weight in [0,4]')
        self.tight_weight=tight_weight
        if not 0.<=chase<=5.:
            raise ValueError('Invalid chase reward')
        self.chase=chase
        self.coverage=None
        self.flow=None
        self.duel_style=None
        self.pursuit=None
        self.impulse_model=None
        self.run_weight=0.
        self.force_weight=0.
        self.start=self.new_points()
        self.side,self.slot,self.state,self.age,self.other,self.previous,self.last=self.start
        self.visible_last=self.last
        self.history=None
        if book.sequence is not None:
            from .g1_sequence import blank
            self.history=blank(worlds,self.side.device)
        self.count=torch.zeros_like(self.side)
        self.seeds=torch.arange(worlds,device=self.device)
        self.observed=None

    def new_points(self):
        book=self.book
        def rand(*shape):
            return torch.rand((self.n,*shape),device=self.device)
        side=(rand()<.50).long()
        # Include every receiving stance as an opening. All subsequent
        # contacts depend on the two actors and the integrated shuttle.
        slot=book.initial[(rand()*len(book.initial)).long()]
        slot=torch.where(rand()<.43,0,slot)
        p=book.points[side,slot]+(rand(3)-.5)*.06
        sign=(side*2.-1.)
        v=torch.stack([sign*(1.6+rand()*1.4),.76*(rand()-.5),-3.8-2.3*rand()],1)
        start=torch.cat([p,v],1)
        age=book.leads[side,slot]+.16+rand()*.37
        return (side,slot,start,age,torch.full_like(side,-1),
                torch.full_like(side,7),torch.full_like(side,-1))

    @torch.no_grad()
    def observe(self):
        b=self.book
        idx=(self.age*100.).round().long().clamp(0,b.motion.shape[2]-1)
        other=b.motion[1-self.side,self.other,idx]
        rest=torch.cat([b.home[1-self.side,0],torch.zeros_like(other[:,2:])],1)
        self.away=torch.where((self.other<0)[:,None],rest,other)
        self.current=b.motion[self.side,self.slot,0]
        observed=None
        if self.history is not None:
            from .g1_sequence import append
            observed=append(self.history,self.previous,self.age)
        return b.encode(self.side,self.slot,self.state,public_pose(self.current,self.pose_noise),
                        public_pose(self.away,self.pose_noise),self.age,self.previous,
                        self.visible_last if self.public else self.last,self.prior,history=observed)

    @torch.no_grad()
    def step(self,action,change=None):
        from .g1_arcs import arcs
        b=self.book
        pair=(self.side,self.slot)
        idx=(*pair,action)
        pos,vel=self.state[:,:3],self.state[:,3:]
        offset=pos-b.points[pair]
        # New request every turn. The correction is a local inverse-physics
        # approximation and its error is part of the training environment.
        scatter=torch.rand_like(offset)*2.-1.
        start=offset-.018*scatter
        if change is None:
            desired=b.velocity[idx]-torch.bmm(b.correction[idx],start.unsqueeze(-1)).squeeze(-1)
        else:
            from .g1_placement import adjust_velocity
            desired=adjust_velocity(b.velocity[idx],b.correction[idx],b.arrival[idx],start,change)
        normal=torch.nn.functional.normalize(desired-vel,dim=1)
        speed=(normal*vel).sum(1)+(desired-vel).norm(dim=1)*.612
        posture=b.heading[pair]
        turn=(1.-(normal*posture[:,:3]).sum(1)).clamp(0.,1.)
        effort=(speed-posture[:,3]).abs()
        # Uncertainty in the swing. These distributions represent a training
        # perturbation, not a physical measurement of either player's skill.
        stress=.36*offset.norm(dim=1)/.10+.56*turn/.105+.33*effort/5.
        sigma=(.00068+.0016*stress.clamp(0.,5.))*self.spread
        noise=torch.randn((self.n,4),device=self.device)*sigma[:,None]
        noise[:,3]*=2.
        launch_v=launch(vel,desired,noise)
        possible=(speed<29.)&(speed>-.6)&(turn<.5)&(effort<12.5)
        if self.impulse_model is not None:
            # Only the simulator samples contact errors. There is no access
            # to a realized hit, sampler output or future ball in observation.
            launch_v,touched=self.impulse_model.sample(
                self.state,b.points[pair],posture,desired,launch_v,self.native_mixture)
            possible=possible&touched
        ready=(b.follow[1-self.side,self.other]-self.age).clamp_min(.01)
        ready=torch.where(self.other<0,.01,ready)
        if b.savings is not None:
            ready=(ready[:,None]-b.savings[1-self.side,self.other]).clamp_min(.01)
        allowed=b.allowed[1-self.side,self.other]
        flight=arcs(torch.cat([pos,launch_v],dim=1),self.side,b.points,b.leads,ready,self.reach,
                    available=allowed,profile=self.depth_style is not None or bool(self.net_touch))
        score,done=point_score(flight,self.side)
        score=torch.where(possible,score,-1.)
        done=done|(~possible)
        crossed=(flight[:,8]>.5)&possible
        target=b.dest[idx]
        run=(b.root[1-self.side,target]-self.away[:,:2]).norm(dim=1)
        bonus=(run*.44+.26*(target!=self.last)).clamp(max=1.)
        r=reward(score,crossed,bonus)
        if self.force_weight:
            from .g1_competition import force_move
            r+=self.force_weight*force_move(b.root,self.side,self.other,flight,done)
        # This component is zero on terminal events and cannot change a point.
        # The second critic is trained only for joint rally practice.
        movement=(run*.56).clamp(0.,1.)
        air=(b.family[idx]==1).float()
        base=.52+.33*movement+.24*air+.13*(target!=self.last)
        receiver=flight[:,0].long()
        travel=b.travel[1-self.side,receiver]*(~done)
        self.joint=activity_credit(base,done,travel,air,receiver!=self.last,self.activity)
        if b.response is not None and b.response_credit:
            p=b.response.score(self.state,b.points[pair],b.heading[pair],desired)
            self.joint-=b.response_credit*(1.-p)
        if self.pace:
            motion=torch.maximum(travel,.78*b.travel[pair])
            self.joint+=self.pace*pace_credit(done,motion,flight[:,1],b.family[idx]!=self.previous)
        terminal=done|(self.count>=47)
        success=crossed&(score>=0.)
        winner=torch.where(score>0.,self.side,1-self.side)
        stats=torch.stack([crossed.float(),success.float(),(~done).float(),(score==1.).float(),
                           (score==-1.).float(),(~possible).float(),
                           (done&(winner==0)).float(),(done&(winner==1)).float(),
                           (self.count+1)*done.float(),run,(target==self.last).float(),
                           (b.family[idx]==1).float(),(b.family[idx]==2).float(),r,
                           (terminal&~done).float(),(self.count+1)*terminal,travel]).mean(1)
        self.count=torch.where(terminal,0,self.count+1)
        family=b.family[idx]
        if b.timing is not None or self.net_touch:
            from .g1_rhythm import infer_family
            family=infer_family(torch.cat([pos,launch_v],1),flight[:,2],flight[:,1],
                                strict_net=bool(self.net_touch))
        if self.net_touch:
            from .g1_touch import net_credit,tight_mask
            from .athletes import FAMILIES
            touch=family==FAMILIES.index('net')
            focus=net_credit(touch,flight,done)
            tight=tight_mask(flight)&possible
            self.touch_stats=torch.stack([(touch&~done).float().mean(),focus.mean(),
                                         tight.float().mean(),(tight&~done).float().mean()])
            self.joint+=self.net_touch*focus
            if self.tight_weight:
                self.joint+=self.tight_weight*(tight&~done)*focus
        if self.chase:
            chase,self.chase_stats=chase_credit(b.root,self.side,self.other,flight,done)
            self.joint+=self.chase*chase
        if self.coverage is not None:
            running,self.run_stats=self.coverage.credit(self.side,self.other,self.age,flight,done)
            self.joint+=self.run_weight*running
        if self.center_style:
            direct=self.joint
            self.joint=torch.zeros_like(direct)
        if self.style is not None:
            self.joint+=self.weight*self.style.credit(self.side,family,done)
        if self.movement is not None:
            self.joint+=self.movement_weight*movement_credit(
                self.movement,b.root,self.side,self.other,flight,done,getattr(self,'emphasis',0.))
        if self.depth_style is not None:
            self.joint+=self.depth_weight*self.depth_style.credit(self.side,flight,done)
        if self.flow is not None:
            value,path,one,two,ok=self.flow.exchange(self.side,self.other,self.age,flight,done)
            self.joint+=self.flow_weight*value
            if self.pursuit is not None:
                self.joint+=self.pursuit_weight*self.pursuit.reward(self.side,path,one,two,ok)
            if self.duel_style is not None:
                from .g1_duel_style import features
                responses=features(path,b.root[pair],one,two,family)
                self.joint+=self.duel_weight*self.duel_style.score(self.side,responses,ok)
        if self.center_style:
            self.joint=direct+relative_style(self.joint,self.side,done)
        next_state=(1-self.side,flight[:,0].long(),flight[:,2:8],flight[:,1],self.slot,
                    family,self.slot)
        def choose(x,y):
            return torch.where(terminal[:,None] if x.ndim==2 else terminal,x,y)
        if self.public:
            # Only the observation loses the hidden skill ID. Readiness,
            # rewards, and allowable stance transitions use the physical slot.
            self.visible_last=choose(torch.full_like(self.slot,-1),public_history(b.points,self.side,pos))
        if self.history is not None:
            from .g1_sequence import append
            observed=append(self.history,self.previous,self.age)
            self.history=torch.where(terminal[:,None,None],-1.,observed)
        self.side,self.slot,self.state,self.age,self.other,self.previous,self.last=(
            choose(x,y) for x,y in zip(self.new_points(),next_state,strict=True))
        return r,terminal,stats


STATS=('cross','legal','returned','winner','fault','unavailable','near','far','length_sum',
       'target_distance','repeat','smash','net','reward','capped','finished_sum','receive_m')


def summary(metrics):
    mean=metrics.mean(0)
    row=dict(zip(STATS,mean.tolist(),strict=True))
    total=max(1.e-9,row['near']+row['far'])
    row['mean_rally']=row.pop('length_sum')/total
    finished=total+row['capped']
    row['mean_including_cap']=row.pop('finished_sum')/finished
    row['censored_fraction']=row['capped']/finished
    row['near_fraction']=row['near']/total
    return row


def update(model,optim,x,side,prior,action,old,value,gae,batch,epochs,penalty,shared=None,
           placement=None,duel_share=0.):
    target=value+gae
    if shared is not None:
        critic,joint,team_target,weight=shared
        if duel_share:
            from .g1_competition import blend
            gae=blend(gae,joint,side,duel_share)
        else:
            gae=gae+weight*joint
    advantage=(gae-gae.mean())/(gae.std(unbiased=False)+1.e-6)
    stats=[]
    for _ in range(epochs):
        accum=[]
        for j in torch.randperm(len(x),device=x.device).split(batch):
            logp,v=model(x[j],side[j],prior[j])
            inc=logp.gather(1,action[j,None]).squeeze(1)-old[j]
            extra=0.
            if placement is not None:
                head,latent=placement
                logc,entc,reg=head.statistics(x[j],side[j],action[j],latent[j])
                inc=inc+logc
                extra=.003*reg.mean()-.002*entc.mean()
            ratio=inc.exp()
            surrogate=torch.minimum(ratio*advantage[j],ratio.clamp(.81,1.19)*advantage[j]).mean()
            deviation=(logp.exp()*(logp-prior[j])).sum(-1).mean()
            entropy=-(logp.exp()*logp).sum(-1).mean()
            error=(v-target[j]).square().mean()
            if shared is not None:
                estimate=critic(torch.cat([x[j],side[j,None].float()],1)).flatten()
                error=error+(estimate-team_target[j]).square().mean()
            loss=-surrogate+.45*error+penalty*deviation-.012*entropy+extra
            optim.zero_grad(set_to_none=True)
            loss.backward()
            grad=nn.utils.clip_grad_norm_(optim.param_groups[0]['params'],.7)
            optim.step()
            with torch.no_grad():
                accum.append(torch.stack([surrogate,error,(ratio-1.-inc).mean(),
                                         deviation,entropy,grad]))
        stats.extend(accum)
        if torch.stack(accum)[:,2].mean().item()>.021:
            break
    result=torch.stack(stats).mean(0)
    if not result.isfinite().all():
        raise ArithmeticError('Nonfinite PPO update')
    return dict(zip(('surrogate','value_loss','kl','prior_kl','entropy','gradient'),
                    result.tolist(),strict=True))


def sample(logp):
    return (logp-torch.empty_like(logp).exponential_().log()).argmax(1)


def train(args,cancel=None):
    import json
    from time import monotonic
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision('high')
    rhythm=json.loads(args.rhythm.read_text()) if args.rhythm else None
    if not 0.<=args.net_touch<=4. or (args.net_touch and not args.rally_credit):
        raise ValueError('Soft net practice needs shared rally credit and a weight in [0,4]')
    book=Catalogue([args.near,args.far],args.intent,args.device,args.lead,args.lift,args.quick,
                   rhythm,args.timing,args.overlap,args.projection_limit,bool(args.net_touch))
    from .g1_routes import table
    if args.routes and not args.public_history:
        raise ValueError('Route features require observable contact history')
    if args.emphasis and (not args.movement_weight or not 0.<args.emphasis<=6.):
        raise ValueError('Use a measured movement profile and emphasis in (0,6]')
    model=Rivals(book.width,book.actions,table(book) if args.routes else None).to(book.device)
    choice=None
    if args.choice is not None:
        choice=torch.load(args.choice,map_location='cpu',weights_only=True)
    book.bind_choice(choice,args.choice_weight)
    sequence=None
    if args.sequence is not None:
        sequence=torch.load(args.sequence,map_location='cpu',weights_only=True)
    book.bind_sequence(sequence,args.sequence_weight)
    response=None
    if args.response is not None:
        from .g1_response import Response
        response=torch.load(args.response,map_location='cpu',weights_only=True)
        book.response=Response.load(response,book.device)
        book.response_bias=args.response_bias
        book.response_credit=args.response_credit
    elif args.response_bias or args.response_credit:
        raise ValueError('Provide a fitted arm response model')
    if (not 0.<=args.response_bias<=6. or not 0.<=args.response_credit<=1.
            or args.response_credit and not args.rally_credit):
        raise ValueError('Invalid arm response weights')
    if args.rally_credit<0.:
        raise ValueError('A shared reward must be non-negative')
    critic=None
    params=list(model.parameters())
    placement=None
    if args.placement:
        from .g1_placement import Placement
        placement=Placement(book.width,book.actions,args.placement).to(book.device)
        params.extend(placement.parameters())
    if args.rally_credit:
        critic=nn.Sequential(nn.Linear(book.width+1,128),nn.ELU(),nn.Linear(128,96),
                             nn.ELU(),nn.Linear(96,1)).to(book.device)
        params.extend(critic.parameters())
    optimizer=torch.optim.AdamW(params,lr=args.lr,weight_decay=.001,
                                fused=book.device.type=='cuda')
    if args.style<0. or (args.style and not args.rally_credit):
        raise ValueError('Style feedback needs a nonzero shared exercise critic')
    style=Style(rhythm,book.device) if args.style else None
    movement=profile=None
    if args.movement or args.movement_weight:
        from .g1_patterns import Feedback
        if not args.movement or not 0.<args.movement_weight<=4. or not args.rally_credit:
            raise ValueError('Movement feedback requires a training profile, weight and joint critic')
        profile=json.loads(args.movement.read_text())
        if 'bank' not in profile or 'trials' in profile:
            raise ValueError('Use a profile from paired training skeletons')
        movement=Feedback(profile,book.device)
    depth_style=depth_profile=None
    if args.depth_profile or args.depth_weight:
        from .g1_landing_style import Feedback,FORMAT,NAMES
        if not args.depth_profile or not 0.<args.depth_weight<=4. or not args.rally_credit:
            raise ValueError('Provide a flight profile, a positive weight and a joint critic')
        depth_profile=json.loads(args.depth_profile.read_text())
        if (depth_profile.get('version')!=FORMAT or depth_profile.get('players')!=list(NAMES)
                or not depth_profile.get('inputs')):
            raise ValueError('Use a measured training profile from g1_landing_style')
        depth_style=Feedback(depth_profile,book.device)
    env=Game(book,args.worlds,args.spread,args.prior,args.reach,args.activity,args.pace,
             style,args.style,movement,args.movement_weight,depth_style,args.depth_weight,
             args.center_style,args.net_touch,args.public_history,args.pose_noise,args.tight_weight,
             args.chase)
    env.emphasis=args.emphasis
    if args.impulse_model or args.native_mixture:
        from .g1_impulse import Risk
        if not args.impulse_model or not 0.<args.native_mixture<=1.:
            raise ValueError('Specify an impulse model and a mixture probability in (0,1]')
        env.impulse_model=Risk.load(args.impulse_model,book.device)
        env.native_mixture=args.native_mixture
    if not 0.<=args.force_weight<=.35 or not 0.<=args.duel_share<=1.:
        raise ValueError('Expected movement bonus in [0,.35] and point advantage share in [0,1]')
    if args.duel_share and not args.rally_credit:
        raise ValueError('Normalizing the two objectives needs the joint value function')
    env.force_weight=args.force_weight
    if args.run_weight:
        from .g1_run_credit import Coverage,read
        if not 0.<args.run_weight<=12. or not args.rally_credit:
            raise ValueError('Running practice requires a joint critic and weight in (0,12]')
        env.coverage=Coverage([[read(p) for p in row] for row in (args.near,args.far)],book.device)
        env.run_weight=args.run_weight
    if args.flow_bank or args.flow_weight:
        from .g1_flow import Coaching
        from .g1_run_credit import read
        if not args.flow_bank or not 0.<args.flow_weight<=10. or not args.rally_credit:
            raise ValueError('Receiver motion matching requires a bank, weight and joint critic')
        env.flow=Coaching(args.flow_bank,[[read(p) for p in row]for row in (args.near,args.far)],book.device)
        env.flow_weight=args.flow_weight
    if args.pursuit_clock!=1. and not args.pursuit:
        raise ValueError('Clock weighting requires --pursuit')
    if args.pursuit:
        from .g1_pursuit import Pursuit
        if not env.flow or not 0.<args.pursuit<=20.:
            raise ValueError('Pace matching needs paired tracks and a positive weight up to 20')
        env.pursuit=Pursuit.from_bank(args.flow_bank,book.device,clock=args.pursuit_clock)
        env.pursuit_weight=args.pursuit
    if args.duel_style:
        from .g1_duel_style import Discriminator,demonstrations
        if not env.flow or not 0.<args.duel_style<=16.:
            raise ValueError('Interaction imitation needs paired motion and weight in (0,16]')
        env.duel_style=Discriminator(*demonstrations(args.flow_bank),device=book.device)
        env.duel_weight=args.duel_style
    out=args.out
    out.mkdir(parents=True,exist_ok=False)
    config=json.loads(json.dumps(vars(args),default=str))
    config.update(width=book.width,actions=book.actions,skills=book.names,
                  device_name=(torch.cuda.get_device_name() if book.device.type=='cuda' else 'CPU'),
                  support=book.stats['support'])
    start=0
    if args.resume:
        prev=torch.load(args.resume,map_location=book.device,weights_only=True)
        if prev.get('response') is not None and response is None:
            raise ValueError('A resumed actor requires its arm response model')
        if prev.get('choice') is not None and choice is None:
            raise ValueError('A resumed actor requires its paired skeleton prior')
        if prev.get('sequence') is not None and sequence is None:
            raise ValueError('A resumed actor requires its tactical history prior')
        if (prev['config']['skills']!=config['skills'] or prev.get('rhythm')!=rhythm or
                prev['config'].get('quick',False)!=args.quick or
                bool(prev['config'].get('net_touch',0.))!=bool(args.net_touch)):
            raise ValueError('Mismatched action catalogue')
        model.load_state_dict(prev['model'])
        if env.flow and prev.get('flow_state') is not None:
            env.flow.objective.restore(prev['flow_state'])
        if env.pursuit and prev.get('pursuit_state') is not None:
            env.pursuit.restore(prev['pursuit_state'])
        if env.duel_style and prev.get('duel_style_state') is not None:
            env.duel_style.restore(prev['duel_style_state'])
        if style and prev.get('observed_mix') is not None:
            style.actual.copy_(prev['observed_mix'])
        if movement and prev.get('movement_profile') is not None:
            if profile!=prev['movement_profile']:
                raise ValueError('Cannot combine statistics from different training banks')
            movement.actual.copy_(prev['observed_movement'])
        if depth_style and prev.get('depth_profile') is not None:
            if depth_profile!=prev['depth_profile']:
                raise ValueError('Cannot mix landing profiles')
            depth_style.actual.copy_(prev['observed_depth'])
        if prev.get('placement') is not None:
            if placement is None or prev['config']['placement']!=args.placement:
                raise ValueError('Placement range differs from saved checkpoint')
            placement.load_state_dict(prev['placement'])
        if ((critic is None)==(prev.get('critic') is None) and
                (placement is None)==(prev.get('placement') is None)):
            optimizer.load_state_dict(prev['optimizer'])
        if critic is not None and prev.get('critic') is not None:
            critic.load_state_dict(prev['critic'])
        for group in optimizer.param_groups:
            group['lr']=args.lr
        start=prev['iteration']
    regulator=None
    if args.end_rate:
        from .g1_competition import PointRate
        regulator=PointRate(args.duel_share,args.end_rate,
                            prev.get('point_control') if args.resume else None)
    config['initial']=start
    (out/'config.json').write_text(json.dumps(config,indent=2,ensure_ascii=False))
    count=args.horizon*args.worlds
    steps=0 if not args.resume else prev['samples']
    t0=monotonic()
    x,prior=env.observe()
    for k in range(1,args.iterations+1):
        data=[]
        info=[]
        shared=None
        pairs=[]
        touches=[]
        movements=[]
        runs=[]
        latent=[]
        positions=None
        iteration=k+start
        with torch.no_grad():
            for i in range(args.horizon):
                who=env.side
                logp,value=model(x,who,prior)
                action=sample(logp)
                old=logp.gather(1,action[:,None])[:,0]
                change=None
                if placement is not None:
                    u,logc=placement.sample(x,who,action)
                    latent.append(u)
                    old=old+logc
                    change=placement.displacement(u)
                r,done,stats=env.step(action,change)
                if args.net_touch:
                    touches.append(env.touch_stats)
                if args.chase:
                    movements.append(env.chase_stats)
                if args.run_weight:
                    runs.append(env.run_stats)
                if critic is not None:
                    pairs.append((env.joint,critic(torch.cat([x,who[:,None].float()],1)).flatten()))
                data.append((x,who,prior,action,old,value,r,done))
                info.append(stats)
                x,prior=env.observe()
            X,S,P,A,L,V,R,D=[torch.stack(z) for z in zip(*data)]
            bootstrap=model(x,env.side,prior)[1]
            gae=alternate_advantage(R,V,D,bootstrap)
            if placement is not None:
                positions=(placement,torch.cat(latent))
            if critic is not None:
                benefit,baseline=(torch.stack(z) for z in zip(*pairs))
                tail=critic(torch.cat([x,env.side[:,None].float()],1)).flatten()
                joint=shared_advantage(benefit,baseline,D,tail)
                shared=(critic,joint.flatten(),(baseline+joint).flatten(),args.rally_credit)
        share=regulator.share if regulator else args.duel_share
        scores=update(model,optimizer,X.flatten(0,1),S.flatten(),P.flatten(0,1),A.flatten(),
                      L.flatten(),V.flatten(),gae.flatten(),args.batch,args.epochs,args.penalty,
                      shared,positions,share)
        if env.duel_style is not None:
            scores.update(env.duel_style.fit())
        if regulator:
            regulator.update(float(1.-torch.stack(info)[:,2].double().mean()))
            scores.update(point_weight=share,point_rate_ema=regulator.average)
        steps+=count
        stop=cancel is not None and cancel.requested
        if k==1 or k%args.log==0 or k==args.iterations or stop:
            stats=summary(torch.stack(info))
            if touches:
                keys=('net_returned','net_quality','tight','tight_returned')
                stats.update(zip(keys,torch.stack(touches).mean(0).tolist(),strict=True))
            if movements:
                raw=torch.stack(movements).sum(0)
                keys=('receiver_displacement_m','receiver_over_235','quick_fraction')
                stats.update(zip(keys,(raw[1:]/raw[0].clamp_min(1.)).tolist(),strict=True))
            if runs:
                raw=torch.stack(runs).sum(0)
                keys=('estimated_active','estimated_motion','estimated_burst')
                stats.update(zip(keys,(raw[1:]/raw[0].clamp_min(1.)).tolist(),strict=True))
            if placement is not None:
                changes=placement.displacement(positions[1])
                stats.update(placement_std=changes.std(dim=0).tolist(),
                             placement_abs=changes.abs().mean(0).tolist())
            if style is not None:
                stats.update(observed_mix=style.actual.tolist(),target_mix=style.goal.tolist(),
                             mix_tv=(.5*(style.actual-style.goal).abs().sum(1)).tolist())
            if movement is not None:
                stats.update(movement_tv=movement.distance().tolist())
            if env.flow is not None:
                stats.update(flow_distance=env.flow.objective.distance().tolist(),
                             flow_reference=env.flow.count)
            if env.pursuit is not None:
                stats.update(pursuit_distance=env.pursuit.distance().tolist())
            if depth_style is not None:
                stats.update(depth_tv=depth_style.distance().tolist(),
                             depth_mix=depth_style.actual.tolist())
            dt=monotonic()-t0
            row=dict(iteration=iteration,samples=steps,wall_s=dt,shots_s=int(count*k/dt),
                     **stats,**scores)
            message=json.dumps(row,allow_nan=False)
            with (out/'train.jsonl').open('a') as f:
                print(message,file=f)
            print(message,flush=True)
        if k%args.every==0 or k==args.iterations or stop:
            path=out/f'actors_{iteration:05d}.pt'
            torch.save(dict(config=config,model=model.state_dict(),iteration=iteration,rhythm=rhythm,
                            point_control=regulator.state() if regulator else None,
                            response=response,choice=choice,sequence=sequence,
                            placement=placement.state_dict() if placement is not None else None,
                            observed_mix=style.actual if style else None,
                            depth_profile=depth_profile,observed_depth=depth_style.actual if depth_style else None,
                            movement_profile=profile,observed_movement=movement.actual if movement else None,
                            flow_state=env.flow.objective.save() if env.flow else None,
                            pursuit_state=env.pursuit.save() if env.pursuit else None,
                            duel_style_state=env.duel_style.save() if env.duel_style else None,
                            optimizer=optimizer.state_dict(),samples=steps,
                            critic=None if critic is None else critic.state_dict()),path.with_suffix('.tmp'))
            path.with_suffix('.tmp').replace(path)
            if stop:
                raise SystemExit(128+cancel.reason)


def parser():
    import argparse
    from pathlib import Path
    p=argparse.ArgumentParser(description=__doc__)
    for side in ('near','far'):
        p.add_argument('--'+side,type=Path,nargs='+',required=True)
    p.add_argument('--out',required=True,type=Path)
    p.add_argument('--intent',required=True,type=Path)
    p.add_argument('--device',default='cuda:0')
    p.add_argument('--seed',type=int,default=543)
    p.add_argument('--worlds',type=int,default=4096)
    p.add_argument('--iterations',type=int,default=200)
    p.add_argument('--horizon',type=int,default=24)
    p.add_argument('--batch',type=int,default=8192)
    p.add_argument('--lead',type=int,default=17)
    p.add_argument('--lift',type=float,default=0.,
                   help='Longest available midcourt lift in seconds. 0 preserves the original menu')
    p.add_argument('--reach',type=float,default=.19)
    p.add_argument('--epochs',type=int,default=3)
    p.add_argument('--every',type=int,default=50)
    p.add_argument('--log',type=int,default=5)
    p.add_argument('--spread',type=float,default=1.)
    p.add_argument('--prior',type=float,default=.78)
    p.add_argument('--penalty',type=float,default=.18)
    p.add_argument('--rally-credit',type=float,default=0.,
                   help='Additional shared return credit for rally practice, zero for strict competition')
    p.add_argument('--activity',type=float,default=0.,
                   help='Weight of measured receiver movement in the shared exercise objective')
    p.add_argument('--quick',action='store_true',help='Include low drives, drops and fast net exchanges')
    p.add_argument('--net-touch',type=float,default=0.,
                   help='Use measured forecourt speed and reward low, short net replies')
    p.add_argument('--rhythm',type=Path,help='Training split timing distributions from g1_rhythm')
    p.add_argument('--timing',type=float,default=1.,help='Weight of the timing likelihood ratio')
    p.add_argument('--overlap',type=int,default=0,help='Maximum blend window in 10 ms motor ticks')
    p.add_argument('--projection-limit',type=float,default=0.,help='Limit extrapolated hip mismatch in metres')
    p.add_argument('--style',type=float,default=0.,help='Shared reward for the measured player shot mix')
    p.add_argument('--center-style',action='store_true',
                   help='Centre aggregate style rewards separately on each side of continuing rallies')
    p.add_argument('--public-history',action='store_true',
                   help='Infer the previous hitter slot from the observed impact as at inference')
    p.add_argument('--pose-noise',type=float,default=0.,help='Randomize the visible hip tracking error')
    p.add_argument('--tight-weight',type=float,default=0.,
                   help='Bonus for returned net shots projecting inside the short service line')
    p.add_argument('--chase',type=float,default=0.,
                   help='Reward actual receiver displacement in completed three-shot sequences')
    p.add_argument('--run-weight',type=float,default=0.,
                   help='Reward estimated active time between completed receptions')
    p.add_argument('--movement',type=Path,help='Per-hitter timing and displacement from g1_patterns')
    p.add_argument('--routes',action='store_true',help='Learn a contextual score for each legal return')
    p.add_argument('--emphasis',type=float,default=0.,help='Match the frequency of long runs and quick shots')
    p.add_argument('--duel-share',type=float,default=0.,
                   help='Fraction of normalized advantage from competitive points, replacing rally-credit scaling')
    p.add_argument('--force-weight',type=float,default=0.,
                   help='Additional competitive credit for forcing the opponent to cover distance')
    p.add_argument('--end-rate',type=float,default=0.,
                   help='Tune the objective share against actual point finishes per decision')
    p.add_argument('--movement-weight',type=float,default=0.,help='Shared movement distribution reward')
    p.add_argument('--flow-bank',type=Path,help='Paired skeletons for matching full reception paths')
    p.add_argument('--flow-weight',type=float,default=0.,help='Trajectory distribution reward')
    p.add_argument('--pursuit',type=float,default=0.,
                   help='Match four running phases and flight time per hitter')
    p.add_argument('--pursuit-clock',type=float,default=1.,
                   help='Weight of flight-time distribution relative to running phases')
    p.add_argument('--impulse-model',type=Path,
                   help='Executed native swing error model for training only')
    p.add_argument('--native-mixture',type=float,default=0.,
                   help='Fraction of stochastic swings drawn from estimated motor errors')
    p.add_argument('--duel-style',type=float,default=0.,
                   help='Adversarial imitation of shot family, timing and movement of both players')
    p.add_argument('--depth-profile',type=Path,help='Training flights from g1_landing_style')
    p.add_argument('--depth-weight',type=float,default=0.,help='Landing zone, peak and clearance reward')
    p.add_argument('--placement',type=float,default=0.,help='Range multiplier for continuous XYZ and timing actions')
    p.add_argument('--response',type=Path,help='Physical swing feasibility checkpoint')
    p.add_argument('--choice',type=Path,help='Conditional player model from g1_choice')
    p.add_argument('--choice-weight',type=float,default=0.,help='Log-probability mixture for the paired model')
    p.add_argument('--sequence',type=Path,help='Causal shot history model from g1_sequence')
    p.add_argument('--sequence-weight',type=float,default=0.,help='Mixture weight on feasible shot families')
    p.add_argument('--response-bias',type=float,default=0.,help='Weight of the arm feasibility prior')
    p.add_argument('--response-credit',type=float,default=0.,help='Joint cost of unreachable wrist targets')
    p.add_argument('--pace',type=float,default=0.,help='Extra shared credit for fast moving returns')
    p.add_argument('--lr',type=float,default=.00075)
    p.add_argument('--resume',type=Path)
    return p


if __name__=='__main__':
    from .motor_ppo import SaveOnStop
    with SaveOnStop() as stop:
        train(parser().parse_args(),stop)


def point_report(info,trace,first):
    """Score the actual landing or failure. Never award a truncated rally."""
    hits=info['hits']
    last=hits[-1]['side'] if hits else 1-first
    end=trace['ball'][-1,:3]
    reason=info['fault']
    fallen=None
    if reason=='fall':
        q=trace['q'][-1]
        fallen=((q[:,2]<.33)|((q[:,4:6]**2).sum(1)>.41)).tolist()
    winner=adjudicate(last,reason,end,fallen)
    if not hits and reason!='fall' and (reason!='ground' or winner!=last):
        winner=None
    return dict(opening_receiver=first,last=last,winner=winner,fault=reason,
                final_position=end.tolist(),during_falls=fallen,
                post_falls=[v['fell'] for v in info.get('recovery',[])])
