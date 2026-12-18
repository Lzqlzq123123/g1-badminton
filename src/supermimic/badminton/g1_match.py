"""Deploy distinct self-play policies to the native two-robot court."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .athletes import FAMILIES
from .g1_tactics import Catalogue,Rivals


def strategy(args,side):
    return getattr(args,('near_policy','far_policy')[side],None) or args.policy


def opening_pool(available,selection):
    """Choose corresponding initial strokes when comparing different libraries."""
    if selection is None:
        return available
    if (not selection or len(selection)!=len(set(selection))
            or not set(selection)<=set(available)):
        raise ValueError('Each opening must be unique and reachable from home')
    return selection


def openers(count,slots,seed,initial=None,*,start=0):
    """Paired coverage of every near/far receive skill in independent points."""
    if min(count,slots)<1 or start<0:
        raise ValueError('Empty test')
    rng=np.random.default_rng(seed)
    eligible=range(slots) if initial is None else initial
    if not len(eligible) or not all(0<=k<slots for k in eligible):
        raise ValueError('Invalid opening set')
    cycle=[(j,k) for k in eligible for j in range(2)]
    trials=[]
    while len(trials)<start+count:
        rng.shuffle(cycle)
        for who,slot in cycle:
            if len(trials)>=start+count:
                break
            trials.append((who,slot,seed*10000+len(trials)))
    return trials[start:]


def infer_previous(x):
    p=x[:3]
    v=x[3:]
    if v[2]<-.3 and np.linalg.norm(v)>25. and p[2]>1.42:
        return FAMILIES.index('smash')
    if p[2]>1.43 and v[2]>6.:
        return FAMILIES.index('clear')
    if abs(p[0])<2.65 and v[2]<6.5:
        return FAMILIES.index('net')
    return FAMILIES.index('lift' if v[2]>5. else 'drive')


class Coach:
    """The actor sees current positions, opponent velocity and incoming state.

    It has no access to the opponent's recovery clock, upcoming commands,
    or next receiver choice. A target and an interval are passed to the
    arm optimizer. The collision code never receives these requests.
    """
    def __init__(self,options):
        torch.set_num_threads(1)
        state=torch.load(options.actors,map_location='cpu',weights_only=True)
        config=state['config']
        self.book=b=Catalogue([options.near,options.far],options.intent,'cpu',options.lead,
                              config.get('lift',0.),config.get('quick',False),
                              state.get('rhythm'),config.get('timing',1.),
                              strict_net=bool(config.get('net_touch',0.)))
        if (config['skills']!=b.names or config['lead']!=options.lead
                or config['width']!=b.width or config['actions']!=b.actions):
            raise ValueError('Checkpoint incompatible with the motion library')
        self.prior=config['prior']
        b.bind_choice(state.get('choice'),config.get('choice_weight',0.))
        b.bind_sequence(state.get('sequence'),config.get('sequence_weight',0.))
        if state.get('response') is not None:
            from .g1_response import Response
            b.response=Response.load(state['response'],'cpu')
            b.response_bias=config['response_bias']
        elif config.get('response_bias',0.):
            raise ValueError('Missing arm feasibility model')
        self.net=Rivals.restore(b.width,b.actions,state['model'])
        self.net.eval()
        self.placement=None
        if config.get('placement',0.):
            from .g1_placement import Placement
            self.placement=Placement(b.width,b.actions,config['placement'])
            self.placement.load_state_dict(state['placement'])
            self.placement.eval()

    @torch.no_grad()
    def propose(self,planner,side,j,y,end,category):
        args=planner.args
        if args.cooperate:
            raise ValueError('A competitive policy does not use the partner clock')
        other=1-side
        b=self.book
        def root(p):
            return np.r_[p.d.qpos[:2],p.d.qvel[:2]]
        obs=planner.decisions[-1]
        first=len(planner.log)==0
        previous=7 if first else infer_previous(obs['state'])
        # Estimate the last receiving zone from the observed impact location.
        last=-1 if first else int(np.argmin(np.linalg.norm(
            planner.players[other].points-np.asarray(obs['state'])[:3],axis=1)))
        roles=getattr(planner.players[other],'variants',None)
        if last>=0 and roles is not None:
            last=roles.role[last]
        def vec(v):
            return torch.as_tensor(np.asarray(v)[None],dtype=torch.float32)
        if not first and (b.timing is not None or b.strict_net):
            from .g1_rhythm import infer_family
            previous=int(infer_family(vec(obs['state']),vec(y)[:,0],
                                      torch.tensor([.01*end-obs['observed']]),
                                      strict_net=b.strict_net).item())
        i=torch.tensor([side])
        seconds=.01*end-obs['observed']
        history=None
        if b.sequence is not None:
            from .g1_sequence import context
            history=context(planner.opportunities,previous,seconds)
        x,z=b.encode(i,torch.tensor([j]),vec(y),vec(root(planner.players[side])),
                     vec(root(planner.players[other])),torch.tensor([seconds]),
                     torch.tensor([previous]),torch.tensor([last]),self.prior,history=history)
        logits,_=self.net(x,i,z)
        mode=strategy(args,side)
        if mode=='prior':
            logits=z
        elif mode=='uniform':
            logits=torch.where(z> -100.,0.,-1.e4).log_softmax(1)
        probs=logits[0].double().softmax(0).numpy()
        # Sampling without replacement for arm-feasibility fallbacks.
        positive=np.flatnonzero(probs>1.e-10)
        order=planner.rng.choice(positive,size=min(3 if args.adapt else 1,len(positive)),
                                 replace=False,p=probs[positive]/probs[positive].sum())
        options=[]
        alternatives=[]
        offsets=None
        if mode=='ppo' and self.placement is not None:
            count=len(order)
            mean,logs=self.placement(x.expand(count,-1),i.expand(count),torch.as_tensor(order))
            # Use this point's random stream so a replay has the same
            # tactical choices even when another match preceded it.
            noise=torch.tensor(planner.rng.normal(size=(count,4)),dtype=x.dtype)
            offsets=self.placement.displacement(mean+logs.exp()*noise).numpy()
        for a in order:
            idx=(side,j,int(a))
            k=int(b.dest[idx])
            dt=float(b.duration[idx])+planner.rng.uniform(-args.tempo,args.tempo)
            pos=b.points[other,k].numpy()+planner.rng.uniform(-1.,1.,3)*args.scatter
            if getattr(planner,'service',None) is not None:
                pos[:2]+=planner.players[other].station_offset
            if offsets is not None:
                adjustment=offsets[len(options)]
                dt+=float(adjustment[3])
                pos+=adjustment[:3]
            options.append((k,pos,dt))
            alternatives.append(dict(action=int(a),family=FAMILIES[int(b.family[idx])],
                requested=pos.tolist(),interval=dt,probability=float(probs[a]),
                prior=float(z[0,a].exp())))
            if offsets is not None:
                alternatives[-1]['placement']=adjustment.tolist()
        k,pos,dt=options[0]
        planner.opportunities.append(dict(who=side,skill=j,stroke=category,mode=mode,
            receiver_target=b.names[other][k],interval=dt,intents=alternatives,
            previous_family=previous,incoming_seconds=float(seconds),
            probabilities=probs.tolist(),features=x[0].tolist()))
        return options


class Opponents:
    """Give each player its own priors, network and continuous adjustments."""
    def __init__(self,near,far):
        if near.book.names!=far.book.names:
            raise ValueError('Cross-play requires the same physical skills')
        self.book=near.book
        self.players=near,far

    def propose(self,planner,side,*args):
        return self.players[side].propose(planner,side,*args)


def opponents(args):
    path=getattr(args,'far_actors',None)
    if path is None or path==args.actors:
        return Coach(args)
    first=argparse.Namespace(**dict(vars(args),far_actors=None))
    second=argparse.Namespace(**dict(vars(first),actors=path))
    return Opponents(Coach(first),Coach(second))


def evaluate(args,cancel=None):
    from .g1_exchange import run
    if args.cooperate or not args.actors:
        raise ValueError('Match play requires a competitive checkpoint')
    out=args.out
    if out.exists():
        raise FileExistsError(out)
    coach=opponents(args)
    slots=opening_pool(coach.book.initial.tolist(),getattr(args,'opening_slots',None))
    out.mkdir(parents=True)
    (out/'settings.json').write_text(json.dumps(vars(args),default=str,indent=2))
    rows=[]
    start=getattr(args,'start_point',0)
    openings=openers(args.points,len(args.near),args.seed,slots,start=start)
    for n,(who,slot,seed) in enumerate(openings,start=start):
        if cancel and cancel.requested:
            break
        opts=argparse.Namespace(**vars(args))
        opts.out=out/f'p{n:03d}'
        opts.first=who
        opts.feed_at=slot
        opts.origin=[3.1*(1.-2.*who),0.,1.05]
        opts.initial=max(1.08,float(coach.book.leads[who,slot])+.095)
        opts.seed=seed
        # Tiny random serve variations, deterministically paired across actors.
        rng=np.random.default_rng(seed)
        opts.perturb=(rng.uniform(-1.,1.,6)*[.01,.012,.01,.017,.014,.017]).tolist()
        info=run(opts,cancel,coach)
        row=dict(n=n,seed=seed,slot=slot,hits=info['contacts'],cross=info['net_crossings'],
                 duration=info['duration'],**info['point'])
        rows.append(row)
        with (out/'points.jsonl').open('a') as f:
            print(json.dumps(row,allow_nan=False),file=f)
        print('point',n,row['hits'],row['fault'],row['winner'],flush=True)
    valid=[r for r in rows if r['winner'] is not None]
    summary=dict(attempted=len(rows),decided=len(valid),wins=[
        sum(r['winner']==j for r in valid) for j in range(2)],contacts=sum(r['hits'] for r in rows),
        crosses=sum(r['cross'] for r in rows),post_falls=sum(any(r['post_falls']) for r in rows),
        mean_contacts=sum(r['hits'] for r in valid)/len(valid) if valid else None)
    (out/'summary.json').write_text(json.dumps(summary,indent=2))
    print('result',summary,flush=True)


def main():
    from .g1_exchange import parser
    from .motor_ppo import SaveOnStop
    p=parser()
    p.add_argument('--points',type=int,default=20)
    p.add_argument('--opening-slots',type=int,nargs='+',
                   help='Ordered common subset of initial stances for paired matches')
    p.add_argument('--start-point',type=int,default=0,
                   help='Use the same seeded openings as a slice of a longer batch')
    args=p.parse_args()
    with SaveOnStop() as stop:
        evaluate(args,stop)
        if stop.requested:
            raise SystemExit(128+stop.reason)


if __name__=='__main__':
    main()
