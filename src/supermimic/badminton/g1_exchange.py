"""Forecast, receive and return free shuttles on a pair of actuated G1s.

Each player's book contains local closed-loop motor skills. There is no rally
timeline or table of future shuttle positions. An approaching shuttle triggers
an interception decision. Every impact, crossing, miss and fall is decided by
the independent rally simulation.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import monotonic

import numpy as np
from .fine_intent import is_smash

from .g1_aim import Arm,Aim,Balance
from .g1_rally import Player,recovery,simulate
from .video_flight import DRAG,shoot
from .video_pair import Air


def contact_grid(now,state,centres,leads,free,reach=.28,available=None,*,drag=DRAG):
    """Rank candidate forehand intercepts on a 100 Hz actuation clock."""
    state=np.asarray(state)
    if state.shape!=(6,) or not np.isfinite(state).all() or len(centres)!=len(leads):
        raise ValueError('A measured six-vector and a lead per reachable centre are required')
    if state[2]<=.013 or abs(state[3])<1.e-6:
        return []
    forecast=Air(now,state[:3],state[3:],drag=drag)
    stop,_=forecast.fault()
    earliest=np.maximum(int(np.ceil(now*100.-1.e-8)),np.broadcast_to(free,(len(leads),)))
    grid=np.arange(int(earliest.min()),int(np.ceil(stop*100.-1.e-8)))
    if not len(grid):
        return []
    path=forecast.state(grid*.01)
    result=[]
    for i,(point,lead) in enumerate(zip(centres,leads,strict=True)):
        if available is not None and not available[i]:
            continue
        if state[3]*point[0]<=0.:
            continue
        error=np.linalg.norm(path[:,:3]-point,axis=1)
        error[(grid-earliest[i])<int(round(lead*100.))]=np.inf
        k=error.argmin()
        if error[k]<reach:
            result.append((float(error[k]),int(grid[k]),i,path[k]))
    return sorted(result,key=lambda item:item[:3])


class Athlete(Player):
    """Reserve only references for the future. Preserve the actual plant state."""
    def __init__(self,folders,seconds):
        super().__init__(folders[0])
        self.book=[self.plan]
        self.names=[]
        self.docs=[]
        self.home=self.nom[0].copy()
        for j,folder in enumerate(folders):
            doc=json.loads((folder/'metrics.json').read_text())
            if j:
                self.book.append(dict(np.load(folder/'control.npz')))
            plan=self.book[j]
            if not (self.hand==doc['hand'] and self.side==doc['side'] and
                    np.max(abs(plan['q'][0,2:]-self.home[2:]))<1.e-6 and
                    np.max(abs(plan['q'][0,:2]-doc['home']))<1.e-6 and np.all(plan['steps']==20)):
                raise ValueError('A skill has a different stance, hand or clock')
            self.names.append(folder.name)
            self.docs.append(doc)
        self.points=np.array([d['point'] for d in self.docs])
        self.starts=np.array([d['home'] for d in self.docs])
        self.finishes=np.array([d.get('finish_home',d['home']) for d in self.docs])
        self.stance=self.home[:2].copy()
        if any(not np.any(np.linalg.norm(self.starts-xy,axis=1)<1.e-6) for xy in self.finishes):
            raise ValueError('No outgoing skill from a planned stance')
        self.leads=[d['lead']*.01 for d in self.docs]
        rest=self.book[0]
        n=int(np.ceil(seconds*100.))+310+max(d['follow'] for d in self.docs)
        self.index=np.arange(n+1)*20
        self.nom=np.repeat(self.home[None],n+1,axis=0)
        self.speed=np.zeros((n+1,35))
        self.K=np.repeat(rest['rest_gain'][None],n,axis=0)
        self.plan=dict(t=self.index*self.dt,q=self.nom,v=self.speed,K=self.K,
                       ctrl=np.repeat(rest['standing'][None],n,axis=0),
                       hits=np.zeros((n+1,8)),recoil=np.zeros((n,35)))
        self.free=0
        self.last_stroke=-1
        self.overlap=np.zeros((len(self.book)+1,len(self.book)),dtype=int)
        self.saved=0
        self.begin()

    def available(self):
        return np.linalg.norm(self.starts-self.stance,axis=1)<1.e-6

    def prepare(self,decision,stroke):
        if not self.available()[stroke]:
            raise ValueError('The selected action requires a different stance')
        plan=self.book[stroke]
        begin=decision-self.docs[stroke]['lead']
        end=begin+len(plan['ctrl'])
        if (begin<max(self.free-self.overlap[self.last_stroke,stroke],self.step)
                or end>=len(self.u)):
            raise ValueError('Overlapping motions or action outside the simulation')
        self.saved=length=max(0,self.free-begin)
        self.last_stroke=stroke
        if length:
            # A late call might need fewer than four ticks of interpolation.
            # Extend the blend into the standing plan without delaying contact.
            from .g1_transition import blend
            tick=slice(begin,begin+max(length,4))
            current=(self.nom,self.speed,self.u,self.K)
            old=tuple(x[tick] for x in current)
            new=tuple(plan[k][:max(length,4)] for k in ('q','v','ctrl','K'))
            combined=blend(old,new)
        window=slice(begin,end)
        self.nom[window]=plan['q'][:-1]
        self.speed[window]=plan['v'][:-1]
        self.K[window]=plan['K']
        self.u[window]=plan['ctrl']
        self.plan['hits'][window]=plan['hits'][:-1]
        self.plan['recoil'][window]=plan['recoil']
        if length:
            for reference,merged in zip(current,combined,strict=True):
                reference[tick]=merged
        self.changed_stance=not np.allclose(self.stance,self.finishes[stroke],rtol=0.,atol=1.e-7)
        if self.changed_stance:
            # Translate the planned rest pose only. The actual root is free.
            self.stance=self.finishes[stroke].copy()
            self.nom[end:,:2]=self.stance
        self.free=end
        return begin


def requests(busy,leads,points,family,flight,attack,available=None):
    """Candidate receiver positions and hitting tempos for cooperative practice.

    A partner may still be braking after a lunge. Only the nominal duration
    of that skill is used, never its simulated future trajectory.
    """
    smash=is_smash(family)
    options=[]
    for j,(lead,point) in enumerate(zip(leads,points,strict=True)):
        if available is not None and not available[j]:
            continue
        minimum=max(0.,busy)+lead+.034
        if minimum>(.79 if smash else 1.93):
            continue
        nominal=attack if smash else max(flight,lead+.083)
        options.append((j,max(minimum,nominal)))
    return options


def front_options(options,points,leads,follow,observed,busy,interval):
    """Tempo choice for cooperative play, subject to the recovery clock."""
    if interval<=0. or abs(observed[0])>2.1:
        return options
    adjusted=[]
    for i,dt in options:
        if abs(points[i,0])<2.1 and leads[i]<=.81:
            short=interval if follow[i]<.8 else max(.88,interval)
            dt=max(short,busy+leads[i]+.034)
        adjusted.append((i,dt))
    return adjusted


def net_interval(start,target,requested,margin):
    """Choose a slower request if even a perfect stroke would hit the tape.

    This runs before the arm planner. The court always computes the actual
    outcome from the observed collision, including net faults and misses.
    """
    if margin==0.:
        return requested
    if requested<=0. or margin<0. or start[0]*target[0]>=0.:
        raise ValueError('An opposite-court target and positive duration are required')
    # Evaluate several slightly slower shots in one batched inverse solve.
    times=requested+np.arange(17)*.02
    velocities=shoot(np.broadcast_to(np.subtract(target,start),(len(times),3)),times,steps=56)
    for t,v in zip(times,velocities,strict=True):
        air=Air(0.,start,v,duration=t)
        cross=air.net()
        if cross is not None:
            _,y,z=air.state(cross)[:3]
            if abs(y)<=3.05 and z>=1.537+.026*(y/3.05)**2+margin:
                return float(t)
    # Keep the original choice if no correction in this tempo range works.
    return requested


def update_balance(bal,begin,end):
    """A new stroke changes only the desired states and controller derivatives."""
    p=bal.p
    window=slice(begin,end)
    bal.obj.X[window,:36]=p.nom[window]
    bal.obj.X[window,36:]=p.speed[window]
    bal.obj.U[window]=p.u[window]
    bal.gain[window]=p.K[window]*p.scale


def anticipate(bal,aim,end,loops):
    """Recompute the approach while both feet can still change takeoff."""
    from .g1_ddp import window,compensate
    p=bal.p
    i=p.step
    if aim<=i or end<=aim:
        raise ValueError('The approach must precede aiming')
    initial=np.r_[p.d.qpos,p.d.qvel]
    before=bal.obj.racket
    try:
        bal.obj.racket=1.65
        result,log=window(bal.obj,i,initial,p.d.qacc_warmstart,horizon=end-i+27,
                          loops=loops,reg=.58,cap=p.cap,initial_gain=bal.gain)
        sl=slice(i,aim)
        p.u[sl]=compensate(bal.model,bal.obj.X[sl],result['U'][:aim-i],
                           result['X'][:aim-i],bal.gain[sl],p.cap)
    finally:
        bal.obj.racket=before
    bal.next=aim
    bal.log.append(dict(k=i*20,rho=0.,n=aim-i,before=log[0][0],after=result['cost'],
                        mode='approach'))


def classify(point,incoming,outgoing,clearance):
    """Approximate stroke labels for review, inferred only after contact."""
    v=float(np.linalg.norm(outgoing))
    if v>=25. and outgoing[2]<-.3 and point[2]>1.42:
        return 'Jump Smash' if clearance>.025 else 'Smash(Full-length)'
    if point[2]>1.43 and outgoing[2]>6.:
        return 'High Clear'
    if np.linalg.norm(incoming)>7.7 and incoming[2]<0. and outgoing[2]>5.:
        return 'Lift Return of Smash'
    if abs(point[0])<2.55 and v<9. and outgoing[2]<5.:
        return 'Net Shot'
    if outgoing[2]>5.:
        return 'Lift'
    return 'Drive'


def label_contacts(info,strokes):
    """Never substitute a requested shot (or takeoff) for a measured one."""
    for h,r in zip(info['hits'],strokes,strict=True):
        if h['side']!=r['side'] or abs(h['time']-r['time'])>.0005:
            raise ValueError('Mismatched contact and motor audit')
        jump=r['jump']
        h['category']=classify(h['point'],h['incoming'],h['outgoing'],
                               min(jump['left_m'],jump['right_m']))


def select_return(arm,begin,end,goals,args):
    """Try alternative requests in scratch worlds. Commit just one command."""
    segment=arm.player.u[begin:end]
    original=segment.copy()
    errors=[]
    seconds=0.
    best=None
    for index,aim in enumerate(goals):
        try:
            info=arm.select(begin,end,aim,args.loops,args.trim,args.retries)
            seconds+=info['sec']
            errors.append(info['cost'][-1])
            value=errors[-1]+.002*info['change']**2+.001*index
            if best is None or value<best[0]:
                best=value,index,info,segment.copy()
        finally:
            segment[:]=original
        if errors[-1]<.012:
            break
    if best is None:
        raise ValueError('No return considered')
    _,index,info,command=best
    segment[:]=command
    return dict(info,sec=round(seconds,5),evaluations=errors),index


class Exchange:
    def __init__(self,players,args,coach=None):
        self.args=args
        self.coach=coach
        self.players=players
        self.arms=[Arm(p,threads=args.threads,fraction=args.fraction,margin=args.margin,
                       fast=getattr(args,'fast_aim',False),budget=getattr(args,'swing_budget',0.),
                       clock=getattr(args,'swing_clock',1),chain=getattr(args,'swing_chain',False),
                       follow=getattr(args,'follow_through',0),
                       check=getattr(args,'check_follow',0),adaptive=getattr(args,'adaptive_tangent',False),
                       self_avoid=getattr(args,'self_avoid',0.),
                       braking=getattr(args,'swing_braking',0.),selective=getattr(args,'selective_brake',0.))
                   for p in players]
        if getattr(args,'proposal',None):
            import torch
            from .g1_swing_prior import Proposal,LEAD
            if args.lead!=LEAD or args.swings:
                raise ValueError('The two-pulse swing proposal needs a 17-tick online solve')
            archive=torch.load(args.proposal,weights_only=True,map_location='cpu')
            for arm in self.arms:
                arm.proposal=Proposal(archive,arm.player.hand)
        self.rng=np.random.default_rng(args.seed)
        self.side=None
        self.pending=None
        self.log=[]
        guard=getattr(args,'guard_racket',0.)
        brake=getattr(args,'joint_brake',0.)
        tolerance=getattr(args,'feedback_preview',0.)
        rescue=getattr(args,'rescue',0.)
        limb=getattr(args,'limb_clearance',0.)
        avoid=getattr(args,'self_avoid',0.)
        drift=getattr(args,'drift_cost',0.)
        lock=getattr(args,'swing_support',0.)
        if (guard or brake or tolerance or rescue or limb or avoid or drift or lock) and not args.recover:
            raise ValueError('Preparation and braking require an active balance controller')
        self.balance=[Balance(p,args.preview,threshold=args.recover,commit=args.commit,
                              loops=args.balance_loops,guard=guard,brake=brake,tolerance=tolerance,
                              settle=getattr(args,'settle',False),short_search=getattr(args,'short_search',False),
                              rescue=rescue,linear_stride=getattr(args,'linear_stride',1),
                              adaptive_commit=getattr(args,'adaptive_commit',0),limb=limb,self_avoid=avoid,
                              drift=drift,lock=lock)
                      for p in players] if args.recover else []
        self.blocked=[-1,-1]
        self.passage=[]
        if getattr(args,'foot_passage',0.):
            from .g1_passage import Passage
            if not self.balance:
                raise ValueError('Foot separation requires balance control')
            self.passage=[Passage(b.model,args.foot_passage) for b in self.balance]
        self.capture=getattr(args,'capture_weight',0.)
        if self.capture:
            from .g1_support import install
            if not self.balance:
                raise ValueError('A capture-point cost needs active balance control')
            for b in self.balance:
                install(b,self.capture)
        self.decisions=[]
        self.opportunities=[]
        self.issued=None
        self.previously=[None,None]
        self.neural=None
        self.active=None
        self.landing=None
        self.footwork=float(getattr(args,'footwork',0.))
        self.restep=getattr(args,'restep',0)
        self.stretch=getattr(args,'stretch',0.)
        if self.stretch and not (args.reach<self.stretch<=.67 and self.balance):
            raise ValueError('An extended approach needs balance control and a larger search radius')
        self.rescue_step=getattr(args,'rescue_step',0.)
        if self.rescue_step and (not self.restep or not 0.<self.rescue_step<=4.):
            raise ValueError('Specify replanning loops and a valid forecast error threshold')
        if self.restep and (not self.footwork or not self.balance or not 1<=self.restep<=8):
            raise ValueError('Replanning needs footwork, balance and 1 to 8 loops')
        self.strides={} if coach is None else vars(coach).setdefault('strides',{})
        if not 0.<=self.footwork<=1.:
            raise ValueError('Footwork fraction must be in [0, 1]')
        if args.landing:
            from .g1_landing import Landing
            if not self.balance:
                raise ValueError('Landing control requires an active recovery controller')
            self.landing=Landing(args.landing,args.landing_trigger,args.landing_mpc,
                                 all_strokes=getattr(args,'recover_strikes',False))
        elif getattr(args,'recover_strikes',False):
            raise ValueError('Provide --landing to replan after every impact')
        if args.swings:
            import torch
            from .g1_swing_actor import SwingActor
            torch.set_num_threads(1)
            self.neural=[SwingActor.load(p,file) for p,file in zip(players,args.swings,strict=True)]
            if any(a.lead!=args.lead for a in self.neural):
                raise ValueError('Swing policies need their original lead')
            if args.swing_ticks is not None and not 1<=args.swing_ticks<=args.lead-2:
                raise ValueError('A hybrid needs at least two ticks remaining for refinement')

    def incoming(self,k,y,side):
        self.issued=None
        p=self.players[side]
        now=k*p.dt
        openings=np.maximum(p.step,p.free-p.overlap[p.last_stroke])
        hits=contact_grid(now,y,p.points,p.leads,openings,self.args.reach,p.available())
        self.pending=None
        variants=getattr(p,'variants',None)
        choice=(variants.select(hits,p.step) if variants else (hits[0] if hits else None))
        reply=None
        if choice is None and getattr(p,'replies',None) and p.last_stroke==-1:
            from .g1_handoff import pick
            candidate=pick(p,now,y,self.args.reach)
            if candidate is not None:
                choice,reply=candidate
        wider=False
        if choice is None and getattr(self,'stretch',0.):
            from .g1_restep import stretch
            choice=stretch(now,y,side,p.points,p.leads,openings,self.stretch,p.available())
            wider=choice is not None
        if choice is None:
            self.decisions.append(dict(side=side,observed=now,state=y,decision='leave'))
            return
        error,end,j,state=choice
        begin=p.prepare(end,j) if reply is None else reply.reserve(p)
        if self.capture:
            from .g1_support import reserve
            reserve(p,begin,p.free,self.balance[side].obj.visual_cost.ramp)
        steering={}
        if wider:
            steering['stretch']=True
        if reply is not None:
            steering['serve_reply']=reply.name
            steering['free_until']=p.free*.01
        if 'specialist' in p.docs[j]:
            steering['motor_plan']=p.docs[j]['specialist']
        if variants:
            steering.update(role=p.names[variants.role[j]],alternate=j>=variants.base)
            if j in getattr(variants,'pickups',()):
                steering['pickup_target']=p.points[j].tolist()
        if self.footwork and reply is None:
            from .g1_approach import basis,preview,profile
            offset=state[:3]-p.points[j]
            _,radius=profile(p.nom[begin:p.free,2],end-begin,p.saved)
            if radius>0. and np.linalg.norm(offset[:2])>.009:
                key=(side,j)
                model=self.arms[side].model
                if key not in self.strides:
                    self.strides[key]=basis(model,p.book[j])
                change,review=preview(model,p,begin,end,p.free,offset,self.footwork,
                                      self.strides[key])
                steering.update(steer_xy=change.tolist(),incoming_offset=offset.tolist(),
                                approach_review=review)
        if self.balance:
            update_balance(self.balance[side],begin,len(p.u) if p.changed_stance else p.free)
            if p.saved or getattr(self.args,'settle',False) or getattr(self.args,'adaptive_commit',0):
                self.balance[side].next=min(self.balance[side].next,begin)
            if p.changed_stance:
                self.balance[side].obj.X[-1,:2]=p.stance
        aim=max(begin,end-self.args.lead)
        self.pending=(side,j,aim,end)
        self.decisions.append(dict(side=side,observed=now,state=y,decision=p.names[j],
                              error=error,predicted=state,begin=begin*.01,opportunity=end*.01,
                              overlap_s=p.saved*.01,**steering))

    def choose(self,side,j,y,end):
        args=self.args
        variants=getattr(self.players[side],'variants',None)
        if variants:
            j=variants.role[j]
        other=self.players[1-side]
        choice=0
        dt=args.flight
        proposals=[]
        category=self.players[side].docs[j].get('training',{}).get('category','return')
        if self.coach is not None:
            return self.coach.propose(self,side,j,y,end,category)
        if args.cooperate:
            busy=max(0.,(other.free-end)*.01)
            proposals=requests(busy,other.leads,other.points,category,args.flight,args.attack,other.available())
            proposals=front_options(proposals,other.points,other.leads,[d['follow']*.01 for d in other.docs],
                                    y[:3],busy,args.net_tempo)
            if proposals:
                weight=np.array([1. if i else args.middle for i,_ in proposals])
                for k,(i,_) in enumerate(proposals):
                    if abs(y[0])<2.1 and abs(other.points[i,0])<2.1:
                        weight[k]*=args.close_weight if other.leads[i]<.55 else args.press
                if len(proposals)>1:
                    for k,(i,_) in enumerate(proposals):
                        if i==self.previously[side]:
                            weight[k]*=args.repeat
                choice,dt=proposals[self.rng.choice(len(proposals),p=weight/weight.sum())]
                self.previously[side]=choice
            else:
                dt=args.attack if is_smash(category) else args.flight
        centre=other.points[choice]
        target=centre+self.rng.uniform(-1.,1.,3)*args.scatter
        dt=dt+self.rng.uniform(-args.tempo,args.tempo)
        self.opportunities.append(dict(who=side,skill=j,stroke=category,
                    receiver_target=other.names[choice],interval=dt))
        offers=[(choice,target,dt)]
        if args.adapt and proposals:
            for i,duration in proposals:
                if i==choice:
                    continue
                offers.append((i,other.points[i],duration))
        return offers

    def issue(self,k,measured):
        """Use the network until physical impact or a specified hand-off."""
        stroke,row,offers,options=self.active
        side=row['side']
        tick=k//20
        if tick>=stroke.end+stroke.policy.extra:
            self.active=None
            return
        if self.args.swing_ticks is not None and stroke.count==self.args.swing_ticks:
            info,pick=select_return(self.arms[side],tick,stroke.end,offers,self.args)
            ii,target,dt=options[pick]
            row.update(refinement=info,outgoing=offers[pick].outgoing,target=target,flight=dt)
            self.previously[side]=ii
            self.opportunities[-1].update(selected=self.players[1-side].names[ii],option=pick)
            self.active=None
            return
        delta=stroke.step(tick,measured)
        row['policy_ticks']=stroke.count
        row['policy_norm'].append(float(np.linalg.norm(delta)))

    def observe(self,k,air,count):
        if k%20:
            return
        if getattr(self,'service',None) is not None and not count:
            if not k:
                self.service.strike(self,air)
            return
        if self.landing:
            index=self.issued
            new=self.landing.count!=count
            if new and index is not None:
                # A racket in recovery may touch the shuttle even if it
                # wasn't the one committed to play this incoming shot.
                actual=max(range(2),key=lambda j:self.players[j].last_contact)
                if self.opportunities[index]['who']!=actual:
                    index=None
            self.landing.observe(count,self.opportunities,self.balance,issued=index)
            if new:
                self.issued=None
        t=k*self.players[0].dt
        y=air.state(t)
        side=int(y[3]>0.)
        if side!=self.side:
            self.active=None
            self.side=side
            self.incoming(k,y,side)
        if self.passage and self.pending is not None:
            actor,action,_,end=self.pending
            player=self.players[actor]
            begin=end-player.docs[action]['lead']
            if k==begin*20:
                from .g1_passage import enable
                guard=enable(self.balance[actor].obj,player,self.passage[actor],begin)
                self.decisions[-1]['foot_passage']=guard
                if guard:
                    self.balance[actor].next=begin
        if self.pending is not None and (self.restep or self.decisions[-1].get('stretch')):
            actor,action,_,end=self.pending
            if k==(end-self.players[actor].docs[action]['lead'])*20:
                from .g1_restep import attempt
                attempt(self.balance[actor],end,self.decisions[-1],self.restep or 5,self.rescue_step)
        if self.pending is not None and self.balance and self.args.approach:
            actor,action,aim,end=self.pending
            if k==(aim-29)*20 and self.players[actor].points[action,2]>1.8:
                anticipate(self.balance[actor],aim,end,self.args.approach)
        for j,bal in enumerate(self.balance):
            if self.passage and bal.p.step>=bal.p.free:
                bal.obj.passage_cost=None
            if self.rescue_step:
                from .g1_restep import expire
                expire(bal,bal.p.step)
            bal.observe(k,k<=self.blocked[j])
        if self.active is not None:
            self.issue(k,y)
        if self.pending is None or k!=self.pending[2]*20:
            return
        side,j,begin,end=self.pending
        self.pending=None
        if self.balance and self.balance[side].lock:
            self.balance[side].before_swing(k,begin,end)
        y=Air(t,y[:3],y[3:]).state(.01*end)
        options=self.choose(side,j,y,end)
        self.issued=len(self.opportunities)-1
        if self.args.net_margin:
            options=[(i,target,net_interval(y[:3],target,dt,self.args.net_margin))
                     for i,target,dt in options]
            self.opportunities[-1]['net_intervals']=[dt for _,_,dt in options]
        def shots():
            for i,target,dt in options:
                out=shoot(target-y[:3],dt,steps=56)
                n=out-y[3:]
                yield Aim(y[:3],y[3:],out,n/np.linalg.norm(n))
        if self.neural:
            offers=list(shots())
            current=self.neural[side].start(begin,end,offers[0])
            ii,target,dt=options[0]
            self.opportunities[-1].update(selected=self.players[1-side].names[ii],option=0)
            self.previously[side]=ii
            self.blocked[side]=end*20
            row=dict(index=len(self.log)+1,side=side,position=y[:3],incoming=y[3:],
                     outgoing=offers[0].outgoing,proposed=offers[0].outgoing,target=target,flight=dt,
                     first=begin,last=end,policy_norm=[],policy_ticks=0)
            self.log.append(row)
            self.active=current,row,offers,options
            self.issue(k,air.state(t))
            print('swing',len(self.log),side,round(end*.01,3),flush=True)
            return
        info,pick=select_return(self.arms[side],begin,end,shots(),self.args)
        ii,target,dt=options[pick]
        out=shoot(target-y[:3],dt,steps=56)
        self.opportunities[-1].update(selected=self.players[1-side].names[ii],option=pick)
        self.previously[side]=ii
        self.blocked[side]=end*20
        self.log.append(dict(index=len(self.log)+1,side=side,position=y[:3],incoming=y[3:],
                        outgoing=out,target=target,flight=dt,**info))
        print('arm',len(self.log),side,round(end*.01,3),round(info['cost'][-1],6),
              'change',round(info['change'],5),'time',info['sec'],flush=True)


def feed(point,duration,delta,origin=None):
    """One incoming training feed. All further flights require a hit."""
    initial=np.array(point)*[-1.,1.,1.] if origin is None else np.array(origin)
    return np.r_[initial,shoot(point-initial,duration,steps=56)]+np.array(delta)


def run(args,cancel=None,coach=None):
    from .g1_tactics import point_report
    if args.out.exists():
        raise FileExistsError(args.out)
    players=[]
    from .g1_variants import per_hand
    shared=getattr(args,'variants',None) or []
    single=getattr(args,'hand_variants',None) or []
    variants=shared or single
    sources=[]
    pickups=getattr(args,'pickups',None) or []
    for pool,hand in zip((args.near,args.far),('left','right'),strict=True):
        extra,urgent=per_hand(hand,shared,single,pickups)
        sources.append(extra)
        p=Athlete([*pool,*extra],args.seconds)
        if extra:
            from .g1_variants import Variants
            if args.cooperate or not args.actors:
                raise ValueError('Motion variants require a competitive actor')
            p.variants=Variants(p,len(pool),pickups=urgent)
        players.append(p)
    if [p.side for p in players]!=['near','far']:
        raise ValueError('Wrong half court')
    secondary=getattr(args,'variant_pupils',None)
    if secondary and (not variants or not args.pupils):
        raise ValueError('A second motor policy needs variants and base policies')
    if args.pupils:
        from .g1_pupil import install,install_pair,Pupil
        for j,(p,file) in enumerate(zip(players,args.pupils,strict=True)):
            net=Pupil.load(file,p.hand)
            if secondary and sources[j]:
                expected={'sources':[str(v) for v in sources[j]]}
                extra=Pupil.load(secondary[j],p.hand,expected=expected)
                install_pair(p.book,p.variants.base,net,extra)
            elif sources[j]:
                raise ValueError('Provide motor policies for the new movement windows')
            else:
                install(p.book,net)
    if getattr(args,'specialists',None):
        from .g1_variants import specialize
        specialize(players,args.specialists)
    fit=[]
    if args.calibrate:
        from .g1_calibrate import adapt
        from .g1_ddp import Model
        for p in players:
            fit.append(adapt(p.book,Model(p.m,p.mot,args.threads),args.calibrate,
                             'network' if args.pupils else 'pd'))
    if args.actors and coach is None:
        from .g1_match import opponents
        coach=opponents(args)
    if args.overlap:
        if args.cooperate or not args.recover:
            raise ValueError('Approach blending requires reactive play and balance control')
        from .g1_transition import overlap_table
        for p in players:
            p.overlap=overlap_table(p.book,args.lead,args.overlap,args.projection_limit)
    service=None
    if getattr(args,'service',None):
        from .g1_service import Service
        service=Service(players,args)
        initial=service.y0
    else:
        initial=feed(players[args.first].points[args.feed_at],args.initial,args.perturb,args.origin)
    logic=Exchange(players,args,coach)
    logic.service=service
    start=monotonic()
    trace,info=simulate(players,initial,stop=args.seconds,aimer=logic,save_inputs=True,cancel=cancel)
    info['interrupted']=info['fault']=='interrupted'
    if args.swings:
        from .g1_swing_actor import hit_report
        info['aim']=hit_report(logic.log,info['hits'])
    info['calibration']=fit
    info.update(mode='closed_loop_rally',decisions=logic.decisions,assisted=False,
                requests=logic.opportunities,config=vars(args),wall_s=monotonic()-start)
    if args.after and not info['interrupted']:
        additional=logic.balance if logic.capture else None
        extra,info['recovery']=recovery(players,int(trace['physics_end']),args.after,feedback=additional)
        trace.update(extra)
    info['point']=point_report(info,trace,args.first)
    if getattr(args,'settle',False):
        info['settle_ticks']=[b.rest_ticks for b in logic.balance]
    if getattr(args,'feedback_preview',0.):
        info['feedback_preview']=[dict(forecasts=b.forecasts,deferred=b.deferred)
                                  for b in logic.balance]
    for hit in info['hits']:
        hit['category']='return'
    if service is not None:
        service.record(info,trace,players)
    args.out.mkdir(parents=True,exist_ok=False)
    np.savez_compressed(args.out/'pair.npz',**trace)
    (args.out/'metrics.json').write_text(json.dumps(info,default=lambda x: str(x) if isinstance(x,Path)
                                                        else x.tolist(),indent=2,allow_nan=False))
    print('finished',info['duration'],info['contacts'],info['net_crossings'],info['fault'],info['wall_s'])
    return info


def parser():
    ap=argparse.ArgumentParser(description=__doc__)
    for name in ('near','far'):
        ap.add_argument('--'+name,type=Path,nargs='+',required=True)
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--service',type=Path,help='Motor serve prefix. --first sets the receiver')
    ap.add_argument('--serve-exit',type=Path,help='Front service with a solved post-contact retreat')
    ap.add_argument('--serve-replies',type=Path,nargs='+',
                    help='Extra post-service transitions, selected only after the incoming shot')
    ap.add_argument('--service-score',type=int,default=0)
    ap.add_argument('--hand-variants',type=Path,nargs='+',
                    help='Additional motor directories ending in _left or _right')
    ap.add_argument('--steady-service',action='store_true',
                    help='Preview service support and count an observed stance violation as a fault')
    ap.add_argument('--service-jitter',type=float,default=.003)
    ap.add_argument('--service-spread',type=float,default=.054)
    ap.add_argument('--follow-through',type=int,default=0,
                    help='Check predicted arm positions for this many ticks after impact')
    ap.add_argument('--swing-chain',action='store_true',
                    help='Add arm acceleration and torso counter-rotation to swing refinement')
    ap.add_argument('--guard-racket',type=float,default=0.,
                    help='Keep the next reserved contact in balance optimization')
    ap.add_argument('--joint-brake',type=float,default=0.,
                    help='Replan when a joint approaches a stop at speed')
    ap.add_argument('--self-avoid',type=float,default=0.,
                    help='Self-contact penalty in balance and checked follow-through')
    ap.add_argument('--pupils',type=Path,nargs=2,metavar=('NEAR','FAR'),
                    help='Infer skill motors and gains from desired pose windows')
    ap.add_argument('--swings',type=Path,nargs=2,metavar=('NEAR','FAR'),
                    help='Use 100 Hz swing residual PPO on the measured body and shuttle')
    ap.add_argument('--swing-ticks',type=int,
                    help='Optionally refine with the physics solver after N policy actions')
    ap.add_argument('--calibrate',type=int,default=0,
                    help='Additional offline inverse dynamics steps per motion')
    ap.add_argument('--seconds',type=float,default=24.)
    ap.add_argument('--after',type=float,default=.72)
    ap.add_argument('--initial',type=float,default=1.24)
    ap.add_argument('--feed-at',type=int,default=0)
    ap.add_argument('--first',type=int,choices=(0,1),default=0)
    ap.add_argument('--actors',type=Path,help='Trained self-play policy pair')
    ap.add_argument('--far-actors',type=Path,help='Second checkpoint for far-side cross-play')
    ap.add_argument('--drift-cost',type=float,default=0.,help='Weight on projected velocity and position error')
    ap.add_argument('--foot-passage',type=float,default=0.,help='Discourage close leg crossovers')
    ap.add_argument('--stretch',type=float,default=0.,
                    help='Maximum initial miss for a whole-body replan of an otherwise lost shuttle')
    ap.add_argument('--swing-support',type=float,default=0.,help='Replan support before a swing above this projected drift in metres')
    ap.add_argument('--adaptive-tangent',action='store_true',
                    help='Try full-rate forward differences before central differences')
    ap.add_argument('--pickups',type=Path,nargs='+',
                    help='Variant prefixes for emergency interceptions at a different contact point')
    ap.add_argument('--variants',type=Path,nargs='+',
                    help='Prefixes of optional footwork plans with the same contact')
    ap.add_argument('--variant-pupils',type=Path,nargs=2,metavar=('NEAR','FAR'),
                    help='Separate regressors for additional footwork, in prefix order')
    ap.add_argument('--specialists',nargs='+',
                    help='Triples of slot name, motion folder and separately trained motor policy')
    ap.add_argument('--policy',choices=('ppo','prior','uniform'),default='ppo')
    ap.add_argument('--near-policy',choices=('ppo','prior','uniform'))
    ap.add_argument('--far-policy',choices=('ppo','prior','uniform'))
    ap.add_argument('--intent',type=Path,help='Pretrained per-player intent profiles')
    ap.add_argument('--origin',type=float,nargs=3)
    ap.add_argument('--cooperate',action='store_true')
    ap.add_argument('--adapt',action='store_true',help='Try alternative returns before the swing')
    ap.add_argument('--middle',type=float,default=.6)
    ap.add_argument('--repeat',type=float,default=.6)
    ap.add_argument('--attack',type=float,default=.61)
    ap.add_argument('--net-tempo',type=float,default=0.,help='Short exchanges in the forecourt')
    ap.add_argument('--net-margin',type=float,default=0.,help='Minimum planned net clearance (metres)')
    ap.add_argument('--close-weight',type=float,default=1.,help='Cooperative short net return weight')
    ap.add_argument('--press',type=float,default=1.,help='Cooperative front lunge weight')
    ap.add_argument('--perturb',type=float,nargs=6,default=[0.]*6)
    ap.add_argument('--scatter',type=float,nargs=3,default=[0.,0.,0.])
    ap.add_argument('--flight',type=float,default=1.24)
    ap.add_argument('--tempo',type=float,default=0.)
    ap.add_argument('--seed',type=int,default=47)
    ap.add_argument('--lead',type=int,default=13)
    ap.add_argument('--reach',type=float,default=.28)
    ap.add_argument('--overlap',type=int,default=0,help='Recovery and approach blend limit in 10 ms ticks')
    ap.add_argument('--projection-limit',type=float,default=0.,help='Limit extrapolated hip mismatch in metres')
    ap.add_argument('--fraction',type=float,default=.51)
    ap.add_argument('--margin',type=float,default=0.,help='Radian clearance inside arm limits')
    ap.add_argument('--loops',type=int,default=9)
    ap.add_argument('--trim',type=int,default=7)
    ap.add_argument('--fast-aim',action='store_true',help='Reuse accurate local swing derivatives')
    ap.add_argument('--swing-clock',type=int,choices=range(1,6),default=1,
                    help='Time-step multiplier on derivative probes only')
    ap.add_argument('--check-follow',type=int,choices=range(9),default=0,
                    help='Recheck the next N servo ticks and refine risky arm movements')
    ap.add_argument('--selective-brake',type=float,default=0.,
                   help='Refine only swings predicted to overshoot arm limits, seconds')
    ap.add_argument('--swing-braking',type=float,default=0.,
                    help='Soft braking distance estimate from simulated arm speed, in seconds')
    ap.add_argument('--swing-budget',type=float,default=0.,
                    help='Bounded least-squares arm correction, 0 keeps the baseline solver')
    ap.add_argument('--threads',type=int,default=10)
    ap.add_argument('--proposal',type=Path,help='Learned initial arm correction to check against native physics')
    ap.add_argument('--short-search',action='store_true',help='Stage balance step lengths on full physics rollouts')
    ap.add_argument('--adaptive-commit',type=int,default=0,
                    help='Extend stable MPC prefixes up to this many control ticks')
    ap.add_argument('--linear-stride',type=int,choices=range(1,5),default=1,
                    help='Spacing of feedback derivatives on continuous balance rollouts')
    ap.add_argument('--rescue',type=float,default=0.,help='Alternative balance solve threshold in metre equivalents')
    ap.add_argument('--recover',type=float,default=0.)
    ap.add_argument('--limb-clearance',type=float,default=0.,
                    help='Replan low non-foot approaches with this ground margin in metres')
    ap.add_argument('--settle',action='store_true',help='Check stance stability before replacing feedback')
    ap.add_argument('--restep',type=int,choices=range(9),default=0,
                    help='Reshape an unstable approach from measured stance, loops per window')
    ap.add_argument('--rescue-step',type=float,default=0.,
                    help='Limit replanning to unstable strides above this predicted miss in m, with extra leg clearance')
    ap.add_argument('--feedback-preview',type=float,default=0.,
                    help='Defer expensive balance replanning on contracting closed-loop forecasts, m')
    ap.add_argument('--capture-weight',type=float,default=0.,
                    help='Stabilize the final stance using the predicted centre of mass over the feet')
    ap.add_argument('--preview',type=int,default=38)
    ap.add_argument('--commit',type=int,default=8)
    ap.add_argument('--balance-loops',type=int,default=2)
    ap.add_argument('--landing',type=float,default=0.,help='Seconds of CoM velocity projection after jump contact')
    ap.add_argument('--landing-trigger',type=float,default=.018,help='Minimum support offset in metres')
    ap.add_argument('--recover-strikes',action='store_true',
                    help='Also check measured support drift following non-jump strikes')
    ap.add_argument('--landing-mpc',nargs=3,type=int,metavar=('PREVIEW','COMMIT','LOOPS'))
    ap.add_argument('--approach',type=int,default=0,help='Extra takeoff control iterations')
    ap.add_argument('--footwork',type=float,default=0.,
                    help='Fraction of a predicted lateral/depth miss assigned to the run-up')
    ap.add_argument('--retries',type=int,choices=range(4),default=1)
    return ap


if __name__=='__main__':
    from .motor_ppo import SaveOnStop
    with SaveOnStop() as stop:
        run(parser().parse_args(),stop)
        if stop.requested:
            raise SystemExit(128+stop.reason)
