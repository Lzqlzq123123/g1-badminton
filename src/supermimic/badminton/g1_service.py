"""Live service and game scoring for the native singles court.

Start at release. The free hand and the feathers are not simulated. The cork
starts at rest and falls with the same drag and gravity as all later flights.
Nothing in this module sets a post-impact state or changes the contact solver.
"""
from pathlib import Path
import json
import numpy as np

from .video_pair import Air


def formation(score):
    """Right service courts at even scores. World +Y is right for the far G1."""
    if not isinstance(score,(int,np.integer)) or not 0<=score<30:
        raise ValueError('Expected the serving side score before service')
    return np.array([[s*2.215,.30] if j!=score%2 else [s*3.65,-.48]
                     for j,s in enumerate((-1.,1.))])


def advance(scores,winner):
    if (winner not in (0,1) or len(scores)!=2 or min(scores)<0 or max(scores)>29
            or any(int(n)!=n for n in scores)):
        raise ValueError('Expected a decided rally in a live 21-point game')
    a,b = scores
    updated = (a+int(winner==0),b+int(winner==1))
    return updated,(max(updated)==30 or (max(updated)>=21 and abs(updated[1]-updated[0])>=2))


def release(point,fall):
    """Choose drop height using translation invariance of vertical drag."""
    point=np.asarray(point,dtype=float)
    if (point.shape!=(3,) or not np.isfinite(point).all() or
            not .10<=fall<=.24 or not .4<=point[2]<1.15):
        raise ValueError('Invalid service release')
    dy=Air(0.,point,np.zeros(3)).state(fall)[:3]-point
    return np.r_[point-dy,np.zeros(3)]


def validate_serve(hits,server,score):
    """Conservative training checks, not a certification of all service rules.

    Leave 90 mm above the centre of the cork. Reject a projected miss even
    if the receiver could intercept it. This stricter training constraint
    makes the outcome independent of whether a bad serve is intercepted.
    """
    if not hits:
        return dict(valid=False,fault='missed_release')
    e=hits[0]
    p=np.asarray(e['point'])
    v=np.asarray(e['outgoing'])
    target=formation(score)[1-server]
    if e['side']!=server or p[0]*target[0]>=0.:
        return dict(valid=False,fault='wrong_server')
    if p[2]+.090>=1.15:
        return dict(valid=False,fault='height')
    if v[2]<=0. or v[0]*target[0]<=0.:
        return dict(valid=False,fault='direction')
    arc=Air(e['time'],p,v)
    stop,cause=arc.fault()
    if cause!='ground' or arc.net() is None:
        return dict(valid=False,fault='net')
    landing=arc.state(stop)[:3]
    inside=(1.98<=abs(landing[0])<=6.70 and landing[0]*target[0]>0.
            and abs(landing[1])<=2.59 and landing[1]*target[1]>=0.)
    return dict(valid=bool(inside),fault=None if inside else 'diagonal',landing=landing.tolist())


def localize(p,station):
    """Move the entire reference library on the uniform floor before reset.

    The positive-Y front home is offset 65 and 40 mm from the training
    origin, to keep each shoe outside the short and centre service lines.
    No state of a live robot may be modified by this coordinate transform.
    """
    if p.step or hasattr(p,'station_offset'):
        raise ValueError('Only localize a fresh athlete')
    delta=np.asarray(station)-p.starts
    shift=delta[np.linalg.norm(delta,axis=1).argmin()]
    if np.linalg.norm(shift)>.081:
        raise ValueError('No matching service stance')
    p.station_offset=shift
    p.starts+=shift
    p.finishes+=shift
    p.points[:,:2]+=shift
    for plan in p.book:
        plan['q'][:,:2]+=shift
        hit=plan['hits']
        hit[hit[:,0]!=0.,1:3]+=shift
    p.stance=np.array(station,dtype=float)
    p.nom[:,:2]=p.stance
    p.home[:2]=p.stance


def check_support(result):
    """Strict training variant. Allow 3 mm drift for compliant sole deformation."""
    if not result['valid']:
        return result
    feet=result.get('feet',[])
    if len(feet)!=2:
        raise ValueError('Missing stance evidence')
    for f in feet:
        if not supported(f):
            return dict(result,valid=False,fault='stance')
    return result


def stable_swing(base,corrected,valid):
    """Reduce a service correction only if the planned swing would lose stance."""
    for weight in (1.,.86,.72,.55,.39,.22,0.):
        proposed=corrected if weight==1. else base+weight*(corrected-base)
        if valid(proposed):
            return proposed,weight
    # With no feasible swing, play the original attempt and score its fault.
    return corrected,None


def preview(player,air,command,side,score,station):
    """Try servo candidates on a separate MuJoCo plant before the first control."""
    import copy
    import mujoco
    if player.step!=0 or player.previous is not None or not player.ddp:
        raise ValueError('Preview must precede the release')
    p=copy.copy(player)
    p.d=copy.copy(player.d)
    p.collision=mujoco.MjData(p.m)
    p.delta=player.delta.copy()
    # The swept crossing can lie between the nominal impact tick and the
    # next physics sample. Keep the same follow-through as the live player.
    if not 0<len(command)<len(p.index) or command.shape!=player.u[:len(command)].shape:
        raise ValueError('Expected a service motor prefix')
    p.u=player.u.copy()
    p.u[:len(command)]=command
    clock=[]
    frames=[]
    end=min(len(command)+1,len(p.index)-1)
    for k in range(int(p.index[end])+1):
        t=k*p.dt
        p.control(k)
        hit=p.intercept(t,air,air.state(t))
        if k%8==0 or hit:
            frames.append(p.d.qpos.copy())
            clock.append(t)
        if hit:
            serve=validate_serve([dict(hit,side=side)],side,score)
            if not serve['valid']:
                return False
            trace=dict(t=np.array(clock),q=np.array(frames)[:,None,:])
            foot=service_feet(p,trace,hit['time'],0,station)
            return supported(foot)
        mujoco.mj_step(p.m,p.d)
    return False


def supported(f):
    return (f['frames']>0 and not f['without_both_feet'] and f['min_margin_m']>0.
            and 0.<=f['max_foot_shift_m']<=.003)


class Service:
    """Preparatory motion ends at release. Play starts from that motor state."""

    def __init__(self,players,args):
        self.server=server=1-args.first
        self.steady=bool(getattr(args,'steady_service',False))
        self.score=args.service_score
        self.stations=formation(self.score)
        for athlete,home in zip(players,self.stations,strict=True):
            localize(athlete,home)
        p=players[server]
        name='front' if p.stance[1]>0. else 'deep'
        folder=Path(f'{args.service}{name}_{p.hand}')
        move=getattr(args,'serve_exit',None) if name=='front' else None
        if move:
            if not args.recover:
                raise ValueError('Moving after service requires balance feedback')
            base=folder
            folder=Path(f'{move}_{p.hand}')
        desc=json.loads((folder/'metrics.json').read_text())
        cfg=desc['service']
        if (desc['hand']!=p.hand or desc['side']!=p.side or
                not np.allclose(desc['home'],p.stance,rtol=0.,atol=1.e-7)
                or not 0.<=args.service_jitter<=.025 or not 0.<=args.service_spread<=.16):
            raise ValueError('Incompatible serve or release variation')
        with np.load(folder/'control.npz') as f:
            data=dict(f)
        self.end=round(cfg['fall_seconds']*100.)
        begin=desc['lead']-self.end
        if (begin<0 or not np.all(data['steps']==20) or
                not np.array_equal(np.flatnonzero(data['hits'][:,0]),[desc['lead']])):
            raise ValueError('Invalid serve motor plan')
        n=len(data['ctrl'])-begin
        for key in ('q','v','hits','ctrl','recoil','K'):
            # Copy only a reference into a fresh plant before reset. There
            # are no resets, external forces or state substitutions in play.
            p.plan[key][:n]=data[key][begin:begin+n]
        p.free=n
        if move:
            from .g1_exit import check,reserve
            params=desc['exit']
            if Path(params['source']).resolve()!=base.resolve():
                raise ValueError('Mismatched original serve')
            original=json.loads((base/'metrics.json').read_text())
            if original['service']!=cfg or original['lead']!=desc['lead']:
                raise ValueError('Service target or contact clock has changed')
            with np.load(base/'control.npz') as prior:
                check(prior,data,params['cut'],np.asarray(desc['finish_home']))
            reserve(p,data,args,desc['finish_home'])
            replies=getattr(args,'serve_replies',None)
            if replies:
                from .g1_handoff import load
                p.replies=[r for path in replies if (r:=load(path,p,folder,begin,data)) is not None]
        self.target=np.array(cfg['target'])
        self.duration=cfg['interval']
        self.y0=release(desc['point'],self.end*.01)
        rng=np.random.default_rng(args.seed)
        self.y0[:3]+=rng.uniform(-1.,1.,3)*args.service_jitter
        self.target[:2]+=rng.uniform(-1.,1.,2)*args.service_spread
        self.duration+=rng.uniform(-.32,.32)*args.service_spread
        self.details=dict(server=server,score=self.score,folder=str(folder),
                          stations=self.stations.tolist(),release=self.y0.tolist(),
                          intended=self.target.tolist(),interval=self.duration)
        if move:
            self.details.update(recovery_home=p.stance.tolist(),recovery_until_s=n*.01)

    def strike(self,exchange,air):
        from .g1_aim import Aim
        from .video_flight import shoot
        y=air.state(self.end*.01)
        out=shoot(self.target-y[:3],self.duration,steps=56)
        delta=out-y[3:]
        aim=Aim(y[:3],y[3:],out,delta/np.linalg.norm(delta))
        a=exchange.args
        arm=exchange.arms[self.server]
        if self.steady:
            motor=arm.player.u[:self.end]
            original=motor.copy()
        result=arm.select(0,self.end,aim,a.loops,a.trim,a.retries)
        if self.steady:
            def assess(candidate):
                return preview(arm.player,air,candidate,self.server,self.score,
                               self.stations[self.server])
            choice,weight=stable_swing(original,motor.copy(),assess)
            motor[:]=choice
            result['supported_fraction']=weight
        self.details.update(aim=result)
        exchange.blocked[self.server]=self.end*20
        exchange.side=self.server
        print('service attempt',self.server,self.score,result['cost'][-1],flush=True)

    def record(self,info,trace,players):
        result=validate_serve(info['hits'],self.server,self.score)
        if info['hits']:
            info['hits'][0]['category']='serve'
            stamp=info['hits'][0]['time']
            result['feet']=[service_feet(p,trace,stamp,i,self.stations[i])
                            for i,p in enumerate(players)]
        if self.steady:
            result=check_support(result)
        if info['fault'] not in ('fall','interrupted','end') and not result['valid']:
            info['point']['winner']=1-self.server
            info['point']['fault']='service_'+result['fault']
        info['service']=dict(self.details,**result)


def line_margin(pos,radii,station):
    """Use the starting service court, even when recovery changed the stance."""
    xy=pos*np.sign(station)
    inside=np.minimum(xy-[2.02,.02],[6.66,2.55]-xy)-radii
    return float(inside.min())


def service_feet(player,trace,time,side,station):
    """Geometric diagnostics from the actual run, at the saved frame rate."""
    import mujoco
    m=player.m
    d=mujoco.MjData(m)
    ids=[[g for g in range(m.ngeom) if f'/{leg}_foot' in m.geom(g).name
          and m.geom_contype[g]] for leg in ('left','right')]
    if not all(ids):
        raise ValueError('Expected foot collision capsules')
    pieces=sum(ids,[])
    starts=None
    drift=0.
    margin=np.inf
    off=0
    times=trace['t']
    mask=times<=time+1.e-10
    for q in trace['q'][mask,side]:
        d.qpos[:]=q
        mujoco.mj_fwdPosition(m,d)
        pos=d.geom_xpos[pieces,:2]
        # Use the capsule envelope, not just contact point centres.
        radii=m.geom_size[pieces,0:1]+np.abs(d.geom_xmat[pieces][:,[2,5]])*m.geom_size[pieces,1:2]
        if starts is None:
            starts=pos.copy()
        drift=max(drift,float(np.linalg.norm(pos-starts,axis=1).max()))
        margin=min(margin,line_margin(pos,radii,station))
        contacts={int(k) for geom in d.contact.geom if m.geom('floor').id in geom for k in geom}
        if any(contacts.isdisjoint(group) for group in ids):
            off+=1
    return dict(frames=int(mask.sum()),without_both_feet=off,
                min_margin_m=margin,max_foot_shift_m=drift)
