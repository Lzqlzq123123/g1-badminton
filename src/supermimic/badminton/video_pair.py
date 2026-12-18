"""Trajectory-guided robot demonstration with live point-shuttle physics.

The guide observes a future stroke schedule and desired receiving zones from a
training rally. Only the articulated racket can change an in-flight velocity.
Ball motion is integrated from the previous physical state with gravity and
quadratic drag. This mode is kinematic; it is not a learned motor rollout.
"""
import argparse
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import CubicSpline, CubicHermiteSpline
from scipy.optimize import brentq

from .video_flight import DRAG, G, flight, face_velocity, shoot, impact

OFFSET = .017
CORK = .013
HALF_WIDTH = 2.59
HALF_LENGTH = 6.70
RADIUS = np.array([.135,.101])


class Air:
    """One initial-value problem. No next stroke, target, or destination input."""
    def __init__(self,start,p,v,duration=3.,drag=DRAG):
        def rhs(_,state):
            vel = state[3:]
            return np.concatenate([vel,G-drag*np.linalg.norm(vel)*vel])
        self.start = start
        self.end = start+duration
        ode = solve_ivp(rhs,(start,self.end),np.r_[p,v],method='DOP853',rtol=2.e-12,
                        atol=2.e-13,max_step=.025,dense_output=True)
        if not ode.success:
            raise ValueError(ode.message)
        self.path = ode.sol

    def state(self,t):
        if np.any(np.asarray(t)<self.start-1.e-10) or np.any(np.asarray(t)>self.end+1.e-10):
            raise ValueError('Outside the free-flight interval')
        return self.path(t).T

    def net(self):
        if self.path(self.start)[0]*self.path(self.end)[0]>=0.:
            return None
        return brentq(lambda t:self.path(t)[0],self.start,self.end,xtol=1.e-13)

    def fault(self):
        t = self.net()
        ground = (brentq(lambda u:self.path(u)[2]-CORK,self.start,self.end)
                  if self.path(self.end)[2]<CORK else self.end)
        if t is not None and t<=ground:
            _,y,z = self.path(t)[:3]
            height = 1.524+.026*(y/3.05)**2
            if abs(y)>3.05 or z-CORK<=height:
                return t,'net'
        if ground<self.end:
            return ground,'ground'
        return self.end,'timeout'


@dataclass
class Racket:
    center: np.ndarray
    basis: np.ndarray
    velocity: np.ndarray
    omega: np.ndarray

    def local(self,p):
        return (p-self.center)@self.basis

    def surface(self,p):
        return self.velocity+np.cross(self.omega,p-self.center)


def find_hit(air,paddle,begin,end,period=.001,select=None):
    """Find the first inward face crossing, refined at substep resolution."""
    if end<=begin:
        return None
    ticks = np.linspace(begin,end,int(np.ceil((end-begin)/period))+1)
    ball = air.state(ticks)
    chosen = np.arange(len(ticks)) if select is None else np.flatnonzero(select(ticks,ball))
    old = -10
    distance = 0.
    for k in chosen:
        t = ticks[k]
        piece = paddle(t)
        z = piece.local(ball[k,:3])[2]
        if old==k-1:
            sign = 1. if distance>=0 else -1.
            depth = sign*OFFSET
            if sign*distance>=OFFSET-1.e-10 and sign*z<=OFFSET+1.e-10:
                def gap(tau):
                    return paddle(tau).local(air.state(tau)[:3])[2]-depth
                root = (ticks[old] if abs(distance-depth)<1.e-10 else t if abs(z-depth)<1.e-10
                        else brentq(gap,ticks[old],t,xtol=1.e-14))
                state = air.state(root)
                piece = paddle(root)
                local = piece.local(state[:3])
                normalized = np.linalg.norm(local[:2]/RADIUS)
                n = piece.basis[:,2]*sign
                face = piece.surface(state[:3])
                approach = n@(face-state[3:])
                if normalized<=1. and approach>1.e-5:
                    outgoing = impact(state[3:],n,face)
                    return dict(time=float(root),point=state[:3],incoming=state[3:],outgoing=outgoing,
                                normal=n,face=face,approach=float(approach),offset=float(normalized))
        distance = z
        old = k
    return None


def opening(state):
    """A held serve has XYZ only. A cropped incoming flight also has velocity."""
    state=np.asarray(state,float)
    if not np.isfinite(state).all() or state.shape not in ((3,),(6,)):
        raise ValueError('Expected finite starting XYZ or XYZ and velocity')
    if state.shape==(3,):
        return Held(state)
    return Air(0.,state[:3],state[3:])


class Held:
    """Stationary feed before the first stroke only."""
    def __init__(self,p):
        self.value = np.r_[p,0.,0.,0.]

    def state(self,t):
        return np.broadcast_to(self.value,(*np.shape(t),6))


@dataclass
class Stroke:
    time: float
    width: np.ndarray
    q: np.ndarray
    v: np.ndarray
    tau: np.ndarray
    idx: np.ndarray
    event: int
    additive: bool = False

    def apply(self,t,y,dy):
        off = np.asarray(t)-self.time
        width = np.where(off<0.,self.width[0],self.width[1])
        u = np.clip(np.abs(off)/width,0.,1.)[...,None]
        weight = 1.-u**3*(10.-15.*u+6.*u**2)
        derivative = (-30.*u**2*(1.-u)**2)*(np.sign(off)/width)[...,None]
        if self.additive:
            difference = self.q+self.v*off[...,None]
            y[...,self.idx] += weight*difference
            dy[...,self.idx] += derivative*difference+weight*self.v
            return
        travel = np.tanh(off[...,None]/self.tau)
        pose = self.q+self.v*self.tau*travel
        rate = self.v*(1.-travel**2)
        diff = pose-y[...,self.idx]
        dy[...,self.idx] += derivative*diff+weight*(rate-dy[...,self.idx])
        y[...,self.idx] += weight*diff


class Player:
    """Reference-controlled G1. All velocity estimates are site Jacobians."""
    def __init__(self,ref,times,side,grip,fps):
        self.polished = isinstance(ref,CubicHermiteSpline)
        self.clip = ref if self.polished else CubicSpline(np.arange(len(ref))/fps,ref)
        self.times = times
        self.side = side
        self.grip = grip
        self.strokes = []

    def state(self,t):
        clamped = np.clip(t,0.,self.clip.x[-1])
        q,v = self.clip(clamped),self.clip(clamped,1)
        for stroke in self.strokes:
            if np.ndim(t)==0 and not -stroke.width[0] < t-stroke.time < stroke.width[1]:
                continue
            stroke.apply(t,q,v)
        return q,v

    def withhold(self,idx,now):
        """Blend the playing arm to its resting pose without disabling collisions."""
        t = self.times[idx]
        width = np.array([min(.33,t-now),.34])
        i = self.grip.index[-7:]
        frozen = self.state(t-width[0])[0][i]
        self.strokes.append(Stroke(t,width,frozen,np.zeros(7),np.ones(7),i,idx))

    def paddle(self,t):
        import mujoco
        from .video_grip import angular_rates
        g = self.grip
        q,v = self.state(t)
        g.at(q,1.)
        J,A = np.empty((2,3,35))
        mujoco.mj_jacSite(g.m,g.d,J,A,g.site)
        v[3:6] = angular_rates(q)@v[3:6]
        return Racket(g.d.site_xpos[g.site].copy(),g.d.site_xmat[g.site].reshape(3,3).copy(),
                      J@v,A@v)

    def near(self,t,ball):
        # Reject only points outside a conservative upper bound on the G1's reach.
        return np.sum((self.clip(t)[:,:2]-ball[:,:2])**2,axis=1)<1.74**2

    def respond(self,idx,guide,arrival,now):
        """Correct the dominant grip to the *predicted* post-flight arrival."""
        t = self.times[idx]
        if t<=now:
            raise ValueError("Late response")
        p = arrival[:3]
        if idx+1<len(self.times):
            target = guide['point'][idx+1]
            dt = self.times[idx+1]-t
        elif 'landing' in guide:
            target=guide['landing'][:3]
            dt=float(guide['landing'][3])-t
        else:
            target = np.array([0.,p[1]-.04*np.sign(p[1]),1.28])
            dt = .40
        desired = shoot(target-p,dt,steps=64)
        normal, face = face_velocity(arrival[3:],desired)
        sign = guide['sign'][idx]
        g = self.grip
        original = self.clip(t) if self.polished else guide['q'][idx]
        x = g.aim(original,p,normal,sign)
        i = g.index
        width = np.array([min(.41,t-now),min(.37,(self.times[idx+1]-t) if idx+1<len(self.times) else .4)])
        if self.polished:
            v = self.clip(t,1)
            proj = normal@g.jacobian(x,sign)[2]
            d = proj[i]*g.preferred**2
            change = (normal@face-proj@v)*d/(proj[i]@d)
            if np.any(np.abs(v[i]+change)>g.limit*1.01):
                raise ValueError("Corrective stroke exceeds angular speed")
            self.strokes.append(Stroke(t,width,x[i]-original[i],change,np.ones(len(i)),i,idx,True))
            return
        v = g.swing(x,self.clip(t,1),normal,normal@face,lead=.026)
        room = np.minimum(x[i]-g.lower,g.upper-x[i])-.001
        tau = np.minimum(.063,room/np.maximum(.01,np.abs(v[i])))
        # A correction may start only after the opponent's previous impact.
        self.strokes.append(Stroke(t,width,x[i],v[i],tau,i,idx))


def play(players,guide,period=.001,discard=-1,twist=-1,radians=.05):
    """End a point on the first missed contact, fault, net or ground crossing."""
    air = opening(guide.get('opening',guide['point'][0]))
    if isinstance(air,Air) and air.fault()[0]<guide['t'][0]:
        raise ValueError('Opening flight cannot reach the receiver')
    now = 0.
    hits = []
    arcs = []
    nets = []
    failure = ''
    for j,t in enumerate(guide['t']):
        if j and cutoff<=t-.12:
            break
        side = int(guide['sides'][j])
        player = players[side]
        try:
            if j==discard:
                player.withhold(j,now)
            else:
                player.respond(j,guide,air.state(t),now)
                if j==twist:
                    width = np.array([min(.19,t-now),.19])
                    player.strokes.append(Stroke(t,width,np.array([radians]),np.zeros(1),
                                                 np.ones(1),player.grip.index[-1:],j,True))
        except ValueError as exc:
            failure = str(exc)
            print('response_failed',j,failure,flush=True)
            if j==0:
                return hits,arcs,nets,0.,'no_serve',failure
            break
        end = min(t+.14,cutoff) if j else t+.06
        # Search actual elapsed time, including before and after the intended hit.
        candidates = []
        for k,agent in enumerate(players):
            hit = find_hit(air,agent.paddle,now if not j else now+1.e-6,end,period,agent.near)
            if hit:
                candidates.append(dict(hit,side=k))
        if not candidates:
            failure = 'miss'
            if j==0:
                return hits,arcs,nets,0.,'no_serve',failure
            break
        hit = min(candidates,key=lambda a:a['time'])
        if hit['side']!=side or (j and (cross is None or hit['time']<=cross)):
            return hits,arcs,nets,hit['time'],'double_hit',failure
        if j:
            nets.append(dict(time=cross,point=air.state(cross)[:3]))
        hits.append(hit)
        now = hit['time']
        print('hit',j,side,round(now,5),'off',round(hit['offset'],6),
              'speed',round(float(np.linalg.norm(hit['outgoing'])),3),flush=True)
        air = Air(now,hit['point'],hit['outgoing'])
        cross = air.net()
        cutoff,reason = air.fault()
        arcs.append(air)
        if reason=='net':
            break
    if arcs and cross is not None and cross<cutoff-1.e-6:
        nets.append(dict(time=cross,point=air.state(cross)[:3]))
    return hits,arcs,nets,cutoff,reason,failure


def build_pair(guide,meta,folder,name,refined=None):
    from .video_grip import Grip
    players = []
    for i,side in enumerate(('near','far')):
        left = meta[side]=='lin_dan'
        q = np.load(folder/f'{name}_{side}.npz')['x']
        if 'stride_x' in guide and not refined:
            from .video_stance import stance_path
            q = q.astype(float)
            q[:,0] += stance_path(np.arange(len(q))/meta['fps'],guide['t'],guide['sides'],guide['stride_x'],i)
        if refined:
            item = np.load(refined/(side+'.npz'))
            q = CubicHermiteSpline(item['t'],item['x'],item['v'])
        players.append(Player(q,guide['t'],i,Grip(left),meta['fps']))
    return players


def capture(players,guide,events,result,out,rate):
    hits,arcs,nets,end,reason,failure = result
    t = np.arange(0.,end,1./rate)
    t = np.unique(np.r_[t,[a.start for a in arcs],[n['time'] for n in nets],end])
    idx = np.searchsorted([a.start for a in arcs],t,side='right')-1
    ball = np.zeros((len(t),6))
    ball[idx<0] = opening(guide.get('opening',guide['point'][0])).state(t[idx<0])
    for j,a in enumerate(arcs):
        if np.any(idx==j):
            ball[idx==j] = a.state(t[idx==j])
    q,v = [np.stack(s,axis=1) for s in zip(*[player.state(t) for player in players])]
    np.savez_compressed(out/'pair.npz',t=t,x=q,dx=v,ball=ball,arc=idx)
    info = dict(mode='guided_kinematic',handedness=['left' if a.grip.left else 'right' for a in players],
                source_strokes=len(events),contacts=len(hits),net_crossings=len(nets),
                duration=float(end),fault=reason,failure=failure,
                assisted=True,drag=float(DRAG),restitution=.72,peak_speed=float(np.linalg.norm(ball[:,3:],axis=1).max()),
                hits=[dict(h,category=events[j]['label'] if j<len(events) else 'unlabelled attempt')
                      for j,h in enumerate(hits)],nets=nets)
    if 'opening' in guide:
        info['opening']=guide['opening']
    if 'landing' in guide:
        info['landing']=guide['landing']
    if bool(guide.get('same_side',False)):
        info['same_side']=True
    (out/'metrics.json').write_text(json.dumps(info,indent=2,allow_nan=False,
                                                default=lambda x:x.tolist()))
    print({k:v for k,v in info.items() if k not in ('nets','hits')},flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('source','strike','body','out'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--index',type=int,default=71)
    p.add_argument('--period',type=float,default=.001)
    p.add_argument('--refined',type=Path)
    p.add_argument('--record-rate',type=int,default=200)
    p.add_argument('--discard',type=int,default=-1)
    p.add_argument('--twist',type=int,default=-1)
    p.add_argument('--radians',type=float,default=.05)
    args=p.parse_args()
    name = f'point_{args.index:03d}'
    meta=json.loads((args.source/(name+'.json')).read_text())
    assert meta['split']=='train'
    guide=dict(np.load(args.strike/(name+'.npz')))
    from .g1_corpus import visible_events
    events=visible_events(meta,'opening' in guide)
    guide['sides']=np.array([int(label['location']=='Upper Half') for label in events])
    if 'landing' not in guide:
        guide['sides']=np.r_[guide['sides'],1-guide['sides'][-1]]
    if len(guide['sides'])!=len(guide['t']):
        raise ValueError('Labels do not match the visible impacts')
    players=build_pair(guide,meta,args.body,name,args.refined)
    result=play(players,guide,args.period,args.discard,args.twist,args.radians)
    args.out.mkdir(parents=True,exist_ok=False)
    capture(players,guide,events,result,args.out,args.record_rate)


if __name__=='__main__':
    main()
