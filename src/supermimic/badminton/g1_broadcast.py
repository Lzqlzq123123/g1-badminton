"""Framing and labels for a paired G1 simulation, without edits to its state."""
from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter1d, maximum_filter1d


class TrackingLens:
    """Widen the calibrated lens on clears, keeping the near baseline fixed.

    Use only the intrinsics to reframe. The eye, depth and perspective stay
    unchanged. The future envelope is available exclusively to the renderer.
    """
    def __init__(self,calibration,t,ball):
        self.eye,m=calibration
        t=np.asarray(t)
        m=np.asarray(m,float)
        if (t.ndim!=1 or len(t)<2 or np.any(np.diff(t)<=0.) or
                m.shape!=(4,4) or ball.shape!=(len(t),3)):
            raise ValueError('Expected monotone shuttle times and a 4x4 projection')
        clip=ball@m[:,:3].T+m[:,3]
        if not np.isfinite(clip).all() or np.min(clip[:,3])<.05:
            raise ValueError('Shuttle is outside the forward viewing frustum')
        xy=clip[:,:2]/clip[:,3:4]
        self.anchor=-.78
        y=xy[:,1]-self.anchor
        need=np.maximum.reduce([np.ones(len(t)),abs(xy[:,0])/.92,
                                y/(.88-self.anchor),-y/(.95+self.anchor)])
        # Bin *all* samples before smoothing to retain fast sub-frame peaks.
        self.rate=200.
        ticks=np.rint((t-t[0])*self.rate).astype(int)
        bins=np.ones(ticks[-1]+1)
        np.maximum.at(bins,ticks,need)
        envelope=maximum_filter1d(bins,131,mode='nearest')
        smoothed=1.+gaussian_filter1d(envelope-1.,.21*self.rate,mode='nearest')
        self.t=t[0]+np.arange(len(bins))/self.rate
        self.zoom=np.maximum(smoothed,maximum_filter1d(bins,5))
        self.m=m.copy()

    def camera(self,t):
        zoom=float(np.interp(t,self.t,self.zoom))
        m=self.m.copy()
        if zoom>1.:
            m[:2]/=zoom
            m[1]+=self.m[3]*self.anchor*(1.-1./zoom)
        return self.eye,m


def annotated(info,audit):
    """Return a new set of labels, derived from measured motion and impacts."""
    from .g1_guided_eval import classify_hit
    if (not audit['same_grid'] or audit['max_ball_error'] or audit['max_motor_q_error']
            or audit.get('recovery_error') or info['mode'] not in ('actuated_guided','closed_loop_rally')
            or len(info['hits'])!=info['contacts']
            or any(info[k]!=audit[k] for k in ('contacts','fault','net_crossings','duration'))):
        raise ValueError('Verify the full motor and ball history before labelling')
    result=[]
    for i,(h,r) in enumerate(zip(info['hits'],audit['strokes'],strict=True),1):
        if (r['index']!=i or h['side']!=r['side'] or abs(h['time']-r['time'])>1.e-7
                or not np.allclose(h['point'],r['position'],atol=1.e-6,rtol=0.)
                or abs(np.linalg.norm(h['outgoing'])-r['outgoing_mps'])>1.e-6):
            raise ValueError('Audit belongs to another impact')
        label=classify_hit(h,r['jump'],r['push']['bilateral'])
        category=label['actual']
        # A hard downward contact close to the short service line can use
        # both feet without being a backcourt jump smash. Keep the actual
        # support and flight data separate from this location-based label.
        j=r['jump']
        low_peak=j.get('peak_low_foot_m',min(j['left_m'],j['right_m']))
        if (abs(h['point'][0])<=2.25 and low_peak<.16 and
                category in ('Jump Smash','Smash(Full-length)')):
            category='Net Kill'
        elif label['two_foot_smash']:
            category='Bilateral Smash'
        elif label['air_smash']:
            category='Jump Smash'
        elif category=='Jump Smash':
            category='Smash(Full-length)'
        elif category=='Lift Return of Smash':
            category='Lift'
        if i==1 and ('service' in info or
                    ('opening' not in info and np.linalg.norm(h['incoming'])<1.e-6)):
            category='Serve'
        result.append(dict(h,category=category))
    return dict(info,hits=result)


class Motion:
    """Read only independently re-simulated velocities and sole heights."""
    def __init__(self,data):
        self.motion=[]
        for side in (0,1):
            t,v,h=(data[f'{key}_{side}']for key in ('t','v','sole'))
            if (v.ndim!=2 or h.shape!=(len(t),2) or len(v)!=len(t) or len(t)<2
                    or not np.all(np.diff(t)>0.) or not np.isfinite(v).all()
                    or not np.isfinite(h).all()):
                raise ValueError('Missing body or foot data')
            self.motion.append((t,np.linalg.norm(v[:,:2],axis=1),np.min(h,axis=1)))

    def at(self,time,side):
        t,v,h=self.motion[side]
        return float(np.interp(time,t,v)),max(0.,float(np.interp(time,t,h)))


def view_points(engine,trace,hands):
    """Protected subjects in court coordinates, only for movie framing."""
    import mujoco
    m,d=engine.m,engine.d
    near=len(trace['t'])
    # Body frames, sole, helmet, and the perimeter of each racket.
    pts=np.empty((near,2,37,3))
    for j,hand in enumerate(hands):
        wrist=23 if hand=='left' else 30
        for i,q in enumerate(trace['q'][:,j]):
            d.qpos[:]=q
            mujoco.mj_kinematics(m,d)
            group=pts[i,j]
            group[:30]=d.xpos[1:31]
            group[30]=d.xpos[16]+d.xmat[16].reshape(3,3)@[0.,0.,.43]
            group[31:33]=d.xpos[[7,13]]-[0.,0.,.07]
            group[33:]=d.xpos[wrist]+np.array([[.075,-.11,.53],[.075,.11,.53],
                           [.075,0.,.68],[.075,0.,-.12]])@d.xmat[wrist].reshape(3,3).T
    return np.concatenate((trace['ball'][:,None,:3],pts.reshape(near,-1,3)),axis=1)


class PairLens:
    """Keep a close calibrated eye and change the framing using a digital crop."""
    def __init__(self,calibration,t,subjects):
        t=np.asarray(t)
        self.eye,self.m=calibration
        m=self.m
        if (t.ndim!=1 or len(t)<2 or np.any(np.diff(t)<=0) or
                subjects.ndim!=3 or subjects.shape[0]!=len(t) or
                subjects.shape[1]<1 or subjects.shape[2]!=3 or m.shape!=(4,4)):
            raise ValueError('Expected synchronized 3D subjects')
        v=subjects@m[:,:3].T+m[:,3]
        if not np.isfinite(v).all() or v[...,3].min()<=.10:
            raise ValueError('Subjects behind the lens')
        x=v[...,:2]/v[...,3:4]
        # A common framing envelope preserves size ratios and perspective.
        # Follow body motion gently, while covering the extremes of the ball.
        rate=160
        k=np.rint((t-t[0])*rate).astype(int)
        self.t=t[0]+np.arange(k[-1]+1)/rate
        mid=(x.min(1)+x.max(1))*.5
        aim=np.column_stack([np.interp(self.t,t,a) for a in mid.T])
        self.centre=gaussian_filter1d(aim,.42*rate,axis=0,mode='nearest')
        reach=np.max(np.abs(x-self.centre[k,None,:])/[.688,.80],axis=(1,2))
        need=np.full(len(self.t),.93)
        np.maximum.at(need,k,reach)
        wide=maximum_filter1d(need,155,mode='nearest')
        self.zoom=np.maximum(gaussian_filter1d(wide,.216*rate,mode='nearest'),
                             maximum_filter1d(need,7,mode='nearest'))

    def camera(self,t):
        centre=np.array([np.interp(t,self.t,v) for v in self.centre.T])
        m=self.m.copy()
        m[:2]=(m[:2]-centre[:,None]*m[3])/np.interp(t,self.t,self.zoom)
        return self.eye,m
