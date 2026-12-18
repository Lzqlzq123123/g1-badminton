"""Compare G1 movement with the video retarget at the original frame times.

Report two horizontal velocities on each 240 ms window. The reference is the
single-camera skeleton fitted to G1 dimensions, not motion-capture truth.
Missing frames never contribute and lead-ins are never substituted.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .g1_similarity import masks,sample

COLUMNS=('start_s','end_s','ref_mps','robot_mps','along_mps','lateral_mps','error_m')
FAST=2.5
TICKS=6


def compare(t,reference,robot,valid):
    """Return complete overlapping windows on the 25 Hz observation grid."""
    n=len(t)
    if (n<=TICKS or t.shape!=(n,) or valid.shape!=t.shape or valid.dtype!=bool or
            reference.shape!=(n,2) or robot.shape!=(n,2) or
            not np.allclose(np.diff(t),.04,atol=1.e-7,rtol=0.) or
            not np.isfinite(reference[valid]).all() or not np.isfinite(robot[valid]).all()):
        raise ValueError('Expect two aligned horizontal tracks and a 25 Hz camera mask')
    ok=np.lib.stride_tricks.sliding_window_view(valid,TICKS+1).all(axis=1)
    a=np.flatnonzero(ok)
    b=a+TICKS
    def velocity(x):
        return (x[b]-x[a])/(t[b]-t[a])[:,None]
    u=velocity(reference)
    v=velocity(robot)
    length=lambda x:np.linalg.norm(x,axis=1)
    speed=length(u)
    direction=u/np.maximum(speed[:,None],1.e-8)
    along=(direction*v).sum(1)
    lateral=length(v-along[:,None]*direction)
    mid=a+TICKS//2
    return np.column_stack([t[a],t[b],speed,length(v),along,lateral,
                            length(reference[mid]-robot[mid])])


def within(table,start,stop):
    return table[(table[:,0]>=start-1.e-8)&(table[:,1]<=stop+1.e-8)]


def summary(table):
    if not len(table):
        return dict(windows=0,fast=0,maintained=0,mean_error_m=None,along_ratio=None)
    speed=table[:,2]
    fast=speed>=FAST
    along=table[fast,4]
    target=speed[fast]
    usual=dict(windows=len(speed),fast=int(fast.sum()),maintained=int((along>=.8*target).sum()),
               mean_error_m=float(table[:,6].mean()),
               along_ratio=float(along.sum()/target.sum()) if len(along) else None,
               ref_p95_mps=float(np.percentile(speed,95)),
               robot_p95_mps=float(np.percentile(table[:,3],95)))
    return usual


def reception(number,hit,table):
    data=dict(number=number,side=hit['side'],time=hit['time'],run_windows=len(table))
    if not len(table):
        return dict(data,reference_run_mps=None,matched_run_mps=None,
                    peak_window_start_s=None,midpoint_error_m=None)
    # The reference chooses the interval. An equally fast run later in
    # the rally cannot make up for missing the incoming shuttle here.
    t,_,speed,actual,_,_,error=table[table[:,2].argmax()]
    return dict(data,reference_run_mps=float(speed),matched_run_mps=float(actual),
                peak_window_start_s=float(t),midpoint_error_m=float(error))


def join(rows,run):
    result=[]
    for shot,measured in zip(rows,run,strict=True):
        if (shot['side']!=measured['side'] or shot['number']!=measured['number'] or
                abs(shot['time']-measured['time'])>1.e-5):
            raise ValueError('Motion and contact rows refer to different shots')
        result.append(dict(shot,**{k:v for k,v in measured.items() if k not in ('side','number','time')}))
    return result


def adjust(t,q,v,frames,ref,visible,gain):
    """Match measured displacement over complete windows in an inverse solve.

    Position is a soft objective. Velocity is a separate target to prevent
    the inverse optimizer from replacing a short run with a long slow drift.
    Retain the original 100 Hz variation and correct only its local mean.
    """
    if (q.shape!=(len(t),36) or v.shape!=(len(t),35) or not np.all(np.diff(t)>0.)
            or not 0.<gain<=2.5 or not np.isfinite(q).all() or not np.isfinite(v).all()):
        raise ValueError('Invalid whole-body velocity reference')
    def limit(x,bound):
        return x/np.maximum(1.,np.linalg.norm(x,axis=1,keepdims=True)/bound)
    def smooth(u):
        u=u.clip(0.,1.)
        return u*u*(3.-2.*u)
    ok=visible&(frames>=t[0])&(frames<=t[-1])
    sel=compare(frames,ref,ref,ok)
    if len(sel)<2:
        raise ValueError('Missing full stride windows')
    valid=np.lib.stride_tricks.sliding_window_view(ok,TICKS+1).all(axis=1)
    a=np.flatnonzero(valid)
    mid=a+TICKS//2
    dt=(frames[a+TICKS]-frames[a])[:,None]
    old=(sample(t,q[:,:2],frames[a+TICKS])-sample(t,q[:,:2],frames[a]))/dt
    video=(ref[a+TICKS]-ref[a])/dt
    correction=np.zeros((len(frames),4))
    gate=smooth((sel[:,2]-.82)/1.43)[:,None]
    correction[mid,:2]=gate*limit(.55*gain*(ref[mid]-sample(t,q[:,:2],frames[mid])),.18)
    correction[mid,2:]=gate*limit(gain*(video-old),2.4)
    profile=sample(frames,correction,t.clip(frames[0],frames[-1]))
    # Interpolating the first usable interval from a neighbouring zero
    # would otherwise introduce information in a partly unobserved window.
    edges=np.diff(np.r_[False,valid,False].astype(int))
    taper=np.zeros_like(t,dtype=float)
    for i,j in zip(np.flatnonzero(edges==1),np.flatnonzero(edges==-1),strict=True):
        left=frames[i+TICKS//2]
        right=frames[j-1+TICKS//2]
        taper+=smooth(np.minimum(t-left,right-t)/.08)
    profile*=taper[:,None]
    target,velocity=q.copy(),v.copy()
    target[:,:2]+=profile[:,:2]
    moving=np.any(profile[:,2:]!=0.,axis=1)
    velocity[moving,:2]=limit(v[moving,:2]+profile[moving,2:],4.85)
    return target,velocity


def after(t,old,new,begin):
    """Keep the accepted prefix and ramp in the remaining training targets."""
    if not 0<=begin<len(t) or old.shape!=new.shape or len(old)!=len(t):
        raise ValueError('Incompatible stride targets')
    if not begin:
        return new
    w=np.clip((t-t[begin])/.20,0.,1.)
    return old+(w*w*(3.-2.*w))[:,None]*(new-old)


def apply_report(prior,doc,report,gain,begin=0,*,integrated=False):
    from .g1_corpus import split
    video=Path(report['observations'])
    name=report['name']
    metadata=json.loads((video/(name+'.json')).read_text())
    side=doc['side']
    hand='left' if metadata[side]=='lin_dan' else 'right'
    if split(metadata)!='train' or hand!=doc['hand']:
        raise ValueError('Expected a training clip with the correct hand')
    with np.load(video/(name+'.npz')) as raw:
        t=(raw['frame']-raw['frame'][0])/float(raw['fps'])
        visible=masks(raw)[1]&raw['wide'].astype(bool)
        visible=visible&(raw['kp'][:,int(side=='far'),11:13,2].mean(1)>=.4)
    with np.load(Path(report['body'])/(name+'_'+side+'.npz')) as first:
        raw=first['x'][:,:2]
    update=adjust
    if integrated:
        from .g1_stride import integrate
        update=integrate
    adjusted=update(prior['t'],prior['desired'],prior['desired_v'],t,raw,visible,gain)
    for key,target in zip(('desired','desired_v'),adjusted,strict=True):
        prior[key]=after(prior['t'],prior[key],target,begin)
    return t,raw,visible


class PaceCost:
    """Local running objective about a prior *forward* simulation.

    The motion solver keeps the original feasible feedforward and feedback
    as a candidate. Only the cost and its derivatives use video positions.
    """
    columns=np.array([0,1,36,37])
    tangent=np.array([0,1,35,36])

    def __init__(self,original,q,v,position,velocity,previous=None):
        n=len(original)
        if (original.shape!=(n,71) or q.shape!=(n,36) or v.shape!=(n,35)
                or not 0.<=position<=8. or not 0.<=velocity<=8.
                or not np.isfinite(q).all() or not np.isfinite(v).all()):
            raise ValueError('Invalid pace targets or weights')
        self.target=np.column_stack([q[:,:2],v[:,:2]])
        d=self.target-original[:,self.columns]
        # No extra cost outside a fully observed, moving window. Fade
        # before the edge instead of clamping missing hips to the court.
        activity=np.maximum(np.linalg.norm(d[:,:2],axis=1)/.044,
                            np.linalg.norm(d[:,2:],axis=1)/.36)
        scale=np.repeat([position/.045,velocity/.26],2)
        self.weight=activity.clip(0.,1.)[:,None]*scale**2
        self.radius=np.array([.18,.18,1.4,1.4])
        self.previous=previous

    def __call__(self,start,X,H=None,grad=None):
        s=slice(start,start+X.shape[-2])
        delta=X[...,self.columns]-self.target[s]
        scale=np.sqrt(1.+np.square(delta/self.radius))
        weight=self.weight[s]
        # Pseudo-Huber loss, using the same half-gradient convention as
        # the DDP pose objective. The free quaternion has three tangents.
        cost=(2.*weight*delta**2/(scale+1.)).sum(-1)
        if H is not None:
            grad[:,self.tangent]+=weight*delta/scale
            H[:,self.tangent,self.tangent]+=weight/scale**3
        if self.previous is not None:
            cost+=self.previous(start,X,H,grad)
        return cost


class WindowVelocity:
    """Match displacement over complete 25 Hz video intervals in each rollout.

    Interpolate the two ends on the nonuniform control clock. A pair
    couples four motor ticks. Keep its exact gradient and use a diagonal
    upper bound on the curvature for the time-local Riccati solve.
    """
    def __init__(self,t,frames,ref,visible,weight,previous=None):
        if (t.ndim!=1 or len(t)<2 or not np.all(np.diff(t)>0.) or not 0.<weight<=8.):
            raise ValueError('Invalid timing or interval tracking weight')
        ok=visible&(frames>=t[0])&(frames<=t[-1])
        rows=compare(frames,ref,ref,ok)
        valid=np.lib.stride_tricks.sliding_window_view(ok,TICKS+1).all(axis=1)
        left=np.flatnonzero(valid)
        right=left+TICKS
        times=np.column_stack((frames[left],frames[right]))
        i=np.searchsorted(t,times,side='right').clip(1,len(t)-1)-1
        f=(times-t[i])/(t[i+1]-t[i])
        self.ends=np.column_stack((i[:,0],i[:,0]+1,i[:,1],i[:,1]+1))
        self.coef=np.column_stack((f[:,0]-1.,-f[:,0],1.-f[:,1],f[:,1]))
        self.delta=ref[right]-ref[left]
        self.weights=((weight/.055)**2*np.clip((rows[:,2]-1.25)/1.25,0.,1.))
        self.previous=previous

    def __call__(self,start,X,H=None,grad=None):
        n=X.shape[-2]
        out=np.zeros(X.shape[:-1])
        if self.previous is not None:
            out+=self.previous(start,X,H,grad)
        keep=((self.ends[:,0]>=start)&(self.ends[:,-1]<start+n)&(self.weights>0.))
        keys=self.ends[keep]-start
        if not len(keys):
            return out
        c=self.coef[keep]
        err=(X[...,keys,:2]*c[:,:,None]).sum(axis=-2)-self.delta[keep]
        w=self.weights[keep,None]
        z=np.sqrt(1.+(err/.28)**2)
        cost=(2.*w*err**2/(z+1.)).sum(-1)
        # The cost is charged once, at the last tick of the window.
        np.add.at(out,(...,keys[:,-1]),cost)
        if H is not None:
            slope=w*err/z
            # (sum c_j*d_j)^2 <= sum |c_j| * sum |c_j|*d_j^2.
            bound=w/z*np.abs(c).sum(axis=1,keepdims=True)
            for j,idx in enumerate(keys.T):
                a=c[:,j,None]
                np.add.at(grad[:,:2],idx,a*slope)
                for axis in (0,1):
                    np.add.at(H[:,axis,axis],idx,abs(a[:,0])*bound[:,axis])
        return out


def refine_cost(obj,doc,report,position,velocity,gain,*,integrated=False,interval=0.):
    prior=dict(t=obj.t,desired=obj.X[:,:36],desired_v=obj.X[:,36:])
    raw=apply_report(prior,doc,report,gain,integrated=integrated)
    cost=PaceCost(obj.X,prior['desired'],prior['desired_v'],position,velocity,obj.visual_cost)
    return WindowVelocity(obj.t,*raw,interval,cost) if interval else cost


def evaluate(trial,observations,body,name):
    info=json.loads((trial/'metrics.json').read_text())
    if info['mode']!='actuated_guided':
        raise ValueError('Motion scoring needs a video-guided pairing')
    with np.load(trial/'pair.npz') as x,np.load(observations/(name+'.npz')) as raw:
        stamps=(raw['frame']-raw['frame'][0])/float(raw['fps'])
        t=x['t']
        positions=x['x'][:,:,:2]
        fitted=masks(raw)[1]&raw['wide'].astype(bool)
        valid=(stamps>=t[0])&(stamps<=t[-1])&fitted
        # Reject untracked hips. Both knees may be occluded during a lunge.
        visible=raw['kp'][:,:,11:13,2].mean(2)>=.4
    tables=[]
    for j,side in enumerate(('near','far')):
        with np.load(body/(name+'_'+side+'.npz')) as source:
            ref=source['x'][:,:2]
        measured=np.zeros_like(ref,dtype=float)
        measured[valid]=sample(t,positions[:,j],stamps[valid])
        tables.append(compare(stamps,ref,measured,valid&visible[:,j]))
    shots=[]
    previous=0.
    for i,h in enumerate(info['hits']):
        chunk=within(tables[h['side']],previous,h['time'])
        shots.append(reception(i+1,h,chunk))
        previous=h['time']
    report=dict(trial=trial.name,observations=str(observations),body=str(body),name=name,
                frame_rate=25,window_s=TICKS/25.,fast_mps=FAST,minimum_fraction=.8,
                near=summary(tables[0]),far=summary(tables[1]),
                combined=summary(np.vstack(tables)),shots=shots)
    return report,tables


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('trial','out','body','observations'):
        p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--name',default='point_071')
    a=p.parse_args()
    report,tables=evaluate(a.trial,a.observations,a.body,a.name)
    data=json.dumps(report,allow_nan=False,indent=2)
    a.out.mkdir(parents=True,exist_ok=True)
    with (a.out/'windows.csv').open('w',newline='') as stream:
        writer=csv.writer(stream)
        writer.writerow(['side',*COLUMNS])
        for k,table in enumerate(tables):
            writer.writerows([k,*row] for row in table)
    (a.out/'metrics.json').write_text(data)
    print(a.trial.name,report['combined'])


if __name__=='__main__':
    main()
