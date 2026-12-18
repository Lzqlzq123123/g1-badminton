"""Fit the trajectory of a receiver between two of their own contacts.

A hits, B replies, A hits. Attribute the five positions of A to B's choice.
During PPO only the training reward sees the complete interval. The live
actor still observes just the opponent and the current incoming flight.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch


def sample(t,xy,t0,t1,t2):
    times=[t0,(t0+t1)*.5,t1,(t1+t2)*.5,t2]
    if not t[0]<=t0<t1<t2<=t[-1]+1.e-6:
        raise ValueError('Missing turn in receiver motion')
    track=np.stack([np.interp(times,t,x)for x in xy[:,:2].T],axis=1)
    if not np.isfinite(track).all():
        raise ValueError('Non-finite receiver track')
    return track


def reference(bank):
    from .g1_patterns import clips,intervals
    for doc,bodies in clips(bank):
        for player,age,flight,body,i,mid,j in intervals(doc,bodies):
            yield player,age,flight,sample(np.arange(len(body)),body,i,mid,j)


def measured(paths,*,guided=False):
    """Use the full-body simulation log, without substituting nominal hips."""
    for path in map(Path,paths):
        report=json.loads((path/'metrics.json').read_text())
        mode='actuated_guided' if guided else 'closed_loop_rally'
        if report.get('assisted') is not guided or report['mode']!=mode:
            raise ValueError('Keep assisted and autonomous rallies in separate reports')
        with np.load(path/'pair.npz') as f:
            t,q=f['t'],f['q']
        events=report['hits']
        for a,b,c in zip(events,events[1:],events[2:]):
            if a['side']==b['side'] or a['side']!=c['side']:
                raise ValueError('Expected alternating contacts')
            actor=('left','right').index(report['handedness'][b['side']])
            start,middle,stop=(event['time']for event in (a,b,c))
            yield actor,middle-start,stop-middle,sample(t,q[:,a['side']],start,middle,stop)


def coordinates(track,age,flight):
    # Rotate the far court through pi. Never reflect one player's handedness.
    path=track*torch.where(track[:,:1,:1]>0.,-1.,1.)
    segment=path.diff(dim=1)
    lengths=segment.norm(dim=2)
    total=lengths.sum(1)
    chord=(path[:,-1]-path[:,0]).norm(dim=1)
    # Capture whether the player recovered early or rushed late. The four
    # short chords approximate path length and undercount curved running.
    elapsed=torch.stack([age,age,flight,flight],dim=1)
    speeds=2.*lengths/elapsed.clamp_min(.16)
    return path,lengths,total,chord,speeds


def projection(device,dtype):
    # Three separate random Fourier maps avoid letting a large spatial
    # error erase information about speed. Fixed seed independent of PPO.
    rng=np.random.default_rng(124827)
    parts=[rng.normal(size=(size,48))/scale for size,scale in [(5,1.38),(7,1.9),(10,2.38)]]
    return tuple(torch.as_tensor(w,device=device,dtype=dtype) for w in parts)


def embedding(track,age,flight,project=None):
    """Gaussian kernels on timing, speed and the sequence of hip positions."""
    path,lengths,total,chord,speed=coordinates(track,age,flight)
    w=projection(track.device,track.dtype) if project is None else project
    times=torch.stack([age/.41,flight/.41,(age+flight)/.49,chord/.95,total/1.35],dim=1)
    motion=torch.cat([speed/1.12,(lengths[:,:2].sum(1)/.89)[:,None],
                      (lengths[:,2:].sum(1)/.89)[:,None],((total-chord)/.78)[:,None]],1)
    angle=torch.cat([times@w[0],motion@w[1],path.flatten(1)@w[2]],1)
    return torch.cat([angle.cos(),angle.sin()],1)/angle.shape[1]**.5


def data(rows):
    side,age,flight,path=zip(*rows,strict=True)
    return (torch.tensor(side),torch.as_tensor(np.stack(path),dtype=torch.float32),
            torch.tensor(age,dtype=torch.float32),torch.tensor(flight,dtype=torch.float32))


def means(side,features):
    if not len(side) or not torch.isfinite(features).all() or set(side.tolist())!={0,1}:
        raise ValueError('Expected complete finite tracks from both players')
    return torch.stack([features[side==s].mean(0)for s in (0,1)])


class Footwork:
    """Sample the two skill tracks that were joined by each actual return.

    The interval between contacts can include a wait at the recovery stance,
    or the new approach can supersede the tail of the previous movement.
    """
    def __init__(self,books,device):
        if len(books)!=2 or len(books[0])!=len(books[1]) or not books[0]:
            raise ValueError('Expected equally sized movement books')
        self.slots=len(books[0])
        size=max(len(q)for row in books for q,_ in row)
        points=np.empty((2,self.slots,size,2),dtype='f')
        lead=np.empty((2,self.slots),dtype='f')
        for i,row in enumerate(books):
            for j,(xy,k) in enumerate(row):
                if xy.shape!=(len(xy),2) or not 0<k<len(xy) or not np.isfinite(xy).all():
                    raise ValueError('Invalid nominal skill path')
                points[i,j,:len(xy)]=xy
                points[i,j,len(xy):]=xy[-1]
                lead[i,j]=k
        self.points=torch.as_tensor(points,device=device)
        self.lead=torch.as_tensor(lead,device=device)

    def measured(self,side,previous,age,flight,done):
        who=1-side
        slot=flight[:,0].long()
        dt=flight[:,1]
        ok=(~done)&(slot>=0)&(previous>=0)&(slot<self.slots)&(previous<self.slots)
        old=previous.clamp(0,self.slots-1)
        new=slot.clamp(0,self.slots-1)
        start=self.lead[who,new]
        ok=ok&torch.isfinite(age+dt)&(age>0.)&(100.*dt>=start-.001)
        first=torch.where(ok,age,1.)
        second=torch.where(ok,dt,1.)
        t=100.*torch.stack([torch.zeros_like(first),first*.5,first,first+second*.5,first+second],1)
        begin=t[:,-1:]-start[:,None]
        use_new=t>=begin-1.e-4
        index=torch.where(use_new,new[:,None],old[:,None])
        tick=torch.where(use_new,t-begin,t+self.lead[who,old,None])
        tick=tick.clamp(0.,float(self.points.shape[2]-1))
        i=tick.long()
        a=self.points[who[:,None],index,i]
        b=self.points[who[:,None],index,(i+1).clamp_max(self.points.shape[2]-1)]
        return torch.lerp(a,b,(tick-i)[:,:,None]),ok


class Flow:
    """First variation of squared mean embedding distance, per player.

    The moving estimate used for scoring precedes this rollout step. Its
    update ignores terminal shots and first returns without a previous hit.
    """
    def __init__(self,target,alpha=.026):
        if len(target)!=2 or not 0.<alpha<=1. or not torch.isfinite(target).all():
            raise ValueError('Expected two trajectory means and a valid EMA rate')
        self.target=target
        self.actual=torch.zeros_like(target)
        self.rate=alpha
        self.seen=torch.zeros((2,1),dtype=torch.bool,device=target.device)

    def credit(self,who,x,ok):
        valid=torch.stack([ok&(who==0),ok&(who==1)],1).to(x.dtype)
        count=valid.sum(0)[:,None]
        observed=(valid.T@x)/count.clamp_min(1.)
        delta=self.target-self.actual
        score=(x@delta.T).gather(1,who[:,None]).squeeze(1)
        center=(self.actual*delta).sum(1)[who]
        # Bounded shaping keeps the movement estimator independent of score.
        value=torch.where(self.seen[who,0],((score-center)*7.).clamp(-1.,1.),score)
        reward=torch.where(ok,value,0.)
        update=torch.where(self.seen,torch.lerp(self.actual,observed,self.rate),observed)
        self.actual.copy_(torch.where(count>0,update,self.actual))
        self.seen.logical_or_(count>0)
        return reward

    def save(self):
        return dict(target=self.target,actual=self.actual,seen=self.seen)

    def restore(self,state):
        if not torch.equal(self.target,state['target']):
            raise ValueError('Receiver motion reference changed')
        self.actual.copy_(state['actual'])
        self.seen.copy_(state['seen'])

    def distance(self):
        return (self.target-self.actual).norm(dim=1)


class Coaching:
    def __init__(self,bank,books,device):
        side,path,age,flight=data(reference(bank))
        self.count=torch.bincount(side).tolist()
        self.objective=Flow(means(side,embedding(path,age,flight)).to(device))
        self.project=projection(device,torch.float32)
        self.body=Footwork(books,device)

    def exchange(self,side,previous,age,flight,done):
        path,ok=self.body.measured(side,previous,age,flight,done)
        first=torch.where(ok,age,1.)
        second=torch.where(ok,flight[:,1],1.)
        x=embedding(path,first,second,self.project)
        return self.objective.credit(side,x,ok),path,first,second,ok

    def credit(self,side,previous,age,flight,done):
        return self.exchange(side,previous,age,flight,done)[0]


def summarize(rows):
    from .g1_patterns import NAMES
    side,path,age,flight=data(rows)
    features=embedding(path,age,flight)
    _,lengths,total,chord,speeds=coordinates(path,age,flight)
    mean=means(side,features)
    stats=[]
    for i in range(2):
        keep=side==i
        stats.append(dict(hitter=NAMES[i],receiver=NAMES[1-i],triples=int(keep.sum()),
                          flight_s=float(flight[keep].mean()),chord_m=float(chord[keep].mean()),
                          path_m=float(total[keep].mean()),halfway_m=float(lengths[keep,:2].sum(1).mean()),
                          path_mps=float(total[keep].sum()/(age+flight)[keep].sum()),
                          fast_fraction=float((speeds[keep]>=2.5).float().mean())))
    return stats,mean


def compare(ref,trial):
    target,a=summarize(ref)
    actual,b=summarize(trial)
    return dict(reference=target,observed=actual,distance=(a-b).norm(dim=1).tolist())


def main():
    import argparse
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--bank',type=Path,required=True)
    ap.add_argument('--trials',type=Path,nargs='+',required=True)
    ap.add_argument('--guided',action='store_true')
    ap.add_argument('--out',type=Path,required=True)
    args=ap.parse_args()
    selected=[]
    for p in args.trials:
        if (p/'pair.npz').is_file():
            selected.append(p)
        else:
            selected.extend(sorted(f.parent for f in p.glob('p[0-9]*/pair.npz')))
    if not selected or len(set(str(p.resolve())for p in selected))!=len(selected):
        raise ValueError('Need unique native trials')
    record=compare(reference(args.bank),measured(selected,guided=args.guided))
    record.update(samples=[str(p) for p in selected],bank=str(args.bank),guided=args.guided)
    with args.out.open('x')as f:
        json.dump(record,f,indent=2,allow_nan=False)
    print('Motion distances by hitter',record['distance'])


if __name__=='__main__':
    main()
