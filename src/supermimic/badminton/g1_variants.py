"""Different physical footwork for the same receiving opportunity.

A short movement remains available for urgent returns. For a longer
approach, commit the moving version only when it reaches the very same
shuttle state and the controller has time to execute the entire run-up.
The controller is unaware of when the opponent will return the shot.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np


def per_hand(hand,shared,single,pickups):
    """Resolve movement directories before matching motor network metadata."""
    if (hand not in ('left','right') or
            any(not path.name.endswith(('_left','_right')) for path in single) or
            not set(pickups)<=set(shared)|set(single) or len(set(pickups))!=len(pickups)):
        raise ValueError('Invalid hand-specific movements or pickup list')
    pairs=[(path,Path(f'{path}_{hand}')) for path in shared]
    pairs.extend((path,path) for path in single if path.name.endswith('_'+hand))
    files=[v for _,v in pairs]
    if len({p.name for p in files})!=len(files):
        raise ValueError('Repeated movement for this racket hand')
    return files,[v.name for p,v in pairs if p in pickups]


def pickup_slot(roles,doc):
    """Map a separate low interception into an existing tactical category.

    Only the categorical PPO input uses this index. Flight prediction,
    interception error and arm aiming use the new physical geometry.
    """
    match=[]
    for i,base in enumerate(roles):
        if (base['hand']!=doc['hand'] or base['side']!=doc['side']
                or any(not np.allclose(base.get(key,base['home']),doc.get(key,doc['home']),
                                       rtol=0.,atol=1.e-7) for key in ('home','finish_home'))):
            continue
        gap=np.linalg.norm(np.subtract(doc['point'],base['point']))
        if (gap<=.85 and doc['point'][0]*doc['home'][0]>0. and doc['lead']>0 and
                np.isfinite([doc['point'],doc['incoming'],doc['outgoing']]).all()):
            match.append((gap,i))
    if not match:
        raise ValueError('No nearby stroke with this entry and exit stance')
    return min(match)[1]


class Variants:
    def __init__(self,p,base,pickups=()):
        if not 0<base<len(p.docs) or len(set(p.names))!=len(p.docs):
            raise ValueError('Need distinct base and secondary controllers')
        self.base=base
        self.role=list(range(base))
        self.score=[]
        self.lead=[]
        self.emergency=set()
        if not set(pickups)<=set(p.names[base:]) or len(set(pickups))!=len(pickups):
            raise ValueError('Pickups must be unique additional movements')
        self.pickups={p.names.index(name) for name in pickups}
        for j,(d,plan) in enumerate(zip(p.docs,p.book,strict=True)):
            self.lead.append(d['lead'])
            if j in self.pickups:
                self.role.append(pickup_slot(p.docs[:base],d))
                self.emergency.add(j)
            elif j>=base:
                # Fallbacks are solved from an existing controller, either
                # with less time or from another stance in the same library.
                fallback=('role' not in d and 'retime' in d and 'parent' in d)
                k=p.names[:base].index(Path(d['parent'] if fallback else d.get('role','')).name)
                original=p.docs[k]
                same=np.allclose(d['home'],original['home'],rtol=0.,atol=1.e-8)
                entry=d.get('retime',{}).get('start')
                if not same:
                    if (not fallback or entry is None or np.shape(entry)!=(2,) or
                            not np.allclose(d['home'],entry,atol=1.e-8,rtol=0.) or
                            not any(np.allclose(a['home'],entry,atol=1.e-8,rtol=0.)
                                    for a in p.docs[:base])):
                        raise ValueError('Alternate entry must use an existing stance')
                if (d['hand']!=original['hand'] or d['side']!=original['side'] or
                    (same and (d['lead']<original['lead'])!=fallback) or d['lead']<=0 or
                    any(not np.allclose(d[key],original[key],rtol=0.,atol=1.e-8)
                        for key in ('point','incoming','outgoing')) or
                    not np.allclose(d.get('finish_home',d['home']),
                                    original.get('finish_home',original['home']),atol=1.e-8,rtol=0.)):
                    raise ValueError('Variant must preserve the contact and the stance transition')
                self.role.append(k)
                if fallback:
                    self.emergency.add(j)
            xy=plan['q'][:,:2]
            if (len(xy)!=1+d['lead']+d['follow'] or len(xy)<=24 or
                    not np.isfinite(xy).all()):
                raise ValueError('Bad duration or reference')
            speed=np.linalg.norm(xy[24:]-xy[:-24],axis=1)/.24
            gain=np.linalg.norm(xy[d['lead']]-xy[0])
            # A slight preference for a shorter recovery among similar options.
            self.score.append(float(.55*gain+.21*np.quantile(speed,.9)-.002*d['follow']))

    def select(self,hits,now):
        original=next((h for h in hits if h[2]<self.base),None)
        if original is None:
            # The flight search already checked the current stance and
            # overlap. Keep its distance ordering and original reach limit.
            return next((h for h in hits if h[2] in self.emergency and
                         h[1]-now>=self.lead[h[2]]),None)
        err,end,k,_=original
        best=original
        for h in hits:
            j=h[2]
            if (j<self.base or j in self.emergency or self.role[j]!=k or h[1]!=end or
                    abs(h[0]-err)>1.e-8 or end-now<self.lead[j]):
                continue
            if self.score[j]>self.score[best[2]]+.01:
                best=h
        return best


def confirm_stroke(old,new,plan,trial):
    """Preserve the tactical slot and stance transition across a motor refit."""
    if (any(old[k]!=new[k] for k in ('hand','side','lead','follow')) or
            any(not np.allclose(old[k],new[k],rtol=0.,atol=1.e-8)
                for k in ('home','point','incoming','outgoing')) or
            not np.allclose(old.get('finish_home',old['home']),
                            new.get('finish_home',new['home']),rtol=0.,atol=1.e-8)):
        raise ValueError('Motor specialization cannot change the offer')
    for key in ('t','q','v','hits','recoil','steps','ctrl','K'):
        if (trial[key].shape!=plan[key].shape or not np.isfinite(trial[key]).all()):
            raise ValueError('Invalid controller arrays')
    i=old['lead']
    if (not np.array_equal(trial['steps'],plan['steps']) or
            not np.array_equal(trial['t'],plan['t']) or
            not np.allclose(trial['q'][0],plan['q'][0],atol=1.e-6,rtol=0.) or
            not np.array_equal(np.flatnonzero(trial['hits'][:,0]),[i]) or
            not np.allclose(trial['hits'][i,1:4],old['point'],atol=1.e-8,rtol=0.)):
        raise ValueError('Changed strike or start of a specialized motion')


def specialize(players,entries):
    """Replace a named skill with a separately trained contact-equivalent policy."""
    import json
    from .g1_pupil import Pupil,install
    if len(entries)%3 or len(set(entries[::3]))!=len(entries)//3:
        raise ValueError('Expected distinct triples of name, motion directory and regressor')
    for slot,path,file in zip(entries[::3],entries[1::3],entries[2::3],strict=True):
        player,=[p for p in players if slot in p.names]
        j=player.names.index(slot)
        folder=Path(path)
        meta=json.loads((folder/'metrics.json').read_text())
        with np.load(folder/'control.npz') as f:
            motion=dict(f)
        confirm_stroke(player.docs[j],meta,player.book[j],motion)
        net=Pupil.load(file,player.hand,expected=dict(sources=[str(folder)]))
        install([motion],net)
        player.book[j]=motion
        player.docs[j]=dict(player.docs[j],specialist=str(folder))
