"""Recover an interrupted camera opening for the train-only M05 point 59.

The camera cuts in during a jump. A short offline approach provides time
to establish real foot forces before the observed swing. It has no video
measurements and is excluded from all reported source-frame agreement.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .g1_corpus import split
from .video_flight import fit_ground


def lead_in(raw,meta,corners,count,observed_body):
    if (split(meta)!='train' or not 1<=observed_body<=len(raw['frame'])
            or count<12 or len(raw['frame'])!=meta['frames']
            or not np.array_equal(raw['frame'],meta['original_frame']+np.arange(meta['frames']))):
        raise ValueError('Only use complete, consecutive training observations')
    n=meta['frames']+count
    aligned=dict(meta,lead_in_frames=count,observed_start=meta['original_frame'],
                 original_frame=meta['original_frame']-count,frames=n,
                 observed_frames=meta['frames'],body_frames=observed_body)
    k=np.arange(n)-count
    data=dict(frame=k+meta['original_frame'],fps=raw['fps'],camera=raw['camera'],
              image_observed=k>=0,body_observed=(k>=0)&(k<observed_body))
    for name in ('wide','kp','shuttle'):
        x=raw[name]
        data[name]=np.pad(x,[(count,0)]+[(0,0)]*(x.ndim-1))
    knots=dict(corners,corner_frame=corners['corner_frame']+count)
    return data,aligned,knots


def approach(pose,plant,stand,count,tail,jumper):
    """Add an inverse-dynamics seed and support schedule. No live state edits."""
    if (len(pose)<22 or pose.shape!=(len(pose),35) or plant.shape!=(len(pose),2)
            or stand.shape!=(35,) or count<12 or tail<0):
        raise ValueError('Inconsistent motion observations')
    x=np.pad(pose.astype(float),((count,tail),(0,0)),mode='edge')
    x[:,3:6]=np.unwrap(x[:,3:6],axis=0)
    start=stand.copy()
    start[5]+=2.*np.pi*np.round((x[count,5]-start[5])/(2.*np.pi))
    foot=np.pad(plant.astype(float),((count,tail),(0,0)),mode='edge')
    clock=np.arange(len(x))-count
    phase=np.clip((clock+count-2.)/(count+3.),0.,1.)
    weight=phase*phase*(3.-2.*phase)
    x[:]=np.where(weight[:,None]<1.,start+weight[:,None]*(x-start),x)
    foot[:count]=1.
    if jumper:
        # Reconstruct a loading crouch before the first *visible* pose.
        # Both soles must clear the floor as the shuttle approaches.
        crouch=np.maximum(0.,1.-abs((clock+5.)/6.))**2
        x[:,[6,12]]-=.39*crouch[:,None]
        x[:,[9,15]]+=.72*crouch[:,None]
        x[:,[10,16]]-=.32*crouch[:,None]
        x[:,2]-=.112*crouch
        w=np.clip((clock+1.)/7.,0.,1.)[:,None]
        x[:,3:5]=w*x[:,3:5]+(1.-w)*start[3:5]
        dh=.302-4.905*((clock-6.)/25.)**2
        x[:,2]=np.where(dh>0.,np.maximum(x[:,2],start[2]+dh),x[:,2])
        foot[(clock>=0)&(clock<=12)]=0.
    return x,foot


def prepare(root,dest):
    from .g1_skills import equilibrium
    from .mimic_motor import build
    from .motor_assay import render_pose
    name='point_55900'
    folder=root/'track05c'
    tracked=np.load(folder/(name+'.npz'))
    meta=json.loads((folder/(name+'.json')).read_text())
    full=root/'world05a'/'point_059.npz'
    original=json.loads(full.with_suffix('.json').read_text())
    full_data=dict(np.load(full))
    corners=dict(np.load(root/'arcsM05a'/(name+'.npz')))
    observed=len(tracked['frame'])
    if (split(original)!='train' or meta['parent']!=59 or meta['fixture']!=5 or
            meta['original_frame']!=27777 or meta['fps']!=25. or observed!=243 or
            original['frames']!=257 or original['events']!=meta['events'] or
            not meta.get('stabilized') or meta['events'][0]['label']!='Jump Smash'
            or not np.array_equal(full_data['camera'],tracked['camera'])
            or any(not np.array_equal(full_data[k][:observed],tracked[k])
                   for k in ('frame','kp','pan'))):
        raise ValueError('A different cut, clock or pose reconstruction was supplied')
    full_data['shuttle'][:observed]=tracked['shuttle']
    count=17
    data,revised,knots=lead_in(full_data,dict(meta,frames=original['frames']),corners,
                              count,observed)
    dest.mkdir(exist_ok=False,parents=True)
    video=dest/'video'
    video.mkdir()
    np.savez_compressed(video/(name+'.npz'),**data)
    (video/(name+'.json')).write_text(json.dumps(revised,ensure_ascii=False,indent=2))
    # Marker is the reviewed change from descent to the first floor bounce,
    # in stabilized 640 by 360 coordinates of the original wide shot.
    fit_ground(data,revised,knots,[count+248.98,424.66,240.5],dest/'flight',name,
               incoming=True,clear_net=True)
    for folder in ('seed','measured'):
        (dest/folder).mkdir()
    for side,hand,stance in [('near','right',[-3.23,.70]),('far','left',[3.87,.17])]:
        model,_,motor=build(hand)
        ready,_=equilibrium(model,motor,hand,stance)
        stand=render_pose(ready[None])[0]
        filename=f'{name}_{side}.npz'
        src=np.load(root/'fit05a'/'body'/filename)
        tail=original['frames']-observed
        x,plant=approach(src['x'],src['planted'],stand,count,tail,side=='near')
        measured=np.pad(src['x'],((count,tail),(0,0)),mode='edge')
        np.savez_compressed(dest/'measured'/filename,x=measured)
        np.savez_compressed(dest/'seed'/filename,x=x,planted=plant)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    prepare(args.root,args.out)
