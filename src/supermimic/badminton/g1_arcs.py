"""Batched 100 Hz interception and flight for the reduced tactical game.

The tactical sampler does not simulate G1 joints. It integrates one shot
from its launch state using the same drag/cork constants as the native
court. The opponent can intercept only after a legal net crossing and
after the measured lead plus remaining follow-through time of that skill.
"""
import torch
import warp as wp

from .video_flight import DRAG


@wp.func
def accel(v:wp.vec3,k:wp.float32):
    return wp.vec3(0.,0.,-9.81)-k*wp.length(v)*v


@wp.kernel
def _arc(x:wp.array2d(dtype=wp.float32),side:wp.array(dtype=wp.int64),
         zones:wp.array3d(dtype=wp.float32),lead:wp.array2d(dtype=wp.float32),
         ready:wp.array2d(dtype=wp.float32),reach:wp.float32,k:wp.float32,
         valid:wp.array2d(dtype=wp.int32),result:wp.array2d(dtype=wp.float32)):
    i=wp.tid()
    other=1-int(side[i])
    p=wp.vec3(x[i,0],x[i,1],x[i,2])
    v=wp.vec3(x[i,3],x[i,4],x[i,5])
    sign=float(2*other-1)
    can=float(0.)
    best=reach*reach
    receiver=int(-1)
    t=float(0.)
    at=wp.vec3(0.,0.,0.)
    inc=wp.vec3(0.,0.,0.)
    margin=float(-1.)
    peak=p[2]
    for tick in range(1,301):
        a=accel(v,k)
        u=v+.005*a
        b=accel(u,k)
        w=v+.005*b
        c=accel(w,k)
        z=v+.01*c
        d=accel(z,k)
        pn=p+(.01/6.)*(v+2.*(u+w)+z)
        vn=v+(.01/6.)*(a+2.*(b+c)+d)
        peak=wp.max(peak,pn[2])
        if can==0. and sign*p[0]<=0. and sign*pn[0]>0.:
            cross=p+(pn-p)*(-p[0]/(pn[0]-p[0]))
            margin=cross[2]-1.537-.026*cross[1]*cross[1]/(3.05*3.05)
            if wp.abs(cross[1])>3.05 or cross[2]<=1.537+.026*cross[1]*cross[1]/(3.05*3.05):
                p=cross
                break
            can=1.
        if pn[2]<=.013:
            p=p+(pn-p)*((.013-p[2])/(pn[2]-p[2]))
            break
        p=pn
        v=vn
        if can>0.:
            for j in range(zones.shape[1]):
                off=p-wp.vec3(zones[other,j,0],zones[other,j,1],zones[other,j,2])
                dist=wp.dot(off,off)
                if valid[i,j]!=0 and dist<best and float(tick)*.01+.000001>=ready[i,j]+lead[other,j]:
                    best=dist
                    receiver=j
                    t=float(tick)*.01
                    at=p
                    inc=v
    result[i,0]=float(receiver)
    result[i,1]=t
    result[i,8]=can
    if result.shape[1]>12:
        result[i,12]=margin
        result[i,13]=peak
    for axis in range(3):
        result[i,2+axis]=at[axis]
        result[i,5+axis]=inc[axis]
        result[i,9+axis]=p[axis]


def arcs(states,side,zones,lead,ready,reach,available=None,*,profile=False):
    """Return [receiver, time, pose3, velocity3, over_net, floor/net XYZ].

    A profile appends cork clearance and the unreturned flight apex.
    """
    device=states.device
    n=len(states)
    if ready.ndim==1:
        ready=ready[:,None].expand(-1,lead.shape[1])
    if (states.shape!=(n,6) or zones.shape!=(2,lead.shape[1],3) or
            side.shape!=(n,) or ready.shape!=(n,lead.shape[1]) or not 0.<reach<=.45):
        raise ValueError('Invalid flight batch')
    out=torch.empty((n,14 if profile else 12),device=device)
    if available is None:
        available=torch.ones((n,lead.shape[1]),device=device,dtype=torch.int32)
    elif available.shape!=(n,lead.shape[1]):
        raise ValueError('Expected one skill mask per incoming shuttle')
    mask=available.to(device=device,dtype=torch.int32).contiguous()
    wp.init()
    stream=wp.stream_from_torch(torch.cuda.current_stream(device)) if device.type=='cuda' else None
    wp.launch(_arc,dim=n,device=str(device),stream=stream,
              inputs=[*[wp.from_torch(a.contiguous()) for a in (states,side,zones,lead,ready)],
                      float(reach),float(DRAG),wp.from_torch(mask),wp.from_torch(out)])
    return out
