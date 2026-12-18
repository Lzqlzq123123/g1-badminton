"""Calibrated court cameras and time-coherent player tracks for G1 fitting."""
import numpy as np


def track_sections(ids,kp,fps,min_time=.72):
    """Indices in one camera with at most 0.12s between exact detections."""
    if len(ids)==0:
        return []
    center=kp[:,11:13,:2].mean(1)
    gaps=np.diff(ids)
    distance=np.linalg.norm(np.diff(center,axis=0),axis=1)
    cuts=(gaps>max(1,round(fps*.12)))|(gaps<=0)|(distance>8+350*gaps/fps)
    groups=np.split(np.arange(len(ids)),np.flatnonzero(cuts)+1)
    return [g for g in groups if ids[g[-1]]-ids[g[0]]>=min_time*fps
            and len(g)>=.73*(ids[g[-1]]-ids[g[0]]+1)]


def projection(h):
    """Recover vertical vanishing geometry, using metric court and square pixels."""
    m=np.array([[1.,0.,-320.],[0.,1.,-180.],[0.,0.,1.]])@h
    a,b=m[:,0],m[:,1]
    c=np.array([a[2]**2-b[2]**2,2*a[2]*b[2]])
    d=np.array([a[:2]@a[:2]-b[:2]@b[:2],2*a[:2]@b[:2]])
    f2=-np.dot(c,d)/max(np.dot(c,c),1.e-18)
    if not np.isfinite(f2) or f2<160.**2 or f2>3000.**2:
        raise ValueError(f"implausible vertical projection {f2}")
    f=np.sqrt(f2)
    k=np.array([[f,0.,320.],[0.,f,180.],[0.,0.,1.]])
    a,b=np.linalg.solve(k,h[:,:2]).T
    vertical=k@np.cross(a,b)/np.sqrt(np.linalg.norm(a)*np.linalg.norm(b))
    return np.column_stack((h[:,:2],vertical,h[:,2]))


def project(p,xyz):
    pix=xyz@p[:,:3].T+p[:,3]
    return pix[...,:2]/pix[...,2:]


def unproject(p,uv,z):
    """World plane inverse for a known (or estimated) height, in metres."""
    offset=p[:,3]+np.asarray(z)[...,None]*p[:,2]
    rhs=uv*offset[...,2:]-offset[...,:2]
    a=p[:2,:2]-uv[...,None]*p[2,:2]
    return np.linalg.solve(a,rhs[...,None])[...,0]

def segments(entries):
    groups=[]
    for i,event in enumerate(entries):
        e=dict(event,row=i,start=int(event['start']),end=int(event['end']))
        serving=e['label'] in ('Short Serve','Flat Serve','High Serve')
        if not i or serving or (e['start']-groups[-1][-1]['end'])>55:
            groups.append([])
        groups[-1].append(e)
    return groups


def unique_track(frames,kp):
    """Interpolate short occlusions within an already isolated track."""
    dense=kp.copy()
    for j in range(kp.shape[1]):
        ok=kp[:,j,2]>.3
        if ok.sum()<2:
            dense[:,j,2]=0.
            continue
        for axis in range(2):
            dense[~ok,j,axis]=np.interp(frames[~ok],frames[ok],kp[ok,j,axis])
        dense[~ok,j,2]=np.minimum(dense[~ok,j,2],.20)
    return dense

def heat_features(h):
    """Centroid in a local high-probability island, plus next competing peak."""
    H,W=h.shape
    j=int(h.argmax())
    y,x=divmod(j,W)
    pr=float(h[y,x])
    if pr<=0.:
        return -1.,-1.,0.,0.
    a,b=max(0,y-5),max(0,x-5)
    local=h[a:y+6,b:x+6].astype(np.float64)
    local[local<.32*pr]=0.
    vy,vx=np.indices(local.shape)
    height=a+(local*vy).sum()/local.sum()
    width=b+(local*vx).sum()/local.sum()
    alt=h.copy()
    alt[max(0,y-8):y+9,max(0,x-8):x+9]=0.
    return ((width+.5)*(640/W)-.5,(height+.5)*(360/H)-.5,pr,float(alt.max()))

def admissible(kp,side,net_level=None):
    """Filter candidates at 640 by 360, optionally using the camera projection."""
    heights=kp[15:17,1]
    feet=heights[kp[15:17,2]>.18]
    if not len(feet) or np.mean(kp[13:15,2])<.27:
        return False
    level=feet.max()
    low,high=(178,360) if side==0 else (109,220)
    if net_level is not None:
        low,high=(net_level-45.,360.) if side==0 else (109.,net_level+16.)
    return low<level<high and level-kp[5:7,1].mean()>21.
