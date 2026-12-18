"""Try alternating steps on a fast transfer between two strikes.

Only the force initialization and contact cost in the inverse problem are
changed. Free-base dynamics subsequently receive motor commands alone.
"""
import numpy as np


def contacts(t,on,start,end,count,first,duty):
    """Place half-cosine support pulses on a possibly nonuniform time grid."""
    if (t.ndim!=1 or len(t)<4 or on.shape!=(len(t),2)
            or not np.isfinite([start,end,count,first,duty]).all()
            or not np.all(np.diff(t)>0.) or not t[0]<=start<end<=t[-1]
            or count<3 or int(count)!=count or first not in (0,1)
            or not .135<=(end-start)/count<=.315 or not .58<=duty<=.98):
        raise ValueError('Invalid running interval, side or step timing')
    a,b=np.searchsorted(t,[start,end])
    x=on.astype(float,copy=True)
    x[a:b]=0.
    period=(end-start)/count
    seq=[]
    # A force pulse integrates to one step of nominal weight even when
    # the motor knots are not uniformly spaced around the previous shot.
    widths=np.gradient(t)
    for i in range(int(count)):
        j=(int(first)+i)%2
        mid=start+(i+.5)*period
        half=.5*duty*period
        lo,hi=mid-half,mid+half
        use=(t>=lo)&(t<hi)
        if use.sum()<6:
            raise ValueError('Too few knots per stance')
        w=.21+.79*np.cos((t[use]-mid)/half*(np.pi/2.))**2
        x[use,j]=336.*period*w/(w@widths[use])
        seq.append((j,lo,hi))
    return a,b,x,seq


def _arc(t,xy,seq,leg,first,last):
    targets=[]
    for j,left,right in seq:
        if j!=leg:
            continue
        i=np.searchsorted(t,.5*(left+right))
        delta=xy[min(i+6,len(t)-1)]-xy[max(0,i-6)]
        if np.linalg.norm(delta)<.03:
            raise ValueError('Running seed needs nonzero horizontal displacement')
        forward=delta/np.linalg.norm(delta)
        lateral=np.array([-forward[1],forward[0]])
        point=xy[i]+.047*forward+(.112 if leg==0 else -.112)*lateral
        targets.append((left,right,np.r_[point,.01],forward))
    direction=targets[0][3]
    out=[]
    targets=[(t[0],t[0],first,direction),*targets,(t[-1],t[-1],last,targets[-1][3])]
    k=0
    for time in t:
        while k+1<len(targets) and time>=targets[k+1][0]:
            k+=1
        _,right,pos,yaw=targets[k]
        if time<=right:
            out.append((pos,yaw))
            continue
        left,_,next_pos,next_yaw=targets[k+1]
        u=(time-right)/(left-right)
        w=u*u*(3.-2.*u)
        height=min(.104,1.95*(left-right)**2)*np.sin(u*np.pi)**2
        out.append((pos*(1.-w)+next_pos*w+[0.,0.,height],yaw*(1.-w)+next_yaw*w))
    return out


def _seed_legs(m,mot,t,q,seq,strength):
    """Solve ankle pose IK for initialization. Keep hands and free joint unchanged."""
    import mujoco
    d=mujoco.MjData(m)
    ids=mot.foot_capsules
    points=[]
    for row in (q[0],q[-1]):
        d.qpos[:]=row
        mujoco.mj_fwdPosition(m,d)
        points.append(d.geom_xpos[ids].mean(1))
    out=q.copy()
    dp=np.empty((3,m.nv))
    dr=np.empty_like(dp)
    for foot in (0,1):
        body=m.geom_bodyid[ids[foot,0]]
        col=7+6*foot
        span=slice(col,col+6)
        lower,upper=m.jnt_range[1+6*foot:7+6*foot].T
        path=_arc(t,q[:,:2],seq,foot,points[0][foot],points[1][foot])
        for i,(target,direction) in enumerate(path):
            if i==0 or i==len(path)-1:
                continue
            # Begin from a flexed posture to avoid a straight-leg singularity.
            d.qpos[:]=q[i]
            d.qpos[span]=[-.51,0.,0.,1.,-.49,0.]
            for _ in range(13):
                mujoco.mj_fwdPosition(m,d)
                center=d.geom_xpos[ids[foot]].mean(0)
                R=d.xmat[body].reshape(3,3)
                tilt=np.cross(R[:,2],[0.,0.,1.])
                tilt[2]=R[0,0]*direction[1]-R[1,0]*direction[0]
                weight=np.array([.125,.125,.062])
                y=np.r_[target-center,weight*tilt]
                if y@y<2.e-8:
                    break
                mujoco.mj_jac(m,d,dp,dr,center,body)
                J=np.vstack((dp,weight[:,None]*dr))[:,col-1:col+5]
                delta=np.linalg.solve(J.T@J+.0012*np.eye(6),J.T@y)
                d.qpos[span]=np.clip(d.qpos[span]+delta.clip(-.24,.24),lower+.019,upper-.019)
            u=min(1.,min(t[i]-t[0],t[-1]-t[i])/.158)
            out[i,span]+=strength*u*u*(3.-2.*u)*(d.qpos[span]-q[i,span])
    return out


def reseed(m,mot,prior,init,begin,clock,strength):
    t=prior['t']
    a,b,x,seq=contacts(t,prior['on'],*clock)
    if a<begin or np.any(prior['hits'][a:b,0]):
        raise ValueError('Step interval overlaps a committed pose or strike')
    free=prior['on'][a:b].max(1)<.5
    edges=np.diff(np.r_[0,free.astype(int),0])
    if any(t[a+j]-t[a+i]>.178 for i,j in
           zip(np.flatnonzero(edges>0),np.flatnonzero(edges<0),strict=True)):
        raise ValueError('Do not replace jump flight with running steps')
    if not 0.<=strength<=1.:
        raise ValueError('Invalid leg seed strength')
    if strength:
        init=init.copy()
        part=slice(a,b+1)
        init[part]=_seed_legs(m,mot,t[part],init[part],seq,strength)
        goal=prior['desired']
        delta=np.zeros((len(t),12))
        delta[part]=.64*(init[part,7:19]-prior['q'][part,7:19])
        goal[:,7:19]+=delta
        prior['desired_v'][a:b,6:18]+=np.gradient(delta,t,axis=0)[a:b]
    prior['on']=x
    prior['load'][a:b]=0.
    prior['load'][a:b,:,:,2]=x[a:b,:,None]/4.
    if 'clearance' in prior:
        prior['clearance'][a:b]=0.
    return init
