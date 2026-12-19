"""Infer sparse stroke events from video, with a quadratic-drag flight model.

This module supplies labels and inverse ballistics, never a playback command.
The point-shuttle approximation uses the mass and axial drag of shuttle.xml.
It omits the transient skirt rotation of the native six-DoF simulator.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from .video_motion import project

DRAG = 1.20 * .325 * np.pi * .02985**2 / .005
G = np.array([0., 0., -9.81])


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1.e-12)


def rk4(v, dt, k=DRAG):
    """One Runge-Kutta update. dt and k carry a singleton coordinate axis."""
    def acc(w):
        return G - k*np.sqrt(np.sum(w*w, axis=-1, keepdims=True))*w
    a = acc(v)
    u = v + .5*dt*a
    b = acc(u)
    w = v + .5*dt*b
    c = acc(w)
    z = v + dt*c
    d = acc(z)
    return dt/6*(v+2*(u+w)+z), v + dt/6*(a+2*(b+c)+d)


def flight(v, t, k=DRAG, steps=40):
    """Batched displacement and terminal velocity. More samples near takeoff."""
    t = np.asarray(t, float)[..., None]
    k = np.asarray(k, float)[..., None]
    v = np.asarray(v, float)
    dx = 0.
    for i in range(steps):
        dp, v = rk4(v, t*((2*i+1)/steps**2), k)
        dx = dx + dp
    return dx, v


def shoot(delta, t, k=DRAG, steps=40, *, integrator=flight):
    """Solve outgoing velocity given *one* desired interception, not a path."""
    t = np.asarray(t, float)
    if np.any(t <= 0):
        raise ValueError('Time to impact must be positive')
    y = np.asarray(delta, float)
    z = y - .39 * G * t[..., None]**2
    gain = np.asarray(k)*np.linalg.norm(y, axis=-1)
    v = z / t[..., None] * np.expm1(np.minimum(gain, 4.)) [ ..., None] / np.maximum(gain[..., None], 1.e-12)
    v = np.where((gain < 1e-6)[..., None], z/t[..., None], v)
    eps = 1.e-5
    for _ in range(11):
        trial = v[..., None, :] + eps*np.vstack([np.zeros(3), np.eye(3)])
        dx = integrator(trial, t[..., None], np.asarray(k)[..., None], steps)[0]
        err = y-dx[..., 0, :]
        if np.max(np.abs(err)) < 1.e-9:
            break
        jac = np.swapaxes((dx[..., 1:, :]-dx[..., :1, :])/eps, -1, -2)
        v += np.linalg.solve(jac, err[..., None])[..., 0]
    if not np.isfinite(v).all() or np.max(np.abs(err)) > 1.e-5:
        raise ValueError('Unreachable ballistic condition or inverse did not converge')
    return v


def face_velocity(vin, vout, restitution=.72):
    """Ideal frictionless face motion for transfer of the desired impulse."""
    n = unit(vout - vin)
    vn = np.sum((vout + restitution*vin)*n, axis=-1, keepdims=True)/(1+restitution)
    return n, n*vn


def impact(v, n, face_v, restitution=.72):
    normal_speed = np.minimum(0., ((v-face_v)*n).sum(-1, keepdims=True))
    return v - n*((1+restitution)*normal_speed)


def court_pixel(p, xyz):
    return project(p, np.stack([-xyz[..., 1], xyz[..., 0], xyz[..., 2]], -1))


def floor_point(p,uv,height=.013):
    """Invert the camera on the plane of the cork centre at first ground contact."""
    z=np.linalg.solve(np.stack([p[:,1],-p[:,0],p[:,3]+height*p[:,2]],axis=1),
                      np.r_[uv,1.])
    if not np.isfinite(z).all() or z[2]<=0.:
        raise ValueError('Ground marker outside camera view')
    return np.r_[z[:2]/z[2],height]



def depth_point(p, uv, x):
    m = np.stack([-p[:, 0], p[:, 2]], 1)
    offset = np.asarray(x)[..., None]*p[:, 1] + p[:, 3]
    b = uv*offset[..., 2:] - offset[..., :2]
    a = m[:2] - uv[..., None]*m[2]
    yz = np.linalg.solve(a, b[..., None])[..., 0]
    return np.concatenate([np.asarray(x)[..., None], yz], -1)

# Manually reviewed intervals around 2-D direction changes, in original frames.
# A final turn at 84073 is visible after the last annotated stroke. It serves
# only as a terminal constraint on the 27th flight.
CHECKED_FRAMES = {
    # M07 point 13 starts mid-flight after a broadcast cut. The first
    # node is only for estimating launch state, never a robot strike.
    (7, 23043): [0.,19.25,40.88,73.38,92.25,111.75,133.62,156.75,
                 180.25,227.,238.38,262.,284.88,313.5,328.38],
    # M07 point 57. Local corners from g1_events, followed by a visually
    # checked defensive contact at frame 73512 after the annotated jump smash.
    (7, 73206): [2.34, 20.19, 42.87, 74.80, 103.10, 115.80, 130.80,
                 150.27, 166.55, 196., 228.06, 248.41, 271.92, 293.45, 306.05],
    (7, 83422): [3.6, 24.6, 52., 74.55, 98.55, 119.8, 141.9, 179.35, 204.8,
                 220.75, 243.9, 274.95, 297.25, 305., 327.35, 362.1, 373.5,
                 402.1, 425.05, 455.05, 467.1, 496.05, 533., 563.15, 575.9,
                 604.15, 626.85, 651.0]
}


def net_intersection(pos, v, duration, k=DRAG):
    """Bracket a plane crossing. Return NaNs if no crossing exists."""
    duration = np.asarray(duration)
    begin = np.zeros_like(duration)
    end = duration.copy()
    finish = pos+flight(v, duration, k)[0]
    crosses = pos[..., 0]*finish[..., 0] < 0
    for _ in range(25):
        t = .5*(begin+end)
        p = pos+flight(v, t, k, 24)[0]
        before = p[..., 0]*pos[..., 0] > 0.
        begin = np.where(before, t, begin)
        end = np.where(before, end, t)
    return np.where(crosses[..., None], p, np.nan)


def fitted_crossing(p, v, dt, k):
    """Fast net-plane root for the inverse problem. Recheck by bisection after fitting."""
    # Ignoring gravity gives a closed form for distance along the launch
    # direction. Newton steps then restore vertical acceleration and drag.
    r=np.maximum(1.e-8,np.linalg.norm(v,axis=-1)*k)
    x=v[...,0]
    tau=np.divide(-p[...,0],x,out=np.zeros_like(r),where=abs(x)>1.e-7)
    time=np.clip(np.expm1(np.clip(tau*r,0.,6.))/r,0.,dt)
    for _ in range(3):
        move,end=flight(v,time,k,17)
        speed=end[...,0]
        step=np.divide(p[...,0]+move[...,0],speed,out=np.zeros_like(r),where=abs(speed)>1.e-7)
        time=np.clip(time-step,0.,dt)
    return p+flight(v,time,k,21)[0]


def estimate(p, detection, centers, initial, fps=25., *, initial_uv=None, radius=.84,ground=False,
             clear_net=False,marker_sigma=None):
    """Fit alternating free flights. Each residual depends on only two nodes.

    The end of each unconstrained flight must meet the next measured event.
    Finite difference Jacobians are batched using two colours on this chain.
    """
    n = len(initial)
    if marker_sigma is not None and (not ground or initial_uv is None or
                                    not np.isfinite(marker_sigma) or marker_sigma<=0.):
        raise ValueError('A positive pixel uncertainty needs a reviewed floor marker')
    if n < 2 or (np.diff(initial)<4).any():
        raise ValueError("Too few frames between events")
    indices = np.arange(len(detection))
    valid = (detection[:, 2]>.26) & (detection[:, 2]>detection[:, 3]*1.14)
    if initial_uv is None:
        uv = np.stack([np.interp(initial, indices[valid], col[valid]) for col in detection[:, :2].T], -1)
    else:
        uv = np.asarray(initial_uv, float)
        if uv.shape!=(n,2) or not np.isfinite(uv).all() or not 0.<radius<2.:
            raise ValueError('Invalid timing prior')
    if centers.shape!=(n-int(ground),3):
        raise ValueError('Expect one centre per actual stroke')
    x = centers[:, 0] - np.sign(centers[:, 0])*.64
    if ground:
        terminal=floor_point(p,uv[-1])
        x=np.r_[x,terminal[0]]
        centers=np.vstack([centers,terminal])
    estimate = depth_point(p, uv, x)
    estimate[:, 2] = np.clip(estimate[:, 2], .22, 3.1)
    if ground:
        estimate[-1]=terminal
    initial_v = shoot(np.diff(estimate, axis=0), np.diff(initial)/fps)
    seed = np.column_stack([estimate, initial, np.vstack([initial_v, np.zeros(3)]), np.full(n, DRAG)])
    index = np.searchsorted(initial, indices, side='right')-1
    valid &= ((index>=0) & (index<n-1) &
              (np.min(abs(indices[:, None]-initial), axis=1)>.86))
    track = indices[valid]
    j = index[valid]
    scale = np.maximum(.35, detection[track, 2])**.5
    observed = detection[track, :2]

    def residual(params, detail=False):
        nodes = params.reshape(-1, n, 8)
        u = nodes[:, :-1]
        end = nodes[:, 1:]
        time = (track - nodes[:, j, 3])/fps
        delta, _ = flight(nodes[:, j, 4:7], time, nodes[:, j, 7], 21)
        err = court_pixel(p, nodes[:, j, :3]+delta) - observed
        dt = (end[..., 3]-u[..., 3])/fps
        dest = u[..., :3] + flight(u[..., 4:7], dt, u[..., 7], 30)[0]
        if detail:
            return err[0], dest[0]-end[0, :, :3]
        # Smooth heavy-tailed pixel noise, with diminishing influence of
        # spurious detections. Endpoint and time priors use metric units.
        pixel = err * scale[None, :, None]/1.4
        pixel /= np.sqrt(1.+(pixel/3.5)**2)
        velocity = np.linalg.norm(nodes[..., 4:7], axis=-1)
        reach = np.linalg.norm(nodes[..., :3] - centers - np.array([0., 0., .56]), axis=-1)
        prior = np.concatenate([(nodes[..., :3]-estimate)/np.array([.45,.44,.38]),
                                (nodes[..., 3:4]-initial[None, :, None])/.64,
                                (nodes[..., 7:8]-DRAG)/.023,
                                (np.maximum(0., reach-1.55)/.086)[..., None],
                                (np.maximum(0., velocity-82.)/8.)[..., None]], axis=2)
        if marker_sigma is not None:
            # The final point is a measurement on the court plane. Use its
            # two image residuals in place of the loose horizontal reach
            # prior. Its height remains fixed and there is no subsequent arc.
            prior[:,-1,:2]=(court_pixel(p,nodes[:,-1,:3])-uv[-1])/marker_sigma
        terminal = (dest-end[..., :3])/.012
        if clear_net:
            # Only enable on points with confirmed uninterrupted crossings.
            # A near-net turn has ambiguous depth in the single camera view.
            cross=fitted_crossing(u[...,:3],u[...,4:7],dt,u[...,7])
            height=1.549+.026*(cross[...,1]/3.05)**2
            low=np.maximum(0.,height-cross[...,2])/.004
            terminal=np.concatenate((terminal,low[...,None]),axis=-1)
        return np.concatenate([a.reshape(len(nodes), -1) for a in (pixel, terminal, prior)], axis=1)

    # Sparse supports used to expand the two-colour finite difference result.
    ii = np.arange(n)
    width=3+int(clear_net)
    own = np.repeat(np.r_[j, np.arange(n-1), ii], np.r_[np.full(len(j), 2),
                    np.full(n-1, width), np.full(n, 7)])
    other = np.repeat(np.arange(1, n), width)
    rows = np.arange(len(own))
    late = np.arange(2*len(j), 2*len(j)+len(other))
    columns = np.arange(8)
    eps = np.tile(np.array([.00001]*4+[.0001]*3+[.000001]), n)
    colors = np.tile(np.eye(16), (1, (n+1)//2))[:, :8*n]
    def jac(flat):
        val = residual(np.vstack([flat, flat+eps*colors]))
        d = (val[1:]-val[:1]).T
        result = np.zeros((len(own), len(flat)))
        for local, gid in ((rows, own), (late, other)):
            col = gid[:, None]*8+columns
            result[local[:, None], col] = d[local[:, None], col%16]/eps[col]
        return result
    lo = seed.copy()
    hi = seed.copy()
    lo[:, :4] -= [1.25, 1.3, 1.25, radius]
    hi[:, :4] += [1.25, 1.3, 1.25, radius]
    lo[:, 2] = np.maximum(lo[:, 2], .10)
    hi[:, 2] = np.minimum(hi[:, 2], 3.55)
    lo[:, 4:7], hi[:, 4:7] = -180., 180.
    lo[:, 7], hi[:, 7] = .148, .294
    # The terminal node has no outgoing velocity. Freeze unused parameters.
    select = np.arange(8*n-4)
    if ground:
        # The floor height is fixed. Fit the landing time and horizontal
        # position using the last inbound pixels, with no outgoing flight.
        select=select[select!=8*(n-1)+2]
    def unpack(x):
        params=seed.ravel().copy()
        params[select]=x
        return params
    fit = least_squares(lambda x: residual(unpack(x))[0], seed.ravel()[select],
                        bounds=(lo.ravel()[select], hi.ravel()[select]),
                        jac=lambda x: jac(unpack(x))[:, select], x_scale='jac', max_nfev=85,
                        ftol=2.e-7)
    result = unpack(fit.x).reshape(n, 8)
    e, gap = residual(result, True)
    dt = np.diff(result[:, 3])/fps
    crossing = net_intersection(result[:-1, :3], result[:-1, 4:7], dt, result[:-1, 7])
    miss = np.linalg.norm(e, axis=-1)
    stats = dict(n=int(n-1), observations=len(track), median_px=float(np.median(miss)),
                 p90_px=float(np.quantile(miss, .9)), min_net_z=float(np.nanmin(crossing[:, 2])),
                 max_gap=float(np.linalg.norm(gap, axis=-1).max()), nfev=fit.nfev, converged=bool(fit.success))
    strokes=result[:-1] if ground else result
    if marker_sigma is not None:
        delta=court_pixel(p,result[-1,:3])-uv[-1]
        stats.update(marker_sigma_px=float(marker_sigma),marker_error_px=float(np.linalg.norm(delta)))
    outcome={'landing':np.r_[result[-1,:3],result[-1,3]/fps]} if ground else {}
    return dict(xyz=strokes[:, :3], frame=strokes[:, 3], velocity=result[:-1, 4:7],
                drag=result[:-1, 7], net=crossing, measurement_frame=track, error=e,
                end_residual=gap, measurement_arc=j,**outcome), stats


def receive_first(record, fps):
    """Separate a cropped opening flight from contacts at measured frames."""
    dt=-record['frame'][0]/fps
    pos=record['xyz'][0]+flight(record['velocity'][0],dt,record['drag'][0])[0]
    out=dict(record,initial_position=pos,measurement_arc=record['measurement_arc']-1)
    for key in ('xyz','frame','velocity','net','drag','end_residual'):
        out[key]=record[key][1:]
    return out


def incoming_prefix(p,detection,record,fps):
    """Fit the opening flight up to an observed first return after a cut.

    The measured first contact constrains the terminal point. Fit velocity
    using only earlier frames. The initial XYZ seeds the inverse problem for
    the robot. None of the prefix pixels are passed to the live simulator.
    """
    frame=record['frame'][0]
    end=record['xyz'][0]
    before=np.arange(len(detection))<frame-.86
    ids=np.flatnonzero(before & (detection[:,2]>.26) &
                       (detection[:,2]>1.14*detection[:,3]))
    if len(ids)<6 or ids[-1]-ids[0]<5 or fps<=0. or not np.isfinite(end).all():
        raise ValueError('Not enough observations for the incoming flight')
    dt=np.r_[ids,frame]/fps
    def evaluate(v):
        dx=flight(v,dt)[0]
        start=end-dx[-1]
        err=court_pixel(p,start+dx[:-1])-detection[ids,:2]
        return start,err
    w=np.sqrt(np.maximum(.35,detection[ids,2]))
    def residual(v):
        return (evaluate(v)[1]*w[:,None]).ravel()
    v0=np.array([10.*np.sign(end[0]),0.,3.])
    fit=least_squares(residual,v0,loss='soft_l1',f_scale=1.6,bounds=(-120.,120.),x_scale='jac')
    start,err=evaluate(fit.x)
    if (not fit.success or np.median(np.linalg.norm(err,axis=1))>4.
            or not np.isfinite(start).all() or start[2]<=.013 or end[0]*fit.x[0]<=0.):
        raise ValueError('Opening shuttle estimate is inconsistent with the return')
    return dict(record,initial_position=start,
                measurement_frame=np.r_[ids,record['measurement_frame']],
                measurement_arc=np.r_[np.full(len(ids),-1,dtype=int),record['measurement_arc']],
                error=np.vstack([err,record['error']]))


def ground_inputs(meta,corners,landing):
    """Attach one observed floor marker to a training point's labelled turns."""
    from .g1_corpus import split
    events=meta['events']
    turns=corners['corner_frame']
    labels=np.array([(r['start']-meta['original_frame']) for r in events])
    sides=np.array([int(r['location']=='Upper Half') for r in events])
    if (split(meta)!='train' or not len(events) or not np.array_equal(sides,corners['sides'])
            or corners['centers'].shape!=(len(events),3) or turns.shape!=labels.shape
            or corners['corner_uv'].shape!=(len(events),2) or (np.diff(sides)==0).any()
            or not np.isfinite(turns).all() or np.max(abs(turns-labels))>.18*meta['fps']
            or not np.isfinite(landing).all() or not turns[-1]+4.<landing[0]<meta['frames']):
        raise ValueError('Invalid landing, stroke times or split')
    return np.r_[turns,landing[0]],np.vstack([corners['corner_uv'],landing[1:]])


def fit_ground(raw,meta,corners,landing,out,name,incoming=False,clear_net=False,same_side=False,
               marker_sigma=None):
    from hashlib import sha256
    clock,uv=ground_inputs(meta,corners,landing)
    if (len(raw['frame'])!=meta['frames'] or raw['frame'][0]!=meta['original_frame']
            or not np.all(np.diff(raw['frame'])==1) or float(raw['fps'])!=meta['fps']):
        raise ValueError('Recording clock changed')
    record,stats=estimate(raw['camera'],raw['shuttle'],corners['centers'],clock,meta['fps'],
                          initial_uv=uv,radius=1.29,ground=True,clear_net=clear_net,
                          marker_sigma=marker_sigma)
    if same_side:
        if clear_net or len(record['net'])<2 or np.isfinite(record['net'][-1]).all():
            raise ValueError('A reviewed short return must fall before the net')
        record['net']=record['net'][:-1]
        record['same_side']=np.asarray(True)
        stats['same_side']=True
    if clear_net:
        clearance=record['net'][:,2]-(1.537+.026*(record['net'][:,1]/3.05)**2)
        stats.update(net_prior=True,min_clearance_m=float(clearance.min()))
        if not np.all(clearance>0.) or np.any(abs(record['net'][:,1])>3.05):
            raise ValueError('Fitted strokes do not clear the net')
    if (not stats['converged'] or stats['p90_px']>8. or stats['max_gap']>.055
            or not np.isfinite(record['net']).all() or stats['min_net_z']<1.46
            or record['landing'][0]*record['xyz'][-1,0]*(-1. if same_side else 1.)>=0.
            or np.linalg.norm(court_pixel(raw['camera'],record['landing'][:3])-uv[-1])>7.):
        raise ValueError('The observations do not support a clean final flight to ground')
    stats.update(landing=record['landing'].tolist(),ground_marker=landing,
                 observed_shots=len(record['frame']),original_frame=meta['original_frame'])
    if incoming:
        from .g1_corpus import visible_events
        if len(visible_events(meta,True))!=len(record['frame']):
            raise ValueError('Need a lead-in before the first annotated return')
        record=incoming_prefix(raw['camera'],raw['shuttle'],record,meta['fps'])
        lead=record['measurement_arc']<0
        stats.update(incoming_n=int(lead.sum()),initial_position=record['initial_position'].tolist(),
                     incoming_median_px=float(np.median(np.linalg.norm(record['error'][lead],axis=1))))
    out.mkdir(exist_ok=False,parents=True)
    reviewed=dict(meta,landing=stats['landing'],ground_marker=landing,
                  detection_hash=sha256(raw['shuttle'].tobytes()).hexdigest())
    if same_side:
        reviewed['same_side']=True
    (out/(name+'.json')).write_text(json.dumps(reviewed,indent=2,allow_nan=False))
    np.savez_compressed(out/(name+'.npz'),**record,centers=corners['centers'],sides=corners['sides'])
    (out/'fit.json').write_text(json.dumps(stats,indent=2,allow_nan=False))
    print(stats,flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', required=True, type=Path)
    p.add_argument('--fit', required=True, type=Path)
    p.add_argument('--out', required=True, type=Path)
    p.add_argument('--index', type=int, default=71)
    p.add_argument('--incoming',action='store_true',help='Fit the visible incoming prefix before a return')
    p.add_argument('--clear-net',action='store_true',
                   help='Constrain all reviewed over-net strokes in a complete floor-ending point')
    p.add_argument('--same-side',action='store_true',
                   help='Reviewed mishit that fell on the hitter’s half without reaching the net')
    p.add_argument('--observed-floor',type=float,nargs=3,metavar=('FRAME','U','V'),
                   help='Reviewed floor marker. Use --fit with g1_events output.')
    p.add_argument('--marker-sigma',type=float,
                   help='Use a manually observed ground point with this pixel uncertainty')
    cfg = p.parse_args()
    if (cfg.incoming or cfg.clear_net or cfg.same_side or cfg.marker_sigma is not None) and not cfg.observed_floor:
        p.error('Switches for ground-ending points need --observed-floor')
    if cfg.clear_net and cfg.same_side:
        p.error('A short final flight cannot be required to cross the net')
    name = f'point_{cfg.index:03d}'
    raw = np.load(cfg.source/(name+'.npz'))
    meta = json.loads((cfg.source/(name+'.json')).read_text())
    if meta['split'] != 'train':
        raise ValueError('Use training material for reference construction')
    if cfg.observed_floor:
        with np.load(cfg.fit/(name+'.npz')) as corners:
            fit_ground(raw,meta,corners,cfg.observed_floor,cfg.out,name,cfg.incoming,cfg.clear_net,
                       cfg.same_side,cfg.marker_sigma)
        return
    labels = meta['events']
    start = int(raw['frame'][0])
    reviewed = np.array(CHECKED_FRAMES[(7, start)])
    assert len(reviewed) == len(labels)+1
    sides = [int(e['location']=='Upper Half') for e in labels]
    sides.append(1-sides[-1])
    q = np.stack([np.load(cfg.fit/(name+'_'+side+'.npz'))['x'] for side in ['near','far']])
    centers = q[sides, np.rint(reviewed).astype(int), :3]
    record, stats = estimate(raw['camera'], raw['shuttle'], centers, reviewed)
    if (7,start)==(7,23043):
        record=receive_first(record,meta['fps'])
        centers,sides=centers[1:],sides[1:]
        stats.update(opening='in_flight',visible_impacts=len(sides))
    print(json.dumps(stats), flush=True)
    cfg.out.mkdir(exist_ok=False, parents=True)
    np.savez_compressed(cfg.out/(name+'.npz'), **record, centers=centers, sides=sides)
    (cfg.out/(name+'.json')).write_text(json.dumps(stats, indent=2))


if __name__=='__main__':
    main()
