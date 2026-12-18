"""Small offline adjustments when shortening a filmed player's reach for G1.

The strike plan alone changes. Neither the simulation step nor the incident
shuttle is moved. The unmodified observations remain the scoring reference.
"""
import numpy as np


def reshape(t, goal, landing, fps, advance, slack, limit):
    """Allocate a fraction of a frame, then shorten excessive deep exchanges.

    The horizontal drag-only solution estimates the required court depth.
    video_strike subsequently solves full 3-D flight, incoming velocity, arm
    geometry and net clearance. The last ground event is never translated.
    """
    from .video_flight import DRAG

    t, p = np.asarray(t, float), np.asarray(goal, float)
    if not (0. <= advance <= 1.15 and 0. <= slack <= 1. and
            15. <= limit <= 52. and np.isfinite(fps) and fps > 0.):
        raise ValueError("Invalid stance bounds")
    if (p.shape != (len(t), 3) or not np.isfinite(p).all() or not np.isfinite(t).all()
            or not len(t) or t[0] < 0.):
        raise ValueError("Invalid event sequence")
    end = t if landing is None else np.r_[t, landing[3]]
    xyz = p if landing is None else np.vstack((p, landing[:3]))
    intervals = np.diff(end)
    if not np.all(intervals > 0.) or not np.isfinite(xyz).all():
        raise ValueError("Non-increasing stroke times or invalid target")
    norm = np.linalg.norm(np.diff(xyz, axis=0), axis=1)
    # Reserve some of the paddle speed for reversing the incoming flight.
    launch = limit * 1.72 - 3.5
    def reach(dt):
        return np.log1p(launch * dt * DRAG) / DRAG
    pressure = np.clip((norm-reach(intervals)) / .65, 0., 1.)
    delta = np.zeros_like(end)
    delta[1:-1] = pressure[:-1] - pressure[1:]
    if landing is None and len(pressure):
        delta[-1] = pressure[-1]
    bound = np.full_like(end, slack / fps)
    bound[:-1] = np.minimum(bound[:-1], .22 * intervals)
    bound[1:] = np.minimum(bound[1:], .22 * intervals)
    end = end + bound*delta
    capacity = np.minimum(advance+.40, np.maximum(0., np.abs(p[:,0])-.85))
    depth = np.zeros_like(t)
    # Each stroke is also the receiver on the preceding arc. Reuse, rather
    # than add, the step if both arcs ask that player to move forward.
    budget = reach(np.diff(end))**2 - np.sum(np.diff(xyz[:,1:], axis=0)**2, axis=1)
    short = np.abs(np.diff(xyz[:,0])) - np.sqrt(np.maximum(budget,0.))
    for i in np.argsort(-short):
        if short[i] <= 0.:
            break
        pair = slice(i,i+2)
        for _ in range(2):
            need = short[i]-depth[pair].sum()
            free = capacity[pair]-depth[pair]
            if need <= 0. or not np.any(free>0.):
                break
            depth[pair] += np.minimum(free,need/np.count_nonzero(free>0.))
    stride = np.minimum(advance, np.maximum(.74*depth, depth-.40))
    direction = -np.sign(p[:,0])
    return end[:len(t)], direction*stride, direction*np.minimum(.4,depth-stride)


def stance_path(frames, t, sides, step, side):
    """Blend one player's requested offsets with zero endpoint velocities."""
    frames = np.asarray(frames, float)
    select = np.asarray(sides) == side
    when = np.asarray(t)[select]
    requested = np.asarray(step)[select]
    result = np.zeros_like(frames)
    for i,(peak,dx) in enumerate(zip(when, requested)):
        if not dx:
            continue
        pre = min(1.10,peak-when[i-1]) if i else 1.10
        post = min(1.10,when[i+1]-peak) if i+1<len(when) else 1.10
        s = np.clip(np.abs(frames-peak)/np.where(frames<peak,pre,post),0.,1.)
        result += dx * (1.-s**3*(10.+s*(-15.+6.*s)))
    return result
