"""Shuttle observations for fixture 7, point 11 (moving low court view).

Use a separate stabilized TrackNet pass. All annotated turns are soft
initialization for inverse flight estimation, never runtime shuttle states.
The last ground contact was outside of the shot and remains an estimate.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from . import g1_sweep as sweep
from .video_flight import court_pixel, estimate, flight


# Local frame clock, u, v in the 640x360 reference. Last row is only a
# prior on the ending flight, from the outgoing angle and direction of chase.
NODES = np.array([
[5.6,343,178],
[24.3,232,183],
[45.3,222,185],
[68.83,121,206],
[122.5,365,88],
[132.6,-14,257],
[151.2,250,141],
[169.6,101,214],
[203.2,477,141],
[227.1,260,-60],
[247.35,455,235],
[274.1,389,79],
[286.35,410,146],
[305,426,164],
[323.3,501,181],
[347,446,248],
[375.2,491,132],
[404.57,370,119],
[434.3,479,79],
[445.8,-112,291]
],float)

# Visible portions after review. Bright lights behind the court generate
# confident false positives in the original unstabilized detector.
INTERVALS = [(6,25),(28,46),(47,55),(118,123),(124,128),(140,151),(154,169),(172,179),(190,206),(229,260),(276,379),(407,408),(426,439)]
LIGHTS = np.array([[145,87],[366,81],[504,45],[119,24],[166,44]])

# Visible blur centroids marked on the source broadcast at display width
# 610. Transform each measurement back to the stabilized camera separately.
STREAKS = [[399,383,2],
    [400,380,24],
    [401,376,43],
    [402,373,67],
    [403,371,94],
    [404,369,121],
    [406,394,75],
    [407,405,46],
    [408,415,24],
    [409,420,11],
    [132,24,235],
    [70,228,96],
    [71,246,17],
    [204,459,88],
    [205,442,52],
    [206,430,28],
    [207,418,1],
    [123,374,63],
    [124,302,89],
    [125,259,106],
    [229,303,9],
    [230,337,35],
    [120,399,8],
    [121,400,25],
    [122,401,42],
    [434,437,80],
    [436,303,115],
    [437,254,127],
    [439,172,147]]


def track(base, video, folder):
    import cv2
    cv2.setNumThreads(1)
    a = np.load(folder/'alignment.npz')
    canvas = []
    for frame,G in zip(sweep.read(video,a['frame']),a['maps'],strict=True):
        frame[61:143,210:403] = 0
        canvas.append(cv2.warpPerspective(frame,np.linalg.inv(G),(1280,720)))
    small = np.stack([cv2.resize(f,(640,360),interpolation=cv2.INTER_AREA)
                      for f in canvas[::7]]).astype(np.float32)
    small[small.sum(axis=-1)<.2,:] = np.nan
    bg = cv2.resize(np.nan_to_num(np.nanmedian(small,axis=0)).astype(np.uint8),(1280,720))
    for f in canvas:
        h = cv2.cvtColor(f,cv2.COLOR_BGR2GRAY)
        edge = cv2.dilate((h==0).astype(np.uint8),np.ones((7,7),np.uint8))
        f[edge==1] = bg[edge==1]
    out = folder/'static'
    out.mkdir(exist_ok=True)
    sweep.find_ball(canvas,base/'weights/tracknet3_fp32.onnx',a['frame'],out)


def review(d,maps,good):
    sel = np.zeros(len(d),bool)
    for a,b in INTERVALS:
        sel[a:b] = True
    close = np.linalg.norm(d[:,None,:2]-LIGHTS,axis=2).min(1)<6.5
    sel &= ~close & good & (d[:,2]>.26) & (d[:,2]>1.14*d[:,3])
    result = d.copy()
    result[~sel,2:] = 0.
    source = sel.astype(np.uint8)
    for i,u,v in STREAKS:
        if good[i]:
            xy = sweep.trans(np.linalg.inv(maps[i]),np.array([u,v])*1280./610.)*.5
            result[i] = [*xy,.62,0.]
            source[i] = 2
    return result,source


def withheld(d):
    """Probe interpolation on arcs with enough data for a separate fit."""
    clock = np.arange(len(d))
    hold = np.zeros(len(d),bool)
    for a,b in zip(NODES[:-1,0],NODES[1:,0],strict=True):
        ids = np.flatnonzero((d[:,2]>.26)&(clock>a+1.)&(clock<b-1.))
        if len(ids)>=6:
            hold[ids[2::5]] = True
    return hold


def solve(raw,meta,readings,centers):
    from .g1_corpus import split
    labels = np.array([e['start']-meta['original_frame'] for e in meta['events']])
    if (split(meta)!='train' or not meta.get('fixture')==7 or meta['index']!=11
            or meta['original_frame']!=19654 or len(labels)+1!=len(NODES)
            or np.max(abs(labels-NODES[:-1,0]))>4 or float(raw['fps'])!=25.):
        raise ValueError('Unrelated broadcast view or timebase')
    def fit(d):
        return estimate(raw['camera'],d,centers,NODES[:,0],25.,
                        initial_uv=NODES[:,1:],radius=1.25,ground=True,clear_net=True)
    hold = withheld(readings)
    partial = readings.copy()
    partial[hold,2:] = 0.
    sample,test = fit(partial)
    ts = np.flatnonzero(hold)
    j = np.searchsorted(sample['frame'],ts,side='right')-1
    move,_ = flight(sample['velocity'][j], (ts-sample['frame'][j])/25.,sample['drag'][j])
    pred = court_pixel(raw['camera'],sample['xyz'][j]+move)
    err = np.linalg.norm(pred-readings[hold,:2],axis=1)
    full,stats = fit(readings)
    count = np.bincount(full['measurement_arc'],minlength=len(labels))
    clearance = full['net'][:,2]-(1.537+.026*(full['net'][:,1]/3.05)**2)
    if (not stats['converged'] or not test['converged'] or stats['p90_px']>8.
            or stats['max_gap']>.055 or not np.isfinite(full['net']).all()
            or not np.all(clearance>0) or (abs(full['net'][:,1])>3.05).any()
            or np.min(count)<2 or len(err)<15 or not np.isfinite(err).all()):
        raise ValueError('Insufficient flight evidence')
    stats.update(landing_observed=False,landing=full['landing'].tolist(),
                 visible_per_arc=count.tolist(),min_clearance_m=float(clearance.min()),
                 interpolation_n=len(err),interpolation_median_px=float(np.median(err)),
                 interpolation_p90_px=float(np.percentile(err,90)))
    full.update(interpolation_frame=ts,interpolation_error_px=err)
    return full,stats


def build(folder,pose,out,solved):
    stem = 'point_011'
    raw = dict(np.load(folder/(stem+'.npz')))
    meta = json.loads((folder/(stem+'.json')).read_text())
    a = np.load(folder/'alignment.npz')
    d = np.load(folder/'static/flight.npz')
    if not all(np.array_equal(raw['frame'],f['frame']) for f in (a,d)):
        raise ValueError('Camera/pose/shuttle clocks do not agree')
    reviewed,source = review(d['shuttle'],a['maps'],a['wide'])
    raw.update(shuttle=reviewed,source=source)
    sides = np.array([int(r['location']=='Upper Half') for r in meta['events']])
    if (np.diff(sides)==0).any():
        raise ValueError('Need alternating hits')
    tracks = np.stack([np.load(pose/f'{stem}_{side}.npz')['x'] for side in ('near','far')])
    centers = tracks[sides,np.rint(NODES[:-1,0]).astype(int),:3]
    record,stats = solve(raw,meta,reviewed,centers)
    meta.update(landing=stats['landing'],landing_observed=False,
                detection_hash=hashlib.sha256(reviewed.tobytes()).hexdigest())
    # Keep the original shot labels, adding the two visually confirmed
    # airborne overheads. They are never counted as physical jumps here.
    for i in (4,18):
        meta['events'][i]['aerial'] = True
    out.mkdir(parents=True,exist_ok=False)
    solved.mkdir(parents=True,exist_ok=False)
    for directory in (out,solved):
        (directory/(stem+'.json')).write_text(json.dumps(meta,indent=2,allow_nan=False))
    np.savez_compressed(out/(stem+'.npz'),**raw)
    np.savez_compressed(solved/(stem+'.npz'),**record,centers=centers,sides=sides)
    (solved/'fit.json').write_text(json.dumps(stats,indent=2,allow_nan=False))
    print(stats)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--track-base',type=Path)
    p.add_argument('--pose',type=Path)
    p.add_argument('--out',type=Path)
    p.add_argument('--flight',type=Path)
    args = p.parse_args()
    if args.track_base:
        track(args.track_base,args.track_base/'m07_full.mp4',args.source)
    if args.pose and args.out and args.flight:
        build(args.source,args.pose,args.out,args.flight)
    elif not args.track_base:
        p.error('Specify --pose, --out, and --flight for the inverse flight fit')
