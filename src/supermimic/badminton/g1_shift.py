"""Exploit translation symmetry of the flat training floor for stationary skills.

This is an offline preparation step. Only the independent training rollout
starts at the new stance. Live rallies must still reach it with joint torques.
"""
from pathlib import Path
import json
import numpy as np


def lane(plan,metrics,y):
    home = metrics['home']
    if (not np.array_equal(home,metrics.get('finish_home',home)) or
            not np.isfinite(y) or abs(y)>2.59):
        raise ValueError('Expected a stationary stance within court bounds')
    i = metrics['lead']
    hits = plan['hits']
    if (not np.array_equal(np.flatnonzero(hits[:,0]),[i]) or
            not np.allclose(hits[i,1:4],metrics['point'],atol=1.e-8,rtol=0.)):
        raise ValueError('Expected one matching skill contact')
    delta = y-home[1]
    point = list(metrics['point'])
    point[1] += delta
    if abs(point[1])>2.59 or not np.isfinite(point).all():
        raise ValueError('Strike outside the singles court')
    out = {k:v.copy() for k,v in plan.items()}
    out['q'][:,1] += delta
    out['hits'][i,2] = point[1]
    return out,dict(metrics,home=[home[0],y],finish_home=[home[0],y],point=point)


def place(source,dest,y):
    from .g1_ddp import Model
    from .g1_stop import certify
    from .mimic_motor import build
    source,dest = Path(source),Path(dest)
    m = json.loads((source/'metrics.json').read_text())
    model,_,motor = build(m['hand'])
    with np.load(source/'control.npz') as data:
        out,meta = lane(data,m,y)
    error = certify(Model(model,motor,1),out)
    meta['lane'] = dict(source=source.name,delta=y-m['home'][1],open_loop_error=error)
    dest.mkdir(parents=True,exist_ok=False)
    np.savez_compressed(dest/'control.npz',**out)
    (dest/'metrics.json').write_text(json.dumps(meta,indent=2,allow_nan=False))
    return error
