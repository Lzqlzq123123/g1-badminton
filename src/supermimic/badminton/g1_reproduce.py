"""Re-run one native or guided rally from controller inputs and compare traces.

The saved physics output is opened for comparison *after* the second simulation.
Its metrics are used solely to recover the original command line. Use a trusted
local experiment directory with the corresponding policy and plan files.
"""
import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

import numpy as np


def command(config, out, *, limit=None):
    """Turn a single-point config into a checked CLI, ignoring match sequencing."""
    cfg=dict(config, out=str(out))
    if 'plans' in cfg:
        from . import g1_rally as driver
        time_arg='stop'
    else:
        from . import g1_exchange as driver
        time_arg='seconds'
        for k in ('points','opening_slots','start_point'):
            cfg.pop(k,None)
    if limit is not None:
        if not np.isfinite(limit) or limit<=0:
            raise ValueError('Time limit must be positive')
        cfg[time_arg]=min(cfg.get(time_arg) or limit,limit)
    parser=driver.parser()
    flags=[]
    for action in parser._actions:
        key=action.dest
        if key not in cfg or key=='help':
            continue
        v=cfg.pop(key)
        if v is None:
            continue
        if type(v) is bool:
            if action.nargs!=0:
                raise ValueError(f'Expected a value for {key}')
            if v!=action.default:
                flags.append(action.option_strings[0])
            continue
        flags.append(action.option_strings[0])
        flags.extend(map(str, v if isinstance(v,(list,tuple)) else [v]))
    if cfg:
        raise ValueError(f'Unhandled options {sorted(cfg)}')
    parser.parse_args(flags)
    return driver.__name__,flags


def differences(original,fresh):
    result={}
    for k in sorted(set(original.keys())|set(fresh.keys())):
        a,b=original.get(k),fresh.get(k)
        comparable=a is not None and b is not None and a.shape==b.shape
        same=comparable and np.array_equal(a,b,equal_nan=True)
        worst=None
        if comparable and a.dtype.kind in 'iufb' and b.dtype.kind in 'iufb':
            diff=np.abs(a.astype(float)-b.astype(float))
            if np.isfinite(diff).all():
                worst=float(np.max(diff,initial=0))
        result[k]=dict(exact=bool(same),max_abs=worst,
                       original=None if a is None else a.shape,
                       fresh=None if b is None else b.shape)
    return result


def reproduce(source,out,*,limit=None,check=False):
    config=json.loads((source/'metrics.json').read_text())['config']
    module,flags=command(config,out,limit=limit)
    argv=[sys.executable,'-m',module,*flags]
    print(shlex.join(argv),flush=True)
    if check:
        return
    if out.exists():
        raise FileExistsError(out)
    env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',
             MKL_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='',OMP_WAIT_POLICY='PASSIVE')
    subprocess.run(argv,check=True,env=env)
    from .g1_audit import audit
    verified=audit(out,out/'audit')
    info={'source':str(source),'mode':module,'limit_s':limit,
          'contacts':verified['contacts'],'net_crossings':verified['net_crossings'],
          'max_motor_q_error':verified['max_motor_q_error'],
          'max_ball_error':verified['max_ball_error']}
    if limit is None:
        with np.load(source/'pair.npz') as orig,np.load(out/'pair.npz') as new:
            delta=differences(orig,new)
        info['arrays']=delta
        info['exact']=bool(delta) and all(x['exact'] for x in delta.values())
    (out/'comparison.json').write_text(json.dumps(info,ensure_ascii=False,indent=2,allow_nan=False))
    print({k:v for k,v in info.items() if k!='arrays'})
    if info.get('exact') is False:
        raise RuntimeError('The new rollout passed the physics audit but differs from the original. See comparison.json')


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--source',type=Path,required=True)
    cli.add_argument('--out',type=Path,required=True)
    cli.add_argument('--limit',type=float,help='Run only a short diagnostic, no equality claim')
    cli.add_argument('--check',action='store_true',help='Validate arguments and print the command only')
    args=cli.parse_args()
    reproduce(args.source,args.out,limit=args.limit,check=args.check)


if __name__=='__main__':
    main()
