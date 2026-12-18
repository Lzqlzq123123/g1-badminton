"""Inference-only averaging of checkpoints within one motor PPO run."""
from __future__ import annotations
import argparse
from pathlib import Path
import torch


def combine(records):
    if len(records)<2:
        raise ValueError('Use at least two successive motor policies')
    last=records[-1]
    iterations=[r['iteration'] for r in records]
    if any(b<=a for a,b in zip(iterations,iterations[1:])):
        raise ValueError('Checkpoints must have increasing iterations')
    required=('hand','base','width','source','clip')
    optional=('out','align','preview','boost','spring','racket','task_gain')
    cfg=last['config']
    for r in records:
        spec=r['config']
        if (any(k not in spec or spec[k]!=cfg.get(k) for k in required)
                or any(spec.get(k)!=cfg.get(k) for k in optional)
                or r['policy'].keys()!=last['policy'].keys()):
            raise ValueError('Incompatible motor policies')
    result={}
    for key,target in last['policy'].items():
        series=[r['policy'][key] for r in records]
        if any(x.shape!=target.shape or x.dtype!=target.dtype or not torch.isfinite(x).all()
               for x in series):
            raise ValueError(f'Invalid parameter {key}')
        if key.startswith(('actor.','drive.')):
            result[key]=torch.stack(series).double().mean(0).to(target.dtype)
        else:
            result[key]=target.clone()
    return dict(config=dict(cfg),policy=result,iteration=iterations[-1],
                averaged_iterations=iterations,inference_only=True)


def save(paths,out):
    if len({p.resolve().parent for p in paths})!=1:
        raise ValueError('All inputs should come from a single run')
    records=[torch.load(p,map_location='cpu',weights_only=True) for p in paths]
    data=combine(records)
    data['components']=list(map(str,paths))
    out.parent.mkdir(parents=True,exist_ok=True)
    with out.open('xb') as f:
        torch.save(data,f)
    print(out,data['averaged_iterations'])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--models',type=Path,nargs='+',required=True)
    p.add_argument('--out',type=Path,required=True)
    opts=p.parse_args()
    torch.set_num_threads(1)
    save(opts.models,opts.out)
