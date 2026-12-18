"""Inference-only averaging of compatible SuperMimic residual PPO checkpoints."""
from __future__ import annotations

from pathlib import Path

import torch
from torch import nn


def signature(c):
    return (c['hand'],str(c['base']),c['width'],c.get('align',False),c.get('preview',False),
            bool(c.get('spring')),bool(c.get('racket')),c.get('task_gain',0.),c.get('boost',False),
            bool(c.get('sole')))


def combine(records,weights,mode):
    """Keep actor compatibility and omit optimizer, samplers, and RNG states."""
    w=torch.as_tensor(weights,dtype=torch.float64)
    if (mode not in ('actions','weights') or len(records)<2 or w.shape!=(len(records),)
            or not w.isfinite().all() or not (w>0).all() or not torch.isfinite(w.sum())):
        raise ValueError('Need positive finite weights for each policy')
    w=w/w.sum()
    c=records[0]['config']
    if any('policy' not in r or signature(r['config'])!=signature(c) for r in records):
        raise ValueError('The motor policies do not share an observation and command space')
    fields=('base','hand','width','align','preview','spring','racket','task_gain','boost','experts','sole',
            'takeoff_expert','run_expert')
    out=dict(config={key:c[key]for key in fields if key in c},mode=mode,weights=w.tolist(),
             iterations=[int(r['iteration'])for r in records],inference_only=True)
    if mode=='actions':
        out['members']=[dict(policy=r['policy'],experts=r['config'].get('experts',0))
                        for r in records]
        return out
    state=records[0]['policy']
    if any(set(r['policy'])!=set(state)for r in records):
        raise ValueError('Parameter averaging requires identical network architectures')
    merged={}
    for name,tensor in state.items():
        params=[r['policy'][name]for r in records]
        if any(a.shape!=tensor.shape or a.dtype!=tensor.dtype for a in params):
            raise ValueError('Incompatible motor tensors')
        if tensor.is_floating_point():
            merged[name]=sum(k*a.double() for k,a in zip(w,params,strict=True)).to(tensor.dtype)
        elif all(torch.equal(a,tensor) for a in params):
            merged[name]=tensor.clone()
        else:
            raise ValueError('Non-floating state buffers differ')
    return dict(out,policy=merged)


class Pool(nn.Module):
    def __init__(self,nets,weights):
        super().__init__()
        self.nets=nn.ModuleList(nets)
        self.register_buffer('weights',torch.tensor(weights,dtype=torch.float32))

    def predict(self,x):
        commands=torch.stack([net.predict(x)for net in self.nets])
        return torch.einsum('j,j...->...',self.weights,commands)


def load_actor(record):
    from .motor_ppo import Residual
    cfg=record['config']
    def restore(weights,experts):
        net=Residual(cfg['width'],boost=cfg.get('boost',False),experts=experts,
                     takeoff='takeoff.net.0.weight' in weights,run='run.net.0.weight' in weights)
        net.load_state_dict(weights)
        return net.eval()
    if record.get('mode')=='strike':
        from .motor_strike import Composed,Strike
        runner=restore(record['frozen'],cfg.get('experts',0))
        strike=Strike(cfg['width'],cfg['hand'])
        strike.load_state_dict(record['strike'])
        return Composed(runner,strike).eval().requires_grad_(False)
    if record.get('mode')=='actions':
        nets=[restore(r['policy'],r['experts'])for r in record['members']]
        return Pool(nets,record['weights']).eval()
    return restore(record['policy'],cfg.get('experts',0))


def export(files,weights,mode,out):
    records=[torch.load(file,map_location='cpu',weights_only=True) for file in files]
    result=combine(records,weights,mode)
    result['sources']=[str(Path(file).resolve())for file in files]
    load_actor(result)
    out.parent.mkdir(parents=True,exist_ok=True)
    with out.open('xb')as f:
        torch.save(result,f)
