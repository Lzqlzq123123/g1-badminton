"""Count environment transitions along a residual policy's own branch.

A resumed update can change both world count and horizon. Never multiply
the previous update counter by the new batch size, or include sibling runs.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def decisions(config,iteration):
    total=0
    seen=set()
    cfg=config
    hand=config['hand']
    while True:
        start=cfg['initial']
        if (cfg['hand']!=hand or not 0<=start<=iteration<=start+cfg['iterations']
                or cfg['worlds']<1 or cfg['horizon']<1):
            raise ValueError('Inconsistent resume count, hand or rollout dimensions')
        total+=(iteration-start)*cfg['worlds']*cfg['horizon']
        if start==0:
            return total
        if cfg.get('initial_decisions') is not None:
            baseline=cfg['initial_decisions']
            if type(baseline) is not int or baseline<0:
                raise ValueError('Invalid parent transition count')
            return baseline+total
        if not cfg.get('resume'):
            return None
        parent=Path(cfg['resume']).resolve().parent/'config.json'
        if parent in seen:
            raise ValueError('Cycle in rollout history')
        if not parent.is_file():
            return None
        seen.add(parent)
        iteration=start
        cfg=json.loads(parent.read_text())


def report(folder):
    cfg=json.loads((folder/'config.json').read_text())
    lines=(folder/'train.jsonl').read_text().splitlines()
    row=json.loads(lines[-1])
    i=row['iteration']
    batch=cfg['worlds']*cfg['horizon']
    return dict(run=folder.name,hand=cfg['hand'],initial=cfg['initial'],iteration=i,
                updates=i-cfg['initial'],worlds=cfg['worlds'],horizon=cfg['horizon'],
                elapsed_s=row['elapsed_s'],new_decisions=(i-cfg['initial'])*batch,
                decisions=decisions(cfg,i),logged_decisions=row.get('decisions'),
                batch=batch,overflow=row.get('overflow'))


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('runs',type=Path,nargs='+')
    ap.add_argument('--out',type=Path)
    args=ap.parse_args()
    rows=[report(p) for p in args.runs]
    payload=json.dumps(rows,ensure_ascii=False,indent=2,allow_nan=False)
    print(payload)
    if args.out:
        args.out.write_text(payload+'\n')
