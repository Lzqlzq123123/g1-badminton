"""Audit a paired 2 x 2 policy comparison on unaltered, identical service trials."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path

import numpy as np


def signature(run):
    """The tested weights can vary. The launch and motor settings must agree."""
    cfg={k:v for k,v in run['config'].items()
         if k not in {'actors','far_actors','out'} and v is not None}
    # Exchange uses getattr(args, 'foot_passage', 0.) for older runs.
    # A disabled cost adds no residual, unlike every nonzero setting.
    if cfg.get('foot_passage')==0.:
        del cfg['foot_passage']
    serve={k:run['service'][k] for k in ('server','score','stations','release')}
    first=run['hits'][:1]
    return sha256(json.dumps([cfg,serve,first],allow_nan=False,sort_keys=True).encode()).hexdigest()


def compare(records,base,trial):
    base,trial=str(base),str(trial)
    if base==trial:
        raise ValueError('Two different policies required')
    label={base:'a',trial:'b'}
    groups=defaultdict(dict)
    for r in records:
        if len(r['actors'])!=2 or any(f not in label for f in r['actors']):
            raise ValueError('Unexpected policies')
        match=''.join(label[f] for f in r['actors'])
        pair=groups[r['seed']]
        if match in pair:
            raise ValueError('Repeated policy assignment for the same seed')
        pair[match]=r
    table={k:[] for k in ('aa','ab','ba','bb')}
    excluded=[]
    advantage=[]
    if not groups:
        raise ValueError('No paired results')
    for key,group in sorted(groups.items()):
        if group.keys()!=table.keys():
            raise ValueError(f'Unmatched trial {key}')
        if len({(r['opening'],r['valid_serve']) for r in group.values()})!=1:
            raise ValueError(f'Different serves or physical settings at {key}')
        if not group['aa']['valid_serve']:
            excluded.append(key)
            continue
        for match,row in group.items():
            table[match].append(row)
        winners=[group[match]['winner'] for match in ('ab','ba')]
        advantage.append(None if None in winners else 2*(winners[0]-winners[1]))
    def totals(rows):
        def both(k):
            return [sum(r[k][s] for r in rows) for s in range(2)]
        contacts=[r['hits'] for r in rows]
        return dict(points=len(rows),contacts=sum(contacts),max_contacts=max(contacts,default=None),
                    crossings=sum(r['cross'] for r in rows),
                    over_ten=sum(n>=10 for n in contacts),
                    wins=[sum(r['winner']==s for r in rows) for s in range(2)],
                    falls=sum(r['fault']=='fall' for r in rows),
                    post_falls=sum(any(r['post_falls']) for r in rows),
                    faults=dict(Counter(r['fault'] for r in rows)),
                    shots=dict(sum((Counter(r['shots']) for r in rows),Counter())),
                    coverage_m=both('coverage_m'),decisions=both('decisions'),
                    failures=both('failures'),duration=sum(r['duration'] for r in rows))
    result={k:totals(rows) for k,rows in table.items()}
    wins=[result['ab']['wins'][s]+result['ba']['wins'][1-s] for s in (0,1)]
    valid=len(table['aa'])
    result.update(paired=len(groups),valid_pairs=valid,excluded=excluded,
                  actors=dict(a=base,b=trial),crossplay=dict(decided=sum(wins),wins=wins,
                  undecided=2*valid-sum(wins),challenger_advantage=advantage))
    return result


def audit_row(src,dest,row,seed):
    from .g1_scorecard import audited,check_point
    from .g1_service import advance
    run=json.loads((src/'metrics.json').read_text())
    cfg=run['config']
    if (cfg['cooperate'] or not cfg.get('actors')
            or any(cfg.get(k) not in (None,'ppo') for k in ('near_policy','far_policy','policy'))):
        raise ValueError('Independent PPO actors required')
    report,stamp=audited(src,dest)
    server=run['service']['server']
    before=[0,0]
    before[server]=run['service']['score']
    after=before if row['winner'] is None else list(advance(before,row['winner'])[0])
    logged=dict(row,server=server,before=before,after=after,valid_serve=run['service']['valid'])
    if logged.pop('slot')!=cfg['feed_at']:
        raise ValueError('Opening assignment changed')
    verified=check_point(run,report,logged,row['n'],before,server,seed)
    paths=[]
    with np.load(dest/'samples.npz') as sample:
        for i in (0,1):
            # Integrate at 10 Hz to limit contributions from impact vibrations.
            t=sample[f't_{i}']
            q=sample[f'q_{i}'][:,:2]
            grid=np.r_[np.arange(0.,t[-1],.1),t[-1]]
            xy=np.array([np.interp(grid,t,z) for z in q.T]).T
            paths.append(float(np.linalg.norm(np.diff(xy,axis=0),axis=1).sum()))
    decisions=[sum(d['side']==s for d in run['decisions']) for s in (0,1)]
    failures=[0,0]
    if (row['winner']==row['last'] and row['fault']=='ground' and run['hits']
            and run['hits'][-1]['side']==row['winner']):
        failures[1-row['winner']]=1
    return dict(verified,opening=signature(run),sha256=stamp,decisions=decisions,
                failures=failures,coverage_m=paths,
                actors=[cfg['actors'],cfg.get('far_actors') or cfg['actors']])


def measure(groups,out,base,trial,partial=False):
    """A partial evaluation only uses the intersection of completed seed sets."""
    from .g1_scorecard import save
    out.mkdir(exist_ok=True,parents=True)
    if len(groups)%4 or not groups:
        raise ValueError('Supply a quartet per schedule')
    rows=[]
    for index in range(0,len(groups),4):
        batches=[]
        for path in groups[index:index+4]:
            config=json.loads((path/'settings.json').read_text())
            log=path/'points.jsonl'
            run=[json.loads(s) for s in log.read_text().splitlines()] if log.exists() else []
            if not partial and len(run)!=config['points']:
                raise ValueError(f'Incomplete trials in {path}')
            sequences={}
            for n,r in enumerate(run,config.get('start_point',0)):
                if r['n']!=n or r['seed']!=config['seed']*10000+n or n in sequences:
                    raise ValueError('Bad sequence')
                name=f'p{n:03d}'
                data=audit_row(path/name,out/path.name/name,r,config['seed'])
                sequences[n]=data
                print(path.name,n,data['hits'],data['winner'],flush=True)
            batches.append(sequences)
        complete=set.intersection(*(set(batch) for batch in batches))
        if not partial and any(complete!=set(batch) for batch in batches):
            raise ValueError('Unmatched schedules')
        for n in sorted(complete):
            rows.extend(batch[n] for batch in batches)
    result=compare(rows,base,trial)
    result['partial']=partial
    save(out/('partial.json' if partial else 'summary.json'),dict(result,rows=rows))
    return result


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--groups',nargs='+',type=Path,required=True)
    p.add_argument('--base',type=Path,required=True)
    p.add_argument('--trial',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--partial',action='store_true')
    args=p.parse_args()
    result=measure(**vars(args))
    print(result['valid_pairs'],result['crossplay'],flush=True)


if __name__=='__main__':
    main()
