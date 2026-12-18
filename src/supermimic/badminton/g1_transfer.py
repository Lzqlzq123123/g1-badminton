"""Learn a common response model, then transfer it to named training matches."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from fractions import Fraction
import hashlib
import json
from pathlib import Path

import torch

from .athletes import FAMILIES
from .g1_sequence import STEPS,SERVE,TRAIN,metrics,restore,samples,tensors,tilt,train


TYPE={'serve':'serve','net lift':'lift','clear':'clear','drive':'drive','kill':'smash',
      'block':'block','net shot':'net','cross-court net shot':'net','drop shot':'drop'}
SOURCE=('https://huggingface.co/datasets/iLearn-Lab/Finebadminton-20K/resolve/'
        '72cae601e08c83ee8ec7e19f8fd7850e9158af7d/')


def classify(data):
    """Avoid classifying a high net put-away as an overhead smash."""
    role=data.get('hit type')
    if role=='push shot':
        return 'lift' if 'flat lift' in data.get('subtype',[]) else None
    return TYPE.get(role)


def generic(rallies):
    """Only history before this strike, with no assigned athlete or future interval."""
    seen=set()
    records=[]
    for rally in rallies:
        key,fps=rally['video'],float(rally['fps'])
        if not 20.<=fps<=60.:
            raise ValueError('Invalid annotation clock')
        sequence=[]
        last=None
        for hit in rally['hitting']:
            info=hit.get('Foundational Actions Level',{})
            kind=classify(info)
            who=info.get('hitter')
            t,end=hit.get('start_frame'),hit.get('end_frame')
            if type(t) is int:
                if (key,t) in seen:
                    raise ValueError('Duplicate general training strike')
                seen.add((key,t))
            if not kind or who not in ('top','bottom') or type(t) is not int:
                sequence=[]
                last=None
                continue
            if kind=='serve':
                sequence=[]
            elif last is not None:
                p,a,b,code=last
                dt=(t-a)/fps
                if p!=who and -4<=t-b<=36 and .16<=dt<=2.4:
                    sequence=(sequence+[(code,dt)])[-STEPS:]
                    records.append((key,None,FAMILIES.index(kind),sequence))
                else:
                    sequence=[]
            code=SERVE if kind=='serve' else FAMILIES.index(kind)
            if type(end) is int and end>t:
                last=who,t,end,code
            else:
                last=None
                sequence=[]
    return records


def archive(folder):
    index=json.loads((folder/'index.json').read_text())
    if index.get('revision')!=SOURCE or len(index['files'])!=70:
        raise ValueError('Expected the verified 20K annotation release')
    rallies=[]
    for file in index['files']:
        path=folder/Path(file['path']).name
        raw=path.read_bytes()
        if (hashlib.sha256(raw).hexdigest()!=file['sha256'] or
                hashlib.sha1(f'blob {len(raw)}\0'.encode()+raw).hexdigest()!=file['oid']):
            raise ValueError('Changed annotation file')
        matches=json.loads(raw)
        if any(r['video']!=path.name.split('_')[0]+'.mp4' for r in matches):
            raise ValueError('Invalid full-match ID')
        rallies.extend(matches)
    shots=[h for r in rallies for h in r['hitting']]
    if (len(rallies),len(shots))!=(2066,20757):
        raise ValueError('Incomplete public data')
    names={''.join(str(h.get('player','')).lower().split()) for h in shots}
    if names&{'lindan','danlin','leechongwei','chongweilee'}:
        raise ValueError('Check fixture overlap before pretraining')
    rows=generic(rallies)
    return rows,dict(revision=SOURCE,files=len(index['files']),rallies=len(rallies),
                     raw=len(shots),used=len(rows),counts=dict(Counter(FAMILIES[x[2]] for x in rows)),
                     excluded=dict(Counter(str(h['Foundational Actions Level']['hit type'])
                         for h in shots if not classify(h['Foundational Actions Level']))))


def partial_tilt(logp,scores,family,weight):
    """Keep the existing block mass. The named set cannot label that class."""
    if not weight:
        return logp
    block=FAMILIES.index('block')
    skip=family==block
    # Distribute only the non-block mass, preserving all masked-out actions.
    allowed=(logp>=-100.)&~skip
    rest=logp.masked_fill(~allowed,-1.e4)
    total=torch.logsumexp(rest,1,keepdim=True)
    target=scores.clone()
    target[:,block]=-1.e4
    revised=tilt(rest-total,target,family,weight)+total
    return torch.where(allowed,revised,logp)


def pretrain(data,seed,epochs):
    model,_=train(data,seed,[epochs],anonymous=True)
    return model.state_dict()


def individual(root,metadata,split):
    from .fine_intent import parse_fine
    events,_=parse_fine(root)
    clocks=json.loads(metadata.read_text())
    rates={k:float(Fraction(v['r_frame_rate'])) for k,v in clocks.items()}
    rows={}
    for name in sorted({e['source_member'] for e in events if e['split']==split}):
        with (root/'source'/'fine_badminton'/name).open() as f:
            rows[name]=list(csv.DictReader(f))
    return samples(events,rows,rates,split=split)


def fit(root,metadata,folder,out,baseline,seed=181204):
    torch.set_num_threads(1)
    out.mkdir(parents=True,exist_ok=False)
    data,note=archive(folder)
    print(json.dumps(note),flush=True)
    initial=pretrain(data,seed+100,18)
    torch.save(dict(state=initial,pretrained=note),out/'general.pt')
    named=individual(root,metadata,'train')
    grid=[4,8,13,20,29,43,59]
    fixtures=sorted(set(x[0]for x in named))
    if set(fixtures)!=TRAIN:
        raise ValueError('Incomplete player training split')
    validation=[]
    outputs={e:[] for e in grid}
    for j,name in enumerate(fixtures):
        train_rows=[r for r in named if r[0]!=name]
        test_rows=[r for r in named if r[0]==name]
        _,p=train(train_rows,seed+1+j,grid,test_rows,initial=initial)
        validation.extend(test_rows)
        for e in grid:
            outputs[e].append(p[e])
        print(name,len(train_rows),len(test_rows),flush=True)
    cross={e:metrics(validation,torch.cat(p)) for e,p in outputs.items()}
    best=min(grid,key=lambda e:cross[e]['both']['nll'])
    full,_=train(named,seed,[best],initial=initial)
    info=dict(pretrained=note,train=len(named),seed=seed,fixtures=fixtures,
              validation=cross,epochs=best,partial=True)
    model=dict(version=1,fixtures=fixtures,state=full.state_dict(),partial=True,pretrained=note)
    torch.save(model,out/'sequence.pt')
    # Freeze the epoch and weights before opening the independent fixture.
    held=individual(root,metadata,'holdout')
    if {x[0] for x in held}!={'match06.csv'}:
        raise ValueError('Mismatched independent fixture')
    h,side,_=tensors(held)
    original=torch.load(baseline,map_location='cpu',weights_only=True)
    info['holdout']={}
    with torch.no_grad():
        for name,record in [('original',original),('transfer',model)]:
            lp=restore(record,'cpu')(h,side).log_softmax(1)
            info['holdout'][name]=metrics(held,lp)
    (out/'metrics.json').write_text(json.dumps(info,allow_nan=False,indent=2))
    print(json.dumps(dict(epoch=best,validation=cross[best],holdout=info['holdout'])),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('root','metadata','folder','out','baseline'):
        p.add_argument('--'+name,type=Path,required=True)
    fit(**vars(p.parse_args()))
