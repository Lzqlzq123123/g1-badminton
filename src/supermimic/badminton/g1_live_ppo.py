"""Fine-tune G1 shot choices on fresh, audited, two-robot matches.

Each policy action is the full draw of up to three ranked offers and their
placement offsets. The arm solver's later choice among offers is part of the
environment transition. Scoring only the selected option would give an
incorrect importance ratio. Rollouts are complete points from a single
policy version. Keep evaluation openings separate from the training launch.
"""

import argparse
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch

from .g1_benchmark import attribution, check, jump_smash
from .g1_placement import Placement
from .g1_tactics import Rivals


@dataclass
class Batch:
    features: torch.Tensor
    side: torch.Tensor
    game: torch.Tensor
    order: torch.Tensor
    probabilities: torch.Tensor
    prior: torch.Tensor
    returns: torch.Tensor
    displacement: torch.Tensor | None


def action_logprob(logits,order):
    """Plackett-Luce probability of an ordered sample without replacement."""
    if (logits.ndim!=2 or order.ndim!=2 or len(order)!=len(logits)
            or not 1<=order.shape[1]<=3 or torch.any(order[:,0]<0)
            or torch.any(order < -1) or torch.any(order>=logits.shape[1])
            or torch.any((order[:,:-1]<0)&(order[:,1:]>=0))):
        raise ValueError('Invalid choice slate')
    total=logits.new_zeros(len(order))
    used=torch.zeros_like(logits,dtype=torch.bool)
    for j in order.T:
        rows=torch.where(j>=0)[0]
        cols=j[rows]
        if torch.any(used[rows,cols]) or not torch.isfinite(logits[rows,cols]).all():
            raise ValueError('Repeated or unavailable option')
        z=logits[rows].masked_fill(used[rows],-torch.inf)
        total[rows]=total[rows]+logits[rows,cols]-z.logsumexp(-1)
        used[rows,cols]=True
    return total


def reconstruct_prior(probabilities,raw):
    """The fixed categorical prior cancels from the before/after logit delta."""
    return (probabilities.log()-raw).log_softmax(-1)


def placement_latent(model,displacement):
    normalized=displacement/model.bounds
    if not torch.isfinite(normalized).all() or torch.any(normalized.abs()>=1):
        raise ValueError('Outside the invertible placement range')
    return normalized.atanh()


def centered(values,game,side):
    """Use other points by the same player for the action-independent baseline."""
    members=(game[:,None]!=game)&(side[:,None]==side)
    count=members.sum(1)
    if torch.any(count==0):
        raise ValueError('Need multiple independent points per policy')
    return values-(members.to(values.dtype)@values)/count


def crossing_mask(hits,nets):
    times=np.asarray([h['time'] for h in hits])
    net=np.asarray([h['time'] for h in nets])
    which=np.searchsorted(times,net,side='right')-1
    if (not np.isfinite(times).all() or not np.isfinite(net).all() or np.any(np.diff(times)<=0)
            or np.any(which<0) or np.any(np.diff(which)<=0)):
        raise ValueError('A crossing must follow its own physical contact')
    mask=np.zeros(len(times),bool)
    mask[which]=True
    return mask


def delayed_returns(reward,actors,gamma):
    if reward.shape!=(len(actors),2) or not 0.<=gamma<=1.:
        raise ValueError('Invalid point return')
    future=np.zeros(2)
    result=np.empty(len(actors))
    for i in reversed(range(len(actors))):
        future=reward[i]+gamma*future
        result[i]=future[actors[i]]
    return result


def receiver_motion(t,q,start,stop):
    """Score the receiver only between a real crossing shot and its reply.

    The approach can be a turn or a lunge returning near the same location.
    Use measured root motion on this flight, without rewarding a servo spike
    or any movement made before launch or after the next collision.
    """
    from .g1_activity import motion
    i,j=np.searchsorted(t,[start,stop],side='left')
    if j<len(t) and t[j]<=stop:
        j+=1
    if j<=i+1 or t[j-1]-t[i]<.24-1.e-8:
        return 0.
    row=motion(t[i:j],q[i:j],[t[j-1]])
    seconds=t[j-1]-t[i]
    return float(np.clip((.35*row['active_s']+.4*row['fast_s'])/seconds+.25*row['run_ins'],0.,1.))


def evaluate_point(info,audit,samples,gamma,*,movement_bonus=0.):
    """Credit only true contacts, legal crossings and measured receiver motion."""
    if not 0.<=movement_bonus<=.15:
        raise ValueError('Invalid movement bonus')
    who=[r['who'] for r in info['requests']]
    if not who:
        return np.empty(0)
    score=np.zeros((len(who),2))
    # Costs are small compared with the point outcome. Missing a shot
    # yields no contact credit even if an accidental touch rescues play.
    score[np.arange(len(who)),who]=-.09
    winner=info['point']['winner']
    last=[None,None]
    prev=None
    cross=crossing_mask(info['hits'],info['nets'])
    assigned=attribution(info)
    for j,(h,a,(_,k)) in enumerate(zip(info['hits'],audit['strokes'],assigned,strict=True)):
        side=h['side']
        t=samples[f't_{side}']
        idx=np.argmin(abs(t-h['time']))
        if abs(t[idx]-h['time'])>.004:
            raise ValueError('No measured frame at contact')
        pelvis=samples[f'q_{side}'][idx,:2]
        if prev is not None and who[prev]!=side:
            score[prev]+=.055
            if movement_bonus and cross[j-1]:
                amount=receiver_motion(t,samples[f'q_{side}'],info['hits'][j-1]['time'],h['time'])
                score[prev,who[prev]]+=movement_bonus*amount
            if last[side] is not None:
                distance=np.linalg.norm(pelvis-last[side])
                score[prev]+=.092*np.clip((distance-.35)/2.15,0.,1.)
            if jump_smash(h,a['jump']):
                push=a.get('push')
                if push is None:
                    from .g1_audit import propulsion
                    push=propulsion(t,samples[f'load_{side}'],a['jump'])
                score[prev]+=.025+.03*bool(push['bilateral'])
        last[side]=pelvis
        prev=k
        if k is None:
            continue
        if who[k]!=side:
            raise ValueError('Player differs from the physical contact')
        score[k,side]=.015
        if cross[j] and (j+1<len(cross) or winner is None or winner==side):
            score[k,side]+=.125
        if not cross[j] and j+1<len(cross):
            prev=None
    if winner is not None:
        score[-1,winner]+=1.
        score[-1,1-winner]-=1.
    score[-1]-=.45*np.asarray(info['point']['post_falls'],float)
    return delayed_returns(score,who,gamma)


def collect_request(req,width,actions,continuous):
    p=np.array(req['probabilities'],float)
    x=req['features']
    choices=req['intents']
    order=[z['action'] for z in choices]
    if (req['mode']!='ppo' or req['who'] not in (0,1) or not 0<=req['option']<len(choices)
            or not 1<=len(choices)<=3 or len(set(order))!=len(order)
            or len(x)!=width or not np.isfinite(x).all() or p.shape!=(actions,)
            or np.any(p<0.) or not np.isclose(p.sum(),1.,atol=1.e-8,rtol=0.)):
        raise ValueError('Invalid on-policy action')
    for z in choices:
        j=z['action']
        if (not 0<=j<actions or p[j]<=1.e-10 or abs(p[j]-z['probability'])>1.e-8
                or ('placement' in z)!=continuous or not 0.<z['prior']<=1.):
            raise ValueError('Corrupt offer probability or placement')
    pad=3-len(order)
    return (x,req['who'],order+[-1]*pad,p,[z['prior'] for z in choices]+[0.]*pad,
            [z['placement'] for z in choices]+[[0.]*4]*pad if continuous else None)


def on_policy(config,path):
    """An opponent from a different checkpoint cannot supply on-policy samples."""
    return (all(Path(file).resolve()==path.resolve() for file in
                (config['actors'],config.get('far_actors') or config['actors']))
            and all(config.get(k) in (None,'ppo') for k in
                    ('near_policy','far_policy','policy')))


def game_replays(folder,out,rows):
    """Check every service, score change and physical trace, including the last."""
    from .g1_scorecard import review
    card=review(folder,out)
    if not card['completed'] or not rows or len(card['points'])!=len(rows):
        raise ValueError('Require a complete scored game before policy updates')
    for raw,checked in zip(rows,card['points'],strict=True):
        if any(k not in checked or checked[k]!=v for k,v in raw.items()):
            raise ValueError('Game changed during physical audit')


def serve_credit(info):
    """A stance fault is adjudicated after physics. Discard even a long continuation."""
    if info['service']['valid']:
        return True
    if info['point']['fault'] not in ('service_'+info['service']['fault'],'fall'):
        raise ValueError('Unadjudicated serve fault')
    return False


def load_batch(folders,path,config,gamma,*,movement_bonus=0.,score_replays=None):
    inputs=[]
    seen=set()
    data=[]
    if score_replays is not None and len(score_replays)!=len(folders):
        raise ValueError('Need one scorecard directory per scored game')
    for index,folder in enumerate(folders):
        cfg=json.loads((folder/'settings.json').read_text())
        rows=[json.loads(s) for s in (folder/'points.jsonl').read_text().splitlines()]
        if score_replays is not None:
            game_replays(folder,score_replays[index],rows)
        elif len(rows)!=cfg['points']:
            raise ValueError(f'Incomplete match set {folder}')
        for i,row in enumerate(rows,cfg.get('start_point',0)):
            seed=row['seed']
            if seed in seen or i!=row['n'] or seed!=cfg['seed']*10000+i:
                raise ValueError('Duplicate or shuffled opening')
            seen.add(seed)
            name=f'p{i:03d}'
            meta=folder/name/'metrics.json'
            evidence=(folder/(name+'_audit') if score_replays is None
                      else score_replays[index]/name)
            m=json.loads(meta.read_text())
            audit=json.loads((evidence/'metrics.json').read_text())
            if score_replays is not None and not serve_credit(m):
                continue
            check(m,audit,row)
            if not on_policy(m['config'],path) or audit.get('recovery_error',0.)!=0.:
                raise ValueError('Wrong actor checkpoint or inconsistent replay')
            with np.load(evidence/'samples.npz') as samples:
                ref={f'{k}_{s}':samples[f'{k}_{s}'] for k in ('t','q','load') for s in range(2)}
            target=evaluate_point(m,audit,ref,gamma,movement_bonus=movement_bonus)
            for r,u in zip(m['requests'],target,strict=True):
                v=collect_request(r,config['width'],config['actions'],bool(config.get('placement')))
                data.append((*v,seed,u))
            inputs.append(dict(path=str(meta),seed=seed,sha256=sha256(meta.read_bytes()).hexdigest(),
                               contacts=m['contacts'],crossings=m['net_crossings'],
                               requests=len(m['requests']),winner=row['winner']))
    if not data:
        raise ValueError('No on-policy samples')
    x,side,order,p,prior,delta,group,y=zip(*data)
    batch=Batch(torch.tensor(x),torch.tensor(side),torch.tensor(group),torch.tensor(order),
                torch.tensor(np.stack(p),dtype=torch.float64),torch.tensor(prior),torch.tensor(y),
                torch.tensor(delta) if delta[0] is not None else None)
    return batch,inputs


def actor(model,batch):
    # The logger stores the prior before Rivals.forward adds route geometry.
    # Include that frozen term in the policy contribution. A row-wise log
    # normalizer cancels in both reconstruct_prior and the ordered draw.
    zero=torch.zeros_like(batch.probabilities,dtype=batch.features.dtype)
    return model(batch.features,batch.side,zero)[0]


def optimize(model,placement,batch,*,epochs=24,rate=.002,limit=.014):
    """Small clipped PPO update with frozen encoders and fixed placement scales."""
    if not (epochs>0 and 0.<rate<.1 and 0.<limit<=.2):
        raise ValueError('Invalid adaptation settings')
    model.requires_grad_(False)
    heads=[h.head for h in model.players]
    if placement is not None:
        placement.requires_grad_(False)
        heads.extend(h[-1] for h in placement.heads)
    params=[p for h in heads for p in h.requires_grad_(True).parameters()]
    opt=torch.optim.Adam(params,lr=rate)
    rows,columns=torch.where(batch.order>=0)
    actions=batch.order[rows,columns]
    with torch.no_grad():
        z=reconstruct_prior(batch.probabilities,actor(model,batch))
        if not torch.allclose(z[rows,actions].exp(),batch.prior[rows,columns].double(),
                              rtol=2e-4,atol=1e-7):
            raise ValueError('Logged prior and checkpoint disagree')
        if placement is not None:
            latent=placement_latent(placement,batch.displacement[rows,columns])
        a=centered(batch.returns,batch.game,batch.side)
        adv=(a/a.square().mean().clamp_min(1e-6).sqrt()).clamp(-3.,3.)

    def likelihood():
        raw=actor(model,batch)
        logits=(z+raw).masked_fill(batch.probabilities<=1.e-10,-torch.inf)
        lp=action_logprob(logits,batch.order)
        if placement is not None:
            mean,ls=placement(batch.features[rows],batch.side[rows],actions)
            lp=lp.index_add(0,rows,placement.density(mean,ls,latent).double())
        return lp

    with torch.no_grad():
        old=likelihood()

    def stats():
        log_ratio=likelihood()-old
        ratio=log_ratio.exp()
        surrogate=torch.minimum(adv*ratio,adv*ratio.clamp(.84,1.16)).mean()
        kl=(ratio-1.-log_ratio).clamp_min(0.).mean()
        return surrogate,kl

    with torch.no_grad():
        before=float(stats()[0])
    best=before
    accepted=0
    best_weights=[p.detach().clone() for p in params]
    history=[]
    for k in range(epochs):
        objective,kl=stats()
        opt.zero_grad(set_to_none=True)
        (-objective+.35*kl).backward()
        torch.nn.utils.clip_grad_norm_(params,.8,error_if_nonfinite=True)
        opt.step()
        with torch.no_grad():
            effect,shift=map(float,stats())
            history.append(dict(step=k+1,surrogate=effect,kl=shift))
            if shift>limit:
                break
            if effect>best:
                best=effect
                best_weights=[p.detach().clone() for p in params]
                accepted=k+1
    with torch.no_grad():
        for p,x in zip(params,best_weights,strict=True):
            p.copy_(x)
        score,kl=map(float,stats())
    return dict(epochs=accepted,kl=kl,surrogate_change=score-before,history=history)


def run(args):
    torch.set_num_threads(1)
    pack=torch.load(args.checkpoint,map_location='cpu',weights_only=True)
    cfg=pack['config']
    batch,inputs=load_batch(args.source,args.checkpoint,cfg,args.gamma,
                            movement_bonus=args.movement_bonus,
                            score_replays=getattr(args,'score_replays',None))
    seen={p['seed'] for row in pack.get('native_training',[]) for p in row['inputs']}
    if seen.intersection(r['seed'] for r in inputs):
        raise ValueError('Repeated native training opening')
    model=Rivals.restore(cfg['width'],cfg['actions'],pack['model'])
    placement=None
    if pack.get('placement') is not None:
        placement=Placement(cfg['width'],cfg['actions'],cfg['placement'])
        placement.load_state_dict(pack['placement'])
    result=optimize(model,placement,batch,epochs=args.epochs,rate=args.lr,limit=args.limit)
    if not result['epochs']:
        raise ValueError('No bounded improvement on this batch')
    meta=dict(parent=str(args.checkpoint),digest=sha256(args.checkpoint.read_bytes()).hexdigest(),
              points=len(inputs),decisions=len(batch.side),gamma=args.gamma,lr=args.lr,
              contacts=sum(e['contacts'] for e in inputs),inputs=inputs,
              movement_bonus=args.movement_bonus,**result)
    if getattr(args,'score_replays',None):
        meta['scorecards']=[str(p/'scorecard.json') for p in args.score_replays]
        meta['excluded_faults']=[r['seed'] for path in meta['scorecards']
                                 for r in json.loads(Path(path).read_text())['points']
                                 if not r['valid_serve']]
    pack.setdefault('native_training',[]).append(meta)
    pack['model']=model.state_dict()
    if placement is not None:
        pack['placement']=placement.state_dict()
    # The reduced-game optimizer predates these head updates.
    if pack.get('optimizer') is not None:
        pack['optimizer']['state']={}
    args.out.mkdir(parents=True,exist_ok=False)
    (args.out/'update.json').write_text(json.dumps(meta,indent=2,allow_nan=False))
    torch.save(pack,args.out/'actors.tmp')
    (args.out/'actors.tmp').replace(args.out/'actors.pt')
    print(json.dumps({k:v for k,v in meta.items() if k not in ('inputs','history')}))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',required=True,nargs='+',type=Path)
    p.add_argument('--score-replays',type=Path,nargs='+',
                   help='Audit directories for completed games with service and scoring')
    p.add_argument('--checkpoint',required=True,type=Path)
    p.add_argument('--out',required=True,type=Path)
    p.add_argument('--gamma',type=float,default=.94)
    p.add_argument('--movement-bonus',type=float,default=0.,
                   help='Bounded placement credit for inducing a moving return')
    p.add_argument('--epochs',type=int,default=28)
    p.add_argument('--lr',type=float,default=.00058)
    p.add_argument('--limit',type=float,default=.014)
    run(p.parse_args())
