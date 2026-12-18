import json
import numpy as np
import pytest
import torch


def example(n=64):
    from supermimic.badminton.g1_duel_style import features
    t=torch.arange(5)[None,:,None]/4.
    start=torch.tensor([-2.,-.5])
    path=(start+torch.tensor([-2.7,1.6])*t).expand(n,-1,-1).clone()
    hitter=torch.tensor([[3.6,-1.]]).expand(n,-1).clone()
    dt=torch.ones(n)
    who=torch.arange(n)%2
    kind=who+1
    return features,path,hitter,dt,kind,who


def test_features_use_court_rotation_without_reflecting_racket_hands():
    f,q,h,t,a,_=example()
    ref=f(q,h,t,t,a)
    torch.testing.assert_close(f(-q,-h,t,t,a),ref)
    assert not torch.equal(f(q*torch.tensor([1.,-1.]),h,t,t,a),ref)
    assert not torch.equal(f(q,h,t*.7,t,a),ref)
    assert not torch.equal(f(q,h,t,t,1-a+2),ref)
    assert not torch.equal(f(q,h+.4,t,t,a),ref)
    assert not torch.equal(f(q[:,[0,2,1,3,4]],h,t,t,a),ref)
    assert torch.isfinite(f(q,h,t,t*0.,a)).all()


def test_training_is_masked_and_uses_separate_players_with_exact_resume():
    from supermimic.badminton.g1_duel_style import Discriminator
    f,q,h,t,a,side=example()
    real=f(q,h,t,t,a)
    fake=f(q[:,0:1].expand_as(q),h,t,t,a)
    critic=Discriminator(real,side,seed=6)
    ok=torch.arange(len(side))%3!=1
    before=critic.score(side,real,ok)
    assert not before[~ok].any()
    assert not before.requires_grad
    assert critic.fit()['duel_samples']==int(ok.sum())
    for i in range(45):
        r=critic.score(side,fake,ok)
        assert not r[~ok].any() and torch.isfinite(r).all()
        stats=critic.fit()
    assert stats['duel_real']>stats['duel_fake']+.4
    mixed=torch.where((torch.arange(len(side))%4<2)[:,None],real,fake)
    model=Discriminator(real,side,seed=7)
    model.restore(critic.save())
    a=critic.score(side,mixed,ok)
    b=model.score(side,mixed,ok)
    torch.testing.assert_close(a,b)
    for j in [0,1]:
        assert a[ok&(side==j)].mean().item()==pytest.approx(0.,abs=1.e-5)
        assert a[ok&(side==j)&(torch.arange(len(side))%4<2)].mean()>0.
    assert a.abs().max()<=1.
    assert critic.fit()==pytest.approx(model.fit(),abs=1.e-6)
    assert not critic.score(side,mixed,ok&False).any()
    state=[p.detach().clone() for p in critic.net.parameters()]
    assert critic.fit()['duel_samples']==0
    assert all(torch.equal(p,b)for p,b in zip(critic.net.parameters(),state,strict=True))
    with pytest.raises(ValueError):
        Discriminator(real+1.,side).restore(critic.save())


def test_hitter_given_only_its_own_training_triplets(tmp_path):
    from supermimic.badminton.g1_duel_style import demonstrations
    doc=dict(near='lin_dan',far='lee_chong_wei',original_frame=10,split='train',fps=25,
             events=[dict(row=i,start=10+25*i,end=28+25*i,location=('Lower Half','Upper Half')[i%2],
                          label=label) for i,label in enumerate(('High Clear','Jump Smash','Drive','Drop Shot'))])
    name=tmp_path/'point_002'
    name.with_suffix('.json').write_text(json.dumps(doc))
    (tmp_path/'point_003.json').write_text(json.dumps(dict(doc,split='test')))
    for k,side in enumerate(('near','far')):
        xy=np.stack([np.linspace(-2.,-4.,165),np.linspace(-1.,2.,165)],axis=1)*(1.-2*k)
        np.savez(tmp_path/f'point_002_{side}.npz',x=xy)
    x,who=demonstrations(tmp_path)
    assert who.tolist()==[1,0] and len(x)==2
    assert torch.isfinite(x).all()
    assert x[:,-7:].argmax(1).tolist()==[1,6]
    (tmp_path/'point_003.json').write_text(json.dumps(doc))
    with pytest.raises(ValueError,match='duplicate'):
        demonstrations(tmp_path)
