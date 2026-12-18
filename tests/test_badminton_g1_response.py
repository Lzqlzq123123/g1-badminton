import json

import numpy as np
import pytest
import torch


def test_extract_labels_includes_failed_physical_arm_solves_not_untried_goals():
    from supermimic.badminton.g1_response import attempts
    pose=[-3.,0.,1.]
    p=dict(who=0,skill=4,option=1,intents=[
        dict(requested=[2.,-.6,1.],interval=.8),dict(requested=[3.1,.3,1.12],interval=1.1),
        dict(requested=[2.,.1,1.],interval=.65)],net_intervals=[.95,1.1,.88])
    a=dict(side=0,position=pose,incoming=[-2.,0.,-3.],evaluations=[3.1,.00003],
           target=[3.1,.3,1.12],flight=1.1)
    rows=attempts(p,a)
    assert [r['success'] for r in rows]==[False,True]
    assert [r['interval'] for r in rows]==[.95,1.1]
    assert rows[0]['target']==[2.,-.6,1.]
    assert rows[0]['state']==pose+[-2.,0.,-3.]
    with pytest.raises(ValueError):
        attempts(p,dict(a,side=1))
    with pytest.raises(ValueError):
        attempts(p,dict(a,evaluations=[0.,float("nan")]))
    with pytest.raises(ValueError):
        attempts(dict(p,option=2),a)


def test_features_use_observed_shuttle_and_each_proposal_independently():
    from supermimic.badminton.g1_response import encode
    state=torch.tensor([[-2.7,.9,.64,-5.,1.,-5.],[2.7,.9,.65,5.,1.,-5.]])
    source=state[:,:3]-.05
    face=torch.tensor([[.8,0.,.6,7.],[-.8,0.,.6,7.]])
    desired=torch.tensor([[[15.,1.,8.],[4.,-.2,3.]],[[-15.,1.,8.],[-4.,-.2,3.]]])
    x=encode(state,source,face,desired)
    assert x.shape[:2]==(2,2)
    assert torch.isfinite(x).all() and not torch.equal(x[:,0],x[:,1])
    for a in range(2):
        torch.testing.assert_close(encode(state,source,face,desired[:,a]),x[:,a])
    drift=state.clone()
    drift[:,2]+=.07
    assert not torch.equal(x,encode(drift,source,face,desired))


def test_bounded_log_prior_preserves_legal_support_and_zeroes_influence_when_disabled():
    from supermimic.badminton.g1_response import adjust
    x=torch.tensor([[0.,0.,-1.e4]])
    p=torch.tensor([[.001,.7,1.]])
    torch.testing.assert_close(adjust(x,p,0.),x.log_softmax(1))
    y=adjust(x,p,1.4)
    assert y[0,1]>y[0,0]>-6. and y[0,2].exp()==0.
    torch.testing.assert_close(y.exp().sum(),torch.tensor(1.))


def test_fit_needs_disjoint_training_and_validation_rallies(tmp_path):
    from supermimic.badminton.g1_response import partition
    for parent,n in [('a',4),('b',4)]:
        path=tmp_path/parent/'p001'
        path.mkdir(parents=True)
        (path/'metrics.json').write_text(json.dumps(dict(config=dict(seed=n))))
    with pytest.raises(ValueError,match='overlap'):
        partition([tmp_path/'a'],[tmp_path/'b'])
    (tmp_path/'b/p001/metrics.json').write_text(json.dumps(dict(config=dict(seed=85))))
    train,valid=partition([tmp_path/'a'],[tmp_path/'b'])
    assert len(train)==len(valid)==1


def test_prior_uses_flight_derivative_for_the_actual_incoming_position_and_round_trips():
    from supermimic.badminton.g1_response import Response,preference,encode
    x=torch.tensor([[-3.,0.,1.,-4.,0.,-3.]])
    source=x[:,:3]-.035
    face=torch.tensor([[.8,0.,.6,7.]])
    desired=torch.tensor([[[12.,-1.,7.],[6.,.2,3.]]])
    inv=torch.eye(3)[None,None].expand(1,2,-1,-1)*15.
    target=desired-15.*.035
    feat=encode(x,source,face,target)
    model=Response(feat.shape[-1])
    p=model(feat).sigmoid()
    check=Response.load(model.state_dict(),'cpu')
    actual=preference(check,x,source,face,desired,inv)
    torch.testing.assert_close(actual,p)
    assert not actual.requires_grad
