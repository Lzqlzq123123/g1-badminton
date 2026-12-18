import pytest
import numpy as np
import torch

from supermimic.badminton.g1_impulse import local, launch, label, catalog, Risk


def test_tangents_round_trip_on_both_halves_and_vertical_shot():
    incoming=torch.tensor([[4.,-3.,-1.],[-4.,-3.,-1.],[0.,0.,-4.]])
    target=torch.tensor([[-12.,3.,7.],[12.,3.,7.],[0.,0.,6.]])
    actual=target+torch.tensor([[.6,.2,-.4],[-.6,.2,-.4],[.3,.4,-.1]])
    coords=local(incoming,target,actual)
    torch.testing.assert_close(coords[0],coords[1])
    out=launch(incoming,target,coords)
    torch.testing.assert_close(out,actual)
    torch.testing.assert_close(launch(incoming,target,torch.zeros_like(coords)),target)
    # With an identical perturbation, a different incoming ball produces a
    # different flight. No desired velocity or trajectory in the residual bank.
    assert not torch.allclose(launch(incoming+3.,target,coords),out)


def test_label_uses_forward_contact_no_credits_for_passive_touch():
    aim=dict(side=0,last=124,incoming=[-3.,0.,-1.],outgoing=[8.,-.7,5.])
    hit=dict(side=0,time=1.24003,outgoing=[8.,-.7,5.])
    assert label(aim,[hit])[0]==0
    assert label(aim,[{**hit,'outgoing':[8.,-1.,5.]}])[0]==1
    assert label(aim,[{**hit,'outgoing':[8.,-1.,2.]}])[0]==2
    assert label(aim,[{**hit,'time':.44}])[0]==3
    assert label(aim,[{**hit,'side':1}])[0]==3
    with pytest.raises(ValueError):
        label(aim,[hit,hit])


def test_empirical_errors_exclude_misses_and_never_replace_measurements():
    x=torch.tensor([[0.,0.,0.],[.01,0.,0.],[.13,.02,-.02],[3.,4.,5.]])
    bins=torch.arange(4)
    bank=catalog(x,bins,32)
    assert bank.shape==(4,32,3) and bank[-1].abs().max()==0.
    for j in range(3):
        torch.testing.assert_close(bank[j],x[j].expand(32,3))
    with pytest.raises(ValueError):
        catalog(x,bins*0,32)


def test_no_risk_matches_existing_launch_exactly():
    from supermimic.badminton.g1_response import encode
    state=torch.randn(8,6)
    source=torch.zeros(8,3)
    face=torch.zeros(8,4)
    desired=torch.randn(8,3)
    base=desired+.15
    x=encode(state,source,face,desired)
    net=Risk(x.shape[1],torch.zeros(4,8,3))
    out,live=net.sample(state,source,face,desired,base,0.)
    assert torch.equal(out,base) and live.all()
    with pytest.raises(ValueError):
        net.sample(state,source,face,desired,base,1.1)
