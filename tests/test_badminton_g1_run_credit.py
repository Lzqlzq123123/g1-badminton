"""The tactical critic should reward displacement in available, played time."""
import numpy as np
import pytest
import torch


def test_240ms_profile_measures_net_translation_not_jitter_or_translation_bias():
    from supermimic.badminton.g1_run_credit import profile
    t=np.arange(201)*.01
    flat=np.column_stack([t*0,t*0])
    for xy in [flat,flat+4.,flat+.025*(-1.)**np.arange(201)[:,None]]:
        assert not profile(xy,100).any()
    run=flat.copy();run[:,1]=3.*t
    s=profile(run,100)
    np.testing.assert_allclose(s[0],[1.,1.,1.],atol=1.e-10)
    np.testing.assert_allclose(s[-1],[2.,2.,2.],atol=1.e-10)
    np.testing.assert_allclose(s,profile(run+np.array([-3.,1.]),100),atol=1.e-10)
    with pytest.raises(ValueError):
        profile(run,202)


def make():
    from supermimic.badminton.g1_run_credit import Coverage
    t=np.arange(201)*.01
    r=np.column_stack([t*2.8,t*0])
    stand=r*0.
    return Coverage([[(r,100),(stand,100)],[(stand,100),(r,100)]],'cpu')


def test_first_missing_and_failed_receptions_have_no_activity_reward():
    r=make()
    side=torch.tensor([0,0,1,1])
    before=torch.tensor([-1,1,0,0])
    flight=torch.tensor([[1.,1.],[1.,1.],[-1.,8.],[0.,1.]])
    done=torch.tensor([False,True,True,False])
    credit,stats=r.credit(side,before,torch.ones(4),flight,done)
    assert credit.tolist()==pytest.approx([0.,0.,0.,1.])
    assert stats.tolist()==pytest.approx([1.,1.,1.,1.])


def test_overlap_cannot_pay_twice_and_extra_waiting_dilutes_credit():
    r=make()
    side=torch.tensor([0,0,0,1,0])
    before=torch.tensor([1,1,1,1,1])
    flight=torch.tensor([[1.,1.],[1.,2.],[1.,.8],[1.,1.],[0.,1.]])
    done=torch.zeros(5,dtype=torch.bool)
    reward,stats=r.credit(side,before,torch.ones(5),flight,done)
    assert reward.tolist()==pytest.approx([1.,2./3.,1.,0.,.5],abs=1.e-5)
    # A stationary reception belongs in the denominator.
    assert stats[0].item()==5
    assert torch.all(reward<=1.)


def test_invalid_receptions_do_not_index_mock_or_last_slots():
    r=make()
    flight=torch.tensor([[99.,.61],[-1.,.8],[0.,float('nan')]])
    credit,stats=r.credit(torch.ones(3,dtype=torch.long),torch.zeros(3,dtype=torch.long),
                          torch.ones(3),flight,torch.zeros(3,dtype=torch.bool))
    assert not credit.any() and not stats.any()
