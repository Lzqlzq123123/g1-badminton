import math

import pytest
import torch
import numpy as np

from supermimic.badminton.g1_live_ppo import (
    action_logprob, centered, crossing_mask, delayed_returns, reconstruct_prior, placement_latent,
    collect_request, optimize, Batch,
)


def test_likelihood_includes_all_ranked_options_in_the_order_they_were_drawn():
    p=torch.tensor([[.2,.3,.5],[.2,.3,.5],[.2,.3,.5]],dtype=torch.float64)
    order=torch.tensor([[0,2,1],[2,0,-1],[2,-1,-1]])
    pred=action_logprob(p.log(),order)
    np.testing.assert_allclose(pred.exp(),[.2*.5/.8,.5*.2/.5,.5],atol=1e-9)
    with pytest.raises(ValueError):
        action_logprob(p.log(),torch.tensor([[0,0,-1],[1,-1,-1],[1,2,-1]]))


def test_frozen_prior_and_arm_bias_can_be_removed_and_restored():
    p=torch.tensor([[.25,.75,0.]])
    raw=torch.tensor([[1.,-.2,.5]])
    z=reconstruct_prior(p,raw)
    torch.testing.assert_close((raw+z).softmax(1),p)
    assert torch.isneginf(z[0,2])
    bad=[{'probabilities':[.25,.75,0.],'mode':'prior','who':0,'features':[.3],
          'option':0,'intents':[dict(action=1,probability=.75,prior=.75)]}]
    with pytest.raises(ValueError):
        collect_request(bad[0],1,3,False)
    with pytest.raises(ValueError):
        collect_request(dict(bad[0],mode='ppo',option=1),1,3,False)
    with pytest.raises(ValueError):
        collect_request(dict(bad[0],mode='ppo',probabilities=[.3,.6,.1]),1,3,False)


def test_crossing_and_reward_respect_actual_times_not_next_attempt():
    hits=[dict(time=1.),dict(time=2.),dict(time=3.)]
    assert crossing_mask(hits,[dict(time=1.1),dict(time=2.6)]).tolist()==[True,True,False]
    with pytest.raises(ValueError):
        crossing_mask(hits,[dict(time=.8)])
    with pytest.raises(ValueError):
        crossing_mask(hits,[dict(time=1.2),dict(time=1.4)])
    outcomes=np.array([[.12,.01],[.02,.18],[-1.,1.]])
    # Missed and incidental strokes can produce repeated sides.
    np.testing.assert_allclose(delayed_returns(outcomes,[0,1,1],.9),
                               [.12+.9*.02-.81,.18+.9,1.])
    np.testing.assert_allclose(delayed_returns(np.array([[1.,-1.]]),[0],.9),[1.])


def test_training_baseline_excludes_the_current_point_and_uses_the_same_side():
    g=torch.tensor([0,0,0,1,1,2,2])
    who=torch.tensor([0,0,1,0,1,0,1])
    x=torch.tensor([1.,.3,2.,.2,.55,.6,.75])
    a=centered(x,g,who)
    torch.testing.assert_close(a[:3],torch.tensor([.6,-.1,1.35]))
    with pytest.raises(ValueError):
        centered(x,torch.zeros_like(g),who)


def test_placement_inverse_is_conditional_on_the_actual_action_in_metres_and_seconds():
    from supermimic.badminton.g1_placement import Placement
    p=Placement(2,4,.53)
    x=torch.tensor([[.2,-.1,.7,-.5]])
    torch.testing.assert_close(placement_latent(p,p.displacement(x)),x)
    with pytest.raises(ValueError):
        placement_latent(p,p.bounds[None])


def test_native_update_raises_rewarded_choice_and_does_not_tune_value_network():
    from supermimic.badminton.g1_tactics import Rivals
    torch.manual_seed(2)
    model=Rivals(3,3)
    features=torch.ones(12,3)
    who=torch.tensor([0,1]*6)
    groups=torch.arange(12)//2
    top=torch.tensor([0,0,1,1,2,2]*2)
    returns=(top==0).float()
    logp,value=model(features,who,torch.zeros(12,3))
    prior=torch.full((12,1),1./3.)
    data=Batch(features,who,groups,top[:,None],logp.detach().double().softmax(1),
               prior,returns,None)
    record=optimize(model,None,data,epochs=12,rate=.003,limit=.015)
    post,v=model(features,who,torch.zeros(12,3))
    assert torch.all(post[:,0]>logp[:,0])
    torch.testing.assert_close(value,v)
    assert 0.<record['kl']<=.015 and record['epochs']>0


def test_placement_bonus_looks_only_at_the_opponents_real_run_to_this_shot():
    from supermimic.badminton.g1_live_ppo import receiver_motion
    t=np.arange(1501)*.002
    q=np.zeros((len(t),36))
    q[:,3]=1.
    q[:,0]=2.3*np.clip(t-1.,0.,1.)
    assert receiver_motion(t,q,0.,1.)==0.
    assert receiver_motion(t,q,2.,3.)==0.
    assert receiver_motion(t,q,1.,2.)==pytest.approx(1.)
    q[:,1]=.014*np.cos(100*np.pi*t)
    assert receiver_motion(t,q,0.,1.)==0.
    assert receiver_motion(t,q,1.99,2.)==0.


def test_native_bonus_is_only_for_the_prior_shooter_and_requires_a_crossing(monkeypatch):
    from supermimic.badminton import g1_live_ppo as ppo
    monkeypatch.setattr(ppo,'attribution',lambda info:[('clear',0),('lift',1)])
    monkeypatch.setattr(ppo,'jump_smash',lambda h,j:False)
    info=dict(requests=[dict(who=0),dict(who=1)],
              point=dict(winner=0,post_falls=[False,False]),
              hits=[dict(time=1.,side=0),dict(time=2.,side=1)],nets=[dict(time=1.3)])
    audit=dict(strokes=[dict(jump={})]*2)
    t=np.arange(1501)*.002
    q=np.zeros((len(t),36))
    q[:,3]=1.
    data=dict(q_0=q,t_0=t,q_1=q.copy(),t_1=t)
    data['q_1'][:,1]=2.5*t
    def returns(rate):
        return ppo.evaluate_point(info,audit,data,.95,movement_bonus=rate)
    np.testing.assert_allclose(returns(.08)-returns(0.),[.08,0.])
    info['nets']=[]
    np.testing.assert_array_equal(returns(.08),returns(0.))
    with pytest.raises(ValueError):
        returns(-1.)


def test_scored_game_requires_terminal_verified_result_with_the_exact_inputs(tmp_path,monkeypatch):
    from supermimic.badminton import g1_scorecard
    from supermimic.badminton.g1_live_ppo import game_replays
    folder=tmp_path/'match'
    folder.mkdir()
    out=tmp_path/'evidence'
    rows=[dict(n=0,seed=420000,winner=0,hits=6),dict(n=1,seed=420001,winner=1,hits=9)]
    def fail(*args,**kw):
        return dict(completed=False,points=rows)
    monkeypatch.setattr(g1_scorecard,'review',fail)
    with pytest.raises(ValueError):
        game_replays(folder,out,rows)
    def read(match,audit):
        assert match==folder and audit==out
        return dict(completed=True,points=[dict(r,finished=i==1) for i,r in enumerate(rows)])
    monkeypatch.setattr(g1_scorecard,'review',read)
    game_replays(folder,out,rows)
    for corrupt in [rows[:-1],list(reversed(rows)),[rows[0],dict(rows[1],winner=0)]]:
        with pytest.raises(ValueError):
            game_replays(folder,out,corrupt)


def test_service_fault_cannot_supply_a_shot_choice_for_physical_ppo():
    from supermimic.badminton.g1_live_ppo import serve_credit
    assert not serve_credit(dict(service=dict(valid=False,fault='stance'),requests=[],
                                 point=dict(fault='service_stance')))
    assert not serve_credit(dict(service=dict(valid=False,fault='stance'),requests=[{},{}],
                                 point=dict(fault='service_stance')))
    assert serve_credit(dict(service=dict(valid=True),requests=[{}]))
    with pytest.raises(ValueError):
        serve_credit(dict(service=dict(valid=False,fault='stance'),requests=[{}],
                          point=dict(fault='ground')))


def test_route_bias_is_part_of_the_logged_policy_but_never_the_player_prior():
    from supermimic.badminton.g1_tactics import Rivals
    from supermimic.badminton.g1_live_ppo import actor
    class Routes(torch.nn.Module):
        def forward(self,x,side):
            return x[:,:3]*(1.-2.*side[:,None])
    model=Rivals(4,3)
    model.geometry=Routes()
    x=torch.tensor([[1.,.5,-.9,0.]]*2)
    side=torch.tensor([0,1])
    prior=torch.tensor([[.17,.52,.31],[.45,.17,.38]])
    logp,_=model(x,side,prior.log())
    p=logp.detach().double().softmax(-1)
    batch=Batch(x,side,None,None,p,None,None,None)
    reconstructed=reconstruct_prior(p,actor(model,batch)).exp()
    torch.testing.assert_close(reconstructed,prior.double(),rtol=1.e-5,atol=1.e-8)
