"""Scoring, flight and two-sided policy checks independent of a checkpoint."""
import numpy as np
import pytest
import torch


def test_grass_roots_score_follows_actual_fault_and_location_not_intended_target():
    from supermimic.badminton.g1_tactics import adjudicate
    p=np.array([6.70,-2.59,.013])
    assert adjudicate(0,'ground',p)==0
    assert adjudicate(0,'ground',p+[.001,0.,0.])==1
    assert adjudicate(0,'ground',p+[0.,-.001,0.])==1
    assert adjudicate(0,'ground',-p)==1
    assert adjudicate(1,'net',-p)==0
    assert adjudicate(1,'ground',-p)==1
    assert adjudicate(1,'double_hit',p)==0
    assert adjudicate(1,'fall',p,fallen=[True,False])==1
    assert adjudicate(1,'fall',p,fallen=[True,True]) is None
    assert adjudicate(1,'interrupted',p) is None
    assert adjudicate(0,'end',p) is None


def test_simulated_return_matches_native_forecast_and_net_stop():
    from supermimic.badminton.g1_arcs import arcs
    from supermimic.badminton.video_flight import shoot
    from supermimic.badminton.video_pair import Air
    pts=torch.tensor([[[-3.1,0.,1.05],[-1.7,1.,1.1]],[[3.1,0.,1.05],[1.7,1.,1.1]]])
    leads=torch.tensor([[.32,1.32],[.32,1.32]])
    p=pts[0,0].numpy().copy()
    v=shoot(pts[1,1].numpy()-p,1.45,steps=56)
    states=torch.tensor(np.stack([np.r_[p,v],np.r_[p,v],np.r_[p,18.,0.,.1]]),dtype=torch.float32)
    result=arcs(states,torch.zeros(3,dtype=torch.long),pts,leads,torch.tensor([.02,.6,.01]),.18)
    assert result[0,0]==1. and abs(result[0,1]-1.45)<1.e-4
    np.testing.assert_allclose(result[0,2:8].numpy(),Air(0.,p,v).state(1.45),atol=.00018)
    assert result[1,0]==-1 and result[1,8]==1.
    assert result[2,0]==-1 and result[2,8]==0.
    assert abs(result[2,9])<1.e-5


def test_credit_alternates_across_the_net_and_resets_at_every_point():
    from supermimic.badminton.g1_tactics import alternate_advantage
    r=torch.tensor([[.03],[1.],[-1.]])
    done=torch.tensor([[False],[True],[True]])
    gae=alternate_advantage(r,torch.zeros_like(r),done,torch.ones(1),gamma=1.,lam=1.)
    torch.testing.assert_close(gae,torch.tensor([[-.97],[1.],[-1.]]))
    baseline=torch.tensor([[.1],[-.4],[.6]])
    torch.testing.assert_close(alternate_advantage(r,baseline,done,torch.ones(1),gamma=1.,lam=1.)+baseline,gae)


def test_no_free_point_when_shuttle_is_too_fast_or_over_the_sideline():
    from supermimic.badminton.g1_tactics import point_score
    # columns: receiver index, duration, 6D observation, net success, landing XYZ.
    f=torch.zeros((6,12))
    f[:,0]=torch.tensor([2.,-1.,-1.,-1.,-1.,-1.])
    f[:,8]=torch.tensor([1.,1.,1.,1.,0.,1.])
    f[:,9]=torch.tensor([4.,4.,6.8,-3.,0.,3.])
    f[-1,10]=3.
    pts,done=point_score(f,torch.tensor([0,0,0,1,0,0]))
    torch.testing.assert_close(pts,torch.tensor([0.,1.,-1.,1.,-1.,-1.]))
    assert done.tolist()==[False,True,True,True,True,True]


def test_same_family_prior_shares_mass_across_duplicate_valid_actions():
    from supermimic.badminton.g1_tactics import target_prior
    fam=torch.tensor([[0,0,1,1,2]])
    zones=torch.tensor([[0,0,0,1,0]])
    valid=torch.tensor([[True,True,True,True,False]])
    logits=torch.zeros((1,7))
    preference=torch.zeros((1,7,9))
    preference[0,1,1]=1.
    logp=target_prior(logits,preference,fam,zones,valid)
    p=logp.softmax(-1)
    assert p[0,-1]<1.e-6
    torch.testing.assert_close(p[0,:2],torch.full((2,),.25))
    assert p[0,3]>p[0,2]


def test_near_and_far_actor_observe_opponents_in_independent_facing_frames():
    from supermimic.badminton.g1_tactics import frames
    xy=torch.tensor([[-4.,1.],[4.,-1.]])
    opponent=torch.tensor([[1.6,.8],[-1.6,-.8]])
    own,other=frames(torch.tensor([0,1]),xy,opponent)
    torch.testing.assert_close(own,torch.tensor([[-1.,4.],[-1.,4.]]))
    torch.testing.assert_close(other,torch.tensor([[.8,1.6],[.8,1.6]]))


def test_impact_noise_is_applied_to_racket_before_shuttle_impulse():
    from supermimic.badminton.g1_tactics import launch
    incoming=torch.tensor([[-4.,1.,-1.],[-4.,1.,-1.]])
    out=torch.tensor([[20.,2.,6.],[20.,2.,6.]])
    noise=torch.tensor([[0.,0.,0.,0.],[0.,.01,0.,-.02]])
    actual=launch(incoming,out,noise)
    torch.testing.assert_close(actual[0],out[0])
    assert actual[1,1]>actual[0,1] and actual[1,0]<actual[0,0]


def test_shot_slots_for_a_leap_and_a_lunge_do_not_use_the_same_fixed_timing():
    from supermimic.badminton.g1_tactics import intervals
    assert max(intervals('Jump Smash',4.4,3.1,.32))<.65
    assert min(intervals('Lift',1.7,1.8,1.32))<1.0
    assert max(intervals('High Clear',4.9,4.4,1.49))>1.5


def test_alternating_actors_are_separate_and_never_play_an_illegal_option():
    from supermimic.badminton.g1_tactics import Rivals
    x=torch.randn(18,19)
    model=Rivals(19,9)
    logp=torch.zeros((18,9))
    logp[:,3]=-1.e4
    side=torch.arange(18)%2
    pi,v=model(x,side,logp)
    assert pi.shape==(18,9) and v.shape==(18,)
    assert pi.softmax(1)[:,3].sum()==0.
    before=pi.detach().clone()
    with torch.no_grad():
        model.players[0].head.bias[1]+=1.
    after,_=model(x,side,logp)
    assert (before[::2]-after[::2]).abs().max()>.1
    torch.testing.assert_close(before[1::2],after[1::2])


def test_terminal_legal_bonus_cannot_turn_an_out_ball_into_a_profitable_action():
    from supermimic.badminton.g1_tactics import reward
    score=torch.tensor([-1.,1.,0.,-1.])
    valid=torch.tensor([True,True,True,False])
    bonus=torch.tensor([1.,.4,.8,1.])
    r=reward(score,valid,bonus)
    assert r[1]>r[2]>0.>r[0] and r[3]<0.
    assert r[3]<=r[0]


def test_point_report_identifies_server_and_does_not_count_post_trial_fall_as_point():
    from supermimic.badminton.g1_tactics import point_report
    info=dict(hits=[dict(side=0),dict(side=1)],fault='ground',recovery=[dict(fell=True),dict(fell=False)])
    trace=dict(ball=np.array([[-4.,1.,.013,0.,0.,-1.]]))
    r=point_report(info,trace,0)
    assert r['winner']==1 and r['post_falls']==[True,False]
    assert r['last']==1 and r['opening_receiver']==0
    info.update(hits=[],fault='net')
    assert point_report(info,trace,0)['winner'] is None
    info.update(hits=[],fault='ground')
    assert point_report(info,trace,0)['winner']==1


def test_tournament_clocks_and_openings_are_zero_sum_balanced():
    from supermimic.badminton.g1_match import openers
    fixtures=openers(20,5,7)
    assert len(fixtures)==20 and fixtures==openers(20,5,7)
    for j in range(5):
        assert sum(who==0 and slot==j for who,slot,seed in fixtures)==2
        assert sum(who==1 and slot==j for who,slot,seed in fixtures)==2
    assert len(set(seed for who,slot,seed in fixtures))==20


def test_stance_transitions_limit_the_receiver_without_changing_flight():
    from supermimic.badminton.g1_arcs import arcs
    from supermimic.badminton.video_flight import shoot
    from supermimic.badminton.g1_tactics import transitions
    home=np.array([[[-3.,0.],[-3.,0.],[-2.,0.]],[[3.,0.],[3.,0.],[2.,0.]]])
    finish=home[:,[0,2,0]]
    mask=transitions(home,finish)
    assert mask.shape==(2,4,3)
    assert mask[1,0].tolist()==[True,True,False]
    assert mask[1,1].tolist()==[False,False,True]
    assert mask[0,-1].tolist()==[True,True,False]
    p=np.array([-3.1,0.,1.05])
    z=np.array([1.585,.76,1.2])
    v=shoot(z-p,1.,steps=56)
    states=torch.tensor(np.stack([np.r_[p,v]]*2),dtype=torch.float32)
    pts=torch.tensor(np.stack([[p,p,p],[-p,z,z]]),dtype=torch.float32)
    allowed=torch.tensor(mask[1,:2])
    result=arcs(states,torch.zeros(2,dtype=torch.long),pts,torch.full((2,3),.30),
                torch.tensor([.02,.02]),.18,available=allowed)
    assert result[:,0].tolist()==[1.,2.]
    torch.testing.assert_close(result[0,1:],result[1,1:])


def test_shared_rally_credit_has_no_sign_flip_and_stops_at_the_end_of_a_point():
    from supermimic.badminton.g1_tactics import shared_advantage
    r=torch.tensor([[.2],[.3],[.7],[.6]])
    v=torch.tensor([[.06],[.21],[.31],[.4]])
    done=torch.tensor([[False],[True],[False],[True]])
    a=shared_advantage(r,v,done,torch.tensor([10.]),gamma=1.,lam=1.)
    torch.testing.assert_close(a+v,torch.tensor([[.5],[.3],[1.3],[.6]]))


def test_paired_comparison_assigns_one_strategy_per_arm_and_only_possible_openings():
    from supermimic.badminton.g1_match import strategy,openers
    from types import SimpleNamespace
    args=SimpleNamespace(policy='ppo',near_policy='prior',far_policy=None)
    assert strategy(args,0)=='prior' and strategy(args,1)=='ppo'
    openings=openers(8,5,33,[0,3])
    assert sorted((a,b) for a,b,_ in openings)==sorted([(0,0),(1,0),(0,3),(1,3)]*2)


def test_activity_rewards_successful_measured_receives_instead_of_empty_requests():
    from supermimic.badminton.g1_tactics import activity_credit
    resolved=torch.tensor([False,False,True,False])
    b=torch.ones(4)*.6
    run=torch.tensor([.03,2.5,2.5,.03])
    air=torch.tensor([0.,0.,1.,1.])
    changed=torch.tensor([True,True,True,True])
    score=activity_credit(b,resolved,run,air,changed,1.)
    assert score[1]>score[0] and score[3]>score[0] and score[2]==0.
    same=activity_credit(b,resolved,run,air,changed,0.)
    torch.testing.assert_close(same,torch.tensor([.6,.6,0.,.6]))


def test_training_statistics_distinguish_a_cap_from_a_point():
    from supermimic.badminton.g1_tactics import STATS,summary
    values=torch.zeros((2,len(STATS)))
    for name,v in dict(near=.025,far=.025,length_sum=.4,capped=.0125,finished_sum=1.).items():
        values[:,STATS.index(name)]=v
    out=summary(values)
    assert abs(out['mean_rally']-8.)<1.e-5
    assert abs(out['mean_including_cap']-16.)<1.e-5
    assert abs(out['censored_fraction']-.2)<1.e-5


def test_defensive_lift_can_buy_time_for_landing_after_a_smash():
    from supermimic.badminton.g1_tactics import intervals
    from supermimic.badminton.g1_arcs import arcs
    from supermimic.badminton.video_flight import shoot
    old=intervals('return',3.1,3.1,.32)
    permitted=intervals('return',3.1,3.1,.32,lift=1.738)
    assert old[:2]==permitted[:2] and old[-1]<1.78-.44+.32<permitted[-1]
    assert intervals('Jump Smash',4.4,3.1,.32,lift=1.738)==intervals('Jump Smash',4.4,3.1,.32)
    p=np.array([-3.1,0.,1.05])
    goal=np.array([3.1,0.,1.05])
    v=[shoot(goal-p,t,steps=56) for t in (old[-1],permitted[-1])]
    y=torch.tensor(np.stack([np.r_[p,x] for x in v]),dtype=torch.float32)
    zones=torch.tensor(np.array([[p],[goal]]),dtype=torch.float32)
    result=arcs(y,torch.tensor([0,0]),zones,torch.full((2,1),.32),torch.full((2,),1.34),.19)
    assert result[:,0].tolist()==[-1.,0.]
    assert result[1,8]==1. and abs(float(result[1,1])-1.738)<.01

def test_smash_choices_cover_both_wings_without_a_fixed_return_slot():
    from supermimic.badminton.g1_tactics import blocks
    p=np.array([[3.1,0.,1.05],[1.58,.78,1.2],[3.1,-.55,1.05],
                [4.82,.2,2.1],[3.19,.45,1.05],[3.1,.8,1.05]])
    leads=np.array([.32,.31,.34,1.43,.34,1.20])
    times=np.full((len(leads),3),[.331,.41,.46])
    options=blocks(p,leads,times.reshape(-1))
    np.testing.assert_array_equal(options.reshape(-1,3)[:,2],[1,0,1,0,1,0])
    # A receiver must have time to prepare even when already in position.
    assert not options.reshape(-1,3)[2,0]
    np.testing.assert_array_equal(blocks(-p[::-1],leads[::-1],times.reshape(-1)).reshape(-1,3)[::-1],
                                  options.reshape(-1,3))


def test_resume_point_keeps_opener_and_serve_seed_identical_to_long_batch():
    from supermimic.badminton.g1_match import openers
    import pytest
    for eligible in (None,[0,2,4]):
        a=openers(22,5,2612,eligible)
        assert openers(5,5,2612,eligible,start=11)==a[11:16]
        assert openers(1,5,2612,eligible,start=6)==[a[6]]
    with pytest.raises(ValueError):
        openers(2,5,2612,start=-1)


def test_fast_duration_uses_air_drag_and_limits_required_speed():
    from supermimic.badminton.g1_tactics import quick_durations
    from supermimic.badminton.video_flight import shoot,net_intersection
    p=np.array([[-3.1,0.,1.05],[-4.9,.5,1.73],[-1.58,.76,1.2],[-2.46,-1.86,.69]])
    q=np.array([[3.1,0.,1.05],[3.19,-.47,1.05],[1.58,.76,1.2],[3.1,.4,1.05]])
    t=quick_durations(p,q)
    v=shoot(q-p,t,steps=52)
    net=net_intersection(p,v,t)
    assert np.all(net[:,2]>=1.574+.026*(net[:,1]/3.05)**2)
    assert np.linalg.norm(v,axis=1).max()<28.6
    assert .65<t[0]<.71 and v[0,2]<5. and .54<t[2]<.645
    assert t[-1]>t[0]
    assert t[1]<.86 and v[1,2]<5.
    np.testing.assert_allclose(quick_durations(p*[ -1,-1,1],q*[-1,-1,1]),t,atol=1.e-5)
    with pytest.raises(ValueError):
        quick_durations(p,p)


def test_pace_credit_only_on_measured_returns_with_no_incentive_to_trade_stationary_drives():
    from supermimic.badminton.g1_tactics import pace_credit
    done=torch.tensor([False,False,True,False,False])
    travel=torch.tensor([1.5,1.5,2.,0.,1.5])
    dt=torch.tensor([.67,1.5,.43,.67,.67])
    change=torch.tensor([True,True,True,True,False])
    v=pace_credit(done,travel,dt,change)
    assert v[0]>v[1] and v[0]>v[-1] and v[2]==0
    assert v[3]<v[1] and (v>=0).all()

def test_style_signal_is_relative_to_other_successful_returns_on_the_same_side():
    import torch
    from supermimic.badminton.g1_tactics import relative_style
    side=torch.tensor([0,1,0,1,0,0,1])
    done=torch.tensor([False,False,False,True,False,True,False])
    reward=torch.tensor([-3.,20.,-1.,-1.e4,-2.,10.,22.])
    actual=relative_style(reward,side,done)
    # A match style score of zero is reserved for terminal outcomes or
    # the typical live return. The competitive point signal is separate.
    torch.testing.assert_close(actual,torch.tensor([-1.,-1.,1.,0.,0.,0.,1.]))
    torch.testing.assert_close(relative_style(reward+side.float()*30.-5.,side,done),actual)
    assert actual[~done].sum()==0.
    assert not relative_style(reward,side,~(side==5)).any()
    assert not relative_style(reward[:2],side[:2],done[:2]).any()

def test_public_history_matches_the_nearest_visible_impact_even_for_overlapping_stances():
    from supermimic.badminton.g1_tactics import public_history
    points=torch.tensor([[[1.,0.,.5],[2.,0.,.5],[2.,0.,.5]],
                         [[4.,0.,.5],[5.,0.,.5],[3.,0.,.5]]])
    p=torch.tensor([[1.85,0.,.5],[3.12,0.,.5],[4.99,0.,.5]])
    side=torch.tensor([0,1,1])
    assert public_history(points,side,p).tolist()==[1,2,1]


def test_public_pose_noise_only_changes_the_observation():
    from supermimic.badminton.g1_tactics import public_pose
    x=torch.tensor([[.2,.7,.1,0.],[1.,.1,-1.,.6]])
    before=x.clone()
    assert torch.equal(public_pose(x,0.),x)
    z=public_pose(x,1.)
    assert torch.equal(x,before) and torch.isfinite(z).all() and not torch.equal(x,z)
    with pytest.raises(ValueError):
        public_pose(x,-1.)


def test_tight_credit_uses_legal_projected_ground_and_measured_clearance():
    from supermimic.badminton.g1_touch import tight_mask
    result=torch.zeros((8,14))
    result[:,8]=1.
    result[:,9]=torch.tensor([-1.8,1.98,2.,1.,.8,1.4,1.55,1.7])
    result[3,10]=2.62
    result[4,8]=0.
    result[5,11]=.82
    result[:,12]=torch.tensor([.1,.2,.1,.1,.1,.1,.0,.202])
    assert tight_mask(result).tolist()==[True,True,False,False,False,False,False,False]

def test_chase_reward_uses_completed_receptions_and_opponent_pelvis_shift():
    from supermimic.badminton.g1_tactics import chase_credit
    root=torch.tensor([[[-2.,0.],[-4.5,0.],[-2.,1.]],
                       [[2.,0.],[4.5,0.],[2.,1.]]])
    n=8
    side=torch.tensor([0,0,0,0,1,1,1,1])
    other=torch.tensor([0,0,0,-1,0,0,0,0])
    out=torch.zeros(n,14)
    out[:,0]=torch.tensor([0.,2.,1.,1.,1.,-1.,1.,1.])
    out[:,1]=torch.tensor([.85,.85,.62,.85,.62,.85,.85,1.8])
    done=torch.tensor([False]*6+[True,False])
    credit,observed=chase_credit(root,side,other,out,done)
    assert credit[0]==0 and 0<credit[1]<credit[2]
    assert credit[2]==credit[4] and credit[2]>credit[7]
    assert torch.all(credit[[3,5,6]]==0)
    assert observed.tolist()==pytest.approx([5.,8.5,3.,2.])


def test_chase_credit_empty_batch_of_valid_receptions_is_finite():
    from supermimic.badminton.g1_tactics import chase_credit
    cost,observed=chase_credit(torch.zeros(2,1,2),torch.tensor([0]),torch.tensor([-1]),
                                torch.zeros(1,14),torch.tensor([True]))
    assert cost.item()==0 and torch.equal(observed,torch.zeros(4))


def test_opening_subset_preserves_matching_receivers_when_skills_are_inserted():
    from supermimic.badminton.g1_match import opening_pool,openers
    import pytest
    a=opening_pool([0,1,3,4],[0,1,4])
    b=opening_pool([0,1,2],[0,1,2])
    first=openers(18,5,87154,a)
    other=openers(18,3,87154,b)
    assert [(j,a.index(k),s) for j,k,s in first]==other
    assert opening_pool([0,2],None)==[0,2]
    for bad in [[2,0,2],[-1,2],[0,3],[]]:
        with pytest.raises(ValueError):
            opening_pool([0,2],bad)


def test_a_smash_return_is_defence_and_may_select_a_lift_or_a_drive():
    from types import SimpleNamespace
    from supermimic.badminton.g1_tactics import intervals,proposals
    from supermimic.badminton.athletes import FAMILIES
    for label in ('Drop Shot Return of Smash','Lift Return of Smash','Drive Return of Smash'):
        assert intervals(label,4.7,3.1,.32)==intervals('Lift',4.7,3.1,.32)
        assert intervals(label,4.7,3.1,.32)!=intervals('Jump Smash',4.7,3.1,.32)
    skills=[['dig104_left'],['dig104_right']]
    strokes=[['Drop Shot Return of Smash'],['Lift Return of Smash']]
    xyz=np.array([[[-3.23,-1.67,.78]],[[3.23,-1.67,.78]]])
    models=[SimpleNamespace(court_knots=torch.arange(10.)[:,None].expand(10,2))]*2
    props=proposals(skills,strokes,xyz,np.full((2,1),.65),xyz[:,:,:2],models,quick=True)
    assert props['legal'].any(axis=-1).all()
    assert not (props['family'][props['legal']]==FAMILIES.index('smash')).any()
