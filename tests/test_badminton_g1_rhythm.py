"""Audit the source split and the timing information available to each policy."""
import numpy as np
import pytest
import torch


def test_timing_requires_opposing_adjacent_stamps_and_respects_partition():
    from supermimic.badminton.g1_rhythm import observations
    rows=[dict(start=s,end=e,location=loc,label=l)
          for s,e,loc,l in [(12,30,'Upper Half','Short Serve'),
                             (31,54,'Lower Half','Lift Return of Serve'),
                             (55,65,'Upper Half','Jump Smash'),
                             (70,78,'Upper Half','Drive'),
                             (82,100,'Lower Half','Short Serve'),
                             (110,134,'Upper Half','Net Shot'),
                             (490,524,'Lower Half','Lift')]]
    def tag(row,player,family,previous,split='train'):
        return dict(row=row,player=player,family=family,previous=previous,split=split,
                    start_frame=rows[row-1]['start'],source_member='test.csv')
    events=[tag(2,'lin_dan','lift','service'),tag(3,'lee_chong_wei','smash','lift'),
            tag(4,'lee_chong_wei','drive',None),tag(6,'lin_dan','net',None),
            tag(2,'lee_chong_wei','lift','service','holdout')]
    seen=list(observations(events,{'test.csv':rows},{'test.csv':25.}))
    assert len(seen)==4
    assert seen[0]==(0,7,0,.76,.96)
    assert seen[1]==(1,0,1,.96,None)
    assert seen[2]==(1,-1,6,None,None)
    assert seen[3]==(0,-1,2,None,None)


def test_tempo_uses_hand_and_prior_response_without_pulling_to_empty_bins():
    from supermimic.badminton.g1_rhythm import fit,project
    samples=[(0,0,1,1.2,.44),(1,0,1,1.2,.71),
             (0,0,4,.62,1.6),(0,0,1,1.2,.44)]*70
    r=fit(samples)
    fam=np.array([[[1,1,4,4,6]]]*2)
    dt=np.array([[[.44,.71,1.28,1.6,.7]]]*2)
    tempo,incoming=project(r,fam,dt)
    assert tempo.shape==(2,8,1,5)
    assert np.isfinite(tempo).all() and np.isfinite(incoming).all()
    assert tempo[0,0,0,0]>tempo[0,0,0,1]
    assert tempo[1,0,0,1]>tempo[1,0,0,0]
    assert tempo[0,0,0,3]>tempo[0,0,0,2]
    assert tempo[0,0,0,4]==0.
    assert incoming[0,0,round(1.2/.04),1]>incoming[0,0,round(1.2/.04),4]
    with pytest.raises(ValueError):
        fit([(2,0,0,.5,1.)])


def test_contextual_tempo_preserves_validity_and_handles_openings():
    from supermimic.badminton.g1_rhythm import fit,project,apply
    r=fit([(0,7,2,.3,.66)]*50+[(0,7,2,1.4,.66)]*10+[(0,7,6,1.4,.5)]*80)
    fam=np.array([[[2,2,6]]]*2)
    tempo,react=map(torch.from_numpy,project(r,fam,np.array([[[.97,.66,.5]]]*2)))
    i=torch.tensor([0,0])
    raw=torch.log(torch.tensor([[.25,.25,.5]]*2))
    change=apply(tempo,react,i,i,torch.tensor([7,7]),torch.tensor([.3,1.4]),
                 torch.tensor([[2,2,6]]*2))
    assert torch.allclose(change[0],change[1]) # The feed starts at arbitrary times.
    assert change[0,1]>change[0,0]
    valid=torch.tensor([[True,False,True]]*2)
    logp=((raw+change).masked_fill(~valid,-1e4)).log_softmax(1)
    assert logp[0,1].exp()==0. and logp[0].exp().sum().item()==pytest.approx(1.)

def test_identify_observed_landing_and_trajectory_at_both_receivers():
    from supermimic.badminton.g1_rhythm import infer_family
    from supermimic.badminton.athletes import FAMILIES
    # The previous impact is followed by the current player's predicted contact.
    x=torch.tensor([[-4.,0,2.,36.,0,-2.],[-4.,0,1.7,13.,0.,3.],
                    [-1.5,.4,1.1,6.,0.,3.],[-4.,0.,1.7,17.,0.,7.],
                    [-1.5,0.,1.,10.,0.,7.],[-3.5,.5,1.4,12.,0.,3.]])
    dt=torch.tensor([.42,.84,.94,1.3,1.37,.68])
    to=torch.tensor([3.1,1.6,1.5,4.4,4.,3.])
    family=infer_family(x,to,dt)
    assert [FAMILIES[i]for i in family]==['smash','drop','net','clear','lift','drive']
    assert torch.equal(infer_family(x*torch.tensor([-1,1,1,-1,1,1]),-to,dt),family)


def test_fast_short_shot_menu_still_allows_the_opponent_to_advance():
    from supermimic.badminton.g1_tactics import intervals
    ordinary=intervals('Net Shot',1.53,1.72,1.14)
    choices=intervals('Net Shot',1.53,1.72,1.14,rhythm=True)
    assert len(choices)==3 and min(choices)<=.65
    assert .79<choices[1]<1.
    assert max(choices)>1.14+.1
    assert choices!=ordinary

def test_style_credit_counts_only_handed_returned_shots_and_stays_bounded():
    from supermimic.badminton.g1_tactics import Style
    from supermimic.badminton.g1_rhythm import fit
    # Left-hander almost always uses a net stroke, right-hander prefers a lift.
    r=fit([(0,0,2,1.,.8),(1,0,0,1.,1.3)]*90+[(0,0,0,1.,1.2),(1,0,2,1.,.82)]*10)
    style=Style(r,'cpu',rate=.5)
    who=torch.tensor([0,1,0,1,1])
    shots=torch.tensor([0,0,2,2,0])
    done=torch.tensor([False]*4+[True])
    for _ in range(15):
        b=style.credit(who,shots,done)
    assert b[0]<0<b[1] and b[2]>0>b[3]
    assert b[-1]==0. and b.abs().max()<=2.
    assert torch.allclose(style.actual.sum(1),torch.ones(2),atol=2.e-5)
    old=style.actual.clone()
    style.credit(who,shots,torch.ones_like(done))
    torch.testing.assert_close(style.actual,old)
