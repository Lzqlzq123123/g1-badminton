import pytest
import torch

from supermimic.badminton import motor_sprint as sprint


def trial(n=90):
    q=torch.zeros((n,36))
    q[:,0]=torch.arange(n)*.06
    q[:,2]=.72
    q[:,3]=1.
    feet=torch.tensor([.19,.12,.10,-.19,-.12,.04]).repeat(n,1)
    feet[:,[0,3]]+=q[:,0:1]
    return q,feet.reshape(n,2,3)


def test_clip_ends_and_pauses_do_not_create_sprints():
    q,feet=trial()
    q[:,0]=0.
    feet[:,:,:2]=.1
    q[45:,0]=9.
    last=torch.tensor([44]*45+[89]*45)
    profile=sprint.goals(q,feet,last)
    assert profile.shape==(90,10) and torch.isfinite(profile).all()
    assert profile[:,:4].abs().max()==0
    assert profile[:,4].max()==0
    with pytest.raises(ValueError):
        sprint.goals(q,feet,last-1)


def test_directional_pace_prior_prefers_a_real_court_sprint_and_leg_motion():
    q,feet=trial()
    last=torch.full((len(q),),len(q)-1)
    g=sprint.goals(q,feet,last)
    idx=slice(15,50)
    torch.testing.assert_close(g[idx,0],torch.full((35,),3.),atol=.0001,rtol=0.)
    assert (g[idx,4]>.75).all()
    def score(x,y=0.,hide=False,flip=False,late=0.):
        v=torch.zeros((len(q),35))
        v[:,0]=x
        v[:,1]=y
        f=feet.clone()
        if hide:
            f[:,1]=f[:,0]
        if flip:
            f=f.flip(1)
        a=q.clone()
        a[:,0]-=late
        return float(sprint.credit(a,v,f,q,g)[idx].mean())
    assert score(3.)>score(2.4)>score(1.8)>score(0.)>score(-3.)
    assert score(3.)>score(6.) and score(3.)>score(3.,2.)
    assert score(3.)>score(3.,hide=True) and score(3.)>score(3.,flip=True)
    assert score(3.)>score(3.,late=.8)


def test_approach_to_a_stop_rewards_deceleration_and_handles_a_short_clip():
    q,feet=trial()
    q[40:,0]=q[39,0]
    last=torch.full((len(q),),len(q)-1)
    g=sprint.goals(q,feet,last)
    k=43
    assert g[k,4]>.2 and g[70,4]==0.
    v=torch.zeros((len(q),35))
    still=sprint.credit(q,v,feet,q,g)
    v[:,0]=3.
    running=sprint.credit(q,v,feet,q,g)
    assert still[k]>running[k] and still[70]==running[70]==0.
    assert torch.isfinite(sprint.goals(q[:1],feet[:1],last[:1]*0)).all()


def test_anticipation_follows_the_next_run_and_cannot_see_the_following_clip():
    q,_=trial()
    q[45:,0]=90.
    q[45:,1]=torch.arange(45)*-.05
    original=q.clone()
    last=torch.tensor([44]*45+[89]*45)
    shift=sprint.anticipation(q,last,.060)
    assert shift.shape==(90,2)
    assert .12<float(shift[0,0])<=.18 and not shift[:45,1].any()
    assert not shift[45:,0].any() and shift[45,1]<-.1
    assert shift[44].abs().sum()==shift[89].abs().sum()==0.
    assert shift[43,0]<shift[37,0]<shift[15,0]
    assert torch.equal(original,q)
    assert not sprint.anticipation(q,last,0.).any()
    q[45:,1]=torch.arange(45)*-.25
    assert sprint.anticipation(q,last,.155).norm(dim=1).max()<=.30
    for bad in [-1.,.2,float('nan')]:
        with pytest.raises(ValueError):
            sprint.anticipation(q,last,bad)


def test_slow_corrections_do_not_move_the_aim_point():
    q,feet=trial()
    q[:,0]*=.10
    q[35:,1]=0.
    assert sprint.anticipation(q,torch.full((90,),89),.083).count_nonzero()==0
