import pytest
import torch


def test_sampling_practices_before_errors_without_crossing_rally_boundary():
    from supermimic.badminton.motor_curriculum import Priority
    last=torch.tensor([79]*80+[159]*80)
    valid=torch.arange(160)
    valid=valid[(valid%80<68)&(valid%7!=0)]
    s=Priority(last,valid)
    before=s.probability.clone()
    index=torch.tensor([86]*240+[145]*32)
    s.observe(index,torch.ones(len(index)))
    torch.testing.assert_close(before,s.probability)
    s.refresh()
    weights=torch.zeros(160)
    weights[valid]=s.probability
    assert weights[:80].max()*2<weights[120:134].max()
    assert weights[80:85].max()>weights[1]
    assert weights[132]>weights[146]
    assert weights[56]==0 and weights.min()>=0
    assert torch.isclose(s.probability.sum(),torch.tensor(1.))
    torch.manual_seed(2354)
    sample=s.draw(20000)
    assert torch.isin(sample,valid).all()
    assert torch.count_nonzero(sample>=80)>12000
    second=Priority(last,valid)
    second.restore(s.state())
    torch.testing.assert_close(second.probability,s.probability)
    with pytest.raises(ValueError):
        Priority(last,valid[1:]).restore(s.state())


def test_priority_grades_direction_and_failed_strokes_with_bounded_weights():
    from supermimic.badminton.motor_curriculum import difficulty
    q=torch.zeros(6,36)
    v=torch.zeros(6,35)
    v[1,0]=-2.
    v[2,0]=3.1
    refv=torch.zeros_like(v)
    refv[:,0]=3.1
    actual=q.clone()
    actual[3,1]=.68
    quality=torch.zeros(6,5)
    quality[4,1]=.9
    active=torch.tensor([0.,0.,0.,0.,1.,0.])
    failures=torch.tensor([False]*5+[True])
    s=difficulty(actual,v,q,refv,quality,active,failures)
    assert s[1]>s[0]>s[2]
    assert s[3]>s[0] and s[4]>s[0]
    assert s[5]>s[:5].max() and s.min()>=0 and s.max()<=4.


def test_rolling_speed_uses_displacement_and_excludes_partial_resets():
    from supermimic.badminton.motor_curriculum import Interval
    r=torch.zeros(64,36)
    r[:,0]=torch.arange(64)*.06
    state=torch.zeros(5,36)
    gain=Interval(state)
    scale=torch.tensor([[1.,0.],[.5,0.],[0.,1.],[0.,0.],[1.,0.]])
    for i in range(1,29):
        if i==17:
            state[-1,0]+=130.
        gain.begin(state)
        state[:,:2]+=.06*scale
        age=torch.full((5,),i,dtype=torch.long)
        if i>=17:
            age[-1]=i-16
        bonus= gain.finish(state,r,torch.full_like(age,i),age)
        if i<12:
            assert not bonus.any()
        else:
            assert bonus[0]>bonus[1]>bonus[2]
            assert bonus[1]>bonus[3]
            if 17<=i<=27:
                assert bonus[-1]==0.
    # The reset moved a world, not its reference, and is outside this window.
    torch.testing.assert_close(bonus[0],bonus[-1],rtol=.001,atol=.001)


def test_motionless_reference_receives_no_sprint_credit():
    from supermimic.badminton.motor_curriculum import interval_credit
    ref=torch.zeros(8,2)
    assert not interval_credit(torch.randn_like(ref),ref).any()
