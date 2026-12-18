"""Marginal motion matching concentrates on the missing phases of an exchange."""
import torch
import pytest

from supermimic.badminton.g1_pursuit import Pursuit, survival


def example():
    # Same total distance. Second track covers the first metre earlier.
    path = torch.zeros(2,5,2)
    path[:,:,0] = -3.
    path[:,:,1] = torch.tensor([[0.,0.,0.,0.,2.],[0.,.4,.8,1.4,2.]])
    dt = torch.ones(2)
    return path,dt


def test_smooth_survival_rates_and_court_rotation():
    path,t = example()
    x = survival(path,t,t)
    assert ((x>=0)&(x<=1)).all()
    torch.testing.assert_close(x,survival(-path,t,t))
    assert not torch.equal(x[0],x[1])


def test_opposite_preferences_and_invalid_shots():
    path,t = example()
    model = Pursuit(survival(path.flip(0),t,t))
    hitter = torch.tensor([0,0,1,1,1])
    seen = torch.tensor([1,1,1,1,0],dtype=torch.bool)
    candidates = path[[0,1,0,1,1]]
    dt = torch.ones(5)
    assert torch.count_nonzero(model.reward(hitter,candidates,dt,dt,seen))==0
    r = model.reward(hitter,candidates,dt,dt,seen)
    assert r[1]>r[0] and r[2]>r[3] and r[4]==0
    assert torch.all(r.abs()<=1)
    # A side missing from the rollout must keep its recent history.
    old = model.actual[1].clone()
    model.reward(hitter,candidates,dt,dt,hitter==0)
    torch.testing.assert_close(model.actual[1],old)


def test_distance_and_reference_roundtrip():
    path,t = example()
    target = survival(path,t,t)
    model = Pursuit(target)
    a = torch.tensor([0,1])
    valid = torch.ones(2,dtype=torch.bool)
    model.reward(a,path,t,t,valid)
    torch.testing.assert_close(model.distance(),torch.zeros(2))
    other = Pursuit(target)
    other.restore(model.save())
    torch.testing.assert_close(other.reward(a,path.flip(0),t,t,valid),torch.zeros(2))
    with pytest.raises(ValueError):
        Pursuit(target.flip(0)).restore(model.save())


def test_clock_emphasis_changes_only_the_flight_term_and_keeps_ema():
    # Equal stationary paths, different flight times. Each side gets its
    # own earlier clock, not an incentive to speed up every shot.
    path = torch.zeros(2,5,2)
    duration = torch.tensor([.78,.92])
    target = survival(path,duration,duration)
    side = torch.tensor([0,1])
    ok = torch.ones(2,dtype=torch.bool)
    slow = Pursuit(target)
    loud = Pursuit(target,clock=3.6)
    for p in (loud,slow):
        p.reward(side,path,duration,torch.tensor([.87,.87]),ok)
    args = (side,path,duration,torch.tensor([.805,.90]),ok)
    normal = slow.reward(*args)
    assert (normal>0.).all()
    torch.testing.assert_close(loud.reward(*args),3.6*normal)
    torch.testing.assert_close(loud.actual,slow.actual)
    for bad in [0.,-1.,float('nan'),100.]:
        with pytest.raises(ValueError):
            Pursuit(target,clock=bad)
