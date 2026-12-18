import numpy as np
import pytest


def sample():
    ref=np.zeros((35,71))
    ref[:,0]=-.035*np.arange(len(ref))
    ref[:,36]=-3.5
    ref[:,2]=.76
    ref[:,3]=1.
    return ref


def test_risk_measures_braking_against_the_requested_run_and_not_absolute_speed():
    from supermimic.badminton.g1_recovery import departure
    x=sample()
    y=x.copy()
    y[:,3:7]*=-1.
    assert departure(x,y)==pytest.approx(0.)
    y[-8:,36]+=1.
    assert departure(x,y)>.18
    y=x.copy()
    y[10,2]=.38
    assert departure(x,y)>.3
    y=x.copy()
    y[-2,3:7]=[np.cos(.28),np.sin(.28),0.,0.]
    assert departure(x,y)>.12
    with pytest.raises(ValueError):
        departure(x,y[:12])


def test_second_shot_is_compared_on_identical_clock_and_never_replaces_a_good_run():
    from supermimic.badminton.g1_recovery import rescue
    ref=sample()
    bad=ref.copy()
    bad[15:,36]+=1.
    old=dict(X=bad,U=np.zeros((34,29)),cost=345.)
    calls=[]
    def alternative():
        calls.append('solve')
        return dict(X=ref.copy(),U=np.ones((34,29)),cost=126.)
    selected,review=rescue(ref,old,.12,alternative)
    assert review['accepted'] and selected['cost']==126. and len(calls)==1
    # A high speed by itself is no reason to recalculate a stable motion.
    keep,none=rescue(ref,selected,.12,alternative)
    assert keep is selected and none is None and len(calls)==1
    # A slightly cheaper fall is still a fall.
    worse=bad.copy()
    worse[-1,2]=.22
    keep,review=rescue(ref,old,.12,lambda:dict(X=worse,U=old['U'],cost=320.))
    assert keep is old and not review['accepted']
    keep,review=rescue(ref,old,.12,lambda:dict(X=ref,U=old['U'],cost=2400.))
    assert keep is old and not review['accepted']


def test_drift_uses_relative_translation_and_velocity_gradients():
    from supermimic.badminton.g1_recovery import DriftCost
    cost=DriftCost(38.)
    a=np.zeros((11,70))
    a[::2,0]=.12
    a[::2,35]=-.5
    assert cost(a).max()==pytest.approx(0.,abs=1.e-15)
    a[:,36]=.7
    assert cost(np.stack([a,a+a])).shape==(2,11)
    assert cost(a+a)==pytest.approx(4*cost(a))
    H=np.zeros((len(a),99,99))
    g=np.zeros((len(a),99))
    cost(a,H,g)
    direction=np.random.default_rng(419).normal(size=a.shape)
    predicted=(g[:,:70]*direction).sum()
    actual=(cost(a+direction*1.e-6).sum()-cost(a-direction*1.e-6).sum())/4.e-6
    assert predicted==pytest.approx(actual)
    assert np.einsum("ki,kij,kj->k",direction,H[:,:70,:70],direction)==pytest.approx(cost(direction))
    assert np.max(abs(H[:,70:]))==0.
    with pytest.raises(ValueError):
        DriftCost(np.nan)


def test_protected_swing_only_replans_on_projected_loss_of_balance():
    from supermimic.badminton.g1_recovery import protect
    x=sample()
    assert not protect(x[0],x[0],.1)
    shifted=x[0].copy()
    shifted[36]+=.53
    assert protect(x[0],shifted,.1)
    assert not protect(x[0],shifted,0.)
    shifted[0]-=.12
    assert not protect(x[0],shifted,.1)
