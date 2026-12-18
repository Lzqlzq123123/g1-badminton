"""A preview may postpone a replan, but must never advance the actual world."""
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest


def test_projected_tracking_rejects_drift_and_joint_crossings():
    from supermimic.badminton.g1_preview import converging
    dx=np.zeros((26,70))
    dx[:,0]=np.linspace(.016,.007,len(dx))
    excess=np.zeros((len(dx),29))
    assert converging(dx,excess,.024)
    assert not converging(dx[::-1],excess,.024)
    dx[8,1]=.035
    assert not converging(dx,excess,.024)
    dx[8,1]=0.
    dx[15,36]=-.83
    assert not converging(dx,excess,.024)
    dx[15,36]=0.
    excess[13,6]=.027
    assert not converging(dx,excess,.024)
    excess[13,6]=0.
    dx[9,0]=np.nan
    assert not converging(dx,excess,.024)


@pytest.fixture
def standing():
    from supermimic.badminton.g1_aim import Balance
    from supermimic.badminton.g1_rally import Player
    from supermimic.badminton.g1_skills import equilibrium
    from supermimic.badminton.mimic_motor import build
    p=Player.__new__(Player)
    p.hand='left'
    p.m,p.d,p.mot=build('left')
    q,u=equilibrium(p.m,p.mot,p.hand,[-3.1,0.])
    n=80
    p.nom=np.tile(q,(n+1,1))
    p.speed=np.zeros((n+1,35))
    p.K=np.zeros((n,29,70))
    p.K[:,3,9]=-.2
    p.ddp=True
    p.cap=.6
    p.scale=.84
    p.kp=p.m.actuator_gainprm[p.mot.a,0]
    p.limit=p.m.actuator_forcerange[p.mot.a,1]
    p.index=np.arange(n+1)*20
    p.delta=np.empty(70)
    p.plan=dict(q=p.nom,v=p.speed,t=p.index*.0005,recoil=np.zeros((n,35)),
                hits=np.zeros((n+1,8)),ctrl=np.tile(u,(n,1)))
    p.begin()
    p.d.qpos[10]+=.03
    p.d.qvel[1]+=.02
    b=Balance(p,threshold=.001)
    b.model.threads=1
    return b


def test_predict_existing_closed_loop_matches_native_world_without_touching_it(standing):
    from supermimic.badminton.g1_preview import predict
    b=standing
    p=b.p
    p.u[4:8,3]+=.05
    saved=[a.copy() for a in (p.d.qpos,p.d.qvel,p.d.qacc_warmstart,p.u,p.K)]
    result=predict(b,18)
    assert p.step==0 and p.d.time==0.
    for a,e in zip((p.d.qpos,p.d.qvel,p.d.qacc_warmstart,p.u,p.K),saved,strict=True):
        np.testing.assert_array_equal(a,e)
    for k in range(18*20):
        p.control(k)
        mujoco.mj_step(p.m,p.d)
        if k%20==19:
            np.testing.assert_allclose(result[k//20+1],np.r_[p.d.qpos,p.d.qvel],atol=1.e-10)
    with pytest.raises(ValueError):
        predict(b,81)


def test_no_deferral_over_a_hit_or_a_short_horizon(standing,monkeypatch):
    import supermimic.badminton.g1_preview as test
    b=standing
    monkeypatch.setattr(test,'converging',lambda *a:True)
    assert test.defer(b,.023)
    b.obj.hits[12,0]=1.
    assert not test.defer(b,.023)
    b.obj.hits[12,0]=0.
    b.obj.recoil[0,2]=.1
    assert not test.defer(b,.023)
    b.p.step=len(b.p.u)-5
    assert not test.defer(b,.023)
    with pytest.raises(ValueError):
        test.defer(b,.3)


def test_rest_settle_needs_a_quiet_tail_and_cannot_run_through_next_reservation():
    from supermimic.badminton.g1_preview import rest_window
    ref=np.zeros((180,71))
    hits=np.zeros((180,8)); impulse=np.zeros((179,35))
    assert rest_window(ref,hits,impulse)==128
    ref[49,7]=.03
    assert rest_window(ref,hits,impulse)==48
    hits[31,0]=-1
    assert rest_window(ref,hits,impulse)==30
    impulse[18,9]=-.16
    assert rest_window(ref,hits,impulse)==0
    ref[0,36]=.6
    assert rest_window(ref,hits,hits[:,:1])==0


def test_rest_forecast_catches_late_falls_slip_and_dangerous_joints():
    from supermimic.badminton.g1_preview import settled
    x=np.zeros((121,70))
    x[:,0]=np.linspace(.022,.012,len(x))
    x[:,36]=np.linspace(.195,0.,len(x))
    gap=np.full((121,29),-.1)
    assert settled(x,gap)
    for i,d,v in [(96,0,.15),(-1,35,.44),(-1,3,.28),(72,38,np.nan),
                  (-1,0,.048),(42,2,-.095)]:
        y=x.copy();y[i,d]=v
        assert not settled(y,gap)
    gap[20,2]=.049
    assert not settled(x,gap)
    assert not settled(x[:11],gap[:11])


def test_adaptive_commit_allows_verified_tracking_but_not_blind_contact_or_drift():
    from supermimic.badminton.g1_preview import reserve_ticks, safe_prefix
    import numpy as np
    hits=np.zeros((32,8))
    kicks=np.zeros((31,35))
    hits[15,0]=1.
    assert reserve_ticks(hits,kicks,20)==14
    kicks[9,3]=-.07
    assert reserve_ticks(hits,kicks,20)==9
    assert reserve_ticks(hits[:4],kicks[:3],20)==3
    hits[0,0]=-1.
    assert reserve_ticks(hits,kicks,20)==0
    delta=np.zeros((21,70))
    limits=np.full((21,29),-.5)
    assert safe_prefix(delta,limits,7)==16
    delta[13,35]=1.8
    assert safe_prefix(delta,limits,7)==8
    limits[9,18]=.04
    assert safe_prefix(delta,limits,7)==7
    limits[:]=-.5
    delta[6,0]=np.nan
    assert safe_prefix(delta,limits,7)==7


def test_committing_does_not_modify_live_plant_or_override_the_racket_window():
    from supermimic.badminton.g1_preview import reserve_ticks
    import numpy as np
    hits=np.zeros((15,8))
    kicks=np.zeros((14,35))
    saved=hits.copy()
    assert reserve_ticks(hits,kicks,11)==11
    np.testing.assert_array_equal(hits,saved)
