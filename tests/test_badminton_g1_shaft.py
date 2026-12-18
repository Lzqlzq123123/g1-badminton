"""The racket needs a little lateral clearance before touching the leg."""
import numpy as np
import pytest


# Approximate hand and leg angles at a low drive in a crossing step.
TORSO=np.array([-.411,.584,-.174,1.056,-.428,.005,-.582,-.114,-.111,
                1.113,-.559,.094,-.001,.156,.36,-.627,.333,.27,.899,
                .101,.048,-.004,.210,-.712,.374,1.126,-.388,.005,-.154])


def test_shaft_penalty_gradient_and_global_invariance():
    import mujoco
    from supermimic.badminton.g1_ddp import BodyCost,Model
    from supermimic.badminton.mimic_motor import build

    m,d,w=build('right')
    model=Model(m,w,1)
    args=(model,0.,0.,0.,0.)
    for bad in (-.1,np.nan,13.):
        with pytest.raises(ValueError):
            BodyCost(*args,shaft=bad)
    obs=BodyCost(*args,shaft=1.)
    a=np.r_[d.qpos[:7],TORSO,np.zeros(35)]
    b=a.copy()
    mujoco.mj_integratePos(m,b[:36],np.r_[1.,2.,-.2,.31,.27,-.6,np.zeros(29)],1.)
    X=np.stack((a,b))
    H=np.zeros((2,99,99))
    grad=np.zeros((2,99))
    costs=obs(X,H,grad)
    assert costs[0]>1.
    np.testing.assert_allclose(costs[0],costs[1],rtol=1.e-8)
    np.testing.assert_allclose(grad[0],grad[1],atol=1.e-6)
    assert np.all(grad[:,:6]==0.) and np.all(grad[:,35:]==0.)
    assert np.linalg.eigvalsh(H[0])[0]>=-1.e-7
    assert np.linalg.norm(grad[0,28:35])>1.
    pairs=np.repeat(a[None],58,axis=0)
    pairs[::2,7:36]+=np.eye(29)*1.e-6
    pairs[1::2,7:36]-=np.eye(29)*1.e-6
    vals=obs(pairs.reshape(29,2,71))
    np.testing.assert_allclose((vals[:,0]-vals[:,1])/4.e-6,grad[0,6:35],
                               rtol=1.e-4,atol=1.e-5)
    # The distance penalty must remain active while still clear of the skin.
    trial=np.repeat(a[None],180,axis=0)
    trial[:,30]=np.linspace(-1.65,1.0,len(trial))
    score=obs(trial)
    assert np.any((score>.08)&(score<.8))
    assert score.min()==0.
    assert np.all(BodyCost(*args)(X)==0.)
    combined=BodyCost(*args,limb=.02,shaft=1.4)
    baseline=BodyCost(*args,limb=.02)
    np.testing.assert_allclose(combined(X),baseline(X)+1.4**2*costs)

def test_sweep_checks_interior_without_crossing_trajectory_boundaries():
    from supermimic.badminton.g1_ddp import BodyCost,Model
    from supermimic.badminton.mimic_motor import build
    m,d,w=build('right')
    model=Model(m,w,1)
    args=(model,0.,0.,0.,0.)
    obs=BodyCost(*args,shaft=1.)
    x=np.tile(np.r_[d.qpos[:7],TORSO,np.zeros(35)],(2,1))
    x[:,29:36]=[[.063,-.69,.036,1.006,-.111,.047,-.194],
                [.349,-.461,.609,1.243,-.339,.161,-.256]]
    assert obs(x).max()<1.e-7
    sweep=BodyCost(*args,sweep=1.)
    with pytest.raises(ValueError):
        BodyCost(*args,sweep=-1.)
    h=np.zeros((2,99,99));g=np.zeros((2,99))
    value=sweep(x,h,g)
    assert value[0]>1. and value[1]==0.
    alpha=np.arange(1,8)/8.
    mix=(1.-alpha[:,None])*x[0]+alpha[:,None]*x[1]
    np.testing.assert_allclose(value.sum(),obs(mix).mean(),rtol=1.e-7)
    assert not sweep(x.reshape(2,1,71)).any()
    assert not g[:,:6].any() and not g[:,35:].any()
    assert np.linalg.norm(g[1])>1.
    assert np.linalg.eigvalsh(h).min()>-1.e-7
    samples=np.tile(x,(116,1,1))
    for k in range(58):
        samples[2*k,k//29,7+k%29]+=1.e-6
        samples[2*k+1,k//29,7+k%29]-=1.e-6
    val=sweep(samples).sum(1)
    np.testing.assert_allclose((val[::2]-val[1::2])/4.e-6,g[:,6:35].ravel(),
                               rtol=1.e-4,atol=1.e-5)
    np.testing.assert_allclose(BodyCost(*args,shaft=.37,sweep=2.)(x),obs(x)*.37**2+value*4.)

def test_live_arm_includes_the_first_interval_and_excludes_unrelated_batches():
    from types import SimpleNamespace
    from supermimic.badminton.g1_aim import Arm
    from supermimic.badminton.mimic_motor import build
    m,d,w=build('right')
    p=SimpleNamespace(m=m,mot=w,ddp=True)
    arm=Arm(p,threads=2,sweep=2.2)
    x=np.tile(np.r_[d.qpos[:7],TORSO,np.zeros(35)],(2,1))
    x[:,29:36]=[[.063,-.69,.036,1.006,-.111,.047,-.194],
                [.349,-.461,.609,1.243,-.339,.161,-.256]]
    r=arm.shaft_residual(np.stack([x,x[[0,0]],x[[1,1]]]))
    assert r.shape==(3,1) and r[0,0]>1. and not r[1:].any()
    with pytest.raises(ValueError):
        Arm(p,threads=1,sweep=np.nan)


def test_clearance_guide_bends_an_intermediate_pass_without_editing_the_reference():
    from supermimic.badminton.g1_clearance import Guide
    from supermimic.badminton.g1_ddp import BodyCost,Model
    from supermimic.badminton.mimic_motor import build
    m,d,w=build('right')
    model=Model(m,w,1)
    x=np.tile(np.r_[d.qpos[:7],TORSO,np.zeros(35)],(52,1))
    x[:26,29:36]=[.063,-.69,.036,1.006,-.111,.047,-.194]
    x[26:,29:36]=[.349,-.461,.609,1.243,-.339,.161,-.256]
    t=np.arange(len(x))*.01
    before=x.copy()
    guide=Guide(model,'right',t,x,np.zeros((len(t),8)),1.5)
    np.testing.assert_array_equal(x,before)
    assert guide.report
    assert np.max(np.abs(guide.ref[:,29:36]-x[:,29:36]))>.01
    np.testing.assert_array_equal(guide.ref[:,:29],x[:,:29])
    np.testing.assert_array_equal(guide.ref[[0,-1]],x[[0,-1]])
    probe=BodyCost(model,0.,0.,0.,0.,shaft=1.,sweep=1.)
    assert probe(guide.ref).sum()<.4*probe(x).sum()
    H=np.zeros((len(x),99,99))
    g=np.zeros((len(x),99))
    measured=guide(0,x,H,g)
    assert not guide(0,guide.ref).any()
    np.testing.assert_allclose(guide(12,x[None,12:26])[0],measured[12:26])
    assert np.count_nonzero(g[:,:28])==0
    i,j=np.unravel_index(np.abs(g).argmax(),g.shape)
    dy=np.zeros_like(x)
    dy[i,j+(j<35)]=1.e-6
    fd=(guide(0,x+dy).sum()-guide(0,x-dy).sum())/4.e-6
    assert fd==pytest.approx(g[i,j],rel=1.e-6)
    with pytest.raises(ValueError):
        Guide(model,'right',t,x,np.zeros((len(t),8)),np.nan)
