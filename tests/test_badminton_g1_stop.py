"""Limit reduction is allowed only through re-solved motor commands."""
import numpy as np
import pytest


def test_exit_brake_gradient_and_direction():
    from supermimic.badminton.g1_stop import Brake
    limits=np.tile([-1.,1.],(29,1))
    loss=Brake(limits,3.,.018)
    x=np.zeros((5,71))
    x[1,7+3]=.91
    x[1,42+3]=7.
    x[2,7+7]=-.94
    x[2,42+7]=-6.
    x[3,7+7]=-.94
    x[3,42+7]=6.
    h=np.zeros((5,99,99))
    g=np.zeros((5,99))
    score=loss(0,x,h,g)
    assert score[1]>0. and score[2]>0. and score[3]==0.
    assert g[1,9]>0. and g[1,44]>0. and g[2,13]<0. and g[2,48]<0.
    assert h[1,9,44]==h[1,44,9]>0.
    direction=np.random.default_rng(17).normal(size=g.shape)
    dx=np.zeros_like(x)
    dx[:,7:]=direction[:,6:70]
    eps=1.e-6
    a,b=loss(0,np.stack([x+eps*dx,x-eps*dx]))
    np.testing.assert_allclose((a-b)/(4.*eps),(direction*g).sum(1),rtol=1.e-5,atol=1.e-8)


def test_window_starts_after_the_previous_contact_and_can_include_takeoff():
    from supermimic.badminton.g1_stop import region
    time=np.arange(300)*.01
    assert region(time,[110,252],145)==(111,182)
    assert region(time,[110,252],112)[0]<=80
    assert region(time,[],299)==(251,299)
    assert region(time,[],18)[0]==0
    with pytest.raises(ValueError):
        region(time,[],300)


@pytest.fixture
def moving():
    from supermimic.badminton.mimic_motor import build
    from supermimic.badminton.g1_ddp import Model
    m,d,mot=build('right')
    model=Model(m,mot,threads=1)
    n=25
    x=np.tile(np.r_[d.qpos,d.qvel],(n+1,1))
    x[:,2]+=.18
    u=np.tile(d.qpos[7:],(n,1))
    k=np.zeros((n,29,70))
    k[:,0,6]=-.35
    step=np.full(n,8)
    impulse=np.zeros((n,35));impulse[11,1]=-.052
    y,cmd,w=model.shoot(x[0],np.zeros(35),x,u,step,k,np.zeros_like(u),[0.],.6,impulse)
    data=dict(q=y[0,:,:36],v=y[0,:,36:],ctrl=cmd[0],K=k,steps=step,warm=w[0],
              recoil=impulse,t=np.arange(n+1)*.004,hits=np.zeros((n+1,8)))
    return model,data


def test_patch_tail_rolls_forward_with_the_actual_state_and_preserves_all_impulses(moving):
    from supermimic.badminton.g1_stop import continue_from,certify
    model,prior=moving
    x=np.column_stack([prior['q'],prior['v']])
    j,b=6,17
    u=prior['ctrl'][j:b].copy()
    u[:,0]+=.056
    y,z,w=model.shoot(x[j],prior['warm'][j],x[j:b+1],u,prior['steps'][j:b],
                      prior['K'][j:b],np.zeros_like(u),[0.],.6,prior['recoil'][j:b])
    repaired=continue_from(model,prior,j,dict(X=y[0],U=z[0],warm=w[0],K=prior['K'][j:b]))
    np.testing.assert_array_equal(repaired['q'][:j+1],prior['q'][:j+1])
    np.testing.assert_array_equal(repaired['recoil'],prior['recoil'])
    assert not np.allclose(repaired['q'][b+1:],prior['q'][b+1:])
    assert not np.shares_memory(repaired['ctrl'],prior['ctrl'])
    assert certify(model,repaired)<1.e-8
    repaired['v'][20,2]+=.12
    with pytest.raises(ValueError,match='continuous'):
        certify(model,repaired)


def test_mismatched_branch_start_is_rejected(moving):
    from supermimic.badminton.g1_stop import continue_from
    model,p=moving
    x=np.column_stack([p['q'],p['v']])
    x[0,0]+=.01
    with pytest.raises(ValueError):
        continue_from(model,p,0,dict(X=x,U=p['ctrl'],warm=p['warm'],K=p['K']))


def test_backtracking_scales_motor_inputs_not_joint_states(moving):
    from supermimic.badminton.g1_stop import backtrack,certify,state
    model,prior=moving
    j,b=6,16
    x=state(prior)
    u=prior['ctrl'][j:b].copy()
    u[:,0]+=.025
    gain=prior['K'][j:b]*.9
    y,z,w=model.shoot(x[j],prior['warm'][j],x[j:b+1],u,prior['steps'][j:b],
                      gain,np.zeros_like(u),[0.],.6,prior['recoil'][j:b])
    best=dict(X=y[0],U=z[0],warm=w[0],K=gain)
    trials=list(backtrack(model,prior,j,best,[0.,.35,1.]))
    assert len(trials)==3
    for alpha,data in trials:
        np.testing.assert_array_equal(data['q'][:j+1],prior['q'][:j+1])
        np.testing.assert_array_equal(data['recoil'],prior['recoil'])
        assert certify(model,data)<1.e-8
        assert data['ctrl'][j,0]==pytest.approx(prior['ctrl'][j,0]+.025*alpha)
    np.testing.assert_array_equal(trials[0][1]['q'],prior['q'])
    np.testing.assert_allclose(trials[2][1]['q'][j:b+1],best['X'][:,:36],atol=1.e-9)
    with pytest.raises(ValueError):
        list(backtrack(model,prior,j,best,[1.1]))
