import numpy as np
import torch


def test_swept_warp_hit_has_finite_mass_and_radius():
    from supermimic.badminton.g1_swing_warp import sweep_cpu
    v=np.array([0.,0.,-4.])
    y=np.tile(np.r_[[0.,0.,1.020],v],(4,1))
    y[1,0]=.139
    y[2,1]=.099
    y[3,2]=1.070
    r=np.repeat(np.eye(3)[None],4,0)
    a=np.tile([0.,0.,1.],(4,1))
    b=a+[0.,0.,.011]
    trace=sweep_cpu(y,a,b,r,r,.001,.095)
    assert trace[:,0].tolist()==[1.,0.,1.,0.]
    assert trace[0,6]>0.
    expected=-4.+1.72*(4.+11.)/(1.+.005/.095)
    np.testing.assert_allclose(trace[0,6],expected,atol=.015)
    assert abs(trace[2,7]-.099/.101)<1.e-4
    # A receding face cannot hit the same approach.
    trace=sweep_cpu(y,a,a-[0.,0.,.01],r,r,.001,.095)
    assert np.all(trace[:,0]==0.)


def test_warp_ball_integrates_from_one_feed_without_knowing_where_it_will_land():
    from supermimic.badminton.g1_swing_warp import integrate
    from supermimic.badminton.video_flight import flight
    p=torch.tensor([[-3.,.8,1.9],[2.,-.7,1.2]],dtype=torch.float64)
    v=torch.tensor([[38.,-1.,-1.],[-13.,.3,14.]],dtype=torch.float64)
    end,vs=integrate(p,v,.17)
    dp,actual=flight(v.numpy(),np.full(2,.17),steps=56)
    np.testing.assert_allclose(end.numpy(),p.numpy()+dp,atol=1.e-5)
    np.testing.assert_allclose(vs.numpy(),actual,atol=1.e-5)
    start,speed=integrate(end,vs,-.17)
    np.testing.assert_allclose(start.numpy(),p.numpy(),atol=.0001)
    np.testing.assert_allclose(speed.numpy(),v.numpy(),atol=.0001)


def test_feedback_signal_lives_in_the_same_tangent_frame_as_native_mujoco():
    from supermimic.badminton.g1_swing_warp import tangent
    from scipy.spatial.transform import Rotation
    rng=np.random.default_rng(43)
    r,q=rng.normal(size=(2,6,36))
    v,s=rng.normal(size=(2,6,35))
    def rot(q):
        return Rotation.from_quat(q[:,3:7],scalar_first=True)
    for a in [r,q]:
        a[:,3:7]=rot(a).as_quat(scalar_first=True)
    exp=np.column_stack([q[:,:3]-r[:,:3],(rot(r).inv()*rot(q)).as_rotvec(),q[:,7:]-r[:,7:],v-s])
    np.testing.assert_allclose(tangent(*map(torch.tensor,(q,v,r,s))).numpy(),exp,atol=1.e-6)

def test_placement_reward_uses_actual_departure_and_a_legal_flight():
    import torch
    from supermimic.badminton.g1_swing_warp import placement_reward
    goal=torch.tensor([[-3.,0.,1.,15.,0.,9.]]).repeat(4,1)
    actual=goal.clone()
    actual[1,4]=1.2
    actual[2,4]=4.
    valid=torch.tensor([True,True,True,False])
    r=placement_reward(goal,actual,torch.ones((4,1))*1.22,valid)
    assert r.shape==(4,) and torch.isfinite(r).all()
    assert r[0]>.99 and r[0]>r[1]>r[2]>r[3] and r[3]==0.
    torch.testing.assert_close(actual[:,4],torch.tensor([0.,1.2,4.,0.]))

def test_swing_transfer_reuses_the_physical_interface_only():
    from pathlib import Path
    from types import SimpleNamespace
    import pytest
    from supermimic.badminton.g1_swing_warp import validate_parent

    args=SimpleNamespace(hand='left',skills=[Path('rush37_left')],lead=17,extra=3,
                         transfer=Path('old.pt'),anchor=True)
    parent=dict(hand='left',skills=['move08_left'],lead=17,extra=3,width=189,
                action_scale=[.2]*29,anchor=True)
    validate_parent(parent,args,189,np.ones(29)*.2)
    for k,bad in dict(hand='right',width=190,lead=16,extra=2,action_scale=[.5]*29,
                      anchor=False).items():
        with pytest.raises(ValueError):
            validate_parent({**parent,k:bad},args,189,np.ones(29)*.2)
    args.transfer=None
    with pytest.raises(ValueError):
        validate_parent(parent,args,189,np.ones(29)*.2)
    args.skills=[Path('move08_left')]
    validate_parent(parent,args,189,np.ones(29)*.2)
