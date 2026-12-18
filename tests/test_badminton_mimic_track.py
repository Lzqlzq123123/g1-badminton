import numpy as np
import torch


def test_camera_root_converted_to_native_velocity_not_rotated_twice():
    from supermimic.badminton.mimic_track import demo,initial
    x=np.zeros((20,35))
    x[:,0]=3.+np.arange(len(x))*.08
    x[:,2]=.77
    x[:,5]=np.pi/2
    x[:,3]=np.arange(len(x))*.04
    x[:,8]=np.arange(len(x))*.08
    ref=demo(x,25)
    q,v=initial(ref,0)
    np.testing.assert_allclose(q[:3],[3.,0.,.77],atol=1.e-6)
    np.testing.assert_allclose(v[:6],[2.,0.,0.,1.,0.,0.],atol=1.e-5)
    np.testing.assert_allclose(v[8],2.,atol=1.e-5)
    assert len(ref.joint_pos)==39


def test_goals_change_with_rotated_base_and_stop_at_end_of_clip():
    from supermimic.badminton.mimic_track import demo,motion_goal
    x=np.zeros((100,35))
    x[:,6]=np.arange(len(x))/100
    ref=demo(x,50)
    ref.motion_ends=torch.tensor([26,100])
    full=motion_goal(ref,torch.tensor([20,20]),torch.tensor([[1.,0.,0.,0.],[0.,0.,0.,1.]]))
    assert full.shape==(2,640)
    torch.testing.assert_close(full[0,:580:58],torch.tensor([.2]+[.25]*9))
    assert not torch.allclose(full[0,-60:],full[1,-60:])


def test_augmented_goals_expose_motion_error_in_the_moving_frame():
    from supermimic.badminton.mimic_track import demo,motion_goal
    from supermimic.badminton.mimic_train import widen_motion
    from supermimic.representations import extract_actor_goal
    x=np.zeros((14,35))
    x[:,0]=2.
    ref=demo(x,50)
    goal=motion_goal(ref,torch.tensor([0,0]),torch.tensor([[1.,0.,0.,0.],[0.,0.,0.,1.]]),
                     torch.tensor([[1.,0.,0.],[1.,0.,0.]]))
    assert goal.shape==(2,670)
    torch.testing.assert_close(goal[:,580],torch.tensor([1.,-1.]))
    w=torch.randn(32,640)
    small=extract_actor_goal(goal)
    torch.testing.assert_close(goal@widen_motion(w,0.).T,small@w.T)
    assert torch.all(widen_motion(torch.zeros(1,640),1.)[:,580:610]==1.)


def test_sampling_emphasises_fast_segments_without_contaminating_held_out_sources():
    from supermimic.badminton.court_bank import ranked_spans
    vel=np.zeros((4*200,3))
    vel[100:200,0]=3.5
    vel[200:400,1]=2.5
    vel[400:600,0]=1.1
    vel[600:,0]=4.
    h=np.full(800,.75)
    h[-200:]=.32
    scores=ranked_spans(vel,h,np.arange(1,5)*200)
    assert all(0<=i<3 for i in scores)
    assert scores[0]>scores[2] and scores[1]>scores[2]


def test_court_reward_penalizes_supported_skate_more_than_swing():
    from supermimic.badminton.mimic_train import court_reward
    p=torch.zeros(3,14,3)
    p[:,0,2]=.74
    p[:,[3,6],2]=.035
    p[2,3,2]=.21
    R=torch.eye(3).expand(3,14,3,3)
    v=torch.zeros_like(p)
    w=torch.zeros_like(p)
    v[1:,3,0]=.8
    scores=court_reward((p,R,v,w),p,torch.zeros_like(p))
    assert scores.shape==(3,)
    assert scores[0]>scores[1] and scores[2]>scores[1]
    v.requires_grad_()
    objective=court_reward((p,R,v,w),p,torch.zeros_like(p))
    objective.sum().backward()
    assert v.grad[1,3,0]<0 and torch.isfinite(v.grad).all()


def test_contact_filter_rejects_penetrating_and_terminal_states():
    from supermimic.badminton.mimic_reset import valid_frames
    import mujoco
    m=mujoco.MjModel.from_xml_string("""<mujoco>
    <worldbody><geom type="plane" size="3 3 .1"/>
    <body pos="0 0 1"><freejoint/><geom type="sphere" size=".1"/></body></worldbody>
    </mujoco>""")
    states=np.array([[0.,0.,h,1.,0.,0.,0.] for h in (.1,.02,.1,.1,.1,.11)])
    assert valid_frames(m,states,np.array([3,6])).tolist()==[0,3,4]


def test_refined_demo_uses_its_real_times_and_exact_knots():
    from supermimic.badminton.mimic_track import sampled_path
    t=np.array([0.,.048,.063,.124])
    x=np.zeros((len(t),35))
    x[:,0]=t**2
    v=np.zeros_like(x)
    v[:,0]=2*t
    y=sampled_path(dict(t=t,x=x,v=v),50)
    assert len(y)==7
    np.testing.assert_allclose(y[:,0],(np.arange(7)*.02)**2)


def test_hand_specific_reward_sees_racket_rotation_and_tangential_velocity():
    from supermimic.badminton.mimic_train import racket_reward
    p=torch.zeros(5,14,3)
    p[:,0,2]=.78
    target=p.clone()
    p[1,10,0]+=.20
    p[2,13,0]+=.20
    p.requires_grad_()
    q=torch.zeros(5,14,4)
    q[:,:,0]=1.
    R=torch.eye(3).expand(5,14,3,3).clone()
    R[3,10]=torch.tensor([[0.,-1.,0.],[1.,0.,0.],[0.,0.,1.]])
    w=torch.zeros_like(p)
    w[4,10,1]=16.
    value=racket_reward((p,R,torch.zeros_like(p),w),target,torch.zeros_like(p),q,torch.zeros_like(p),10)
    assert value[0]==value[2]
    assert value[0]>value[1] and value[0]>value[3] and value[0]>value[4]
    value.sum().backward()
    assert p.grad[1,10,0]<0 and torch.isfinite(p.grad).all()


def test_pursuit_recovers_gradient_well_outside_string_bed():
    from supermimic.badminton.mimic_train import pursuit
    p=torch.zeros(3,14,3)
    p[1,0,0]=.3
    p[2,0,0]=1.8
    v=torch.zeros_like(p)
    p.requires_grad_()
    r=pursuit((p,None,v,None),torch.zeros_like(p),v)
    assert r[0]>r[1]>r[2]
    r.sum().backward()
    assert p.grad[2,0,0]<-.4

def test_subjects_ignores_other_athletes_in_individual_crops():
    from supermimic.badminton.mimic_track import subjects
    crop=dict(near="peter_gade",far="lee_chong_wei",side="far",single_hand="right")
    assert list(subjects(crop))==[("far","right")]
    assert list(subjects(crop,"left"))==[]
    pair=dict(near="lee_chong_wei",far="lin_dan")
    assert list(subjects(pair))==[("near","right"),("far","left")]
