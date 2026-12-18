import numpy as np


def test_two_way_impact_conserves_momentum_and_restitution_not_energy():
    from supermimic.badminton.g1_rally import exchange
    mv=.005
    mr=.081
    ball=np.array([-7.,2.,1.])
    face=np.array([11.,1.,-.45])
    n=np.array([1.,0.,0.])
    out,recoil=exchange(ball,face,n,n/mr,mv)
    assert abs((out-face-recoil)@n+.72*((ball-face)@n))<1.e-9
    np.testing.assert_allclose(mv*(out-ball)+mr*recoil,np.zeros(3),atol=1.e-12)
    assert mv*(out@out)+mr*((face+recoil)@(face+recoil))<mv*(ball@ball)+mr*(face@face)
    np.testing.assert_allclose(ball[1:],out[1:])


def test_no_impulse_when_recurring_distance_is_growing():
    from supermimic.badminton.g1_rally import exchange
    n=np.array([1.,0.,0.])
    out,recoil=exchange(24.*n,4.*n,n,n*14.)
    np.testing.assert_array_equal(out,24.*n)
    np.testing.assert_array_equal(recoil,np.zeros(3))


def test_changed_racket_angle_changes_the_ball_without_changing_time_history():
    from supermimic.badminton.g1_rally import exchange
    from supermimic.badminton.video_pair import Air
    p=np.array([-3.,0.,1.6])
    b=np.array([-4.,0.,-2.])
    face=np.array([8.,0.,3.])
    trajectories=[]
    for theta in (.05,-.05):
        n=np.array([np.cos(theta),np.sin(theta),0.])
        out,_=exchange(b,face,n,n*12.)
        trajectories.append(Air(2.,p,out))
    left,right=trajectories
    np.testing.assert_allclose(left.state(2.)[:3],right.state(2.)[:3])
    assert abs(left.state(2.5)[1]-right.state(2.5)[1])>.4

def test_planner_compensates_measured_g1_racket_inertia():
    import mujoco
    from supermimic.badminton.mimic_motor import build
    from supermimic.badminton.g1_fit import stroke_speed
    from supermimic.badminton.g1_rally import reaction,exchange,CORK
    for hand in ('left','right'):
        m,_,_=build(hand)
        d=mujoco.MjData(m)
        mujoco.mj_fwdPosition(m,d)
        site=m.site('near/sweet_spot').id
        n=d.site_xmat[site].reshape(3,3)[:,2].copy()
        point=d.site_xpos[site]+.017*n
        vin=-3.*n
        vout=26.*n
        event=dict(normal=n.tolist(),point=point.tolist(),incoming=vin.tolist(),outgoing=vout.tolist())
        u=stroke_speed(m,d,site,event)
        _,_,response=reaction(m,d,site,n,point-CORK*n)
        assert u>vin@n+29/1.72
        np.testing.assert_allclose(exchange(vin,u*n,n,response)[0],vout,atol=1.e-8)

def test_control_file_changes_only_motor_targets_even_if_it_contains_predicted_kick(tmp_path):
    import json
    import mujoco
    from supermimic.badminton.mimic_motor import build
    from supermimic.badminton.g1_rally import Player
    m,d,mot=build('right')
    q=np.tile(d.qpos,(3,1))
    v=np.zeros((3,35))
    u=q[:-1,7:]+.02
    K=np.zeros((2,29,70))
    K[0,0,0]=1.
    np.savez(tmp_path/'control.npz',q=q,v=v,ctrl=u,t=np.arange(3)*.01,K=K,
             recoil=np.full((2,35),1.e5))
    (tmp_path/'metrics.json').write_text(json.dumps(dict(hand='right',side='far')))
    player=Player(tmp_path)
    player.d.qpos[0]+=.02
    player.control(0)
    assert player.d.qpos[0]==q[0,0]+.02
    assert np.all(player.d.qvel==0.)
    assert not np.any(player.d.qfrc_applied)
    assert not np.any(player.d.xfrc_applied)
    np.testing.assert_allclose(player.d.ctrl[mot.a],u[0]+np.eye(29)[0]*.02,atol=1.e-9)
    mujoco.mj_step(player.m,player.d)
    assert np.linalg.norm(player.d.qvel)<5.
