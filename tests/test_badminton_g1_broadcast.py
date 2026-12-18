import copy

import numpy as np
import pytest


def test_camera_reframes_a_high_clear_and_then_restores_original_lens():
    from supermimic.badminton.court_view import project
    from supermimic.badminton.g1_broadcast import TrackingLens
    t=np.r_[np.arange(0,5,.0017),5.]
    b=np.column_stack((.5*np.sin(t),.14+1.65*np.exp(-((t-2)/.6)**2),t))
    eye=np.array([-13.,.2,4.])
    mat=np.eye(4)
    cam=TrackingLens((eye,mat),t,b)
    ratios=[]
    for i in range(0,len(t),7):
        e,m=cam.camera(t[i])
        np.testing.assert_array_equal(eye,e)
        np.testing.assert_array_equal(mat[2:],m[2:])
        x,y=project(m,b[i:i+1],640,360)[0]
        assert 12<=x<=628 and 15<=y<340
        ratios.append(m[0,0])
    assert min(ratios)<.76
    assert max(abs(np.diff(ratios)))<.018
    np.testing.assert_allclose(cam.camera(5.)[1],mat,atol=.0001)
    np.testing.assert_array_equal(mat,np.eye(4))


def test_low_shot_requires_no_camera_movement():
    from supermimic.badminton.g1_broadcast import TrackingLens
    t=np.linspace(0,1,101)
    cam=TrackingLens((np.zeros(3),np.eye(4)),t,np.zeros((101,3)))
    for stamp in (-.1,.03,.6,1.,1.1):
        np.testing.assert_array_equal(cam.camera(stamp)[1],np.eye(4))


def test_measurements_require_matching_verified_motor_and_ball_history():
    from supermimic.badminton.g1_broadcast import annotated
    hit=dict(time=1.,side=0,point=[-5.,0.,2.19],incoming=[-5.,0.,-3.6],
             outgoing=[47.,.4,-1.],category='High Clear')
    info=dict(contacts=1,fault='ground',net_crossings=1,
              mode='actuated_guided',hits=[hit],duration=2.)
    stroke=dict(index=1,time=1.,side=0,position=hit['point'].copy(),
                outgoing_mps=np.linalg.norm(hit['outgoing']),push=dict(bilateral=True),
                jump=dict(left_m=.31,right_m=.4,flight_s=.27,both_feet_airborne=True))
    check=dict(same_grid=True,max_ball_error=0.,max_motor_q_error=0.,recovery_error=0.,
               contacts=1,fault='ground',net_crossings=1,duration=2.,strokes=[stroke])
    new=annotated(info,check)
    assert new['hits'][0]['category']=='Bilateral Smash'
    assert hit['category']=='High Clear'
    for field in ('max_ball_error','recovery_error','max_motor_q_error','contacts'):
        with pytest.raises(ValueError):
            annotated(info,dict(check,**{field:1.e-5}))
    wrong=copy.deepcopy(stroke)
    wrong['position'][1]+=.01
    with pytest.raises(ValueError):
        annotated(info,dict(check,strokes=[wrong]))
    stroke['jump']['flight_s']=.05
    assert annotated(info,check)['hits'][0]['category']=='Smash(Full-length)'


def test_motion_columns_are_actual_horizontal_speed_and_the_lower_foot():
    from supermimic.badminton.g1_broadcast import Motion
    samples={}
    for j in (0,1):
        t=np.linspace(0.,2.,101)
        samples[f't_{j}']=t
        samples[f'v_{j}']=np.tile([3.,4.,17.],(len(t),1))
        samples[f'sole_{j}']=np.column_stack([.125*t-j,.33*t])
    m=Motion(samples)
    assert m.at(1.,0)==pytest.approx((5.,.125))
    assert m.at(1.,1)==pytest.approx((5.,0.))
    assert m.at(.53,0)==pytest.approx((5.,.06625))


def test_classify_frontcourt_kill_separately_from_backcourt_jump_smashes():
    from supermimic.badminton.g1_broadcast import annotated
    hit=dict(time=1.,side=0,point=[-2.01,.84,2.04],incoming=[-5.,0.,-3.6],
             outgoing=[60.,.4,-14.],category='High Clear')
    info=dict(contacts=1,fault='ground',net_crossings=1,
              mode='actuated_guided',hits=[hit],duration=2.)
    stroke=dict(index=1,time=1.,side=0,position=hit['point'].copy(),
                outgoing_mps=np.linalg.norm(hit['outgoing']),push=dict(bilateral=True),
                jump=dict(left_m=.068,right_m=.093,flight_s=.274,both_feet_airborne=True))
    check=dict(same_grid=True,max_ball_error=0.,max_motor_q_error=0.,recovery_error=0.,
               contacts=1,fault='ground',net_crossings=1,duration=2.,strokes=[stroke])
    assert annotated(info,check)['hits'][0]['category']=='Net Kill'
    assert hit['category']=='High Clear'

def test_low_baseline_lens_covers_both_robots_and_high_flights_without_moving_eye():
    from supermimic.badminton.court_view import calibrated_view,project
    from supermimic.badminton.g1_broadcast import PairLens
    p=np.array([[676.,551.63,12.75,3345.2],[-48.24,182.25,-809.91,2810.89],
                [-.30,.95,.01,10.77]])
    base=calibrated_view(p,close=True)
    t=np.arange(0.,7.,.004)
    pts=np.zeros((len(t),5,3))
    pts[:,:2]=[[-5.7,2.39,0.],[-5.7,2.39,2.5]]
    pts[:,2:4]=[[4.9,-2.,0.],[4.9,-2.,1.74]]
    pts[:,4,0]=np.sin(3.*t)*5.4
    pts[:,4,2]=.48+5.9*np.sin(1.5*t)**2
    cam=PairLens(base,t,pts)
    for i in range(0,len(t),7):
        eye,mat=cam.camera(t[i])
        assert np.array_equal(eye,base[0])
        np.testing.assert_array_equal(mat[2:],base[1][2:])
        xy=project(mat,pts[i],640,360)
        assert (xy>[42,12]).all() and (xy<[598,348]).all()
        clip=pts[i]@mat[:,:3].T+mat[:,3]
        assert (np.abs(clip[:,2]/clip[:,3])<1.).all()
    assert np.abs(np.diff(cam.zoom)).max()<.03
    with pytest.raises(ValueError):
        PairLens(base,t[::-1],pts)
