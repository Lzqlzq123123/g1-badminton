import numpy as np


def test_time_of_flight_inverse_and_drag_match_high_precision():
    from scipy.integrate import solve_ivp
    from supermimic.badminton.video_flight import flight, shoot, DRAG
    velocity=np.array([[74.,12.,-5.],[-19.,7.,15.],[4.,-.6,3.]])
    t=np.array([.48,1.48,.63])
    dx,v=flight(velocity,t)
    for x,w,q,h in zip(dx,v,velocity,t):
        def rhs(_,y):
            z=y[3:]
            return np.r_[z,[0.,0.,-9.81]-DRAG*np.linalg.norm(z)*z]
        final=solve_ivp(rhs,[0.,h],np.r_[np.zeros(3),q],rtol=1e-11,atol=1e-11)
        np.testing.assert_allclose(np.r_[x,w],final.y[:,-1],atol=3.e-5)
    np.testing.assert_allclose(shoot(dx,t),velocity,atol=1e-5)
    assert np.all(np.linalg.norm(v[:2],axis=1)<np.linalg.norm(velocity[:2],axis=1))


def test_invert_camera_at_known_depth_and_detect_ambiguous_contact():
    from supermimic.badminton.video_flight import court_pixel, depth_point
    p=np.array([[50.,12.,-3.,320.],[0.,-7.,-55.,215.],[0.,.038,-.009,1.]])
    xyz=np.array([[4.3,-1.3,1.55],[-5.7,1.2,2.76]])
    uv=court_pixel(p,xyz)
    np.testing.assert_allclose(depth_point(p,uv,xyz[:,0]),xyz,atol=1.e-6)
    assert uv[0,0]>320 and uv[1,0]<320


def test_racket_normal_and_speed_create_return_by_contact_law():
    from supermimic.badminton.video_flight import impact, face_velocity
    incoming=np.array([[-7.,-.8,-5.],[2.,.9,-2.]])
    target=np.array([[54.,6.,-3.2],[-11.,1.,4.]])
    n,v=face_velocity(incoming,target,.72)
    out=impact(incoming,n,v,.72)
    np.testing.assert_allclose(out,target,atol=1.e-10)
    np.testing.assert_allclose(impact(incoming,-n,v,.72),incoming)

def test_camera_crop_does_not_turn_the_first_observation_into_a_phantom_shot():
    from supermimic.badminton.video_flight import receive_first
    r=dict(xyz=np.ones((3,3)),frame=np.array([.5,19.,37.]),velocity=np.ones((2,3)),
           drag=np.ones(2)*.22,net=np.ones((2,3)),end_residual=np.zeros((2,3)),
           measurement_arc=np.array([0,0,1]),measurement_frame=np.array([1,5,32]))
    a=receive_first(r,25.)
    assert a['frame'].tolist()==[19.,37.]
    assert len(a['velocity'])==len(a['net'])==1
    assert a['measurement_arc'].tolist()==[-1,-1,0]
    assert len(r['frame'])==3 and a['initial_position'].shape==(3,)
    assert a['initial_position'][0] < r['xyz'][0,0]


def test_camera_floor_event_is_not_a_fictitious_racket_contact():
    from supermimic.badminton.video_flight import court_pixel,floor_point,estimate,flight,shoot
    p=np.array([[50.,12.,-3.,320.],[0.,-7.,-55.,215.],[0.,.038,-.009,1.]])
    pts=np.array([[-2.7,-1.,1.02],[3.65,1.1,1.86],[-2.52,2.72,.013]])
    t=np.array([2.,32.,59.])
    uv=court_pixel(p,pts)
    np.testing.assert_allclose(floor_point(p,uv[-1]),pts[-1],atol=1.e-8)
    # After the ground hit, detections can include bounces. Exclude them.
    obs=np.zeros((71,4))
    for a,b,start,stop in zip(t[:-1],t[1:],pts[:-1],pts[1:],strict=True):
        k=np.arange(int(a),int(b))
        v=shoot(stop-start,(b-a)/25.)
        x=start+flight(np.tile(v,(len(k),1)),(k-a)/25.)[0]
        obs[k,:2]=court_pixel(p,x)
    obs[:,2]=.99
    obs[59:,:2]=uv[-1]+[27.,-15.]
    centers=pts[:-1].copy()
    centers[:,0]+=[-.64,.64]
    centers[:,2]=.8
    r,m=estimate(p,obs,centers,t,initial_uv=uv,ground=True)
    assert m['median_px']<.05 and m['max_gap']<.001
    assert r['frame'].shape==(2,) and r['velocity'].shape==(2,3)
    assert r['measurement_frame'].max()<59
    np.testing.assert_allclose(r['xyz'],pts[:-1],atol=.005)
    np.testing.assert_allclose(r['landing'],np.r_[pts[-1],59/25.],atol=.003)
    assert r['landing'][2]==.013


def test_floor_annotation_validation_forbids_fake_extra_return_or_other_split():
    import pytest
    from supermimic.badminton.video_flight import ground_inputs
    meta=dict(index=84,split='train',fps=25.,frames=75,original_frame=120,
              events=[dict(location='Lower Half',start=120),dict(location='Upper Half',start=150)])
    corners=dict(sides=np.array([0,1]),corner_frame=np.array([1.,31.3]),
                 corner_uv=np.array([[341.,202.],[221.,101.]]),centers=np.zeros((2,3)))
    landing=[68.2,163.,247.]
    t,uv=ground_inputs(meta,corners,landing)
    np.testing.assert_array_equal(t,[1.,31.3,68.2])
    np.testing.assert_array_equal(uv[-1],[163.,247.])
    for broken in (dict(meta,split='test'),dict(meta,index=87),
                   dict(meta,events=meta['events'][:-1])):
        with pytest.raises(ValueError):
            ground_inputs(broken,corners,landing)
    with pytest.raises(ValueError):
        ground_inputs(meta,corners,[88.1,163.,247.])
    with pytest.raises(ValueError):
        ground_inputs(meta,dict(corners,sides=np.array([1,0])),landing)


def test_recover_preceding_flight_from_visible_prefix_without_counting_a_serve():
    import pytest
    from supermimic.badminton.video_flight import court_pixel, flight, incoming_prefix
    p=np.array([[50.,12.,-3.,320.],[0.,-7.,-55.,215.],[0.,.038,-.009,1.]])
    frames=np.arange(18)
    v=np.array([11.,-2.,2.8])
    start=np.array([-1.64,.32,1.54])
    end=start+flight(v,.64)[0]
    uv=court_pixel(p,start+flight(v,frames/25.)[0])
    detection=np.c_[uv,np.full(18,.83),np.full(18,.04)]
    detection[4,2]=0.
    detection[17,0]+=160.
    record=dict(xyz=end[None],frame=np.array([16.]),measurement_frame=np.array([17]),
                measurement_arc=np.array([0]),error=np.zeros((1,2)))
    result=incoming_prefix(p,detection,record,25.)
    np.testing.assert_allclose(result['initial_position'],start,atol=.003)
    assert len(result['frame'])==1 and (result['measurement_arc']==-1).sum()==15
    assert result['measurement_arc'][-1]==0 and 'initial_position' not in record
    with pytest.raises(ValueError):
        incoming_prefix(p,detection,dict(record,frame=np.array([3.])),25.)


def test_net_constraint_follows_drag_across_near_and_deep_strokes():
    from supermimic.badminton.video_flight import fitted_crossing, net_intersection
    p=np.array([[-.29,-1.9,.91],[5.7,1.,3.2],[-5.,.6,2.37],[2.,-.3,1.15]])
    v=np.array([[7.,-.3,7.],[-66.,0.,-8.],[25.,1.,12.],[-9.,-.8,6.]])
    dt=np.array([1.1,.42,1.36,.75])
    k=np.array([.251,.218,.185,.22])
    ref=net_intersection(p,v,dt,k)
    actual=fitted_crossing(p[None],v[None],dt[None],k[None])
    np.testing.assert_allclose(actual[0],ref,atol=3.e-4)
    assert np.isfinite(fitted_crossing(p,v*0.,dt,k)).all()


def test_known_pass_over_net_constrains_uncertain_monocular_depth():
    from supermimic.badminton.video_flight import court_pixel, estimate, flight, shoot
    p=np.array([[0.,-50.,0.,320.],[-3.,0.,-50.,240.],[.038,0.,-.009,1.]])
    pts=np.array([[-1.85,1.,1.20],[.4,-.1,.86],[-4.7,.1,1.9]])
    t=np.array([1.5,17.75,51.])
    obs=np.zeros((53,4))
    for a,b,start,stop in zip(t[:-1],t[1:],pts[:-1],pts[1:],strict=True):
        idx=np.arange(int(np.ceil(a)),int(np.ceil(b)))
        v=shoot(stop-start,(b-a)/25.)
        x=start+flight(v,(idx-a)/25.)[0]
        obs[idx,:2]=court_pixel(p,x)
        obs[idx,2]=.98
    centers=pts.copy()
    centers[:,0]+=[-.64,.64,-.64]
    centers[:,2]=.76
    uv=court_pixel(p,pts)
    _,base=estimate(p,obs,centers,t,initial_uv=uv)
    fit,checked=estimate(p,obs,centers,t,initial_uv=uv,clear_net=True)
    assert base['min_net_z']<1.48 and checked['min_net_z']>1.535
    assert np.max(abs(fit['end_residual']))<.05


def test_reviewed_floor_pixel_constrains_only_the_last_node():
    import pytest
    from supermimic.badminton.video_flight import court_pixel,estimate,flight,shoot
    camera=np.array([[51.,10.,-3.,320.],[0.,-8.,-56.,215.],[0.,.038,-.009,1.]])
    points=np.array([[-2.7,-1.,1.02],[3.65,1.1,1.86],[-2.52,2.72,.013]])
    frame=np.array([2.,32.,59.])
    reads=np.zeros((72,4))
    for a,b,x,y in zip(frame[:-1],frame[1:],points[:-1],points[1:],strict=True):
        k=np.arange(int(a),int(b))
        v=shoot(y-x,(b-a)/25.)
        reads[k,:2]=court_pixel(camera,x+flight(np.tile(v,(len(k),1)),(k-a)/25.)[0])
    reads[:,2]=1.
    # Perspective bias on the last few moving detections. The actual
    # ground marker comes from a separate, manually reviewed still frame.
    reads[52:59,:2]+=np.arange(7)[:,None]*[.79,-.76]
    reads[59:,:2]=[20.,30.]
    centers=points[:-1].copy()
    centers[:,0]+=[-.64,.64]
    centers[:,2]=.8
    uv=court_pixel(camera,points)
    def project(sigma):
        r,m=estimate(camera,reads,centers,frame,initial_uv=uv,ground=True,marker_sigma=sigma)
        assert r['landing'][2]==.013 and r['measurement_frame'].max()<59
        error=np.linalg.norm(court_pixel(camera,r['landing'][:3])-uv[-1])
        assert abs(m['marker_error_px']-error)<1.e-8
        return error
    assert project(.5)<.4*project(25.)
    for sigma in (-1.,0.,np.inf,np.nan):
        with pytest.raises(ValueError):
            project(sigma)
    with pytest.raises(ValueError):
        estimate(camera,reads,centers,frame,initial_uv=uv,ground=False,marker_sigma=1.)
    with pytest.raises(ValueError):
        estimate(camera,reads,centers,frame,ground=True,marker_sigma=1.)
