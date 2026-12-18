import numpy as np
import pytest


def test_motion_keeps_alignment_and_distinguishes_direction_from_speed():
    from supermimic.badminton.g1_running import compare,summary
    t=np.arange(76)/25.
    ref=np.column_stack([3.*t,t*0])
    valid=np.ones(len(t),bool)
    table=compare(t,ref,ref+.1,valid)
    r=summary(table)
    assert r['windows']==70
    assert r['fast']==70 and r['maintained']==70
    assert r['mean_error_m']==pytest.approx(.1*np.sqrt(2.))
    assert r['along_ratio']==pytest.approx(1.)
    assert summary(compare(t,ref,ref*.6,valid))['maintained']==0
    backward=summary(compare(t,ref,-ref,valid))
    assert backward['along_ratio']==pytest.approx(-1.)
    assert backward['maintained']==0
    still=summary(compare(t,ref*0,ref,valid))
    assert still['fast']==0 and still['along_ratio'] is None


def test_do_not_score_padded_lead_ins_gaps_or_outside_a_reception():
    from supermimic.badminton.g1_running import compare,within
    t=np.arange(26)/25.
    x=np.column_stack([3.*t,t*0])
    valid=t>=.2
    valid[14]=False
    table=compare(t,x,x,valid)
    assert np.all(table[:,0]>=.2)
    assert np.all((table[:,0]>t[14])|(table[:,1]<t[14]))
    assert len(table)==8
    assert len(within(table,.2,.48))==2
    assert not len(within(table,.4,.6))
    with pytest.raises(ValueError):
        compare(t[:-1],x,x,valid)
    with pytest.raises(ValueError):
        compare(t[::-1],x,x,valid)


def test_prevent_unrelated_time_or_side_rows_in_video_ui():
    from supermimic.badminton.g1_running import join
    shots=[dict(number=1,side=0,time=1.23)]
    m=dict(number=1,side=0,time=1.23,run_windows=3,reference_run_mps=4.,matched_run_mps=3.)
    assert join(shots,[m])[0]['matched_run_mps']==3.
    for bad in [dict(m,side=1),dict(m,time=1.3),dict(m,number=2)]:
        with pytest.raises(ValueError):
            join(shots,[bad])

def test_stride_correction_adds_measured_fast_motion_without_changing_jumps_or_slots():
    from supermimic.badminton.g1_running import adjust
    t=np.arange(401)*.01
    q=np.zeros((len(t),36))
    q[:,0]=1.5*t
    q[:,2]=.75
    q[:,3]=1.
    v=np.zeros((len(t),35))
    v[:,0]=1.5
    r=np.arange(101)*.04
    ref=np.column_stack([3.*r,0.*r])
    visible=np.ones(len(r),bool)
    visible[40:55]=False
    out,u=adjust(t,q,v,r,ref,visible,1.)
    assert u[100,0]==pytest.approx(3.,abs=.02)
    np.testing.assert_allclose(u[150:226],v[150:226])
    np.testing.assert_allclose(out[150:226],q[150:226])
    np.testing.assert_array_equal(out[:,2:],q[:,2:])
    np.testing.assert_array_equal(u[:,2:],v[:,2:])
    assert np.max(np.abs(out-q))<=.181
    np.testing.assert_allclose(u[:12],v[:12])
    np.testing.assert_allclose(out[-12:],q[-12:])
    assert (v[:,0]==1.5).all() and np.allclose(q[:,0],1.5*t)
    # An isolated outlier cannot demand an unbounded speed.
    ref[62]+=150.
    z,w=adjust(t,q,v,r,ref,visible,1.5)
    assert np.linalg.norm(w[:,:2],axis=1).max()<=4.8500001
    with pytest.raises(ValueError):
        adjust(t,q,v,r,ref,visible,-2.)


def test_protect_solved_jump_and_ease_in_only_future_stride_targets():
    from supermimic.badminton.g1_running import after
    t=np.arange(50)*.01
    a=np.repeat(t[:,None],36,axis=1)
    b=np.ones_like(a)+a
    out=after(t,a,b,15)
    np.testing.assert_array_equal(out[:16],a[:16])
    np.testing.assert_allclose(out[25]-a[25],.5)
    np.testing.assert_allclose(out[35:],b[35:])
    np.testing.assert_array_equal(after(t,a,b,0),b)
    assert np.all(np.diff(out[:,0])>0)

def test_forward_running_cost_matches_tangent_gradient_and_has_no_quaternion_shift():
    from supermimic.badminton.g1_running import PaceCost
    rng=np.random.default_rng(91)
    n=16
    state=np.zeros((n,71))
    state[:,3]=1.
    q=state[:,:36].copy()
    v=state[:,36:].copy()
    q[5:9,:2]=[.12,-.06]
    v[5:9,:2]=[1.4,-.87]
    objective=PaceCost(state,q,v,.8,1.3)
    test=state[2:13]+rng.normal(0.,.04,(11,71))
    H=np.zeros((11,99,99))
    g=np.zeros((11,99))
    loss=objective(2,test,H,g)
    np.testing.assert_array_equal(loss[:3],0.)
    np.testing.assert_array_equal(loss[7:],0.)
    assert (loss[3:7]>0.).all()
    np.testing.assert_array_equal(np.flatnonzero(abs(g).max(0)),[0,1,35,36])
    samples=[]
    for col in (0,1,36,37):
        for dx in (-1.e-6,1.e-6):
            x=test.copy()
            x[:,col]+=dx
            samples.append(x)
    batch=objective(2,np.stack(samples))
    slope=(batch[1::2]-batch[::2]).T/(2.e-6)
    np.testing.assert_allclose(.5*slope,g[:,[0,1,35,36]],rtol=1.e-6,atol=1.e-7)
    assert np.all(np.linalg.eigvalsh(H)>=-1.e-9)
    np.testing.assert_array_equal(state[:,36:38],0.)


def test_forward_running_cost_preserves_previous_camera_objective_and_zero_target():
    from supermimic.badminton.g1_running import PaceCost
    X=np.zeros((14,71))
    q=X[:,:36].copy()
    v=X[:,36:].copy()
    v[:,0]=1.4
    def previous(start,x,H,g):
        if g is not None:
            g[:,7]+=1.
        return np.full(x.shape[:-1],12.)
    obj=PaceCost(X,q,v,0.,1.,previous)
    H=np.zeros((7,99,99))
    g=np.zeros((7,99))
    out=obj(7,X[:7],H,g)
    assert np.all(out>12.)
    np.testing.assert_array_equal(g[:,7],1.)
    np.testing.assert_array_equal(g[:,:2],0.)
    matched=np.column_stack((q,v))
    np.testing.assert_allclose(obj(0,matched),12.)
    for bad in (-.1,float('inf'),float('nan')):
        with pytest.raises(ValueError):
            PaceCost(X,q,v,1.,bad)
