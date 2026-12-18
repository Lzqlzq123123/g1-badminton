"""Candidate timing and foot poses only, followed by two dynamics solves."""
import numpy as np
import pytest


def test_support_alternates_preserving_other_controls_and_approximate_vertical_impulse():
    from supermimic.badminton.g1_cadence import contacts
    t=np.linspace(0.,2.1,213)
    t[83:121]+=.001
    on=np.zeros((len(t),2))
    on[:,0]=336.
    for first in (0,1):
        a,b,x,seq=contacts(t,on,.3,1.7,7,first,.76)
        assert a==np.searchsorted(t,.3) and b==np.searchsorted(t,1.7)
        np.testing.assert_array_equal(x[:a],on[:a])
        np.testing.assert_array_equal(x[b:],on[b:])
        assert len(seq)==7
        for i,(j,start,stop) in enumerate(seq):
            assert j==(first+i)%2 and start>=.3 and start<stop<=1.7
            part=(t>=start)&(t<stop)
            assert x[part,j].min()>0. and x[part,1-j].max()==0.
        assert (x[a:b].sum(axis=1)==0.).mean()==pytest.approx(.24,abs=.04)
        assert np.trapezoid(x[a:b].sum(1),t[a:b])==pytest.approx(336.*1.4,rel=.02)
    assert np.all(on[:,0]==336.)
    for bad in [(.3,1.7,2,0,.7),(.1,.5,10,1,.7),(.1,1.7,6,2,.7),
                (.1,1.7,6.2,0,.7),(.3,3.,8,1,.7),(.3,1.7,5,1,1.05)]:
        with pytest.raises(ValueError):
            contacts(t,on,*bad)


def test_schedule_cannot_erase_an_overhead_jump_or_a_locked_prefix():
    from supermimic.badminton.g1_cadence import reseed
    t=np.arange(301)*.01
    data=dict(t=t,on=np.full((len(t),2),168.),load=np.zeros((len(t),2,4,3)),
              hits=np.zeros((len(t),8)),clearance=np.full((len(t),2),.1))
    init=np.zeros((len(t),36))
    data['hits'][140,0]=1.
    for e in [(90,1.4), (3,1.41)]:
        with pytest.raises(ValueError):
            reseed(None,None,data,init,e[0],(.6,1.83,6,0,.76),0.)
    data['hits'][140,0]=0.
    data['on'][62:102]=0.
    with pytest.raises(ValueError):
        reseed(None,None,data,init,3,(.6,1.83,6,0,.76),0.)
    data['on'][:]=168.
    x=reseed(None,None,data,init,3,(.6,1.83,6,0,.76),0.)
    np.testing.assert_array_equal(x,init)
    assert np.all(data['clearance'][60:183]==0.)
    assert np.all(data['clearance'][:60]==.1)
    np.testing.assert_allclose(data['load'][60:183,:,:,2].sum(axis=2),data['on'][60:183])
    assert np.all(data['load'][:60]==0.)


def test_running_seed_alternates_feet_in_world_coordinates_without_moving_the_pelvis():
    import mujoco
    from supermimic.badminton.g1_cadence import reseed
    from supermimic.badminton.mimic_motor import build
    m,d,mot=build('right')
    t=np.arange(161)*.01
    q=np.zeros((len(t),36))
    q[:,0]=2.7*t
    q[:,2:4]=[.704,1.]
    q[:,7:19]=[-.54,.02,0.,.96,-.42,-.02,-.54,-.02,0.,.96,-.42,.02]
    prior=dict(t=t,on=np.full((len(t),2),168.),q=q.copy(),hits=np.zeros((len(t),8)),
               desired=q.copy(),desired_v=np.zeros((len(t),35)),load=np.zeros((len(t),2,4,3)))
    seed=reseed(m,mot,prior,q,5,(.2,1.4,6,0,.75),1.)
    np.testing.assert_array_equal(seed[:,:7],q[:,:7])
    np.testing.assert_array_equal(seed[:,19:],q[:,19:])
    np.testing.assert_array_equal(seed[:21],q[:21])
    np.testing.assert_array_equal(seed[140:],q[140:])
    np.testing.assert_array_equal(prior['q'],q)
    assert np.all(seed[:,7:19]<m.jnt_range[1:13,1])
    assert np.all(seed[:,7:19]>m.jnt_range[1:13,0])
    feet=[]
    for i in range(64,77):
        d.qpos[:]=seed[i]
        mujoco.mj_fwdPosition(m,d)
        feet.append(d.geom_xpos[mot.foot_capsules].mean(axis=1))
    feet=np.array(feet)
    assert np.ptp(feet[:,0,0])<.025
    assert np.ptp(feet[:,1,0])>.47
    assert np.abs(feet[:,0,2]-.01).max()<.025
    assert feet[:,1,2].max()>.075
    assert np.max(np.abs(prior['desired_v'][:,6:18]))>1.
