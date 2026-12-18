import numpy as np


def test_live_flight_does_not_depend_on_receiver_and_cannot_be_teleported():
    from supermimic.badminton.video_pair import Air
    from supermimic.badminton.video_flight import flight
    v=np.array([-44.,8.,4.])
    x=np.array([5.,-.75,2.15])
    a=Air(1.3,x,v,1.1)
    dx,dv=flight(v,.92)
    np.testing.assert_allclose(a.state(2.22),np.r_[x+dx,dv],atol=3.e-5)
    np.testing.assert_allclose(a.state(1.3),np.r_[x,v],atol=1.e-11)
    assert a.net() is not None
    assert a.state(a.net())[0]**2<1.e-12


def test_moving_racket_changes_the_ball_only_with_swept_geometric_overlap():
    from supermimic.badminton.video_pair import Air, find_hit, Racket
    a=Air(0.,np.array([1.,.0,1.4]),np.array([-4.,0.,1.]),.5)
    def paddle(t,offset=0.):
        return Racket(np.array([t*3.,offset,1.4]),np.eye(3)[:,[1,2,0]],np.array([3.,0.,0.]),np.zeros(3))
    assert find_hit(a,lambda t:paddle(t,.40),0.,.5) is None
    hit=find_hit(a,paddle,0.,.5)
    assert hit is not None
    assert hit['outgoing'][0]>0. and hit['incoming'][0]<0.
    np.testing.assert_allclose(hit['point'],a.state(hit['time'])[:3],atol=1e-10)
    assert abs(hit['point'][0]-hit['time']*3.-.017)<1.e-7


def test_flat_ball_hits_the_net_before_receiver():
    from supermimic.badminton.video_pair import Air
    a=Air(0.,np.array([1.,0.,1.]),np.array([-10.,0.,1.]),1.0)
    t,reason=a.fault()
    assert reason=='net' and 0.<t<.25
    b=Air(0.,np.array([1.,0.,1.8]),np.array([-10.,0.,2.]),1.0)
    assert b.fault()[1]=='ground'


def test_missed_swing_removes_refined_arm_without_changing_history_or_base():
    from types import SimpleNamespace
    from scipy.interpolate import CubicHermiteSpline
    from supermimic.badminton.video_pair import Player
    t=np.arange(0.,2.01,.1)
    x=np.tile(t[:,None],(1,35))
    x[10,21:28]+=2.
    grip=SimpleNamespace(index=np.r_[18:28])
    player=Player(CubicHermiteSpline(t,x,np.ones_like(x)),[1.],0,grip,50)
    player.withhold(0,.85)
    q,v=player.state(np.array([.84,1.,1.5]))
    np.testing.assert_allclose(q[:,0:21],np.tile(np.array([[.84],[1.],[1.5]]),(1,21)))
    np.testing.assert_allclose(q[[0,2]],player.clip([.84,1.5]))
    np.testing.assert_allclose(v[1,21:28],0.,atol=1.e-9)
    np.testing.assert_allclose(q[1,21:28],player.clip(.85)[21:28])
    q0,v0=player.state(.94)
    np.testing.assert_allclose(v0,(player.state(.940001)[0]-player.state(.939999)[0])/2.e-6,atol=1.e-6)

def test_open_point_has_a_live_incoming_shuttle_before_any_robot_contact():
    import pytest
    from supermimic.badminton.video_pair import opening,Air,Held
    from supermimic.badminton.video_strike import ballistics
    start=np.array([4.63,.73,2.26])
    pts=np.array([[-2.72,.68,1.17],[1.38,-1.,.90]])
    ts=np.array([.77,1.53])
    path=ballistics(pts,ts,start)
    state=path['opening']
    assert state.shape==(6,)
    air=opening(state)
    assert isinstance(air,Air)
    assert air.net()<ts[0]<air.fault()[0]
    np.testing.assert_allclose(air.state(ts[0]),np.r_[pts[0],path['incoming'][0]],atol=1.e-6)
    np.testing.assert_allclose(air.state(0.),state)
    assert isinstance(opening(pts[0]),Held)
    with pytest.raises(ValueError):
        opening(np.r_[state,0.])
    with pytest.raises(ValueError):
        opening(np.r_[state[:5],np.nan])


def test_an_unreachable_first_response_returns_a_fault_record():
    from supermimic.badminton.video_pair import play
    class Unready:
        def respond(self,*args):
            raise ValueError('No room for swing')
    guide={'point':np.array([[-1.8,0.,1.]]),'t':[.12],'sides':[0]}
    hits,arcs,nets,end,fault,detail=play([Unready()],guide)
    assert not hits and not arcs and not nets and end==0.
    assert (fault,detail)==('no_serve','No room for swing')
