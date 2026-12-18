"""A running receiver can replan from measurement. Simulation stays continuous."""
from types import SimpleNamespace

import numpy as np
import pytest


def make_data(n=151):
    x=np.zeros((n+1,71))
    x[:,2:4]=[.745,1.]
    x[:,0]=np.sin(np.linspace(0,np.pi,n+1))*.8
    return x


def test_only_nonstationary_at_risk_approaches_are_replanned_at_launch():
    from supermimic.badminton.g1_restep import needs_replan
    x=make_data()
    assert needs_replan(x,91,{'stable':[False,False]})
    assert not needs_replan(x,91,{'stable':[False,True]})
    assert not needs_replan(x,91,{'stable':[]})
    assert not needs_replan(x,91,None)
    assert not needs_replan(x,28,{'stable':[False]})
    x[:,0]=0.
    assert not needs_replan(x,91,{'stable':[False]})


def test_no_step_may_trade_an_inaccurate_contact_for_a_good_end_position():
    from supermimic.badminton.g1_restep import admissible
    x=make_data()
    assert admissible(x,x.copy(),.08)
    assert not admissible(x,x.copy(),.29)
    for i,k,d in [(31,2,-.27),(22,0,.43),(-1,1,.19),(-1,36,-1.),(4,5,np.nan)]:
        y=x.copy()
        y[i,k]+=d
        assert not admissible(x,y,.05)


def test_control_replacement_does_not_touch_plant_or_reserved_neighbors():
    from supermimic.badminton.g1_restep import commit
    x=make_data(12)
    y=make_data(6)
    y[:,1]=.15
    p=SimpleNamespace(nom=x[:,:36].copy(), speed=x[:,36:].copy(),u=np.zeros((12,29)),
         step=3,free=9,K=np.zeros((12,29,70)),scale=.75,d=SimpleNamespace(qpos=x[3,:36].copy()))
    u=np.ones((6,29))
    k=np.full((6,29,70),.375)
    with pytest.raises(ValueError):
        commit(p,y,u[:-1],k)
    assert not p.u.any()
    commit(p,y,u,k)
    np.testing.assert_array_equal(p.d.qpos,x[3,:36])
    np.testing.assert_array_equal(p.nom[:3],x[:3,:36])
    np.testing.assert_array_equal(p.nom[9:],x[9:,:36])
    np.testing.assert_array_equal(p.nom[3:9],y[:-1,:36])
    assert not p.u[:3].any() and not p.K[9:].any()
    assert (p.K[3:9]==.5).all() and (p.u[3:9]==1.).all()


def test_receding_horizon_preserves_each_dynamics_prefix_and_warm_start(monkeypatch):
    from supermimic.badminton.g1_restep import solve
    from supermimic.badminton import g1_ddp
    calls=[]
    x=make_data(125)
    y=x.copy()
    y[:,0]+=.013
    initial=np.zeros((125,29,70))
    def window(obj,start,state,warm,horizon,loops,initial_gain,overlap,use_bridge,**kw):
        assert use_bridge and initial_gain is initial and loops==4
        assert (overlap is None)==(start==0)
        np.testing.assert_array_equal(state,y[start])
        assert (warm==start).all()
        n=min(horizon,125-start)
        calls.append(start)
        return dict(X=y[start:start+n+1],warm=np.arange(start,start+n+1)[:,None]+np.zeros((n+1,35)),
                    K=initial[:n],U=np.full((n,29),start)),[]
    monkeypatch.setattr(g1_ddp,'window',window)
    pred,u,k=solve(SimpleNamespace(X=x),y[0],np.zeros(35),initial,4,.6)
    np.testing.assert_array_equal(pred,y)
    assert len(calls)>2 and calls[0]==0
    assert u.shape==(125,29) and k.shape==initial.shape and u[-1,0]==calls[-1]


def test_rescue_needs_poor_predicted_contact_across_all_strides():
    from supermimic.badminton.g1_restep import needs_replan
    x=make_data()
    for errors,stable,expected in (([1.,1.24],[False,False],True),([.7,1.65],[False,False],False),
                                   ([1.21,1.21],[False,True],False),
                                   ([],[False],False),([1.,np.nan],[False,False],False)):
        assert bool(needs_replan(x,91,dict(stable=stable,errors=errors),.9))==expected


def test_extra_collision_cost_has_a_bounded_lifetime():
    from supermimic.badminton.g1_restep import protect,expire
    b=SimpleNamespace(probe=None,brake=object(),ground=None,next=19,obj=SimpleNamespace(body_cost=None))
    old=b.brake
    costs=[object() for _ in range(4)]
    protect(b,6,37,costs)
    assert b.next==6 and b.obj.body_cost is costs[0] and b.probe is costs[1]
    assert b.brake is costs[2] and b.ground is costs[3]
    expire(b,36)
    assert b.obj.body_cost is costs[0]
    protect(b,25,50,costs)
    expire(b,37)
    assert b.obj.body_cost is costs[0]
    expire(b,50)
    expire(b,51)
    assert b.obj.body_cost is None and b.probe is None and b.ground is None and b.brake is old


def test_stretch_uses_only_reachable_times_of_a_losing_flight():
    from supermimic.badminton.g1_restep import stretch
    from supermimic.badminton.g1_exchange import contact_grid
    from supermimic.badminton.video_pair import Air
    source=np.array([-3.,.1,1.1,10.,0.,6.])
    sample=Air(0.,source[:3],source[3:])
    target=sample.state(1.)[:3]+[0.,.33,0.]
    assert target[0]>0.
    centers=np.array([target])
    fair=source.copy()
    assert not contact_grid(0.,fair,centers,[.5],0,.247)
    hit=stretch(0.,fair,1,centers,[.5],[0],.47,[True])
    assert hit is not None and hit[2]==0 and hit[0]==pytest.approx(.33)
    assert hit[1]==100
    np.testing.assert_allclose(hit[3],sample.state(1.))
    assert stretch(0.,fair,1,centers,[.5],[0],.31,[True]) is None
    assert stretch(0.,fair,1,centers,[.5],[99],.47,[True]) is None
    assert stretch(0.,fair,1,centers,[.5],[0],.47,[False]) is None
    wide=source.copy()
    wide[1]=3.2
    assert stretch(0.,wide,1,centers+[0.,3.1,0.],[.5],[0],.47,[True]) is None
    np.testing.assert_array_equal(source,fair)


def test_stretch_prior_follows_measured_flight_and_preserves_clock():
    from supermimic.badminton.g1_restep import prepare_contact
    e=prepare_contact(np.array([3.64,-1.25,1.23,3.88,-.71,-4.95]),.87)
    np.testing.assert_allclose(e['point'],[3.64,-1.25,1.23])
    np.testing.assert_allclose(e['incoming'],[3.88,-.71,-4.95])
    assert e['outgoing'][0]<0. and e['time']==.87
    assert np.linalg.norm(e['normal'])==pytest.approx(1.)
    np.testing.assert_allclose(np.cross(e['normal'],e['outgoing']-e['incoming']),0.,atol=1.e-9)
