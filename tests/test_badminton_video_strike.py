import numpy as np


def test_contact_sensitivities_predict_net_height_and_return_directions():
    from supermimic.badminton.video_strike import ballistics
    from supermimic.badminton.video_flight import flight, impact
    a=np.array([[-4.,1.,2.],[3.,-.75,1.],[-3.,1.,.87],[5.,-1.,1.9]])
    t=np.array([0.,.47,1.35,2.22])
    out=ballistics(a,t)
    np.testing.assert_allclose(impact(out['incoming'],out['n'],out['face_v']),out['v'],atol=1e-8)
    np.testing.assert_allclose(out['plane'][:,0],0.,atol=1e-5)
    np.testing.assert_allclose(a[1:],a[:-1]+flight(out['v'][:-1],np.diff(t))[0],atol=1e-5)
    shift=np.random.default_rng(1).normal(size=a.shape)*.0001
    two=ballistics(a+shift,t)
    diff=np.diff(shift,axis=0)
    for key in ('v','incoming'):
        j=out['d'+key]
        dv=(j@diff[...,None])[...,0]
        sl=slice(1,None) if key=='incoming' else slice(None,-1)
        np.testing.assert_allclose((two[key]-out[key])[sl],dv,atol=1.e-6)
    jac=out['dplane']
    np.testing.assert_allclose(two['plane']-out['plane'],
       (jac@np.column_stack([shift[:-1],shift[1:]])[...,None])[...,0],atol=3e-7)


def test_hand_selection_uses_provenance_not_the_fixed_camera_side():
    from supermimic.badminton.video_strike import strike_indices
    a = strike_indices(np.array([True,False,True]))
    assert a.shape==(3,10)
    for idx,start in zip(a,[21,28,21]):
        assert list(idx)==[18,19,20,*range(start,start+7)]


def test_last_drive_reaches_measured_floor_without_a_return_or_velocity_override():
    import pytest
    import torch
    from supermimic.badminton.video_strike import ballistics,local_ballistics
    from supermimic.badminton.video_flight import impact
    from supermimic.badminton.video_pair import Air
    a=np.array([[-2.7,-1.,1.02],[3.65,1.1,1.86]])
    t=np.array([.08,1.28])
    target=np.array([-2.52,2.72,.013,2.36])
    r=ballistics(a,t,landing=target)
    np.testing.assert_allclose(impact(r['incoming'],r['n'],r['face_v']),r['v'],atol=1.e-9)
    air=Air(t[-1],a[-1],r['v'][-1])
    end,fault=air.fault()
    assert fault=='ground' and abs(end-target[-1])<.00001
    np.testing.assert_allclose(air.state(end)[:3],target[:3],atol=1.e-5)
    assert len(r['plane'])==len(a)
    shift=np.random.default_rng(85).normal(size=a.shape)*.0001
    nxt=ballistics(a+shift,t,landing=target)
    n,speed,plane=local_ballistics({k:torch.tensor(v) for k,v in r.items()},torch.tensor(shift))
    np.testing.assert_allclose(n.numpy(),nxt['n'],atol=1.e-6)
    np.testing.assert_allclose(plane.numpy(),nxt['plane'],atol=1.e-6)
    with pytest.raises(ValueError):
        ballistics(a,t,landing=target*[1.,1.,1.,.4])
    with pytest.raises(ValueError):
        ballistics(a,t,landing=target*[-1.,1.,1.,1.])


def test_reviewed_same_side_mishit_preserves_contact_without_credit_for_crossing():
    from supermimic.badminton.video_strike import ballistics,local_ballistics
    from supermimic.badminton.video_pair import Air
    import torch
    p=np.array([[3.6,1.,2.7],[-3.62,.52,.66]])
    t=np.array([.61,1.12])
    floor=np.array([-1.9,-1.32,.013,2.49])
    m=ballistics(p,t,landing=floor,same_side=True)
    assert m['plane'].shape==(1,3) and len(m['v'])==2
    n,_,net=local_ballistics({k:torch.as_tensor(v) for k,v in m.items()},
                               torch.zeros((2,3),dtype=torch.float64))
    assert n.shape==(2,3) and net.shape==(1,3)
    air=Air(t[-1],p[-1],m['v'][-1])
    stop,fault=air.fault()
    assert fault=='ground' and (air.net() is None or air.net()>stop)
    np.testing.assert_allclose(np.r_[air.state(stop)[:3],stop],floor,atol=.0001)
    import pytest
    with pytest.raises(ValueError):
        ballistics(p,t,landing=floor*[-1.,1.,1.,1.],same_side=True)
    with pytest.raises(ValueError):
        ballistics(p,t,same_side=True)
