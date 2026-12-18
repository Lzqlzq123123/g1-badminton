"""A new reception can change commands only after the serve has left."""
import numpy as np
import pytest


def _fixture():
    n=201
    state=np.zeros((n,36))
    state[:,3]=1.
    state[:,0]=np.arange(n)*.01
    serve=dict(t=np.arange(n)*.01,q=state.copy(),v=np.zeros((n,35)),
               ctrl=np.zeros((n-1,29)),K=np.zeros((n-1,29,70)),
               recoil=np.zeros((n-1,35)),steps=np.full(n-1,20),
               hits=np.zeros((n,8)),warm=np.zeros((n,35)))
    step={k:v.copy() for k,v in serve.items()}
    for trial,tick in ((serve,49),(step,135)):
        trial['recoil'][tick]=.002
        trial['hits'][tick,:4]=[1.,5.24,.9,1.14]
        trial['hits'][tick,4]=1.
    step['q'][:,0]+=1.65
    step['ctrl'][:]=.42
    return serve,step


def test_join_has_two_unaltered_contacts_and_keeps_all_inputs_immutable():
    from supermimic.badminton.g1_handoff import seed
    a,b=_fixture()
    a['t'][99]=np.nextafter(a['t'][99],np.inf)
    copies=[{k:v.copy() for k,v in x.items()} for x in (a,b)]
    joined=seed(a,b,np.array([.065,.04]),135,286,27)
    assert len(joined['q'])==352 and len(joined['ctrl'])==351
    np.testing.assert_array_equal(joined['t'][:136],a['t'][:136])
    assert np.allclose(joined['q'][:136],a['q'][:136])
    assert np.allclose(joined['K'][:135],a['K'][:135])
    assert np.flatnonzero(joined['hits'][:,0]).tolist()==[49,286]
    assert np.flatnonzero(joined['recoil'][:,0]).tolist()==[49,286]
    np.testing.assert_allclose(joined['hits'][49],a['hits'][49])
    np.testing.assert_allclose(joined['hits'][286,1:4],[5.305,.94,1.14])
    np.testing.assert_allclose(joined['q'][-1,:2],b['q'][-1,:2]+[.065,.04])
    np.testing.assert_allclose(joined['q'][-1,2:],b['q'][-1,2:])
    np.testing.assert_allclose(joined['ctrl'][-1],b['ctrl'][-1])
    for saved,x in zip(copies,(a,b)):
        for k,v in x.items():
            np.testing.assert_array_equal(v,saved[k])
    for cut,hit,ramp in ((47,286,27),(137,255,31),(150,286,52),(135,400,21)):
        with pytest.raises(ValueError):
            seed(a,b,np.zeros(2),cut,hit,ramp)

def test_switch_only_after_the_incoming_flight_selects_a_reachable_racket():
    from types import SimpleNamespace
    from supermimic.badminton.g1_handoff import Reply,pick,seed
    from supermimic.badminton.video_pair import Air
    a,b=_fixture()
    plan=seed(a,b,np.array([.065,.04]),135,286,27)
    now=.96
    state=np.array([-2.88,-.47,1.22,22.,5.95,17.53])
    predicted=Air(now,state[:3],state[3:]).state(2.52)
    plan['hits'][286,1:4]=predicted[:3]
    trial=Reply('transition',0,101,252,34,plan)
    q=np.zeros((701,36))
    p=SimpleNamespace(last_stroke=-1,step=96,stance=np.array([3.65,-.48]),free=167,
                      finishes=np.array([[3.65,-.48]]),nom=q,speed=np.zeros((701,35)),
                      u=np.zeros((700,29)),K=np.zeros((700,29,70)),
                      plan=dict(recoil=np.zeros((700,35)),hits=np.zeros((701,8))),
                      replies=[trial],available=lambda:np.array([True]))
    assert pick(p,1.1,state,.23) is None
    assert pick(p,now,state+[0,0,0,-15,7,0],.23) is None
    choice,reply=pick(p,now,state,.23)
    assert reply is trial and choice[1:3]==(252,0)
    assert choice[0]<1.e-8 and not p.nom.any()
    assert reply.reserve(p)==101
    assert p.free==317 and p.saved==66 and p.last_stroke==0
    assert not p.nom[:101].any() and not p.u[:101].any()
    assert not p.plan['hits'][:252].any()
    np.testing.assert_allclose(p.plan['hits'][252],plan['hits'][286])
    assert not p.plan['recoil'][:252].any()
    assert pick(p,now,state,.23) is None
    with pytest.raises(ValueError):
        reply.reserve(p)

def test_braking_reuses_the_identical_two_contact_prefix_and_adds_only_rest():
    from supermimic.badminton.g1_handoff import braking
    a,_=_fixture()
    a['hits'][92,0]=1.
    out=braking(a,92,24,a['q'][0],np.full(29,.5),np.ones((29,70)))
    assert len(out['ctrl'])==224 and len(out['q'])==225
    for k in ('q','v','ctrl','K','recoil','hits','t','warm','steps'):
        np.testing.assert_array_equal(out[k][:len(a[k])],a[k])
    assert not out['hits'][201:].any() and not out['recoil'][200:].any()
    assert np.all(out['ctrl'][200:]==.5) and np.all(out['K'][200:]==1.)
    np.testing.assert_allclose(np.diff(out['t']),.01)
    with pytest.raises(ValueError):
        braking(a,49,20,a['q'][0],np.full(29,.5),np.ones((29,70)))
