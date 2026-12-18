"""A moving recovery cannot change the service itself or the court origin."""
from types import SimpleNamespace
import numpy as np
import pytest


def test_retreat_uses_offset_but_keeps_start():
    from supermimic.badminton.g1_exit import route
    d={'hand':'right','side':'far','home':[2.215,.30]}
    step={'hand':'right','side':'far','home':[2.15,.26],'finish_home':[3.65,-.48]}
    xy=route(d,step)
    np.testing.assert_allclose(xy,[3.715,-.44])
    assert d['home']==[2.215,.30]
    for change in (dict(hand='left'),dict(side='near'),dict(home=[2.35,.26]),
                   dict(finish_home=[2.15,.26])):
        with pytest.raises(ValueError):
            route(d,{**step,**change})


def test_install_only_changes_unexecuted_reference():
    from supermimic.badminton.g1_exit import reserve
    begin=np.array([2.215,.3])
    end=np.array([3.715,-.44])
    nom=np.tile(np.r_[begin,.74,1.,np.zeros(32)],(202,1))
    states=np.copy(nom)
    n=122
    nom[n,:2]=end
    player=SimpleNamespace(starts=np.stack([begin,end]),stance=begin.copy(),nom=nom,
                           overlap=np.zeros((3,2),int),free=n,book=[],actual=states)
    cfg=SimpleNamespace(overlap=0)
    data={'q':nom[:n+1]}
    with pytest.raises(ValueError):
        reserve(player,data,cfg,end+[.05,.12])
    reserve(player,data,cfg,end)
    np.testing.assert_allclose(player.nom[:n],states[:n])
    np.testing.assert_allclose(player.nom[n:,:2],np.tile(end,(len(nom)-n,1)))
    np.testing.assert_allclose(player.stance,end)
    np.testing.assert_allclose(player.actual[:,:2],np.tile(begin,(len(nom),1)))


def test_exit_requires_physical_arrival_and_no_added_contacts():
    from supermimic.badminton.g1_exit import check
    z=np.zeros
    prior=dict(t=np.arange(12)*.01,q=z((12,36)),v=z((12,35)),ctrl=z((11,29)),
               hits=z((12,8)),recoil=z((11,35)),K=z((11,29,70)),warm=z((12,35)))
    prior['hits'][3,0]=1.
    candidate={k:v.copy() for k,v in prior.items()}
    check(prior,candidate,5,np.array([0.,0.]))
    for k,i in [('q',1),('ctrl',3),('hits',10),('recoil',9),('q',11),('v',11)]:
        trial={a:b.copy() for a,b in candidate.items()}
        trial[k][i]+=1.
        with pytest.raises(ValueError):
            check(prior,trial,5,np.array([0.,0.]))


def test_separate_follow_through_keeps_arm_speed_continuous():
    from supermimic.badminton.g1_exit import retreat
    from supermimic.badminton.mimic_motor import build
    m,d,_=build('right')
    ready=d.qpos.copy()
    finish=ready.copy()
    finish[0]+=1.5
    n=154
    q=np.repeat(ready[None],n,axis=0)
    source=dict(q=q.copy(),v=np.zeros((n,35)),t=np.arange(n)*.01)
    source['q'][50:101,30]+=np.linspace(1.,0.,51)
    q[:,0]+=np.linspace(0,1.5,n)
    step=dict(q=q,on=np.ones((n,2)),load=np.zeros((n,2,4,3)))
    goal,init=retreat(m,source,step,50,ready,finish,125,.2,release=36)
    np.testing.assert_allclose(goal.q[:6],source['q'][50:56])
    assert goal.q[12,0]>ready[0] and goal.q[12,30]>ready[30]+.50
    assert np.max(abs(np.diff(init['q'][:,30])))<.055
    assert not np.any(goal.hits)


def test_settle_extends_only_the_objective_without_more_hits():
    from supermimic.badminton.g1_exit import settle
    t=np.arange(40)*.01
    q=np.zeros((40,36))
    q[:,3]=1.
    plan=dict(q=q,t=t,v=np.ones((40,35)),hits=np.ones((40,8)),tau=np.ones((40,35)))
    stop=q[0].copy()
    stop[0]=2.4
    padded=settle(plan,stop,15)
    assert len(padded['q'])==55
    for key,item in plan.items():
        np.testing.assert_array_equal(padded[key][:40],item)
    np.testing.assert_allclose(padded['q'][-1],stop)
    np.testing.assert_allclose(np.diff(padded['t']),.01)
    for k in ('v','tau','hits'):
        assert not np.any(padded[k][40:])
    with pytest.raises(ValueError):
        settle(plan,stop,-1)
