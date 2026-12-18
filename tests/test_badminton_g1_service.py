"""Release is an initial condition. The racket must hit a falling shuttle."""
from types import SimpleNamespace
import numpy as np
import pytest

from supermimic.badminton.g1_service import (formation, release, validate_serve,
                                             advance, localize)
from supermimic.badminton.video_pair import Air


def test_diagonal_and_counting():
    for server in (0,1):
        for score in (0,1,12,19):
            stations = formation(score)
            assert stations[0][1]*stations[1][1]<0
            assert (stations[server][0]*stations[server][1]>0)==(score%2==0)
    assert advance((20,19),1)==((20,20),False)
    assert advance((20,19),0)==((21,19),True)
    assert advance((29,29),0)==((30,29),True)
    with pytest.raises(ValueError):
        advance((1,1),None)
    with pytest.raises(ValueError):
        formation(-1)


def test_release_only_sets_initial_position():
    target=np.array([-2.4,.6,1.012])
    y=release(target,.15)
    assert y[2]>target[2] and not np.any(y[3:])
    a=Air(0.,y[:3],y[3:])
    np.testing.assert_allclose(a.state(.15)[:3],target,atol=1.e-9)
    assert a.state(.15)[5]<-1.4
    assert a.fault()[1]=='ground'
    with pytest.raises(ValueError):
        release(target,0.)


def test_serve_requires_contact_and_upward_crossing():
    first=dict(side=0,point=[-3.,-.1,1.01],outgoing=[11.8,2.3,5.3],time=.15)
    result=validate_serve([first],0,0)
    assert result['valid'] and result['landing'][1]>0.
    assert not validate_serve([],0,0)['valid']
    assert not validate_serve([first],1,0)['valid']
    assert not validate_serve([first],0,1)['valid']
    for override in [dict(point=[-3.,-.1,1.175]),dict(outgoing=[10.,1.,-.1]),
                     dict(outgoing=[3.,1.,1.5]),dict(outgoing=[36.,2.,13.])]:
        assert not validate_serve([{**first,**override}],0,0)['valid']


def test_translation_only_changes_world_positions_at_initialization():
    b=dict(q=np.zeros((3,36)),hits=np.zeros((3,8)),ctrl=np.ones((2,29)))
    b['hits'][1,0]=1.
    p=SimpleNamespace(book=[b],step=0,nom=np.zeros((5,36)),
                      points=np.zeros((1,3)),starts=np.array([[-2.15,.26]]),
                      finishes=np.array([[-2.15,.26]]),home=np.zeros(36))
    localize(p,[-2.215,.30])
    np.testing.assert_allclose(p.points[0],[-.065,.04,0.])
    np.testing.assert_allclose(p.nom[:,1],.30)
    np.testing.assert_allclose(p.stance,[-2.215,.30])
    np.testing.assert_allclose(b['q'][:,0],-.065)
    np.testing.assert_allclose(b['hits'][1,1:4],p.points[0])
    assert not b['hits'][0].any() and b['ctrl'].min()==1.
    p.step=1
    with pytest.raises(ValueError):
        localize(p,[-2.215,.30])


def test_game_counts_actual_points_and_winner_serves_next(tmp_path):
    import argparse
    from supermimic.badminton.g1_game import play
    history=[]
    def run(args,cancel,coach):
        history.append((args.first,args.service_score,args.seed))
        j=len(history)-1
        return dict(contacts=2,net_crossings=1,duration=1.3,interrupted=False,
                    point=dict(winner=1 if j!=1 else 0,fault='net',post_falls=[False,False]),
                    service=dict(valid=True,feet=[]))
    out=tmp_path/'run'
    args=argparse.Namespace(service=tmp_path/'srv',actors='dual',seed=39,out=out,
                            first=1,cooperate=False)
    result=play(args,None,runner=run,coach='live')
    assert history[:4]==[(1,0,390000),(0,1,390001),(1,1,390002),(0,2,390003)]
    assert len(history)==22 and result['scores']==[1,21] and result['winner']==1
    assert args.out==out and args.seed==39
    with pytest.raises(FileExistsError):
        play(args,None,runner=run,coach='live')


def test_game_never_assigns_timeouts_or_skips_bad_points(tmp_path):
    import argparse
    from supermimic.badminton.g1_game import play
    args=argparse.Namespace(service='service',actors='dual',seed=4,out=tmp_path/'test',
                            first=0,cooperate=False)
    def run(*args):
        return dict(contacts=30,net_crossings=30,duration=32.,interrupted=False,
                    point=dict(winner=None,fault='end',post_falls=[False,False]),
                    service=dict(valid=True,feet=[]))
    result=play(args,None,runner=run,coach='live')
    assert result['scores']==[0,0] and result['winner'] is None
    assert result['attempted']==1 and result['reason']=='end'


def test_service_line_check_uses_the_starting_court_only():
    from supermimic.badminton.g1_service import line_margin
    pos=np.array([[2.12,.05],[2.06,.48]])
    radius=np.array([[.03,.02],[.035,.033]])
    # The receiver may have returned to a different stance after the point.
    np.testing.assert_allclose(line_margin(pos,radius,[2.215,.30]),.005)
    assert line_margin(pos,radius,[3.65,-.48])<0.


def test_service_support_check_is_symmetric_and_does_not_overrule_a_failed_serve():
    from supermimic.badminton.g1_service import check_support
    stable=dict(frames=41,without_both_feet=0,min_margin_m=.018,max_foot_shift_m=.0006)
    source=dict(valid=True,fault=None,feet=[stable,stable])
    assert check_support(source)==source
    for flag in (dict(without_both_feet=1),dict(min_margin_m=-.0001),dict(max_foot_shift_m=.0035)):
        for j in (0,1):
            feet=[stable,stable]
            feet[j]=dict(stable,**flag)
            result=check_support(dict(source,feet=feet))
            assert not result['valid'] and result['fault']=='stance'
    assert source['valid']
    assert check_support(dict(valid=False,fault='net'))['fault']=='net'
    with pytest.raises(ValueError):
        check_support(dict(source,feet=[stable]))


def test_service_repair_preserves_the_first_supported_swing_and_handles_failure():
    from supermimic.badminton.g1_service import stable_swing
    base=np.zeros((16,29))
    change=np.ones_like(base)
    record=[]
    def evaluate(action):
        record.append(action[0,0])
        return record[-1]<.8
    chosen,weight=stable_swing(base,change,evaluate)
    assert 0.<weight<.8 and record[0]==1. and record[-1]==weight
    np.testing.assert_array_equal(chosen,change*weight)
    assert stable_swing(base,change,lambda a:True)[1]==1.
    untouched,weight=stable_swing(base,change,lambda a:False)
    assert weight is None
    np.testing.assert_array_equal(untouched,change)
    np.testing.assert_array_equal(base,0.)
    np.testing.assert_array_equal(change,1.)


def test_service_preview_sweeps_across_nominal_hit_boundary(monkeypatch):
    import mujoco
    from supermimic.badminton import g1_service as serve

    calls=[]
    class Plant:
        step=0
        previous=None
        ddp=True
        dt=.0005
        index=np.array([0,20,40,60])
        m=None
        d=SimpleNamespace(qpos=np.ones(36))
        delta=np.zeros(70)
        u=np.ones((3,29))
        def control(self,k):
            if k==20:
                calls.append(self.u.copy())
        def intercept(self,t,air,xyz):
            # The crossing is 85 microseconds after the nominal knot.
            if t>=.010085:
                return dict(time=.010085)

    monkeypatch.setattr(mujoco,'MjData',lambda m:None)
    monkeypatch.setattr(mujoco,'mj_step',lambda m,d:None)
    monkeypatch.setattr(serve,'validate_serve',lambda *a:dict(valid=True))
    monkeypatch.setattr(serve,'service_feet',lambda *a:dict(without_both_feet=0,frames=3,
                        min_margin_m=.1,max_foot_shift_m=.001))
    p=Plant()
    air=SimpleNamespace(state=lambda time:np.zeros(6))
    assert serve.preview(p,air,np.full((1,29),2.),0,0,[-3.65,-.48])
    assert len(calls)==1
    np.testing.assert_array_equal(calls[0][0],2.)
    np.testing.assert_array_equal(calls[0][1],1.)
    np.testing.assert_array_equal(p.u,1.)
    assert p.step==0
