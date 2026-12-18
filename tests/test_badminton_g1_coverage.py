import numpy as np
import pytest


def test_minimum_recovery_and_approach_deficit_uses_latest_playable_tick():
    from supermimic.badminton.g1_coverage import diagnose
    # The nearest sample alone would overestimate the time deficit.
    tick=np.array([40,41,42,43])
    dist=np.array([[.3,.06],[.02,.1],[.1,.4],[.2,.4]])
    def solve(lead=30,rest=15,ok=True,d=dist):
        return diagnose(tick,d,np.array([lead,5]),np.array([rest,0]),np.array([ok,False]),.19)
    r=solve()
    assert (r['reason'],r['slot'],r['missing_ticks'])==('recovery',0,3)
    assert solve(lead=45)['reason']=='lead'
    assert solve(lead=45)['missing_ticks']==3
    assert solve(lead=42,rest=0)['reason']=='available'
    assert solve(ok=False)['reason']=='stance'
    assert solve(d=dist+.19)['reason']=='distance'
    assert solve(d=np.full_like(dist,.19))['reason']=='distance'
    with pytest.raises(ValueError):
        solve(d=np.full_like(dist,np.nan))


def test_position_miss_can_use_a_later_slot_without_relaxing_timing():
    from supermimic.badminton.g1_coverage import diagnose
    r=diagnose(np.arange(4),np.array([[.08,.31],[.37,.32],[.47,.24],[.66,.28]]),
               np.array([2,2]),np.zeros(2,int),np.ones(2,bool),.19)
    assert r['reason']=='lead'
    assert r['missing_ticks']==2
    assert r['ready_slot']==1 and r['ready_distance_m']==pytest.approx(.24)


def test_opening_and_recovery_observe_the_actual_exit_stance():
    from supermimic.badminton.g1_coverage import previous_action
    book=[dict(name='dash',home=[-3.,0.],finish_home=[-1.,0.],lead=45,follow=37),
          dict(name='net',home=[-1.,0.],lead=33,follow=28)]
    previous=[dict(side=0,decision='dash',opportunity=1.2),
              dict(side=1,decision='other',opportunity=1.35)]
    overlap=np.array([[0,8],[0,0],[0,0]])
    start,delay=previous_action([],0,.7,book,overlap)
    assert start.tolist()==[True,False] and delay.tolist()==[0,0]
    active,delay=previous_action(previous,0,1.38,book,overlap)
    assert active.tolist()==[False,True] and delay.tolist()==[19,11]


def test_service_localization_and_busy_ticks_apply_only_to_opening(tmp_path):
    import json
    from supermimic.badminton.g1_coverage import localize,previous_action
    original=[dict(name='deep',home=[3.65,-.48],point=[3.,-.4,1.]),
              dict(name='front',home=[2.15,.34],point=[1.9,.71,1.1],finish_home=[3.65,-.48],follow=45)]
    service=dict(server=1,stations=[[-3.65,-.48],[2.215,.3]],folder=str(tmp_path))
    (tmp_path/'metrics.json').write_text(json.dumps(dict(service=dict(fall_seconds=.14),follow=59)))
    shifted,start,free=localize(original,service,1)
    assert free==73 and np.allclose(start,[2.215,.3])
    assert np.allclose(shifted[1]['point'],[1.965,.67,1.1])
    assert np.allclose(shifted[1]['finish_home'],[3.715,-.52])
    assert np.allclose(original[1]['point'],[1.9,.71,1.1])
    overlap=np.zeros((3,2),int)
    active,delay=previous_action([],1,.49,shifted,overlap,start,free)
    assert active.tolist()==[False,True] and delay.tolist()==[24,24]
    previous=[dict(side=1,decision='front',opportunity=1.04)]
    active,delay=previous_action(previous,1,1.32,shifted,overlap,start,free)
    assert active.tolist()==[True,False] and delay.tolist()==[17,17]
    assert localize(original,{**service,'server':0},1)[2]==0
    with pytest.raises(ValueError):
        localize(original,dict(service,stations=[[0.,0.],[2.,1.]]),1)


def test_moving_service_frees_the_new_stance_with_the_correct_overlap(tmp_path):
    import json
    from supermimic.badminton.g1_coverage import localize,previous_action
    book=[dict(name='back',home=[3.65,-.48],point=[3.,-.4,1.],follow=85),
          dict(name='net',home=[2.15,.34],point=[1.9,.7,.9])]
    service=dict(server=1,stations=[[-3.65,-.48],[2.215,.3]],folder=str(tmp_path),
                 recovery_home=[3.715,-.52],recovery_until_s=1.67)
    (tmp_path/'metrics.json').write_text(json.dumps(dict(service=dict(fall_seconds=.15),
                                                       follow=152,finish_home=[3.715,-.52])))
    shifted,start,free=localize(book,service,1)
    np.testing.assert_allclose(start,[3.715,-.52])
    overlap=np.array([[20,13],[21,9],[21,14]])
    active,delay=previous_action([],1,1.,shifted,overlap,start,free)
    assert active.tolist()==[True,False] and delay.tolist()==[46,53]
    # A two-contact reply brakes for longer than the single stroke.
    last=dict(side=1,decision='back',opportunity=2.52,free_until=3.63)
    _,delay=previous_action([last],1,3.11,shifted,overlap,start,free)
    assert delay.tolist()==[32,39]


def test_hand_specific_movements_in_a_placement_review():
    from supermimic.badminton.g1_coverage import motion_files
    c=dict(near=['core_left'],far=['core_right'],variants=['fast'],
           hand_variants=['net_right','rush_left'],pickups=['net_right'])
    assert motion_files(c,0)==('core_left','fast_left','rush_left')
    assert motion_files(c,1)==('core_right','fast_right','net_right')
