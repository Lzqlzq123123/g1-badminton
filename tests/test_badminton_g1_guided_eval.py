import numpy as np
import pytest


def test_speed_bouts_measure_sustained_running_and_interpolate_thresholds():
    from supermimic.badminton.g1_guided_eval import speed_bouts
    t=np.array([0.,.1,.2,.38,.5,.6,.62,.71])
    speed=np.array([2.,3.,3.,3.,2.,2.,4.,2.])
    result=speed_bouts(t,speed,threshold=2.5,minimum=.2)
    bout,=result
    assert bout['start_s']==pytest.approx(.05)
    assert bout['end_s']==pytest.approx(.44)
    assert bout['peak_mps']==3.
    assert bout['distance_m']==pytest.approx(.05*2.75+.28*3.+.06*2.75)
    assert not speed_bouts(t,np.ones_like(t))
    with pytest.raises(ValueError):
        speed_bouts(t[::-1],speed)


def test_clip_edge_runs_do_not_wrap_and_counts_are_hand_specific(tmp_path):
    from supermimic.badminton.g1_guided_eval import speed_bouts, shared_pair
    t=np.array([0.,.26,.31,.36,.62])
    result=speed_bouts(t,[3.,3.,0.,3.,3.])
    assert len(result)==2 and result[0]['start_s']==0. and result[1]['end_s']==t[-1]
    lhs,rhs=tmp_path/'a.pt',tmp_path/'b.pt'
    lhs.write_bytes(b'one')
    rhs.write_bytes(b'two')
    def scene(hands,files):
        return dict(handedness=hands,config=dict(pupils=files))
    a=scene(['left','right'],[lhs,rhs])
    b=scene(['right','left'],[rhs,lhs])
    assert set(shared_pair([a,b]))=={'left','right'}
    with pytest.raises(ValueError):
        shared_pair([a,scene(['left','right'],[rhs,lhs])])
    with pytest.raises(ValueError):
        shared_pair([a,scene(['left','left'],[lhs,lhs])])


def test_strict_shot_classification_does_not_copy_the_video_label():
    from supermimic.badminton.g1_guided_eval import classify_hit
    h=dict(category='Jump Smash',outgoing=[30.,1.,-2.5],incoming=[-2.,0.,-4.],point=[-4.,.1,2.])
    j=dict(both_feet_airborne=True,left_m=.37,right_m=.26,flight_s=.53)
    assert classify_hit(h,j,True)['two_foot_smash']
    assert not classify_hit(h,j,False)['two_foot_smash']
    assert not classify_hit(h,{**j,'left_m':.025},True)['air_smash']
    r=classify_hit(dict(h,outgoing=[9.,0.,7.]),j,True)
    assert r['actual']=='High Clear' and not r['air_smash'] and not r['two_foot_smash']
    assert h['category']=='Jump Smash'


def test_pooling_counts_frames_not_clips_and_rejects_empty_measurements():
    from supermimic.badminton.g1_guided_eval import pooled_mean
    assert pooled_mean([dict(n=1,mean=5.),dict(n=9,mean=1.),dict(n=0)])==pytest.approx(1.4)
    with pytest.raises(ValueError):
        pooled_mean([dict(n=0)])
