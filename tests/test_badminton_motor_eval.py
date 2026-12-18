import numpy as np
import pytest
from supermimic.badminton.motor_eval import score, combine, target

def samples(n):
    q=np.zeros((n,36))
    q[:,3]=1.
    q[:,0]=np.arange(n)*.02
    return dict(q=q,spot=q[:,:3].copy(),normal=q[:,4:7].copy()+[0,0,1],
                span=np.full(n,.22),clearance=np.zeros((n,2)),
                load=np.full((n,2),10.),index=np.arange(n))

def test_missing_frames_and_fall_frame_count_as_misses():
    ref=samples(10)
    act=samples(6)
    r=score(ref,act,'left',[0,5,8],True)
    assert r['planned']==10 and r['tracked']==5
    assert r['xy_capped_m']==1. and r['within_50cm']==.5
    assert r['shot_ready']==pytest.approx(1./3)
    assert r['spot_capped_m']==1.
    assert r['falls']==1
    assert combine([r,score(ref,ref,'left',[6],False)])['shot_ready']==.5
    a=score(ref,samples(1),'right',[3],True)
    assert a['tracked']==0 and a['yaw_deg'] is None
    assert a['spot_capped_m']==2. and a['within_50cm']==0.

def test_falling_is_not_a_short_better_clip():
    ref=samples(100)
    act=samples(100)
    act['q'][:,0]+=.40
    long=score(ref,act,'right',[22],False)
    short=score(ref,samples(3),'right',[22],True)
    assert long['xy_capped_m']<short['xy_capped_m']
    assert long['shot_ready']==0.
    with pytest.raises(ValueError):
        score(ref,samples(10),'right',[],False)
    bad=samples(10)
    bad['index'][5]+=1
    with pytest.raises(ValueError):
        score(ref,bad,'left',[],True)

def test_turns_running_and_jump_are_matched_at_the_same_time():
    ref=samples(51)
    ref['clearance'][12:28]=.18
    ref['span'][5:17]=.8
    ref['q'][10:20,0]+=np.arange(10)*.06
    act={k:v.copy() for k,v in ref.items()}
    act['load'][12:28]=0.
    act['q'][:,3]*=-1.
    act['q'][:,26:29]=.5
    r=score(ref,act,'left',[4,20],False)
    assert r['turns_deg']==0 and r['yaw_deg']==0
    assert r['burst_frames']>0 and r['burst_match']==1.
    assert r['air_frames']==16 and r['air_match']==1.
    assert r['wide_match']==1 and r['wide_frames']==12
    assert r['wrist_rad']==.5 and score(ref,act,'right',[],False)['wrist_rad']==0.
    act['normal'][20]*=-1.
    act['load'][21:]=20.
    r=score(ref,act,'left',[4,20],False)
    assert r['air_match']==9./16
    assert r['shot_ready']==.5

def test_weighting_and_strict_input():
    a,b=samples(5),samples(10)
    s=combine([score(a,a,'right',[],False),score(b,samples(1),'right',[],True)])
    assert s['planned']==15 and s['within_50cm']==1/3
    assert s['air_match'] is None and s['shot_ready'] is None
    with pytest.raises(ValueError):
        score(b,b,'right',[10],False)
    a['q'][1,0]=np.nan
    with pytest.raises(ValueError):
        score(b,a,'left',[],True)

def test_fk_target_agrees_with_motion():
    from supermimic.badminton.mimic_motor import build
    scene=build('left')
    x=np.zeros((5,35))
    x[:,2]=.78
    x[:,5]=np.linspace(3.,3.25,len(x))
    ref=target(x,scene)
    assert ref['q'].shape==(5,36) and ref['span'].shape==(5,)
    s=score(ref,{**ref,'load':np.zeros((5,2))},'left',[2],False)
    assert s['shot_ready']==1. and s['yaw_deg']<1e-6
    assert s['turns_deg']==pytest.approx(np.rad2deg(.25))
