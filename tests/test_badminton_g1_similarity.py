import numpy as np
import pytest


def test_impact_stats_use_original_unedited_reference():
    from supermimic.badminton.g1_similarity import shot_agreement
    original=[dict(time=.1,point=[-3.,0.,1.],side=0),dict(time=.9,point=[2.,0.,1.],side=1)]
    observed=[dict(time=.1002,point=[-3.,0.,1.],side=0),dict(time=.9,point=[2.,.4,1.3],side=1)]
    ref=shot_agreement(original,observed)
    assert ref['observed']==ref['reference']==2
    assert ref['errors_m']['mean']==pytest.approx(.25)
    assert ref['errors_m']['max']==pytest.approx(.5)
    assert ref['errors_ms']['max']==pytest.approx(.2)
    assert shot_agreement(original,observed[:1])['missing']==1
    with pytest.raises(ValueError):
        shot_agreement(original,observed[::-1])


def test_no_extra_alignment_using_a_fitted_time_or_translation_offset():
    from supermimic.badminton.g1_similarity import position_agreement
    t=np.arange(201)*.01
    x=np.stack([t,t*0.,t*0.+1.],axis=1)
    y=x[::4].copy()
    y[:,1]+=.36
    r=position_agreement(t,x,t[::4],y)
    assert r['horizontal_m']['mean']==pytest.approx(.36)
    assert r['samples']==51
    assert r['xy_per_half_second_m']['mean']==pytest.approx(0.,abs=1.e-9)


def test_pixels_only_use_detected_limbs_on_broadcast_frames():
    from supermimic.badminton.g1_similarity import pixel_agreement
    a=np.zeros((4,12,2))
    b=np.ones((4,12,3))
    b[:,:,:2]=a
    b[0,5,0]=21.
    b[0,5,2]=.12
    b[-1]+=50.
    b[2,9,0]=3.
    r=pixel_agreement(a,b,np.array([1,1,1,0],dtype=bool))
    assert r['all']['n']==35
    assert r['all']['mean']==pytest.approx(3./35)
    assert r['wrists']['n']==5
    assert r['knees']['mean']==pytest.approx(.5)

def test_reconstruction_error_is_not_retarget_error():
    from supermimic.badminton.g1_similarity import camera_shots,shot_agreement
    archive=dict(frame=np.array([4.,21.]),xyz=np.array([[-1.,.3,.8],[2.,0.,1.7]]),
                 sides=np.array([0,1]))
    video=camera_shots(archive,25.)
    guide=[dict(side=0,point=[-1.,.3,.8],time=.16),dict(side=1,point=[2.,0.,1.1],time=.84)]
    assert shot_agreement(guide,guide)['errors_m']['max']==0.
    assert shot_agreement(video,guide)['errors_m']['max']==pytest.approx(.6)
    assert shot_agreement(video,guide)['errors_ms']['max']==0.

def test_image_limb_stats_report_stance_and_bend_without_using_hidden_joints():
    from supermimic.badminton.g1_similarity import limb_agreement
    reference=np.ones((4,12,3))
    reference[:,:,0]=np.arange(12)
    reference[:,6,:2]=[0.,1.]
    reference[:,8,:2]=[0.,2.]
    reference[:,10,:2]=[1.,2.]
    reference[:,11,:2]=[5.,2.]
    reference[1,10,2]=.49
    reference[3,:,2]=0.
    p=reference[:,:,:2]+np.array([20.,30.])
    p[:,10,0]-=1.
    p[:,10,1]+=1.
    p[1,10,0]=300.
    result=limb_agreement(p,reference,np.array([True,True,False,True]))
    assert result["stance"]["n"]==1
    assert result["stance"]["observed_p95"]==4.
    assert result["stance"]["robot_p95"]==pytest.approx(np.hypot(5,1))
    assert result["bend_left_deg"]["robot_p95"]==0.
    assert result["bend_left_deg"]["observed_p95"]==90.
    assert result["legs"]["vector_px"]["n"]==7
    assert result["arms"]["vector_px"]["mean"]==pytest.approx(0.)
    assert result["legs"]["vector_px"]["mean"]==pytest.approx(np.sqrt(2.)/7.)
    with pytest.raises(ValueError):
        limb_agreement(p[:,:10],reference,np.ones(4,bool))
    reference[:,:,2]=0.
    assert limb_agreement(p,reference,np.ones(4,bool))["stance"]=={"n":0}
