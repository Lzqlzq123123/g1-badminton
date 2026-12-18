import numpy as np
import pytest


def test_warmup_is_separate_from_real_frames_and_preserves_anchors():
    from supermimic.badminton.g1_approach_clip import lead_in
    from supermimic.badminton.g1_similarity import masks
    raw=dict(frame=np.arange(410,500),fps=25.,kp=np.full((90,2,17,3),12.),
             wide=np.ones(90,bool),shuttle=np.ones((90,4)),camera=np.eye(3,4))
    meta=dict(fixture=5,use='motion_only',parent=59,index=55900,split='train',
              original_frame=410,frames=90,fps=25.,events=[dict(start=414,end=422)])
    knots=dict(corner_frame=np.array([5.8,30.1]),corner_uv=np.ones((2,2)))
    data,review,corners=lead_in(raw,meta,knots,17,83)
    assert review['original_frame']==393 and review['frames']==107
    assert review['events'][0]['start']==414
    np.testing.assert_allclose(corners['corner_frame'],[22.8,47.1])
    np.testing.assert_allclose(knots['corner_frame'],[5.8,30.1])
    np.testing.assert_array_equal(data['frame'][17:],raw['frame'])
    np.testing.assert_array_equal(data['kp'][17:],raw['kp'])
    assert not data['kp'][:17].any() and not data['shuttle'][:17].any()
    assert not data['wide'][:17].any()
    image,body=masks(data)
    assert image.sum()==90 and body.sum()==83
    assert image[-1] and not body[-1] and not image[16] and not body[16]
    assert masks(raw)[0].all() and masks(raw)[1].all()
    with pytest.raises(ValueError):
        lead_in(raw,dict(meta,parent=21),knots,17,83)


def test_approach_seed_has_sustained_two_foot_support_before_liftoff():
    from supermimic.badminton.g1_approach_clip import approach
    pose=np.full((63,35),.09)
    pose[:,:3]=[-3.5,1.,.76]
    stand=pose[0].copy()
    stand[:2]=[-3.25,.47]
    seed,feet=approach(pose,np.ones((63,2)),stand,17,7,True)
    assert seed.shape==(87,35) and feet.shape==(87,2)
    np.testing.assert_allclose(seed[:2],np.tile(stand,(2,1)))
    assert (feet[:10]==1.).all()
    assert not feet[20:27].any() and seed[23,2]>.96
    np.testing.assert_array_equal(seed[35:80],pose[18:])
    np.testing.assert_array_equal(seed[-1],pose[-1])
    np.testing.assert_array_equal(pose[:,2],.76)
    with pytest.raises(ValueError):
        approach(pose,np.ones((62,2)),stand,17,7,True)
