import numpy as np
import pytest


def test_corner_localizes_subframe_change_despite_dropout_and_false_peak():
    from supermimic.badminton.g1_events import corner
    t=np.arange(40)-19.45
    u=np.stack([120.+3.*t-12.*np.maximum(t,0.),100.+5.*np.abs(t)+.16*t**2],1)
    data=np.c_[u,np.ones(40),np.zeros(40)]
    data[15,0]+=90.
    data[19,2]=0.
    stamp,pixel=corner(data,18)
    assert abs(stamp-19.45)<.3
    assert np.linalg.norm(pixel-[120.,100.])<1.5


def test_reject_insufficient_observations_and_nontraining_points():
    from supermimic.badminton.g1_events import corner, fit
    with pytest.raises(ValueError,match='observ'):
        corner(np.zeros((29,4)),12)
    with pytest.raises(ValueError,match='training'):
        fit({'index':30,'split':'train'}, {}, None)


def test_makes_no_detection_for_unannotated_return_or_use_of_future_labels():
    from supermimic.badminton.g1_events import markers
    a=np.arange(80)
    data=np.c_[100+a,120-4*abs(a-23),np.ones(80),np.zeros(80)]
    meta=dict(events=[dict(start=110,location='Upper Half'),
                      dict(start=122,location='Lower Half')],original_frame=100)
    times,pixels,sides=markers(meta,data)
    assert sides.tolist()==[1,0] and pixels.shape==(2,2)
    assert abs(times[1]-23.)<.45
    meta['events'][-1]['location']='Upper Half'
    with pytest.raises(ValueError,match='alternat'):
        markers(meta,data)
