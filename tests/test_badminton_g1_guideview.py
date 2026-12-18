import pytest
import numpy as np


def test_chapter_and_shot_times_share_a_single_movie_clock():
    from supermimic.badminton.g1_guideview import verify
    event=dict(number=1,start=0,cut=44,end=83,duration=.731,hits=[.1,.730],name='a',net=1)
    second=dict(number=2,start=83,cut=113,end=152,duration=.5,hits=[.3+83/60],name='b',net=1)
    shots=[dict(number=i+1,time=t) for i,t in enumerate([.1,.73])]
    rows=[dict(trial='a',seconds=.731,hits=2,cross=1,shots=shots),
          dict(trial='b',seconds=.5,hits=1,cross=1,shots=[dict(number=1,time=.3)])]
    verify([event,second],rows,152,60)
    assert shots[-1]['frame']==43
    assert rows[-1]['shots'][0]['frame']==101
    with pytest.raises(ValueError):
        verify([event,dict(second,hits=[.3])],rows,152,60)
    with pytest.raises(ValueError):
        verify([event,second],rows,151,60)
    with pytest.raises(ValueError):
        verify([event,dict(second,start=82)],rows,152,60)


def test_path_does_not_fill_a_gap_in_the_video_with_fabricated_positions():
    from supermimic.badminton.g1_guideview import trail
    t=np.arange(5)*.1
    x=np.array([[1.,-2.],[2.,1.],[1.,3.],[3.,1.],[1.,1.]])
    a,err=trail(t,x,t,x+.1,np.array([True,False,True,True,False]))
    assert a[1]==[.1,2.,1.,None,None]
    assert a[2]==[.2,1.,3.,1.1,3.1]
    assert err==pytest.approx(2**.5*.1)

def test_compare_motion_gaps_and_centered_window_alignment():
    from supermimic.badminton.g1_guideview import motion_series
    t=np.arange(18)*.04
    sim=np.column_stack([t*3,t*0])
    video=sim*2
    kp=np.ones((len(t),12,3))
    kp[:,10,:2]=0
    kp[:,11,:2]=[3.,4.]
    proj=kp[:,:,:2]*3
    kp[3,10,2]=.49
    image=np.ones(len(t),bool)
    wide=image.copy()
    wide[8]=False
    valid=image.copy()
    image[10]=valid[10]=False
    video[10]=np.nan
    data=motion_series(t,sim,video,proj,kp,wide,image,valid)
    assert data['stance']['n']==15
    assert data['stance']['p95']==[15.,5.]
    assert data['stance']['values'][2]==[15.,5.]
    for i in (3,8,10):
        assert data['stance']['values'][i] is None
    assert data['pace']['values'][3]==[3.,6.]
    assert data['pace']['values'][14]==[3.,6.]
    assert data['pace']['n']==5
    for i in (0,2,*range(7,14),15,17):
        assert data['pace']['values'][i] is None


def test_summarize_motion_without_observations_or_with_nonfinite_values():
    from supermimic.badminton.g1_guideview import series
    a=series(4,np.array([],int),np.empty((0,2)))
    assert a==dict(n=0,p95=None,values=[None]*4)
    with pytest.raises(ValueError):
        series(4,np.array([1,2]),np.array([[3.,4.],[np.nan,5.]]))
