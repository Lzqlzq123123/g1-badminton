"""Clocks include the result freeze at the end of every point."""
import pytest
from supermimic.badminton.g1_scoreview import verify, indices


def demo():
    r=dict(duration=1.02,n=0,before=[0,0],after=[0,1],winner=1,hits=2,cross=1)
    s=dict(duration=.83,n=1,before=[0,1],after=[1,1],winner=0,hits=1,cross=1)
    grid=[dict(n=0,start=0,decided=31,end=58),dict(n=1,start=58,decided=83,end=110)]
    card=dict(attempted=2,hits=3,cross=2,points=[r,s],scores=[1,1])
    return dict(grid=grid,fps=30,scorecard=card)


def test_validate_contiguous_points_and_frames():
    d=demo()
    verify(d,110,30.)
    for wrong in [(111,30.),(110,60.)]:
        with pytest.raises(ValueError):
            verify(d,*wrong)
    for state,key in [('grid','start'),('grid','decided'),('points','hits'),('points','n')]:
        d=demo()
        rows=d['grid'] if state=='grid' else d['scorecard']['points']
        rows[1][key]+=1
        with pytest.raises(ValueError):
            verify(d,110,30.)


def test_first_and_last_contacts_can_never_select_a_result_or_neighboring_point():
    row=demo()['grid'][1]
    shots=[dict(time=.001,number=1),dict(time=.828,number=2)]
    tagged=indices(shots,row,30)
    assert [s['frame'] for s in tagged]==[58,82]
    assert 'frame' not in shots[0]
    with pytest.raises(ValueError):
        indices([dict(time=.618,number=1),dict(time=.218,number=2)],row,30)
