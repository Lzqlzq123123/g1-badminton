"""End assignment and time base for the inspected Wuhan semifinal."""
import pytest


def fixture():
    data=[dict(start=849+i*70,end=869+i*70,
               label='Short Serve' if i%6==0 else 'Drive',
               location='Upper Half' if i%2==0 else 'Lower Half') for i in range(995)]
    data[585].update(start=52417,end=52439,location='Upper Half',label='Drop Shot')
    for i in range(586,len(data)):
        data[i].update(start=53584+(i-586)*92,end=53600+(i-586)*92)
    data[586].update(label='Short Serve')
    data[-1].update(start=92913,end=92925)
    return data


def test_motion_uses_only_lee_on_opposite_ends_of_the_game_boundary():
    from supermimic.badminton.g1_individual import individual_sections
    rows=individual_sections(fixture(),4)
    assert {d['side'] for d in rows}=={'near','far'}
    for row in rows:
        assert row['single_hand']=='right' and row[row['side']]=='lee_chong_wei'
        assert row['index']//1000==104 and row['split']=='train'
        for e in row['events']:
            assert e['location']==('Upper Half' if e['row']<586 else 'Lower Half')
    assert any(e['row']==585 for r in rows for e in r['events'])
    assert not any(e['row']==586 for r in rows for e in r['events'])


def test_end_calibration_rejects_shifted_rows_and_shortened_source():
    from supermimic.badminton.g1_individual import individual_sections
    rows=fixture()
    with pytest.raises(ValueError):
        individual_sections(rows[:-1],4)
    rows[586]['start']+=1
    with pytest.raises(ValueError):
        individual_sections(rows,4)


def test_match_four_uses_actual_picture_rate_including_after_the_switch():
    from supermimic.badminton.g1_individual import regular_clock
    t=regular_clock(4,30000/1001,53584,31)
    assert t[0]==pytest.approx(53584*1001/30000)
    assert t[-1]-t[0]==pytest.approx(1.001)
    with pytest.raises(ValueError):
        regular_clock(4,25.,53584,31)
    with pytest.raises(ValueError):
        regular_clock(1,30000/1001,10,31)
    assert regular_clock(8,25.,30,10) is None
