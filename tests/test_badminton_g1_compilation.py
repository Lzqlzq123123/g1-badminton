import pytest


def test_contacts_keep_original_clock_and_chapters_include_the_rest():
    from supermimic.badminton.g1_compilation import chapter_map,metadata
    source=[dict(name='a',duration=1.017,hits=[dict(time=.05),dict(time=.99)]),
            dict(name='b',duration=.846,hits=[dict(time=.79)])]
    chapters=chapter_map(source,60,.5)
    assert [i['start'] for i in chapters]==[0,92]
    assert [i['cut'] for i in chapters]==[62,143]
    assert chapters[1]['end']==173
    assert chapters[1]['hits'][0]==pytest.approx(92/60+.79)
    text=metadata(chapters,60)
    assert 'TIMEBASE=1/60\nSTART=92\nEND=173' in text
    with pytest.raises(ValueError):
        chapter_map([*source,source[0]],60,.5)
    source[1]['hits'][0]['time']=.92
    with pytest.raises(ValueError):
        chapter_map(source,60,.5)


def test_tight_camera_uses_paired_framing_before_rendering():
    from supermimic.badminton.g1_compilation import camera_mode
    import numpy as np
    lens=np.eye(3,4)
    lens[2,3]=10.77
    assert camera_mode(lens)=='pair'
    lens[2,3]=15.1
    assert camera_mode(2.*lens)=='court'
    lens[2,3]=7.
    with pytest.raises(ValueError):
        camera_mode(lens)
