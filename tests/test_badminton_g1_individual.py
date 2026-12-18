import numpy as np
import pytest


def test_series_labels_keep_correct_handedness_and_quarantine_unverified_rows():
    from supermimic.badminton.g1_individual import individual_sections
    rows=[dict(start=str(100+i*20),end=str(119+i*20),
               location=('Lower Half','Upper Half')[i%2],label='Drive') for i in range(840)]
    for j in (0,395,405,490,780):
        rows[j]['label']='Short Serve'
    rows[10]['label']=rows[441]['label']=rows[494]['label']='Jump Smash'
    left=individual_sections(rows,2)
    assert [(r['side'],r['single_hand'])for r in left]==[('near','left'),('near','left'),('far','left'),('far','left')]
    assert [r['row'] for r in left if r['jump']]==[10,441]
    assert all(e['location']==('Lower Half' if r['side']=='near' else 'Upper Half')
               for r in left for e in r['events'])
    # The first part of match 08 is unattributed. Never use it, or any
    # continuous group straddling a change of ends, to expand the corpus.
    china=individual_sections(rows,8)
    assert len(china)==2 and china[0]['row']==494
    assert all(r['near']=='lin_dan' and min(e['row']for e in r['events'])>=490 for r in china)
    assert set(r['index']for r in left).isdisjoint(r['index']for r in china)
    for bad in [4,5,6,7,10]:
        with pytest.raises(ValueError):
            individual_sections(rows,bad)


def test_single_player_windows_exclude_invisible_tails_and_survive_brief_occlusion():
    from supermimic.badminton.g1_individual import visible_range
    yes=np.ones(178,bool)
    yes[:9]=False
    yes[62:65]=False
    yes[-40:]=False
    assert visible_range(yes,58,True)==slice(9,138)
    assert visible_range(yes,58,False)==slice(9,138)
    assert visible_range(yes,135,True) is None
    yes[40:57]=False
    assert visible_range(yes,58,True) is None
    assert visible_range(yes,82,False)==slice(57,138)

def test_ordinal_window_handles_half_frame_intervals_and_does_not_seek_by_average_fps():
    from supermimic.badminton.g1_individual import clip_clock
    # Presentation times come in decode order. Match annotations identify
    # the displayed frame number even after a shortened interval.
    ticks=[0,7200,3600,9000,16200,12600]
    assert clip_clock(ticks,90000,3,3).tolist()==[9000,12600,16200]
    with pytest.raises(ValueError):
        clip_clock([0,3600,3600],90000,0,3)
    with pytest.raises(ValueError):
        clip_clock(ticks,90000,5,2)
    with pytest.raises(ValueError):
        clip_clock([0,3600,14400],90000,0,3)


def test_fit_timeline_keeps_confidence_and_resamples_exact_jump_times():
    from supermimic.badminton.g1_individual import normalize_clock
    pts=np.array([0.,.04,.06,.10,.14,.16,.20])
    kp=np.zeros((7,17,3))
    kp[:,:,0]=np.tile((100*pts)[:,None],(1,17))
    kp[:,:,2]=.91
    kp[2,:,2]=0.
    meta=dict(original_frame=12,impact=17,events=[dict(start=17,end=18)],frames=7)
    motion,wide,out=normalize_clock(kp,np.ones(7,bool),pts,meta)
    assert len(motion)==len(wide)==out['frames']==6
    np.testing.assert_allclose(motion[:,3,0],[0.,4.,8.,12.,16.,20.])
    assert motion[2,3,2]==0.
    assert out['events'][0]['start']==out['impact']==16 and meta['events'][0]['start']==17
    assert out['events'][0]['end']==17
    assert out['source_events']==meta['events'] and out['source_frames']==len(pts)
    assert out['source_impact']==17

def test_combine_keeps_only_verified_single_hand_sources_and_rejects_duplicates(tmp_path):
    import json
    import hashlib
    from supermimic.badminton.g1_individual import combine
    from supermimic.badminton.motor_teacher import select
    src=tmp_path/'fit'
    src.mkdir()
    meta=dict(index=101003,fixture=1,side='far',near='other',far='lee_chong_wei',single_hand='right',
              split='train',use='motion_only',parent=3,frames=55,jump=True,
              video_sha256='a'*64,response_sha256='b'*64,
              events=[dict(start=15,end=22,label='Jump Smash',location='Upper Half')])
    file=src/'point_101003.json'
    file.write_text(json.dumps(meta))
    motion=src/'point_101003_far.npz'
    np.savez(motion,x=np.zeros((109,35)),impact=np.zeros(109))
    assert select(meta,'train','left') is None
    assert select(meta,'train','right')=='far'
    dst=tmp_path/'out'
    manifest=combine([src],dst)
    assert manifest['right']['ids']==[101003] and manifest['left']['ids']==[]
    record=json.loads((dst/file.name).read_text())
    assert record['sha256']==hashlib.sha256(motion.read_bytes()).hexdigest()
    with pytest.raises(ValueError):
        combine([src,src],tmp_path/'dup')
    for k in [dict(single_hand='left'),dict(split='test'),dict(index=101007),dict(side='near'),
              dict(fixture=6),dict(frames=41),dict(parent=4)]:
        file.write_text(json.dumps(dict(meta,**k)))
        with pytest.raises(ValueError):
            combine([src],tmp_path/'bad')
        assert not (tmp_path/'bad').exists()


def test_fit_and_combine_agree_on_wuhan_roster_and_reject_the_other_side():
    import pytest
    from supermimic.badminton.g1_individual import player_hand
    wuhan=dict(fixture=4, side='far',near='kento_momota',far='lee_chong_wei',single_hand='right')
    assert player_hand(wuhan)=='right'
    for edit in (dict(side='near'), dict(fixture=3), dict(single_hand='left'),
                 dict(fixture=6), dict(far='lin_dan')):
        with pytest.raises(ValueError):
            player_hand({**wuhan,**edit})
