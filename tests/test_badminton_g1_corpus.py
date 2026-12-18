import numpy as np
import pytest


def test_preserve_measured_shot_timing_only_on_playing_side():
    from supermimic.badminton.g1_corpus import impacts
    meta=dict(original_frame=100,fps=25.,near='lin_dan',far='lee_chong_wei',
              events=[dict(start=107,location='Upper Half'),
                      dict(start=120,location='Lower Half')])
    near=impacts(meta,'near',61)
    far=impacts(meta,'far',61)
    assert near[40]==1. and near[14]<1.e-3
    assert far[14]==1. and far[40]<1.e-3
    assert len(far)==61


def test_holdout_explicitly_sealed_even_when_source_match_was_train():
    from supermimic.badminton.g1_corpus import split
    assert split({'split':'train','index':30})=='validation'
    assert split({'split':'train','index':87})=='validation'
    assert split({'split':'train','index':71})=='train'
    assert split({'split':'train','index':20})=='test'
    assert split({'split':'test','index':71})=='test'


def test_filter_rejects_bad_coverage_and_tracks_without_bad_keypoints():
    from supermimic.badminton.g1_corpus import coverage
    data=dict(kp=np.ones((95,2,17,3)),wide=np.ones(95,dtype=bool),
              frame=np.arange(95),fps=25.)
    assert coverage(data) is None
    data['kp'][42:54,1,:,:]=0.
    assert coverage(data)=='gap_far'
    data['frame'][27:]+=1
    assert coverage(data)=='nonuniform'


def test_measured_robot_teacher_uses_positions_after_integration():
    from supermimic.badminton.g1_corpus import actuated
    t=np.arange(251)/250.
    x=np.zeros((251,2,35))
    x[:,0,0]=2*t
    x[:,1,0]=-2*t
    evt=[dict(side=1,time=.21),dict(side=0,time=.6)]
    r=actuated({'x':x,'t':t},evt,'near')
    assert r['x'].shape==(51,35)
    assert r['x'][4,0]==pytest.approx(.16)
    assert r['impact'][30]==1.
    assert r['impact'][10]<1.e-4
    assert not any(k in r for k in ('ctrl','time','ball','motor'))

def _point(src, idx, start, tag=None):
    import hashlib
    from supermimic.badminton.g1_corpus import save_pair
    meta = dict(index=idx, split='train', original_frame=start, fps=25., frames=20,
                near='lin_dan', far='lee_chong_wei',
                events=[dict(start=start+5, location='Lower Half', label='Clear')],
                sha256=hashlib.sha256(str(tag if tag is not None else idx).encode()).hexdigest())
    pack = dict(x=np.zeros((39, 35)), impact=np.ones(39))
    save_pair(src, f'point_{idx:03d}', meta, dict(near=pack, far=pack))


def test_combine_reports_separate_real_and_resampled_counts(tmp_path):
    import json
    from supermimic.badminton.g1_corpus import combine
    _point(tmp_path, 3, 10)
    _point(tmp_path, 30, 31)
    _point(tmp_path, 80, 80)
    out = tmp_path/'bank'
    stats = combine([tmp_path],out)
    assert stats['train']['ids']==[3]
    assert stats['validation']['ids']==[30]
    assert stats['test']['ids']==[80]
    assert stats['train']['labels']==1
    assert stats['train']['by_hand']=={'left':1,'right':0}
    assert stats['train']['source_frames']==20
    assert stats['train']['poses_per_hand']==39
    assert json.loads((out/'point_030.json').read_text())['split']=='validation'
    assert json.loads((out/'bank.json').read_text())['splits']==stats


@pytest.mark.parametrize('reason',['overlap', 'duplicate_file', 'missing', 'duplicate_id'])
def test_combine_rejects_leakage_or_partial_pair(tmp_path, reason):
    from supermimic.badminton.g1_corpus import combine
    _point(tmp_path, 3, 10)
    _point(tmp_path, 30, 29 if reason=='overlap' else 40, 3 if reason=='duplicate_file' else None)
    if reason=='missing':
        (tmp_path/'point_030_far.npz').unlink()
    out=tmp_path/'bank'
    with pytest.raises(ValueError):
        combine([tmp_path]*(2 if reason=='duplicate_id' else 1),out)
    assert not out.exists()

def test_reviewed_flight_evidence_does_not_change_the_annotated_tactic():
    from supermimic.badminton.g1_corpus import body_marks
    m=dict(index=13,original_frame=23043,split='train',
           events=[dict(label='Drive',start=23358,row=216,location='Lower Half')])
    marks=body_marks(m)
    assert marks[0]['label']=='Drive' and marks[0]['aerial']
    assert 'aerial' not in m['events'][0]
    assert 'aerial' not in body_marks(dict(m,index=20))[0]

def test_individual_motion_windows_exclude_opponent_and_preserve_frame_numbers():
    from supermimic.badminton.g1_individual import aerial_sections
    rows=[dict(label='Drive',start=str(i*140+300),end=str(i*140+326),location='Lower Half')
          for i in range(549)]
    for i in (100,101,378,480):
        rows[i]['label']='Jump Smash'
    for i in (100,480):
        rows[i]['location']='Upper Half'
    sections=aerial_sections(rows)
    assert [(s['row'],s['side']) for s in sections]==[(100,'far'),(378,'near')]
    for s in sections:
        assert s['original_frame']<s['impact']<s['original_frame']+s['frames']
        assert len(s['events'])==1 and s['events'][0]['start']==s['impact']


def test_motion_only_source_cannot_train_another_player(tmp_path):
    import json
    from supermimic.badminton.motor_ppo import provenance
    path=tmp_path/'point.json'
    path.write_text(json.dumps(dict(split='train',near='peter_gade',far='lee_chong_wei',
                                    single_hand='right')))
    assert provenance(path,'right',True)=='far'
    with pytest.raises(ValueError):
        provenance(path,'left',True)

def test_teacher_requires_the_measured_pair_and_an_unbroken_motor_audit():
    from supermimic.badminton.g1_corpus import verify_teacher
    meta=dict(index=57,split='train',near='lin_dan',far='lee_chong_wei',
              frames=25,fps=25.,original_frame=500,events=[
              dict(start=503,label='Serve',location='Lower Half'),
              dict(start=518,label='Lift',location='Upper Half')])
    trial=dict(mode='actuated_guided',contacts=3,net_crossings=2,duration=1.,fault='net',
               handedness=['left','right'],hits=[dict(category='Serve',side=0,time=.12),
               dict(category='Lift',side=1,time=.735),dict(category='unlabelled attempt',side=0,time=.92)])
    audit=dict(contacts=3,net_crossings=2,duration=1.,fault='net',same_grid=True,
               max_motor_q_error=0.,max_ball_error=0.,
               robots=[dict(nonfoot_floor=dict(depth_m=0.))]*2)
    verify_teacher(meta,trial,audit)
    for changed in (dict(contacts=2), dict(handedness=['right','left']),dict(duration=.56),
                    dict(hits=[dict(trial['hits'][0],time=.54),*trial['hits'][1:]])):
        with pytest.raises(ValueError):
            verify_teacher(meta,dict(trial,**changed),audit)
    with pytest.raises(ValueError):
        verify_teacher(dict(meta,index=87),trial,audit)
    with pytest.raises(ValueError):
        verify_teacher(meta,trial,dict(audit,max_ball_error=.08))
    source=dict(trial,hits=trial['hits'][1:],opening=[1,2,3,4,5,6],contacts=2,net_crossings=1)
    verify_teacher(meta,source,dict(audit,contacts=2,net_crossings=1))

    # A verified floor endpoint has a last crossing without an extra swing.
    reviewed=dict(meta,landing=[-2.11,2.74,.013,.992])
    landed=dict(trial,contacts=2,fault='ground',hits=trial['hits'][:2])
    exact=dict(audit,contacts=2,fault='ground',final_position=[-2.12,2.75,.013])
    verify_teacher(reviewed,landed,exact)
    # A failed block is a real, labelled strike. Only the preceding shots
    # cross the net and both the video and simulator land on the hitter's side.
    own=dict(reviewed,landing=[2.11,2.74,.013,.992],same_side=True)
    short=dict(landed,net_crossings=1)
    miss=dict(exact,net_crossings=1,final_position=[2.12,2.75,.013])
    verify_teacher(own,short,miss)
    for metadata,simulation,check in (
        (dict(own,same_side=False),short,miss),
        (dict(reviewed,same_side=True),short,dict(exact,net_crossings=1)),
        (own,landed,dict(miss,net_crossings=2)),
        (dict(meta,same_side=True),trial,audit),
        (dict(own,same_side='false'),short,miss)):
        with pytest.raises(ValueError):
            verify_teacher(metadata,simulation,check)
    for changed in (dict(final_position=[-2.11,1.25,.013]),dict(final_position=[2.11,2.74,.013]),
                    dict(final_position=[-2.12,2.75,.5])):
        with pytest.raises(ValueError):
            verify_teacher(reviewed,landed,dict(exact,**changed))
    with pytest.raises(ValueError):
        verify_teacher(reviewed,trial,audit)


def test_initial_shuttle_does_not_erase_a_label_when_the_flight_precedes_annotation():
    from supermimic.badminton.g1_corpus import visible_events
    meta=dict(original_frame=100,fps=25.,events=[dict(start=113),dict(start=145)])
    assert visible_events(meta,True)==meta['events']
    assert visible_events(meta,False)==meta['events']
    early=dict(meta,original_frame=113)
    assert visible_events(early,True)==meta['events'][1:]
    assert visible_events(early,False)==meta['events']
    with pytest.raises(ValueError):
        visible_events(dict(meta,original_frame=160),True)
