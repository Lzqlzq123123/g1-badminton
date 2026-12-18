import json
import numpy as np
import pytest


def raw(n,offset=0):
    return dict(fps=np.array(25.),frame=offset+np.arange(n),
                wide=np.ones(n,bool),kp=np.ones((n,2,17,3)),
                camera=np.eye(3,4),pan=np.ones((n,2,3)),kit=np.ones((n,2)),
                shuttle=np.ones((n,3)))


def test_split_off_unreliable_observations_and_preserve_source_frames():
    from supermimic.badminton.g1_segments import chunks
    x=raw(168,500)
    x['wide'][:4]=False
    x['kp'][42:44,1,:,2]=0.
    x['kp'][87:95,0,:,2]=0.
    x['wide'][-5:]=False
    assert list(chunks(x))==[(4,87),(95,163)]
    x['frame'][10:]+=1
    with pytest.raises(ValueError):
        list(chunks(x))


def source(folder,i,start,n):
    x=raw(n,start)
    x['wide'][60:68]=False
    p=folder/f'point_{i:03d}'
    np.savez_compressed(p.with_suffix('.npz'),**x)
    p.with_suffix('.json').write_text(json.dumps(dict(fixture=5,index=i,original_frame=start,
        frames=n,fps=25.,near='lin_dan',far='lee_chong_wei',split='train',use='motion_only',
        events=[dict(start=start+k,label='Drive',location='Upper Half',row=100*i+k)
                for k in [9,62,75]])))


def test_one_split_per_parent_no_repeated_events(tmp_path):
    from supermimic.badminton.g1_segments import export
    from supermimic.badminton.g1_corpus import split,coverage
    source(tmp_path,21,400,140)
    source(tmp_path,20,160,140)
    out=tmp_path/'out'
    export([tmp_path],out)
    files=sorted(out.glob('point_*.json'))
    assert len(files)==4
    labels=[]
    for f in files:
        meta=json.loads(f.read_text())
        data=dict(np.load(f.with_suffix('.npz')))
        assert meta['index']==int(f.stem[6:])>=50000
        assert meta['split']==split(meta)==('validation' if meta['parent']==21 else 'train')
        assert split(dict(meta,split='train'))==meta['split']
        assert meta['frames']==len(data['kp'])==len(data['pan'])==len(data['frame'])
        assert meta['original_frame']==data['frame'][0] and coverage(data) is None
        assert data['camera'].shape==(3,4) and len(meta['events'])==1
        labels.extend(e['row'] for e in meta['events'])
    assert sorted(labels)==[2009,2075,2109,2175]
    with pytest.raises(ValueError):
        export([tmp_path,tmp_path],tmp_path/'bad')
    assert not (tmp_path/'bad').exists()


def test_fixture_specific_overlap_checks(tmp_path):
    from supermimic.badminton.g1_corpus import save_pair,combine
    def add(id_,fixture,original_frame):
        import hashlib
        m=dict(index=id_,fixture=fixture,parent=0,frames=70,fps=25.,near='lin_dan',
               far='lee_chong_wei',split='train',original_frame=original_frame,events=[],
               use='motion_only',sha256=hashlib.sha256(str(id_).encode()).hexdigest())
        a=dict(x=np.zeros((139,35)),impact=np.zeros(139))
        save_pair(tmp_path,f'point_{id_:03d}',m,dict(near=a,far=a))
    add(0,7,110)
    add(50000,5,110)
    out=tmp_path/'both'
    combine([tmp_path],out)
    report=json.loads((out/'bank.json').read_text())
    assert report['fixtures']==[5,7] and report['fixture'] is None
    assert report['points']['50000']['fixture']==5
    add(50001,5,120)
    with pytest.raises(ValueError,match='Overlapping'):
        combine([tmp_path],tmp_path/'refused')

def test_review_keeps_source_labels_and_refuses_wrong_video_or_partition():
    from supermimic.badminton.g1_world_reference import review
    events=[dict(row=55+j,start=3647+j*15,end=3647+(j+1)*15,
                 location='Upper Half' if j%2 else 'Lower Half',label='Lift') for j in range(11)]
    original=dict(fixture=5,index=50600,parent=6,split='train',use='motion_only',
                  events=events,original_frame=3643,frames=199,near='lin_dan',far='lee_chong_wei',fps=25.)
    mark=np.array([6.,34.,50.,75.5,102.,110.,126.,146.,164.,172.,184.,190.])
    out=review(original,mark)
    assert out['events'][3]['start']==3719
    assert out['events'][3]['annotation_start']==original['events'][3]['start']==3692
    assert out['events'][3]['end']==3745
    assert out['events'][-1]['end']==3833 and len(out['events'])==11
    assert out['unlabelled_frame']==3833
    assert [x['label'] for x in out['events']]==[x['label'] for x in original['events']]
    assert out['use']=='motion_only'
    for incorrect in (dict(original,split='validation'),dict(original,fixture=7),
                      dict(original,parent=21),dict(original,original_frame=3644)):
        with pytest.raises(ValueError):
            review(incorrect,mark)
    with pytest.raises(ValueError):
        review(original,mark[:-1])
