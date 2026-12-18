import json
import numpy as np
import pytest
import torch


def make_clip(root,split='train',index=4):
    events=[dict(location=side+' Half',row=k+1,start=100+20*k,end=119+20*k,
                 label='High Clear') for k,side in enumerate(['Lower','Upper','Lower','Upper'])]
    p=root/f'point_{index:03d}.json'
    p.write_text(json.dumps(dict(events=events,fps=25.,split=split,original_frame=100,
                            index=index,near='lee_chong_wei',far='lin_dan',fixture=7)))
    return p


def test_triplets_come_from_measurements_and_filter_splits_and_repeats(tmp_path):
    from supermimic.badminton.g1_patterns import triplets,observations
    f=make_clip(tmp_path)
    arrays=[]
    for side,sign in [('near',-1),('far',1)]:
        x=np.zeros((141,35))
        x[:,0]=sign*(2.+np.arange(141)/50.)
        x[:,1]=sign*.8
        np.savez(f.with_name(f.stem+'_'+side+'.npz'),x=x)
        arrays.append(x)
    valid=list(triplets(json.loads(f.read_text()),arrays))
    assert len(valid)==2
    assert [r[0] for r in valid]==[0,1]
    assert valid[0][1]==pytest.approx(.8)
    np.testing.assert_allclose(valid[0][2],[-2.,-.8])
    np.testing.assert_allclose(valid[0][3],[-3.6,-.8])
    make_clip(tmp_path,'test',8)
    make_clip(tmp_path,'dev',9)
    assert len(list(observations(tmp_path)))==2
    other=make_clip(tmp_path,'train',10)
    for side,x in zip(('near','far'),arrays,strict=True):
        np.savez(other.with_name(other.stem+'_'+side+'.npz'),x=x)
    with pytest.raises(ValueError,match='duplicate'):
        list(observations(tmp_path))


def test_mirrored_motion_preserves_histogram_and_no_credit_on_unanswered_shot():
    from supermimic.badminton.g1_patterns import labels,profile,Feedback
    step=torch.tensor([[1.7,-1.1],[-1.7,1.1],[1.7,-1.1]])
    dest=torch.tensor([[4.5,.9],[-4.5,-.9],[1.9,.1]])
    dt=torch.tensor([1.44,1.44,.57])
    ix=labels(dt,step,dest)
    assert torch.equal(ix[0],ix[1])
    assert not torch.equal(ix[0],ix[-1])
    samples=[(k,float(dt[k]),step[k].tolist(),dest[k].tolist()) for k in (0,1)]*20
    target=profile(samples)
    fb=Feedback(target,'cpu',rate=.5)
    prev=fb.actual.clone()
    ids=torch.tensor([0,1,0])
    skip=torch.tensor([True,True,True])
    assert torch.all(fb.credit(ids,dt,step,dest,skip)==0)
    torch.testing.assert_close(prev,fb.actual)
    score=fb.credit(ids,dt,step,dest,torch.tensor([False,False,False]))
    assert score[0]>score[2] and torch.isfinite(score).all()
    torch.testing.assert_close(prev[1],fb.actual[1])
    assert fb.distance()[0]>fb.distance()[1]


def test_missing_intermediate_shot_and_new_serve_never_form_a_pair(tmp_path):
    from supermimic.badminton.g1_patterns import triplets
    d=json.loads(make_clip(tmp_path).read_text())
    x=np.zeros((141,35))
    d['events'][1]['row']=55
    assert list(triplets(d,[x,x]))==[]
    d['events'][1].update(row=2,label='Short Serve')
    assert len(list(triplets(d,[x,x])))==1


def test_credit_uses_reached_location_and_excludes_the_opening_and_misses():
    from types import SimpleNamespace as NS
    from supermimic.badminton.g1_tactics import movement_credit
    root=torch.tensor([[[-2.,.42],[-4.,.1]],[[2.,-.1],[5.,-.1]]])
    side=torch.tensor([0,1,1])
    other=torch.tensor([0,-1,0])
    flight=torch.zeros(3,9)
    flight[:,0]=1
    flight[:,1]=torch.tensor([.76,.83,1.01])
    seen=[]
    model=NS(credit=lambda *args:seen.append(args) or torch.zeros(3))
    movement_credit(model,root,side,other,flight,torch.tensor([False,False,True]))
    _,dt,origin,end,skip=seen[0]
    assert skip.tolist()==[False,True,True]
    torch.testing.assert_close(dt,flight[:,1])
    torch.testing.assert_close(origin[0],root[1,0])
    torch.testing.assert_close(end[0],root[1,1])
