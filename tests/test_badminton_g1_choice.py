import numpy as np
import pytest
import torch


def episode(swapped=False):
    n=128
    names=['lin_dan','lee_chong_wei']
    a=np.zeros((n,35))
    b=a.copy()
    a[:,0]=-2.+np.arange(n)*.01
    b[:,0]=3.+np.arange(n)*.02
    b[:,1]=-.78
    events=[dict(row=i+4,start=500+20*i,end=519+20*i,label=kind,
                 location=['Upper Half','Lower Half'][(i+int(swapped))%2])
            for i,kind in enumerate(['Short Serve','Lift','High Clear','Drop Shot'])]
    if swapped:
        a,b=-b,-a
        names.reverse()
    doc=dict(index=29,near=names[0],far=names[1],split='train',events=events,fixture=5,
             fps=25.,original_frame=500)
    return doc,[a,b]


def test_examples_are_canonical_at_decision_time_and_never_peek_at_reply():
    from supermimic.badminton.g1_choice import examples
    doc,bodies=episode()
    unchanged=list(examples(doc,bodies))
    mirror=list(examples(*episode(True)))
    assert unchanged==mirror
    first=unchanged[0]
    assert first['hand']==0 and first['previous']==7 and first['family']==0
    assert first['age']==.8 and first['duration']==.8 and first['zone']==6
    assert first['frame']==31
    assert first['own']==pytest.approx([-1.69,0.,.5,0.])
    assert first['other']==pytest.approx([3.62,-.78,1.,0.])
    bodies[0][32:,:2]+=5.
    bodies[1][32:,:2]=[2.12,1.]
    modified=list(examples(doc,bodies))[0]
    assert modified['zone']==2
    for key in ('own','other','age','previous','hand'):
        assert first[key]==modified[key]
    # Do not infer a landing position when nobody played a return.
    assert unchanged[-1]['zone']==-1 and unchanged[-1]['duration'] is None


def test_breaks_mask_the_answer_and_actual_simulator_traces_are_excluded():
    from supermimic.badminton.g1_choice import examples
    doc,bodies=episode()
    doc['events'][2]['row']=499
    obs=list(examples(doc,bodies))
    assert len(obs)==1 and obs[0]['duration'] is None
    assert list(examples(dict(doc,actuated='motor'),bodies))==[]
    with pytest.raises(ValueError):
        list(examples(dict(doc,near=doc['far']),bodies))


def test_repeated_tactical_options_preserve_mass_and_do_not_create_new_families():
    from supermimic.badminton.g1_choice import partition,project
    logits=torch.tensor([[.46,-.05,.75,.2,-.37,.13,.4]])
    outcomes=torch.zeros(1,7,13)
    fam=torch.tensor([[0,0,1,1,1,6]])
    zone=torch.tensor([[5,5,3,5,5,4]])
    dt=torch.tensor([[.72,.72,.55,.65,.65,.92]])
    valid=torch.tensor([[1,1,1,1,1,0]],dtype=torch.bool)
    ix=partition(fam,zone,dt,valid)
    prob=project(logits,outcomes,ix).exp()
    p,q=logits[0,:2].softmax(0)
    torch.testing.assert_close(prob[0],torch.stack([p*.5,p*.5,q*.5,q*.25,q*.25,p*0.]))
    assert not prob[0,-1]
    outcomes[0,1,5]=3.
    prob=project(logits,outcomes,ix).exp()
    assert prob[0,3]>prob[0,2] and prob[0,3]==prob[0,4]
    torch.testing.assert_close(prob[0,2:].sum(),q)


def test_distilled_network_accepts_live_sides_and_roundtrips_without_training_files():
    from supermimic.badminton.g1_choice import Choice,features
    a=torch.tensor([[-2.,.7,-1.24,.8]])
    b=torch.tensor([[3.,.13,.1,.25]])
    inputs=features(torch.tensor([0,1]),torch.cat([a,-a]),torch.cat([b,-b]),
                    torch.tensor([1.,1.]),torch.tensor([4,4]))
    torch.testing.assert_close(inputs[0,:-2],inputs[1,:-2])
    assert not torch.equal(inputs[0,-2:],inputs[1,-2:])
    net=Choice().eval()
    saved=net.archive(17)
    loaded=Choice.restore(saved,'cpu',17)
    left,right=loaded(inputs)
    assert left.shape==(2,7) and right.shape==(2,7,13)
    for x,y in zip(net(inputs),loaded(inputs),strict=True):
        torch.testing.assert_close(x,y,rtol=0.,atol=0.)
    with pytest.raises(ValueError):
        Choice.restore(saved,'cpu',19)
    with pytest.raises(ValueError):
        Choice.restore(dict(saved,players=['unknown','unknown']),'cpu',17)


def test_split_by_video_rally_and_skip_missing_target_masks():
    from supermimic.badminton.g1_choice import examples,tensors,folds,fit,quality,baseline
    rows=[]
    for i in range(10):
        d,bodies=episode()
        rows.extend(examples(dict(d,index=i),bodies))
    group=folds(rows,5,323)
    assert set(group)==set(range(5)) and all(group[i]==group[i+2] for i in range(0,30,3))
    x,hand,fam,zone,dt=tensors(rows)
    assert len(x)==30 and tuple(hand[:3].tolist())==(0,1,0)
    assert int((zone<0).sum())==int((dt<0).sum())==10
    assert hand[1]==1 and x[1,0]<0.
    net=fit(rows,4,12)
    logits=net(x)
    prior=baseline(rows,rows)
    report=quality(rows,logits,prior)
    assert report['pooled']['zone']['n']==20
    assert report['pooled']['family']['n']==30
    assert all(np.isfinite(v['nll']) for v in report['pooled'].values())


def test_bound_prior_uses_opponent_at_target_and_masks_impossible_slots():
    from supermimic.badminton.g1_choice import Choice,Prior
    from types import SimpleNamespace
    roots=torch.tensor([[[-3.,.52],[-1.7,-.91]],[[4.2,-.71],[1.84,1.]]])
    fam=torch.tensor([[[0,0,1],[0,1,1]],[[0,1,1],[0,0,1]]])
    dest=torch.tensor([[[1,0,1],[0,1,0]],[[0,1,0],[1,1,0]]])
    legal=torch.ones_like(dest,dtype=torch.bool)
    legal[:,:,1]=False
    book=SimpleNamespace(device='cpu',lead=17,root=roots,family=fam,dest=dest,
                         duration=fam.float()*.25+.61,legal=legal)
    prior=Prior(book,Choice().archive(17),1.)
    side=torch.arange(2)
    pair=(side,side)
    assert prior.ix[1][0,0,0]==2 and prior.ix[1][1,1,0]==2
    obs=torch.zeros(2,4)
    result=prior(pair,obs,obs,torch.ones(2),side,torch.zeros(2,3))
    torch.testing.assert_close(result.exp().sum(1),torch.ones(2))
    assert result.exp()[:,1].sum()==0.


def test_choice_weight_is_paired_with_model_and_checked_at_load():
    from supermimic.badminton.g1_tactics import Catalogue
    book=Catalogue.__new__(Catalogue)
    book.bind_choice(None,0.)
    assert book.choice is None
    with pytest.raises(ValueError):
        book.bind_choice(None,.5)
    with pytest.raises(ValueError):
        book.bind_choice({},0.)


def test_tactical_fit_excludes_motion_only_metadata_even_in_training():
    from supermimic.badminton.g1_choice import examples
    doc,bodies=episode()
    assert not list(examples(dict(doc,use='motion_only'),bodies))
