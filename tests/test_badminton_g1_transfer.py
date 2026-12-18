"""Protect the distinction between general match practice and named labels."""
import copy
import pytest
import torch


def rally():
    data=[]
    for j,name in enumerate(['serve','push shot','kill','block','net lift','net shot']):
        data.append({'start_frame':20+j*28,'end_frame':48+j*28,
                     'player':['A','B'][j%2],
                     'Foundational Actions Level':{
                         'hit type':name,'hitter':['bottom','top'][j%2],
                         'subtype':['flat lift'] if name=='push shot' else []}})
    return dict(video='0011.mp4',fps=30.,hitting=data)


def test_only_past_shots_and_the_current_start_can_affect_history():
    from supermimic.badminton.g1_transfer import generic
    from supermimic.badminton.athletes import FAMILIES
    a=rally()
    b=copy.deepcopy(a)
    b['hitting'][3]['Foundational Actions Level']['hit type']='drop shot'
    b['hitting'][3]['end_frame']+=4
    b['hitting'][-1].clear()
    rows=generic([a])
    s=generic([b])
    assert len(rows)==5
    assert rows[2][3]==s[2][3] and rows[2][2]!=s[2][2]
    assert rows[2][3]==[(7,28/30),(FAMILIES.index('lift'),28/30),
                          (FAMILIES.index('smash'),28/30)]
    assert all(x[1] is None for x in rows)
    assert all(x[0]=='0011.mp4' for x in rows)


def test_no_cross_rally_history_or_splicing_across_missing_intervals():
    from supermimic.badminton.g1_transfer import generic
    a=rally()
    b=copy.deepcopy(a)
    b['video']='0012.mp4'
    del b['hitting'][1]['start_frame']
    rows=generic([a,b])
    assert len(rows)==8
    assert len(rows[5][3])==1
    a['hitting'][1]['Foundational Actions Level']['hitter']='bottom'
    assert len(generic([a]))==3
    with pytest.raises(ValueError,match='Duplicate'):
        generic([b,b])


def test_anonymous_pretraining_is_independent_of_hand_and_transfer_preserves_prior():
    from supermimic.badminton.g1_transfer import generic,pretrain
    from supermimic.badminton.g1_sequence import train,tensors
    data=generic([rally()])
    state=pretrain(data,6,3)
    assert torch.equal(state['hand.weight'][0],state['hand.weight'][1])
    before={k:v.clone()for k,v in state.items()}
    named=[(r[0],i%2,r[2],r[3])for i,r in enumerate(data)]
    net,lp=train(named,182,[2],named,initial=state)
    assert lp[2].shape==(5,7)
    assert all(torch.equal(v,state[k])for k,v in before.items())
    assert not torch.equal(net.hand.weight[0],net.hand.weight[1])
    assert torch.isfinite(net(*tensors(named)[:2])).all()


def test_transferred_prior_does_not_erase_block_probability():
    from supermimic.badminton.g1_transfer import partial_tilt
    from supermimic.badminton.athletes import FAMILIES
    f=torch.tensor([[0,0,1,FAMILIES.index('block'),2]])
    p=torch.tensor([[.21,.14,.4,.25,0.]]).log()
    q=partial_tilt(p,torch.tensor([[1.,.1,1.,-.05,.35,0.,0.]]),f,.9)
    r=q.exp()
    assert torch.isclose(r.sum(),torch.tensor(1.))
    assert r[0,3].item()==pytest.approx(.25)
    assert r[0,4]==0. and r[0,0]>p.exp()[0,0]
    assert r[0,0]/r[0,1]==pytest.approx(1.5)
    only=torch.full_like(f,FAMILIES.index('block'))
    torch.testing.assert_close(partial_tilt(p,torch.zeros((1,7)),only,1.).exp(),p.exp())
