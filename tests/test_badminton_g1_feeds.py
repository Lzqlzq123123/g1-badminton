import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch


def sample(hand='left'):
    return dict(mode='closed_loop_rally',handedness=[hand,'right'],
                requests=[dict(who=0,skill=0)],
                decisions=[dict(side=0,decision='d',observed=.75,opportunity=1.)],
                aim=[dict(side=0,first=83,last=100,position=[-3.1,.2,1.05],incoming=[-8.,0.,-4.],
                          outgoing=[7.,3.,11.],target=[2.,.74,1.11],flight=1.45)],
                hits=[dict(side=0,time=1.,outgoing=[7.,3.,11.])])


def test_bank_admits_only_real_swing_requests_and_never_rewrites_command(tmp_path):
    from supermimic.badminton.g1_feeds import examples
    path=tmp_path/'metrics.json'
    data=sample()
    path.write_text(json.dumps(data))
    x,provenance=examples([path],['d'],'left',17)
    assert x.shape==(1,14)
    np.testing.assert_allclose(x[0],[0.,-3.1,.2,1.05,-8.,0.,-4.,7.,3.,11.,2.,.74,1.11,1.45])
    assert len(provenance)==1
    data['hits'][0]['outgoing']=[-4.,3.,5.]
    path.write_text(json.dumps(data))
    np.testing.assert_array_equal(x,examples([path],['d'],'left',17)[0])
    with pytest.raises(ValueError,match='no eligible'):
        examples([path],['d'],'right',17)
    data['mode']='actuated_guided'
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        examples([path],['d'],'left',17)


def test_all_worlds_follow_the_same_randomized_intervention_with_shared_seed():
    from supermimic.badminton.g1_feeds import Feeds
    x=torch.tensor([[0.,1.,2.,3.,4.,5.,6.,7.,8.,9.,4.,5.,6.,.8],
                    [1.,11.,12.,13.,14.,15.,16.,17.,18.,19.,14.,15.,16.,1.5]])
    feed=Feeds(x)
    def draw():
        return feed.draw(127,torch.Generator().manual_seed(52))
    a=draw()
    torch.testing.assert_close(a,draw())
    assert a.shape==(127,14)
    assert set(a[:,0].tolist())=={0.,1.}
    torch.testing.assert_close(a[:,7],a[:,0]*10.+7.)
    with pytest.raises(ValueError):
        Feeds(x[:,1:])


def test_arrival_stats_never_count_net_failures_or_silent_misses():
    from supermimic.badminton.g1_feeds import arrival_stats
    from supermimic.badminton.g1_swing_warp import integrate
    y=torch.tensor([[-1.,0.,1.6,6.,0.,3.]]).repeat(4,1)
    t=torch.full((4,1),.69)
    pos,_=integrate(y[:,:3],y[:,3:],t)
    valid=torch.tensor([True,False,False,True])
    pos[3,1]+=.60
    stats=arrival_stats(y,pos,t,valid)
    assert stats['within_19cm']==pytest.approx(.25)
    assert stats['within_8cm']==pytest.approx(.25)
    assert stats['arrival_error']==pytest.approx(.3,abs=.001)

def test_recovery_resets_copy_the_measured_pose_and_velocity_at_the_first_tick_only(tmp_path):
    from supermimic.badminton.g1_feeds import examples,Feeds
    f=tmp_path/'p000'
    f.mkdir()
    x=f/'metrics.json'
    x.write_text(json.dumps(sample()))
    folder=tmp_path/'p000_audit'
    folder.mkdir()
    info=dict(same_grid=True,max_motor_q_error=0.,max_ball_error=0.)
    (folder/'metrics.json').write_text(json.dumps(info))
    q=np.zeros((3,36))
    q[:,3]=1.
    q[:,2]=.71
    q[:,22]=[.1,.2,.4]
    v=np.zeros((3,35))
    v[:,21]=[2.,5.,1.]
    def save(t):
        np.savez(folder/'samples.npz',q_0=q,v_0=v,t_0=t)
    save([.828,.83,.832])
    arr,refs=examples([x],['d'],'left',17,measured=True)
    assert arr.shape==(1,85) and len(refs)==1
    np.testing.assert_array_equal(arr[0,14:],np.r_[q[1],v[1]])
    q[2]+=3.
    v[2]-=4.
    save([.828,.83,.832])
    feed=Feeds.load([x],[tmp_path/'d'],'left',17,'cpu',measured=True)
    batch=feed.draw(5,torch.Generator().manual_seed(8))
    np.testing.assert_allclose(batch.numpy(),np.tile(arr,(5,1)))
    save([.828,.831,.832])
    with pytest.raises(ValueError,match='tick'):
        examples([x],['d'],'left',17,measured=True)
    save([.828,.83,.832])
    (folder/'metrics.json').write_text(json.dumps(dict(info,max_ball_error=.033)))
    with pytest.raises(ValueError,match='audit'):
        examples([x],['d'],'left',17,measured=True)
