import json
import numpy as np
import torch
import pytest


def test_reference_selects_reply_and_its_opponent_without_split_leakage(tmp_path):
    from supermimic.badminton.g1_flow import reference
    rows=[dict(row=k,label='High Clear',start=i,end=j,location=h+' Half')
          for k,(i,j,h)in enumerate([(0,14,'Lower'),(15,34,'Upper'),(35,55,'Lower')])]
    point=dict(original_frame=0,near='lee_chong_wei',far='lin_dan',fps=25,
               events=rows,fixture=5,split='train')
    (tmp_path/'point_001.json').write_text(json.dumps(point))
    (tmp_path/'point_002.json').write_text(json.dumps(dict(point,split='test')))
    x=np.stack([-2.-np.arange(80)*.02,np.zeros(80)],axis=1)
    np.savez(tmp_path/'point_001_near.npz',x=x)
    np.savez(tmp_path/'point_001_far.npz',x=-x)
    [(side,age,flight,track)]=list(reference(tmp_path))
    assert (side,age,flight)==pytest.approx((0,.6,.8))
    np.testing.assert_allclose(track[:,0],[-2.,-2.3,-2.6,-3.,-3.4])
    (tmp_path/'point_003.json').write_text(json.dumps(point))
    with pytest.raises(ValueError,match='duplicate'):
        list(reference(tmp_path))


def test_receiver_uses_its_own_recovery_then_wait_and_actual_run():
    from supermimic.badminton.g1_flow import Footwork
    def row(x):
        return np.stack([x,np.zeros(len(x))],axis=1)
    # Contact at t=0. Rest from .2 to .8 s. The next approach takes .2 s.
    old=(row(np.linspace(-3.,-2.,31)),10)
    new=(row(np.linspace(-2.,-4.,41)),20)
    path=Footwork([[old,new],[new,old]],'cpu')
    age=torch.tensor([.4,.6])
    flight=torch.tensor([[1.,.6],[0.,.4]])
    actual,ok=path.measured(torch.tensor([1,0]),torch.tensor([0,1]),age,flight,torch.tensor([False,False]))
    assert ok.all()
    np.testing.assert_allclose(actual[:,:,0],np.tile([-8./3.,-2.,-2.,-2.,-3.],(2,1)),atol=2.e-5)
    flight[0]=torch.tensor([-1.,float('nan')])
    flight[1,1]=.1
    actual,ok=path.measured(torch.tensor([1,0]),torch.tensor([0,1]),age,flight,torch.tensor([True,False]))
    assert not ok.any() and torch.isfinite(actual).all()


def test_tempo_and_turns_are_invariant_to_change_of_ends_but_sensitive_to_waiting():
    from supermimic.badminton.g1_flow import embedding
    path=torch.tensor([[[-2.,.2],[-2.5,.3],[-3.,.1],[-3.5,.3],[-4.,.4]]])
    age,dt=torch.tensor([.85]),torch.tensor([.85])
    a=embedding(path,age,dt)
    torch.testing.assert_close(a,embedding(-path,age,dt))
    b=path.clone()
    b[:,1:4]=b[:,0:1].clone()
    for d in (embedding(b,age,dt),embedding(path,age,dt*2)):
        assert (a-d).norm()>.5


def test_distribution_reward_is_player_specific_and_skips_terminal_shots():
    from supermimic.badminton.g1_flow import Flow,embedding
    mask=torch.tensor([True,True,False])
    who=torch.tensor([0,1,1])
    before=torch.tensor([[[-2.,.2],[-2.5,.3],[-3.,.1],[-3.5,.3],[-4.,.4]]])
    still=before[:,:1].expand(-1,5,-1)
    a,b=[embedding(p,torch.ones(1),torch.ones(1))for p in [before,still]]
    obj=Flow(torch.cat([a,b]))
    candidates=a.expand(3,-1)
    value=obj.credit(who,candidates,mask)
    assert value[0]>value[1] and value[2]==0.
    after=obj.actual.clone()
    assert torch.equal(obj.credit(who,candidates,~torch.ones_like(mask)),torch.zeros(3))
    torch.testing.assert_close(obj.actual,after)
    obj.restore(obj.save())
    with pytest.raises(ValueError):
        Flow(torch.cat([b,a])).restore(obj.save())


def test_flow_report_measures_intermediate_turns_with_same_endpoints():
    from supermimic.badminton.g1_flow import compare
    track=np.array([[-2.,0.],[-2.7,0.],[-3.,0.],[-2.5,0.],[-2.,0.]])
    ref=[(i,.5,.5,track)for i in (0,1)]
    trial=[(i,.5,.5,np.broadcast_to(track[0],track.shape))for i in (0,1)]
    stats=compare(ref,trial)
    assert stats['reference'][0]['chord_m']==stats['observed'][0]['chord_m']==0.
    assert stats['reference'][1]['path_m']==pytest.approx(2.)
    assert stats['observed'][1]['path_m']==pytest.approx(0.)
    assert all(d>.05 for d in stats['distance'])
    assert compare(ref,ref)['distance']==pytest.approx([0.,0.],abs=1.e-6)


def test_guided_trajectories_require_a_separate_measurement(tmp_path):
    from supermimic.badminton.g1_flow import measured
    base=dict(mode='actuated_guided',assisted=True,handedness=['right','left'])
    base['hits']=[dict(side=i%2,time=i*.8) for i in range(3)]
    (tmp_path/'metrics.json').write_text(json.dumps(base))
    np.savez(tmp_path/'pair.npz',t=np.arange(101)*.02,q=np.zeros((101,2,36)))
    with pytest.raises(ValueError):
        list(measured([tmp_path]))
    row,=measured([tmp_path],guided=True)
    assert row[0]==0 and row[-1].shape==(5,2)
    base['mode']='closed_loop_rally'
    base['assisted']=False
    (tmp_path/'metrics.json').write_text(json.dumps(base))
    with pytest.raises(ValueError):
        list(measured([tmp_path],guided=True))
