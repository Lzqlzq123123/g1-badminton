"""Every sequence feature must already be observable at decision time."""
from copy import deepcopy
import pytest
import torch


def sample():
    labels=['Short Serve','Lift','Short Smash','Drive','High Clear','Drop Shot','Net Shot',
            'Lift','Short Smash','Drive']
    rows=[dict(start=100+20*j,end=118+20*j,label=x,location=('Upper Half','Lower Half')[j%2])
          for j,x in enumerate(labels)]
    event=dict(player='lee_chong_wei',family='drive',row=10,start_frame=280,split='train',
               source_member='match01.csv',previous='smash')
    return event,rows


def test_previous_six_physical_events_only_ignore_target_and_future_information():
    from supermimic.badminton.g1_sequence import history,STEPS
    e,rows=sample()
    before=history(e,rows,25.)
    assert len(before)==STEPS and before[-1]==(1,.8)
    altered=deepcopy(rows)
    altered[-1].update(label='Lift Return of Serve',end=380)
    altered.extend(rows)
    altered[1]['label']='Net Shot'
    e.update(previous='service',family='lift')
    assert history(e,altered,25.)==before
    altered[8]['label']='Lift'
    assert history(e,altered,25.)[-1]==(0,.8)


def test_context_stops_at_service_cut_or_inconsistent_side_and_never_crosses_game():
    from supermimic.badminton.g1_sequence import history
    e,r=sample()
    r[7]['label']='Short Serve'
    assert history(e,r,25.)==[(7,.8),(1,.8)]
    r[7]['location']=r[8]['location']
    assert history(e,r,25.)==[(1,.8)]
    r[8]['end']=200
    assert history(e,r,25.)==[]
    e['start_frame']+=1
    with pytest.raises(ValueError):
        history(e,r,25.)


def test_mutating_holdout_does_not_change_training_views():
    from supermimic.badminton.g1_sequence import samples
    e,r=sample()
    other=dict(e,split='holdout',row=400,source_member='match06.csv')
    a=samples([e,other],{'match01.csv':r},{'match01.csv':25.})
    b=samples([e],{'match01.csv':r},{'match01.csv':25.})
    assert a==b and len(a)==1
    with pytest.raises(ValueError):
        samples([e,e],{'match01.csv':r},{'match01.csv':25.})


def test_rollout_context_and_match_log_have_identical_timestamps_and_clear_on_reset():
    from supermimic.badminton.g1_sequence import blank,append,context,STEPS
    h=blank(2,'cpu')
    log=[]
    for k in range(9):
        prev=7 if k==0 else k%6
        t=.52+.08*k
        new=append(h,torch.tensor([prev,prev]),torch.tensor([t,t]))
        assert torch.equal(context(log,prev,t),new[:1])
        log.append(dict(previous_family=prev,incoming_seconds=t))
        h=new
    assert h.shape==(2,STEPS,2)
    h=append(h,torch.tensor([7,6]),torch.tensor([.62,.63]))
    assert (h[0,:-1,0]==-1).all()
    assert h[1,0,0]>=0
    assert torch.equal(context([],7,.62),h[:1])
    assert torch.equal(context(log,7,.62),h[:1])


def test_projection_changes_only_marginals_and_keeps_infeasible_actions_closed():
    from supermimic.badminton.g1_sequence import tilt
    base=torch.tensor([[.5,.15,.05,.3,0.]])
    family=torch.tensor([[0,1,1,2,4]])
    scores=torch.tensor([[.15,.5,.35,0.,0.,0.,0.]]).clamp_min(1.e-12).log()
    out=tilt(base.clamp_min(1.e-30).log().masked_fill(base==0,-1.e4),scores,family,1.).exp()
    torch.testing.assert_close(out,torch.tensor([[.15,.375,.125,.35,0.]]))
    closed=tilt(base.clamp_min(1.e-30).log().masked_fill(base==0,-1.e4),
                scores+torch.tensor([[0.,0.,0.,0.,100.,0.,0.]]),family,.8)
    assert closed[0,-1].exp()==0.
    with pytest.raises(ValueError):
        tilt(base,scores,family,1.5)


def test_personal_conditioning_takes_no_future_tokens_and_restores_exactly():
    from supermimic.badminton.g1_sequence import Sequence,blank,append,restore
    net=Sequence().eval()
    side=torch.tensor([0,1])
    h=append(blank(2,'cpu'),torch.tensor([3,3]),torch.tensor([.45,.45]))
    y=net(h,side)
    assert y.shape==(2,7) and not torch.equal(y[0],y[1])
    new=restore(dict(version=1,state=net.state_dict(),fixtures=['match04.csv']),'cpu')
    torch.testing.assert_close(y,new(h,side))
    with pytest.raises(ValueError):
        restore(dict(version=1,state=net.state_dict(),fixtures=['match06.csv']),'cpu')


def test_tactical_teacher_requires_a_valid_sequence_and_holdout_is_never_loaded():
    from supermimic.badminton.g1_tactics import Catalogue
    from supermimic.badminton.g1_sequence import Sequence
    b=object.__new__(Catalogue)
    b.device='cpu'
    b.bind_sequence(None,0.)
    assert b.sequence is None
    doc=dict(version=1,fixtures=['match04.csv'],state=Sequence().state_dict())
    with pytest.raises(ValueError):
        b.bind_sequence(None,.3)
    with pytest.raises(ValueError):
        b.bind_sequence(doc,1.1)
    with pytest.raises(ValueError):
        b.bind_sequence(dict(doc,fixtures=['match06.csv']),.3)
    b.bind_sequence(doc,.38)
    assert b.sequence_weight==.38 and not b.sequence.training
    assert not any(p.requires_grad for p in b.sequence.parameters())


def test_policy_bootstrap_observation_never_appends_the_same_shot_twice():
    from types import SimpleNamespace
    from supermimic.badminton.g1_sequence import blank
    from supermimic.badminton.g1_tactics import Game
    def encode(*args,**kwargs):
        return kwargs['history']
    game=object.__new__(Game)
    game.book=SimpleNamespace(encode=encode,sequence=True,motion=torch.zeros(2,1,56,4),
                              home=torch.zeros(2,1,2))
    game.n=2
    game.side=torch.tensor([0,1])
    game.slot=game.other=game.last=torch.tensor([0,0])
    game.age=torch.tensor([.32,.53])
    game.previous=torch.tensor([0,1])
    game.pose_noise=0.
    game.state=torch.zeros(2,6)
    game.public=False
    game.prior=1.
    game.history=blank(2,'cpu')
    a=game.observe()
    b=game.observe()
    torch.testing.assert_close(a,b)
    assert (game.history==-1).all()
    assert torch.equal(a[:,-1,0].long(),game.previous)
