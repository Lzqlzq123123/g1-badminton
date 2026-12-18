"""A training group compares actions on one initial MuJoCo state."""
import pytest
import torch


def test_loss_matches_cpu_runner_including_aerial_and_hit():
    from supermimic.badminton.motor_horizon import loss,aerial
    from supermimic.badminton.motor_branches import objective
    import numpy as np
    rng=np.random.default_rng(2335)
    n=19
    def rand(k):
        return rng.standard_normal((n,k))
    q,v,feet,spot,axis=map(rand,(36,35,3,3,3))
    q[:,3:7]/=np.linalg.norm(q[:,3:7],axis=1)[:,None]
    ref,vel,stance,target,face,impact,phase=map(rand,(36,35,3,3,3,1,8))
    ref[:,3:7]/=np.linalg.norm(ref[:,3:7],axis=1)[:,None]
    ref[:,:3]=q[:,:3]
    impact=impact[:,0].clip(0.,1.)
    vals,bad=objective(*map(torch.tensor,(q,v,feet,spot,axis,ref,vel,stance,
                                          target,face,impact,phase)),sport=1.25)
    for i in range(n):
        args=[a[i:i+1] for a in (q,v,feet,spot,axis)]
        normal,fall=loss(*args,ref[i],vel[i],stance[i],target[i],face[i],impact[i])
        goal=stance[i,2].clip(.59,.84)
        width=max(0,goal-feet[i,2]) if goal>.59 else 0.
        extra=aerial(*args[:3],phase[i])+.63*width+1.96*impact[i]*np.linalg.norm(spot[i]-target[i])
        assert np.allclose(vals[i],normal+1.25*extra)
        assert bool(bad[i])==bool(fall[0])


def test_no_cross_clip_data_after_close_or_fall():
    from supermimic.badminton.motor_branches import score
    # Each group has two options, with an equal amount of valid future.
    v=torch.tensor([[.1,.5,.2,.8],[.4,.1,999.,999.],[.3,.3,999.,999.]])
    bad=torch.zeros_like(v,dtype=torch.bool)
    bad[1,0]=True
    ticks=torch.tensor([3,3,1,1])
    a=score(v,bad,ticks,2)
    assert a.shape==(2,2) and a[0,0]>a[0,1]+1.
    torch.testing.assert_close(a[1],torch.tensor([.2,.8]))
    # Once the branch fell, the post-fall trajectory cannot contribute.
    v[2,0]=100000
    bad[2,2]=True
    torch.testing.assert_close(score(v,bad,ticks,2),a)
    with pytest.raises(ValueError):
        score(v,bad,ticks,3)


def test_centered_regret_and_neutral_flat_decision():
    from supermimic.badminton.motor_branches import target
    cost=torch.tensor([[2.,1.,.8,1.2],[.16,.16,.16,.16],[0.,.001,.004,.003]])
    logits,weight=target(cost)
    assert torch.isfinite(logits).all()
    assert torch.equal(logits.argmax(1),torch.tensor([2,0,0]))
    assert torch.allclose(logits[1],torch.zeros(4))
    assert weight[1]==0. and weight[2]<weight[0]
    assert torch.max(torch.abs(logits))<=5.


def test_near_optimal_option_after_reranking():
    from supermimic.badminton.motor_branches import select
    cost=torch.tensor([[.35,.33,.29],[.21,.1,.45],[.2,.195,.21]])
    choice=torch.tensor([1,2,2])
    prev=torch.tensor([-1,0,0])
    # Fully on-policy, fully teacher, and staying with a close previous option.
    assert torch.equal(select(cost,choice,prev,0.,0.),choice)
    assert torch.equal(select(cost,choice,prev,1.,0.),torch.tensor([2,1,1]))
    assert torch.equal(select(cost,choice,prev,1.,.01),torch.tensor([2,1,0]))
