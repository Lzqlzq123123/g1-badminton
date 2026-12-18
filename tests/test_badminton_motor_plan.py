import numpy as np
import pytest

from supermimic.badminton.motor_plan import check_plan,fit_poses,drive_seed,split_side


def test_plan_excludes_rollouts_and_measured_controller():
    n=5
    q=np.zeros((n,36))
    q[:,3]=1.
    plan=dict(q=q,v=np.zeros((n,35)),t=np.arange(n)*.02,
              load=np.zeros((n,2,4,3)),tau=np.zeros((n,35)))
    check_plan(plan,n)
    for malformed in [dict(plan,K=np.ones(5)),dict(plan,ctrl=np.zeros((n-1,29))),
                      dict(plan,t=plan['t']*2),dict(plan,q=plan['q'][:-1]),dict(plan,q=q*np.nan)]:
        with pytest.raises(ValueError):
            check_plan(malformed,n)


def test_verified_hands_and_reserved_evaluation():
    meta=dict(index=30,near='lee_chong_wei',far='lin_dan',split='train')
    assert split_side(meta,'validation','left')=='far'
    for k in (30,80,98):
        with pytest.raises(ValueError):
            split_side(dict(meta,index=k),'train','right')
    with pytest.raises(ValueError):
        split_side(dict(meta,near='lin_dan'),'validation','right')


def test_feed_forward_seed_matches_objective_without_ddp():
    from supermimic.badminton.mimic_motor import build
    from supermimic.badminton.motor_assay import render_pose
    from supermimic.badminton import g1_ddp
    m,d,w=scene=build('left')
    x=render_pose(np.tile(d.qpos,(21,1)))
    x[:,12]+=.04*np.sin(np.arange(len(x))*.4)
    plan,_=fit_poses(x,scene,threads=1,iterations=3,release=.45,stride=0.)
    check_plan(plan,len(x))
    obj=g1_ddp.Objective(g1_ddp.Model(m,w,1),dict(plan,hits=np.zeros((len(x),8))))
    goal=drive_seed(plan,m,w)
    np.testing.assert_allclose(goal,obj.U,atol=1e-10)
    assert goal.shape==(len(x)-1,29)
