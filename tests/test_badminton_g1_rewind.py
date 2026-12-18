"""Offline repair must always produce a continuous solution under physics."""
import numpy as np
import pytest


def training_case(n=70):
    from supermimic.badminton.mimic_motor import build
    from supermimic.badminton.g1_ddp import Objective,Model,TailCost
    from supermimic.badminton.g1_running import PaceCost
    m,d,mot=build('left')
    model=Model(m,mot,threads=1)
    q=np.tile(d.qpos,(n+1,1))
    v=np.zeros((n+1,35))
    p=dict(t=np.arange(n+1)*.01,q=q,v=v,hits=np.zeros((n+1,8)),tau=v.copy())
    obj=Objective(model,p)
    goal=q.copy()
    goal[:,1]+=.17
    pace=PaceCost(obj.X,goal,v,1.5,1.7)
    obj.visual_cost=TailCost(obj,1.4,.27,pace)
    return obj,pace,np.zeros((n,29,70))


def test_rewind_decays_run_objective_locally_and_retries_from_clean_boundary():
    from supermimic.badminton.g1_ddp import RunGuard
    obj,pace,_=training_case(400)
    old=pace.weight.copy()
    repair=RunGuard(obj,0)
    assert repair.obj is not obj
    assert repair.obj.visual_cost.previous is not pace
    anchor=repair.rewind(210,range(0,201,20),.23,.05)
    assert 60<=anchor<=130 and anchor%20==0
    local=repair.obj.visual_cost.previous.weight
    np.testing.assert_array_equal(local[:anchor],old[:anchor])
    assert local[188,1]<.60*old[188,1]
    np.testing.assert_array_equal(local[-10:],old[-10:])
    a=repair.rewind(203,range(0,201,10),.37,.23)
    assert a<anchor and local[188,1]<.25*old[188,1]
    np.testing.assert_array_equal(pace.weight,old)
    assert repair.events[-1]['attempt']==2
    assert repair.rewind(376,range(0,361,20),.26,.15)>=240
    assert repair.events[-1]['attempt']==1


def test_rewind_has_a_bound_and_preserves_a_frozen_prefix():
    from supermimic.badminton.g1_ddp import RunGuard
    obj,_,_=training_case(400)
    repair=RunGuard(obj,165)
    anchors=[repair.rewind(175,[165,170],.16,.45) for _ in range(9)]
    assert anchors[0]==165 and anchors[-1] is None
    np.testing.assert_array_equal(repair.obj.visual_cost.previous.weight[:165],
                                  obj.visual_cost.previous.weight[:165])
    obj.visual_cost=None
    with pytest.raises(ValueError,match='pace'):
        RunGuard(obj,165)


def test_after_retry_commands_reconstruct_the_same_native_state(monkeypatch):
    import mujoco
    from supermimic.badminton import g1_ddp as ddp
    obj,pace,gain=training_case(38)
    obj.recoil[16,0]=.028
    saved=pace.weight.copy()
    perturb=[False]
    window=ddp.window
    def inject(o,j,x,w,**kw):
        result,hist=window(o,j,x,w,**kw)
        if j>=15 and not perturb[0]:
            result['X'][2:,1]+=.5
            result['U'][0]=12.
            perturb[0]=True
        return result,hist
    monkeypatch.setattr(ddp,'window',inject)
    opts=dict(commit=5,loops=2,log=30,carry=True,initial_gain=gain,horizon=12,use_bridge=True)
    early,_=ddp.run(obj,stop=.1,**opts)
    data,hist=ddp.run(obj,prior=early,until=.1,guard=True,**opts)
    assert len(data['ctrl'])==38 and perturb[0]
    assert len(hist[-1]['repairs'])>=1
    assert hist[-1]['repairs'][0]['resume_s']==pytest.approx(.1)
    assert np.all(np.diff([row['t'] for row in hist])>0.)
    for key in ('q','warm','ctrl','K','recoil'):
        np.testing.assert_array_equal(data[key][:len(early[key])],early[key])
    np.testing.assert_array_equal(pace.weight,saved)
    m=obj.model.m
    d=mujoco.MjData(m)
    d.qpos[:]=obj.X[0,:36]
    for j,ctrl in enumerate(data['ctrl']):
        d.qvel[:]+=obj.recoil[j]
        d.ctrl[obj.model.mot.a]=ctrl
        mujoco.mj_step(m,d,nstep=int(obj.steps[j]))
        np.testing.assert_allclose(d.qpos,data['q'][j+1],atol=2.e-9)
        np.testing.assert_allclose(d.qvel,data['v'][j+1],atol=2.e-9)


def test_guard_requires_a_feedback_prior():
    from supermimic.badminton.g1_ddp import run
    obj,_,_=training_case()
    with pytest.raises(ValueError,match='feedback'):
        run(obj,guard=True)


def test_rewind_scales_displacement_terms_only_on_affected_windows():
    from supermimic.badminton.g1_ddp import RunGuard
    from supermimic.badminton.g1_running import WindowVelocity
    obj,pace,_=training_case(400)
    f=np.arange(101)*.04
    ref=np.column_stack((3.2*f,np.zeros_like(f)))
    layer=WindowVelocity(obj.t,f,ref,np.ones(len(f),bool),2.5,pace)
    obj.visual_cost.previous=layer
    initial=layer.weights.copy()
    repair=RunGuard(obj,0)
    anchor=repair.rewind(210,range(0,201,20),.23,.05)
    actual=repair.obj.visual_cost.previous
    early=layer.ends[:,-1]<=anchor
    np.testing.assert_array_equal(actual.weights[early],initial[early])
    assert actual.weights[44]<.60*initial[44]
    np.testing.assert_array_equal(actual.weights[-10:],initial[-10:])
    np.testing.assert_array_equal(layer.weights,initial)

def test_rewind_gently_relaxes_relative_limb_targets_but_keeps_camera_positions():
    from supermimic.badminton.g1_ddp import RunGuard,VisualCost
    obj,pace,_=training_case(400)
    marks=np.ones((401,12,3))
    marks[202,10,2]=0.
    camera=np.eye(3,4)
    absolute=VisualCost(obj.model,camera,marks,.1)
    shape=VisualCost(obj.model,camera,marks,2.,relative=True,previous=absolute)
    pace.previous=shape
    repair=RunGuard(obj,0)
    anchor=repair.rewind(210,range(0,201,20),.23,.05)
    new=repair.obj.visual_cost.previous.previous
    assert new is not shape
    np.testing.assert_array_equal(new.marks[:anchor],marks[:anchor])
    np.testing.assert_array_equal(new.marks[-50:],marks[-50:])
    np.testing.assert_array_equal(new.marks[:,:,:2],marks[:,:,:2])
    np.testing.assert_array_equal(new.previous.marks,marks)
    np.testing.assert_array_equal(shape.marks,marks)
    assert new.marks[202,10,2]==0.
    assert new.marks[202,9,2]**2==pytest.approx(.43)
