"""Relative limb targets in the training camera should not move the root."""
import numpy as np
import pytest


def test_shape_error_ignores_translation_and_missing_endpoints():
    import mujoco
    from supermimic.badminton.g1_ddp import Model,VisualCost
    from supermimic.badminton.mimic_motor import build
    m,d,w=build('right')
    rng=np.random.default_rng(52)
    model=Model(m,w,1)
    x=np.tile(np.r_[d.qpos,d.qvel],(4,1))
    camera=np.array([[1120.,24.,0.,3200.],[0.,-6.,-920.,1800.],[0.,0.,0.,10.]])
    marks=rng.uniform(120.,240.,(4,12,3))
    marks[:,:,2]=.92
    marks[1,:,2]=0.
    marks[1,6,2]=.99
    shape=VisualCost(model,camera,marks,1.5,relative=True)
    moved=marks.copy()
    moved[:,:,:2]+=rng.uniform(-58.,58.,(4,1,2))
    H=np.zeros((4,99,99));grad=np.zeros((4,99))
    score=shape(0,x,H,grad)
    assert score[1]==0. and score[3]>0.
    np.testing.assert_allclose(VisualCost(model,camera,moved,1.5,relative=True)(0,x),score)
    np.testing.assert_allclose(grad[:,:3],0.,atol=1.e-8)
    assert np.linalg.norm(grad[:,6:18])>0. and np.linalg.norm(grad[:,21:35])>0.
    assert not grad[1].any()
    assert np.linalg.eigvalsh(H)[0,0]>-1.e-7
    np.testing.assert_allclose(shape(2,np.tile(x[None,2:],(3,1,1)))[2],score[2:])
    direction=rng.normal(size=(4,35))
    vals=[]
    for e in (1.e-6,-1.e-6):
        y=x.copy()
        for i in range(4):
            mujoco.mj_integratePos(m,y[i,:36],direction[i],e)
        vals.append(shape(0,y))
    np.testing.assert_allclose((vals[0]-vals[1])/4.e-6,(grad[:,:35]*direction).sum(1),
                               atol=1.e-5,rtol=1.e-5)

def test_ankle_vector_weights_follow_wide_steps_only_while_both_feet_visible():
    from supermimic.badminton.g1_ddp import stride_marks
    raw=np.ones((12,12,3))
    raw[:,11,0]=np.arange(12)*5.+1.
    raw[4,10,2]=0.
    raw[8,11,2]=.1
    raw[9,10,2]=.8
    original=raw.copy()
    out=stride_marks(raw)
    np.testing.assert_array_equal(raw,original)
    assert not out[:,:10,2].any()
    assert not out[[4,8],10:,2].any()
    np.testing.assert_array_equal(out[:,:,:2],raw[:,:,:2])
    assert 0.<=out[0,-1,2]<out[6,-1,2]<out[10,-1,2]<=1.
    assert out[9,10,2]<=.8
    assert not stride_marks(np.zeros_like(raw)).any()
    with pytest.raises(ValueError):
        stride_marks(raw[:,2:])
