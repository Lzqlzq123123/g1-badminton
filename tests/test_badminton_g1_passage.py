"""Keep the two shins separated as a swing foot passes the support leg."""
import numpy as np
import pytest


def test_anatomical_crossing_cost_invariant_to_global_pose():
    import mujoco
    from supermimic.badminton.g1_ddp import Model
    from supermimic.badminton.mimic_motor import build
    from supermimic.badminton.g1_passage import Passage
    m,d,w=build('left')
    model=Model(m,w,1)
    cost=Passage(model,1.)
    with pytest.raises(ValueError):
        Passage(model,-4.)
    q=np.r_[d.qpos,d.qvel]
    # Close both hip roll angles, bringing the feet across the midline.
    a=q.copy()
    a[8]-=.29
    a[14]+=.29
    b=a.copy()
    b[:3]+=2.7
    mujoco.mj_integratePos(m,b[:36],np.r_[0.,0.,0.,.31,.27,-.6,np.zeros(29)],1.)
    value=cost(np.stack((q,a,b)))
    assert value[0]<value[1] and value[1]>0.
    np.testing.assert_allclose(value[1],value[2],atol=1.e-9)
    H=np.zeros((1,99,99))
    grad=np.zeros((1,99))
    cost(a[None],H,grad)
    assert np.all(grad[0,:6]==0.) and np.all(grad[0,35:]==0.)
    assert np.linalg.eigvalsh(H[0])[0]>=-1.e-7
    for j in (6,7,8,9,11,12,13,14,15,16,17):
        x=np.stack([a.copy(),a.copy()])
        x[:,j+1]+=[1.e-6,-1.e-6]
        expect=cost(x)
        np.testing.assert_allclose((expect[0]-expect[1])/4.e-6,grad[0,j],rtol=2.e-6,atol=2.e-6)


def test_passage_activates_at_a_crossing_and_resets_after_a_straight_stride():
    from types import SimpleNamespace as Box
    from supermimic.badminton.g1_passage import enable
    costs=Box(passage_cost=None)
    p=Box(step=12,free=25,nom=np.zeros((26,36)),speed=np.zeros((26,35)))
    class Meter:
        def risk(self,x):
            assert x.shape==(13,71)
            return float(x[:,7].max())
    sensor=Meter()
    p.nom[20,7]=.29
    assert enable(costs,p,sensor,12) and costs.passage_cost is sensor
    p.nom[20,7]=.20
    assert not enable(costs,p,sensor,12) and costs.passage_cost is None
