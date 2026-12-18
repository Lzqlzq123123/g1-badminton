import numpy as np
from scipy.spatial.transform import Rotation
import torch
import pytest

from supermimic.badminton.motor_reflex import (context,encode_gains,decode_gains,
    tangent,plan_features,Reflex,select_entries,imitation_loss,limits)


def trace(n=16):
    r=np.random.default_rng(115)
    plan=dict(q=r.normal(size=(n,36)),v=r.normal(size=(n,35)),
              t=np.arange(n)*.02,tau=r.normal(size=(n,35)),load=r.normal(size=(n,2,4,3)))
    plan['q'][:,3:7]=Rotation.random(n,random_state=r).as_quat(scalar_first=True)
    return plan


def test_invariance_to_world_pose_and_quaternion_sign():
    a=trace()
    z=Rotation.from_euler('z',1.37)
    b={k:v.copy() for k,v in a.items()}
    b['q'][:,:3]=z.apply(a['q'][:,:3])+np.array([2.,-12.,0.])
    b['q'][:,3:7]=-(z*Rotation.from_quat(a['q'][:,3:7],scalar_first=True)).as_quat(scalar_first=True)
    b['v'][:,:3]=z.apply(a['v'][:,:3])
    b['load'][:]=z.apply(a['load'].reshape(-1,3)).reshape(a['load'].shape)
    a0,b0=[plan_features(p,np.ones(29))for p in (a,b)]
    np.testing.assert_allclose(a0,b0,atol=1.e-5)
    np.testing.assert_allclose(context(a0),context(b0),atol=1.e-5)
    np.testing.assert_allclose(context(a0)[:1],context(a0[:14])[:1])


def test_policy_matrix_and_error_give_same_delta_after_changing_coordinates():
    r=np.random.default_rng(18)
    plan=trace()
    rot=Rotation.from_quat(plan['q'][:,3:7],scalar_first=True).as_matrix()
    d=r.normal(size=(len(rot),70))*.045
    k=r.normal(size=(len(rot),29,70))
    span=r.uniform(.25,2.,size=29)
    ig,idx=encode_gains(k,d,rot,span)
    np.testing.assert_allclose(decode_gains(ig,rot,span),k,atol=1.e-6)
    np.testing.assert_allclose((ig@idx[...,None])[...,0]*span,(k@d[...,None])[...,0],atol=1.e-6)


def test_tangent_uses_joint_differences_and_local_angular_error():
    x=trace()
    other={k:v.copy() for k,v in x.items()}
    other['q'][:,3:7]*=-1
    other['q'][:,10]+=.025
    other['v'][:,29]-=.13
    d=tangent(x['q'],x['v'],other['q'],other['v'])
    goal=np.zeros_like(d)
    goal[:,9]=.025
    goal[:,64]=-.13
    np.testing.assert_allclose(d,goal,atol=1.e-7)


def test_gain_regression_is_robust_to_outliers_but_updates_both_heads():
    net=Reflex(7,width=48,depth=2)
    x=torch.rand(9,7)
    bias,gain=net(x)
    assert bias.shape==(9,29) and gain.shape==(9,29,70)
    target=torch.randn_like(bias)*.07
    K=torch.randn_like(gain)*.03
    K[3,1,0]=1.e5
    error=torch.randn_like(gain[:,0])
    loss,log=imitation_loss(bias,gain,target,K,error)
    loss.backward()
    assert 0<float(loss.detach())<100
    assert torch.isfinite(log).all()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())


def test_refuse_foreign_records(tmp_path):
    import json
    path=tmp_path/'point_030_far.npz'
    path.touch()
    path.with_suffix('.json').write_text(json.dumps(dict(clip=30,hand='left',split='validation')))
    manifest=tmp_path/'teacher_set.json'
    manifest.write_text(json.dumps(dict(entries=[dict(path=str(path))])))
    with pytest.raises(ValueError):
        select_entries(manifest,'left')

def test_native_drives_motors_only_and_corrects_a_measured_disturbance():
    from supermimic.badminton.motor_reflex_eval import rollout
    from supermimic.badminton.mimic_motor import build
    scene=build('right')
    m,d,w=scene
    p=trace(10)
    p['q'][:]=d.qpos.copy()
    p['v'][:]=0.
    u=p['q'][:-1,7:].copy()
    k=np.zeros((9,29,70))
    k[:,0,35]=.15
    original=p['q'].copy()
    a=rollout(scene,p,u,k,initial_velocity=(.20,0.))
    b=rollout(scene,p,u,0*k,initial_velocity=(.20,0.))
    np.testing.assert_allclose(a['ctrl'][0,0]-b['ctrl'][0,0],.03,atol=1e-8)
    np.testing.assert_allclose(b['ctrl'][0],u[0])
    np.testing.assert_allclose(p['q'],original)
    assert np.linalg.norm(a['q'][1]-p['q'][1])>.001
    assert abs(a['q'][1,0]-p['q'][1,0])>.001
    assert not np.array_equal(a['q'],b['q'])
