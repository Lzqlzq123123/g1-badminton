import mujoco
import numpy as np
import torch


def test_recursive_dynamics_matches_both_native_hands_and_has_finite_gradients():
    from supermimic.badminton.video_dynamics import Inertia
    from supermimic.badminton.video_grip import Grip, angular_rates, cartesian
    rng=np.random.default_rng(721)
    x=rng.normal(size=(4,35))*.3
    x[:,2]=.77
    x[:,5]+=[3.14,0.,1.57,1.2]
    v=rng.normal(size=x.shape)*2.3
    a=rng.normal(size=x.shape)*7.5
    rigs=[Grip(False),Grip(True)]
    r=Inertia(rigs[0].m,rigs[0].mot,'cpu')
    for g in rigs:
        q=r.t(x).requires_grad_(True)
        xyz,rot=r.fk(q)
        F,M,tau=r.inverse(xyz,rot,q,r.t(v),r.t(a),g.left)
        pred=torch.cat([F,(rot[:,0].transpose(1,2)@M[:,:,None]).squeeze(2),tau],1)
        target=[]
        mass_target=[]
        for ix,iv,ia in zip(x,v,a):
            m,d=g.m,g.d
            T=angular_rates(ix)
            d.qpos[:]=cartesian(ix)
            d.qvel[:]=iv
            d.qvel[3:6]=T@iv[3:6]
            mujoco.mj_fwdPosition(m,d)
            mujoco.mj_fwdVelocity(m,d)
            d.qacc[:]=ia
            d.qacc[3:6]=T@ia[3:6]+((angular_rates(ix+iv*1e-6)-angular_rates(ix-iv*1e-6))/2e-6)@iv[3:6]
            out=np.empty(m.nv)
            mujoco.mj_rne(m,d,1,out)
            target.append(out)
            ma=np.empty(m.nv)
            mujoco.mj_mulM(m,d,ma,d.qacc)
            mass_target.append((ma+d.qfrc_bias+m.dof_damping*d.qvel)[6:])
        np.testing.assert_allclose(pred.detach().numpy(),target,rtol=1e-4,atol=2e-4)
        torque=r.required(xyz,rot,q,r.t(v),r.t(a),g.left)[2]
        np.testing.assert_allclose(torque.detach().numpy(),mass_target,rtol=1e-4,atol=2e-4)
        pred.square().sum().backward()
        assert torch.isfinite(q.grad).all() and q.grad.abs().sum()>0.
