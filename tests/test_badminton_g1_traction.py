import numpy as np
import pytest


def make_model():
    from supermimic.badminton.mimic_motor import build
    from supermimic.badminton.g1_ddp import Model
    m,_,w=build('right')
    return Model(m,w,threads=1)


def test_load_belongs_to_reference_and_aerial_ticks_have_no_target():
    from supermimic.badminton.g1_traction import supports
    from supermimic.badminton.g1_skills import equilibrium
    import mujoco
    model=make_model()
    m=model.m
    q,u=equilibrium(m,model.mot,'right',[3.2,0.])
    poses=np.stack([q,q,q])
    poses[1:,2]+=.40
    table=supports(model,dict(q=poses,v=np.zeros((3,35)),ctrl=np.stack([u,u])))
    assert table.shape==(3,2,5) and np.isfinite(table).all()
    assert (table[0,:,0]>.04).all()
    assert not table[1:,:,0].any()
    # The local pressure centre reprojects back to the ground.
    d=mujoco.MjData(m)
    d.qpos[:]=q
    mujoco.mj_forward(m,d)
    for j,caps in enumerate(model.mot.foot_capsules):
        body=m.geom_bodyid[caps[0]]
        xyz=d.xpos[body]+d.xmat[body].reshape(3,3)@table[0,j,1:4]
        assert abs(xyz[2])<.006 and xyz[2]==pytest.approx(table[0,j,4],abs=.0001)


def test_local_no_slip_cost_has_consistent_quaternion_gradients_and_psd_curvature():
    from supermimic.badminton.g1_traction import Traction
    import mujoco
    model=make_model()
    m=model.m
    rng=np.random.default_rng(73)
    x=rng.normal(size=(5,71))*.42
    x[:,3:7]/=np.linalg.norm(x[:,3:7],axis=1,keepdims=True)
    x[:,36:]*=5.
    table=np.zeros((10,2,5))
    table[2:7,:,0]=.7
    table[2:7,:,1:4]=[.052,-.012,-.04]
    table[5]=0.
    cost=Traction(model,table,2.,.8)
    H=np.zeros((5,99,99));grad=np.zeros((5,99))
    y=cost(2,x,H,grad)
    assert (y>=0.).all() and y[3]==0. and not grad[3].any()
    assert not H[3].any() and not H[:,70:,:].any()
    np.testing.assert_allclose(H,H.swapaxes(1,2),atol=1.e-8)
    assert np.linalg.eigvalsh(H).min()>-1.e-7
    for _ in range(6):
        tangent=rng.normal(size=(5,70))
        def vary(h):
            r=x.copy()
            for j,row in enumerate(r):
                mujoco.mj_integratePos(m,row[:36],tangent[j,:35],h)
                row[36:]+=h*tangent[j,35:]
            return r
        h=1.e-6
        plus,minus=cost(2,np.stack([vary(h),vary(-h)]))
        numerical=(plus-minus)/(2*h)
        np.testing.assert_allclose(2.*np.sum(grad[:,:70]*tangent,axis=1),numerical,atol=1.e-6,rtol=2.e-6)
    with pytest.raises(ValueError):
        cost(6,x)


def test_tangent_motion_reduces_reward_without_counting_air_as_support():
    from supermimic.badminton.g1_traction import Traction
    model=make_model()
    table=np.zeros((4,2,5))
    table[1:3,0,:4]=[1.,.04,0.,-.035]
    cost=Traction(model,table,1.,0.)
    x=np.zeros((4,71))
    x[:,3]=1.
    x[:,36]=[2.,.2,.7,5.]
    a,b,c,d=cost(0,x)
    assert a==d==0. and 0.<b<c


def test_loading_before_next_tick_is_seen_without_pulling_the_airborne_foot_to_the_floor():
    from supermimic.badminton.g1_traction import plant_supports,supports
    from supermimic.badminton.g1_skills import equilibrium
    import mujoco
    model=make_model()
    m=model.m
    q,u=equilibrium(m,model.mot,'right',[3.2,0.])
    rows=7
    poses=np.tile(q,(rows,1))
    poses[:,2]+=[.19,.10,.052,.032,.019,.006,.0]
    v=np.zeros((rows,35))
    v[:,2]=-1.1
    v[-1,2]=0.
    plan=dict(q=poses,v=v,ctrl=np.tile(u,(rows-1,1)),steps=np.full(rows-1,20),
              warm=np.zeros_like(v),recoil=np.zeros((rows-1,35)))
    before={k:a.copy() for k,a in plan.items()}
    base=supports(model,plan)
    weighted=plant_supports(model,plan,.031)
    assert not base[5,:,0].any()
    assert not weighted[:2,:,0].any()
    assert (weighted[5,:,0]>0.).all() and (weighted[4,:,0]>0.).all()
    assert (weighted[4,:,0]<weighted[5,:,0]).all()
    assert (weighted[4,:,4]>.008).all()
    d=mujoco.MjData(m)
    d.qpos[:]=poses[4]
    mujoco.mj_forward(m,d)
    for j,caps in enumerate(model.mot.foot_capsules):
        b=m.geom_bodyid[caps[0]]
        x=d.xpos[b]+d.xmat[b].reshape(3,3)@weighted[4,j,1:4]
        assert x[2]==pytest.approx(weighted[4,j,4],abs=1.e-8)
    for k in before:
        np.testing.assert_array_equal(plan[k],before[k])
    for bad in [-.01,.1,float('nan')]:
        with pytest.raises(ValueError):
            plant_supports(model,plan,bad)


def test_unloaded_swing_targets_match_actual_capsule_bottom_and_do_not_reward_hopping():
    import mujoco
    from supermimic.badminton.g1_traction import SoleLift
    model=make_model()
    m=model.m
    d=mujoco.MjData(m)
    x=np.zeros((4,71))
    x[:,3]=1.
    x[:,7:36]=np.linspace(.14,-.21,29)
    d.qpos[:]=x[0,:36]
    mujoco.mj_fwdPosition(m,d)
    x[:,2]=.006-model.mot.sole_clearance(d)[0]
    x[2:,2]+=.23
    wanted=np.zeros((5,2))
    wanted[2,0]=wanted[3,0]=.085
    cost=SoleLift(model,wanted,1.25)
    loss=cost(1,np.array([x,x]))
    assert loss.shape==(2,4)
    assert np.all(loss[:,[0,2,3]]==0.)
    assert loss[0,1]==pytest.approx((1.25*(.085-.006)/.014)**2)
    np.testing.assert_array_equal(loss[0],loss[1])
    with pytest.raises(ValueError):
        cost(2,x)
    with pytest.raises(ValueError):
        SoleLift(model,np.ones((4,2)),1.)
    with pytest.raises(ValueError):
        SoleLift(model,wanted,-2.)


def test_swing_clearance_gradient_uses_free_joint_tangent_and_loaded_side_is_unchanged():
    import mujoco
    from supermimic.badminton.g1_traction import SoleLift
    model=make_model()
    m=model.m
    d=mujoco.MjData(m)
    x=np.zeros((1,71))
    x[0,3:7]=[.97,.06,-.14,.012]
    x[0,3:7]/=np.linalg.norm(x[0,3:7])
    x[0,7:36]=np.linspace(.42,-.25,29)
    d.qpos[:]=x[0,:36]
    mujoco.mj_fwdPosition(m,d)
    x[0,2]=.011-model.mot.sole_clearance(d)[1]
    cost=SoleLift(model,np.array([[0.,.09]]),.92)
    H=np.zeros((1,99,99))
    g=np.zeros((1,99))
    assert cost(0,x,H,g)[0]>0.
    assert not np.any(g[0,6:12]) and not np.any(g[0,18:])
    assert g[0,2]<0. and np.linalg.eigvalsh(H[0]).min()>-1.e-7
    for j,axis in enumerate(np.eye(35)):
        a,b=x.copy(),x.copy()
        mujoco.mj_integratePos(m,a[0,:36],axis,1.e-6)
        mujoco.mj_integratePos(m,b[0,:36],axis,-1.e-6)
        assert g[0,j]==pytest.approx((cost(0,a)-cost(0,b))[0]/4.e-6,abs=2.e-5)

def test_landing_damping_only_penalizes_excess_closing_speed_with_support():
    from supermimic.badminton.g1_traction import Traction
    model=make_model()
    table=np.zeros((6,2,5))
    table[1:,0,:4]=[1.,.04,0.,-.035]
    x=np.zeros((6,71))
    x[:,3]=1.
    x[:,38]=[-4.,.1,-.25,-1.,-3.,2.]
    assert np.array_equal(Traction(model,table,0.,0.)(0,x),np.zeros(len(x)))
    cost=Traction(model,table,0.,0.,landing=1.95)
    H=np.zeros((6,99,99));g=np.zeros((6,99))
    result=cost(0,x,H,g)
    assert result[0]==result[1]==result[2]==result[5]==0.
    assert 0.<result[3]<result[4]
    assert g[3,37]<0. and g[4,37]<0.
    assert H[4,37,37]>0.
    with pytest.raises(ValueError):
        Traction(model,table,0.,0.,landing=-.2)


def test_landing_damping_curvature_and_derivatives_for_rotating_body():
    from supermimic.badminton.g1_traction import Traction
    import mujoco
    model=make_model()
    rng=np.random.default_rng(558)
    x=rng.normal(size=(5,71))*.39
    x[:,3:7]/=np.linalg.norm(x[:,3:7],axis=1,keepdims=True)
    x[:,38]-=3.2
    table=np.zeros((5,2,5))
    table[:,:,:4]=[1.31,.084,-.016,-.022]
    cost=Traction(model,table,0.,0.,landing=1.27)
    H=np.zeros((5,99,99));g=np.zeros((5,99))
    assert (cost(0,x,H,g)>0.).all()
    assert np.linalg.eigvalsh(H).min()>-1.e-7
    for _ in range(4):
        dx=rng.normal(size=(5,70))
        perturbed=[]
        for h in (1.e-6,-1.e-6):
            a=x.copy()
            for row,v in zip(a,dx,strict=True):
                mujoco.mj_integratePos(model.m,row[:36],v[:35],h)
                row[36:]+=h*v[35:]
            perturbed.append(a)
        p,m=cost(0,np.stack(perturbed))
        np.testing.assert_allclose((p-m)/2.e-6,2.*np.sum(g[:,:70]*dx,axis=1),rtol=3.e-6,atol=1.e-5)
