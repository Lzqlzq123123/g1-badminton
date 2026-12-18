"""The trajectory solver may change motor setpoints only."""
import numpy as np
import pytest
import mujoco


@pytest.fixture(scope='module')
def plant():
    from supermimic.badminton.mimic_motor import build
    from supermimic.badminton.g1_ddp import Model
    m,d,mot=build('left')
    return Model(m,mot,threads=3),d.qpos.copy()


def test_unloaded_multistep_response_is_close_to_native_finite_difference(plant):
    model,q=plant
    q=q.copy();q[2]+=.35
    rng=np.random.default_rng(10)
    v=rng.normal(size=35)*.22
    u=q[7:]+rng.normal(size=29)*.016
    n=10
    Q=np.tile(q,(4,1));V=np.tile(v,(4,1));U=np.tile(u,(4,1))
    steps=np.array([1.,2.,5.,float(n)])
    F,x=model.linearize(Q,V,U,steps)
    assert F.shape==(4,70,99)
    for j,h in enumerate(steps.astype(int)):
        d=mujoco.MjData(model.m)
        du=rng.normal(size=29)
        dv=rng.normal(size=35)
        dq=rng.normal(size=35)
        def end(k):
            mujoco.mj_resetData(model.m,d)
            d.qpos[:]=q
            mujoco.mj_integratePos(model.m,d.qpos,dq,k)
            d.qvel[:]=v+k*dv
            d.ctrl[model.mot.a]=u+k*du
            mujoco.mj_step(model.m,d,nstep=int(h))
            return np.r_[d.qpos,d.qvel]
        np.testing.assert_allclose(x[j],end(0.),atol=1.e-10)
        dx=model.diff(end(-1.e-6),end(1.e-6)) / 2.e-6
        estimate=F[j]@np.r_[dq,dv,du]
        assert np.linalg.norm(dx-estimate)<.055*np.linalg.norm(dx)


def test_backward_recursion_drives_a_forced_particle_towards_the_reference():
    from supermimic.badminton.g1_ddp import riccati
    n=50
    F=np.tile([[1.,.1,0.],[0.,1.,.1]],(n,1,1))
    g=np.tile([0.,.03],(n,1))
    L=np.tile(np.diag([42.,1.,.1]),(n+1,1,1))
    L[-1,:2,:2]*=100.
    grad=np.zeros((n+1,3))
    gain,shift=riccati(F,g,L,grad)
    x=np.array([.2,.2])
    ctrl=[]
    states=[x]
    for i in range(n):
        u=gain[i]@x+shift[i]
        ctrl.append(u)
        x=F[i]@np.r_[x,u]+g[i]
        states.append(x)
    assert np.linalg.norm(x)<.02
    # First-order stationarity of every input of the unconstrained problem.
    adj=L[-1,:2,:2]@states[-1]
    for i in reversed(range(n)):
        assert abs(F[i,:,2]@adj+.1*ctrl[i][0])<1.e-9
        adj=F[i,:,:2].T@adj+L[i,:2,:2]@states[i]


def test_malformed_window_rejected(plant):
    model,q=plant
    with pytest.raises(ValueError):
        model.linearize(q[None],np.zeros((1,35)),np.zeros((1,29)),np.zeros(1))

def test_open_loop_sequence_chains_actual_motor_states(plant):
    model,q=plant
    m=model.m
    d=mujoco.MjData(m)
    d.qpos[:]=q
    n=30
    x=np.tile(np.r_[d.qpos,d.qvel],(n+1,1))
    u=np.tile(q[7:],(n,1))
    t=np.full(n,4)
    X,U,warm=model.shoot(x[0],np.zeros(35),x,u,t,np.zeros((n,29,70)),np.zeros_like(u),[1.,0.])
    for i in range(n):
        d.ctrl[model.mot.a]=u[i]
        mujoco.mj_step(m,d,nstep=4)
        np.testing.assert_allclose(X[0,i+1],np.r_[d.qpos,d.qvel],atol=2.e-10)
        np.testing.assert_allclose(warm[0,i+1],d.qacc_warmstart,atol=2.e-9)
    np.testing.assert_array_equal(X[0],X[1])
    np.testing.assert_allclose(U[0],u)

def test_contact_tangent_does_not_perturb_actual_last_state(plant):
    model,q=plant
    d=mujoco.MjData(model.m)
    d.qpos[:]=q
    d.ctrl[model.mot.a]=q[7:]
    mujoco.mj_step(model.m,d,nstep=125)
    mujoco.mj_forward(model.m,d)
    q=d.qpos.copy()
    q[2]-=model.mot.sole_clearance(d).min()
    Q=np.tile(q,(12,1))
    Q[:,2]+=np.linspace(-.00023,.00023,len(Q))
    V=np.zeros((len(Q),35))
    U=Q[:,7:].copy()
    t=np.full(len(Q),20)
    F,y=model.linearize(Q,V,U,t)
    for i in range(len(Q)):
        mujoco.mj_resetData(model.m,d)
        d.qpos[:]=Q[i]
        d.ctrl[model.mot.a]=U[i]
        mujoco.mj_step(model.m,d,nstep=int(t[i]))
        np.testing.assert_allclose(y[i],np.r_[d.qpos,d.qvel],atol=2.e-10)
    assert np.isfinite(F).all()

def test_independent_command_perturbations_cannot_change_initial_state(plant):
    model,q=plant
    x=np.tile(np.r_[q,np.zeros(35)],(3,1))
    u=np.tile(q[7:],(2,1))
    bundle=np.tile(u,(4,1,1))
    bundle[1,0,17]+=.014
    bundle[2,1,5]-=.004
    t=np.array([10,12])
    X,U,w=model.shoot(x[0],np.zeros(35),x,bundle,t,np.zeros((2,29,70)),np.zeros_like(u),[0.]*4)
    np.testing.assert_array_equal(U,bundle)
    np.testing.assert_array_equal(X[0],X[3])
    np.testing.assert_array_equal(X[2,:2],X[0,:2])
    assert np.linalg.norm(X[2,2]-X[0,2])>.001
    assert np.linalg.norm(X[1,1]-X[0,1])>.001

def test_reusing_verified_prefix_keeps_last_state_and_warmstart(plant):
    from supermimic.badminton.g1_ddp import prefix_index
    model,q=plant
    grid=np.arange(21)*.01
    dv=np.zeros((20,35))
    dv[15,0]=1.
    prior=dict(t=grid[:19],recoil=dv[:18].copy(),q=np.tile(q,(19,1)),
               v=np.zeros((19,35)),warm=np.full((19,35),2.))
    assert prefix_index(grid,dv,prior,.145)==14
    prior['recoil'][4,0]=2.
    with pytest.raises(ValueError):
        prefix_index(grid,dv,prior,.145)
    prior['recoil'][4,0]=0.
    prior['t']=prior['t']+.0005
    with pytest.raises(ValueError):
        prefix_index(grid,dv,prior,.17)

def test_reference_correction_preserves_predicted_commands_after_feedback_clip(plant):
    from supermimic.badminton.g1_ddp import compensate
    model,q=plant
    n=12
    rng=np.random.default_rng(66)
    X=np.tile(np.r_[q,np.zeros(35)],(n,1))
    trial=X.copy()
    trial[:,7:]+=rng.normal(size=(n,64))*.01
    U=np.tile(q[7:],(n,1))
    K=rng.normal(size=(n,29,70))*8.
    out=compensate(model,X,U,trial,K,.25)
    predicted=out+np.clip(np.einsum('buv,bv->bu',K,model.diff(X,trial)),-model.span*.25,model.span*.25)
    np.testing.assert_allclose(predicted,U,atol=1.e-11)

def test_policy_transfer_keeps_unchanged_standing_controls(plant):
    from supermimic.badminton.g1_ddp import controller_prior,window
    model,q=plant
    # Integrate a real short reference under identical plant settings first.
    count=16
    x=np.tile(np.r_[q,np.zeros(35)],(count+1,1))
    u=np.tile(q[7:],(count,1))
    k=np.zeros((count,29,70))
    steps=np.full(count,2)
    states,_,_=model.shoot(x[0],np.zeros(35),x,u,steps,k,np.zeros_like(u),[0.])
    prior=dict(t=np.arange(count+1)*.001,q=states[0,:,:36],v=states[0,:,36:],
               ctrl=u,K=k,hits=np.zeros((count+1,8)),recoil=np.zeros((count,35)))
    obj=controller_prior(model,prior,[],0)
    result,_=window(obj,0,x[0],np.zeros(35),horizon=15,loops=1,initial_gain=prior['K'])
    np.testing.assert_allclose(result['U'],u[:15],atol=1.e-10)
    np.testing.assert_allclose(result['X'],states[0,:16],atol=1.e-10)


def test_transfer_retargets_only_existing_strikes_and_rejects_timing_change(plant):
    from supermimic.badminton.g1_ddp import controller_prior
    model,q=plant
    d=mujoco.MjData(model.m)
    d.qpos[:]=q
    mujoco.mj_fwdPosition(model.m,d)
    n=d.site_xmat[model.site].reshape(3,3)[:,2]
    p=d.site_xpos[model.site]+.017*n
    x=dict(t=np.arange(20)*.01,q=np.tile(q,(20,1)),v=np.zeros((20,35)),
           ctrl=np.tile(q[7:],(19,1)),K=np.zeros((19,29,70)),
           hits=np.zeros((20,8)),recoil=np.zeros((19,35)))
    x['hits'][10,0]=1.
    hit=dict(side=0,time=.1001,point=p,incoming=-3.*n,outgoing=12.*n,normal=n)
    obj=controller_prior(model,x,[hit],0)
    assert np.linalg.norm(obj.recoil[10])>1.e-6
    assert abs(obj.hits[10,7])>1.
    np.testing.assert_allclose(obj.hits[10,1:4],p)
    np.testing.assert_array_equal(x['hits'][:,1:],0.)
    # A retargeted centre hit must not have the leverage of a fictional
    # contact outside the original racket. Retain the displaced goal itself.
    shifted=p+.24*d.site_xmat[model.site].reshape(3,3)[:,0]
    new=controller_prior(model,x,[dict(hit,point=shifted)],0)
    np.testing.assert_allclose(new.hits[10,1:4],shifted)
    np.testing.assert_allclose(new.recoil,obj.recoil,atol=1.e-10)
    np.testing.assert_allclose(new.hits[10,7],obj.hits[10,7])
    with pytest.raises(ValueError):
        controller_prior(model,x,[dict(hit,time=.083)],0)

def test_joint_cost_handles_limits_without_changing_state(plant):
    from supermimic.badminton.g1_ddp import BodyCost
    model,q=plant
    x=np.tile(np.r_[q,np.zeros(35)],(3,1))
    x[:,2]=2.
    x[0,7:36]=model.m.jnt_range[1:].mean(1)
    x[1,7:]=x[0,7:]
    x[1,35]=model.m.jnt_range[-1,1]+.03
    x[2]=x[1]
    x[2,35]+=.00001
    x[2,-1]=35.
    check=x.copy()
    loss=BodyCost(model,1.,0.,0.,0.)
    value=loss(x)
    assert value.shape==(3,) and value[2]>value[1]>value[0]==0.
    np.testing.assert_array_equal(check,x)
    H=np.zeros((3,99,99));g=np.zeros((3,99))
    np.testing.assert_allclose(loss(x,H,g),value)
    assert H[1,34,34]>0. and g[1,34]>0. and H[2,69,69]>0.
    assert not H[:,70:].any() and not g[:,70:].any()
    eps=1e-6
    d=np.zeros_like(x)
    d[:,35]=eps
    np.testing.assert_allclose((loss(x+d)-loss(x-d))/(4*eps),g[:,34],rtol=1.e-6)


def test_body_cost_ground_and_tangential_velocity(plant):
    from supermimic.badminton.g1_ddp import BodyCost
    model,q=plant
    m=model.m
    d=mujoco.MjData(m)
    d.qpos[:]=q
    mujoco.mj_fwdPosition(m,d)
    x=np.tile(np.r_[q,np.zeros(35)],(3,1))
    x[:,2]-=model.mot.sole_clearance(d).min()+.012
    x[1:,36]=1.
    x[2,2]+=.20
    obj=BodyCost(model,0.,1.,0.,1.)
    H=np.zeros((3,99,99));g=np.zeros((3,99))
    y=obj(x,H,g)
    assert y[1]>y[0]>y[2]==0.
    assert g[0,2]<0. and g[1,35]>0. and g[0,35]==0.
    np.testing.assert_allclose(y,obj(x[None])[0])
    for h in H:
        np.testing.assert_allclose(h,h.T,atol=1.e-9)
        assert np.linalg.eigvalsh(h).min()>-1.e-5
    with pytest.raises(ValueError):
        obj(x,np.ones((1,1)),g)

def test_dynamic_pose_likelihood_has_local_gradient_and_masks_unseen_frames(plant):
    from supermimic.badminton.g1_ddp import VisualCost
    model,q=plant
    x=np.tile(np.r_[q,np.zeros(35)],(4,1))
    rng=np.random.default_rng(91)
    points=rng.uniform(90.,260.,(4,12,3))
    points[:,:,2]=.85;points[2,:,2]=0.
    # Camera in the broadcast frame, with lateral, longitudinal, vertical axes.
    camera=np.array([[92.,24.,0.,3200.],[0.,-6.,-81.,1800.],[0.,.08,-.012,10.]])
    obj=VisualCost(model,camera,points,1.8)
    H=np.zeros((4,99,99));g=np.zeros((4,99))
    score=obj(0,x,H,g)
    np.testing.assert_allclose(obj(1,np.tile(x[None,1:],(2,1,1)))[0],score[1:])
    assert score[2]==0. and not g[2].any()
    p=rng.normal(size=(4,35))
    def cost(h):
        xp=x.copy()
        for j in range(4):
            mujoco.mj_integratePos(model.m,xp[j,:36],p[j],h)
        return obj(0,xp)
    np.testing.assert_allclose((cost(1.e-6)-cost(-1.e-6))/4.e-6,(p*g[:,:35]).sum(1),rtol=1.e-5)
    assert not H[:,35:].any()
    with pytest.raises(ValueError):
        obj(1,x)

def test_rim_margin_pushes_before_any_actual_ground_contact(plant):
    from supermimic.badminton.g1_ddp import BodyCost
    model,q=plant
    m=model.m
    d=mujoco.MjData(m)
    d.qpos[:]=q
    mujoco.mj_fwdPosition(m,d)
    rim=m.geom('near/strings').id
    rot=d.geom_xmat[rim].reshape(3,3)
    z=d.geom_xpos[rim,2]-np.linalg.norm(rot[2]*m.geom_size[rim])
    state=np.r_[q,np.zeros(m.nv)][None,:]
    state[0,2]+=.012-z
    obj=BodyCost(model,0.,0.,0.,0.,rim=.03)
    H,g=np.zeros((1,99,99)),np.zeros((1,99))
    assert obj(state,H,g)[0]>0. and g[0,2]<0.
    assert H[0,2,2]>0.
    step=1.e-6
    d=np.zeros_like(state)
    d[0,2]=step
    np.testing.assert_allclose((obj(state+d)-obj(state-d))/(4*step),g[:,2],rtol=1.e-5)
    state[:,2]+=.025
    assert obj(state)[0]==0.

def test_refine_fixed_controller_preserves_recoil_and_owns_copy(plant):
    from supermimic.badminton.g1_ddp import refine_prior
    model,q=plant
    t=np.arange(6)*.01
    prior=dict(q=np.tile(q,(6,1)),v=np.zeros((6,35)),hits=np.zeros((6,8)),
               t=t,ctrl=np.ones((5,29)),recoil=np.zeros((5,35)))
    prior['recoil'][2,1]=.123
    obj=refine_prior(model,prior)
    assert obj.recoil[2,1]==.123 and obj.U[4,3]==1.
    obj.recoil[2,1]=0.
    obj.U[4,3]=0.
    assert prior['recoil'][2,1]==.123 and prior['ctrl'][4,3]==1.
    with pytest.raises(ValueError):
        refine_prior(model,dict(prior,recoil=np.zeros((6,35))))


def test_stiff_redundant_directions_keep_the_minimum_norm_control_solution():
    from supermimic.badminton.g1_ddp import riccati
    # Forming R + B.T P B in double precision loses unit regularization.
    a=1.e9
    F=np.array([[[1.,a,a]]])
    H=np.tile(np.eye(3),(2,1,1))
    v=np.zeros((2,3))
    gain,bias=riccati(F,np.array([[.3]]),H,v)
    exact=-a/(1.+2.*a*a)
    np.testing.assert_allclose(gain,exact,rtol=2.e-5,atol=1.e-15)
    np.testing.assert_allclose(bias,.3*exact,rtol=2.e-5,atol=1.e-15)
    H[0,1,1]=-1.
    with pytest.raises(ArithmeticError):
        riccati(np.zeros_like(F),np.zeros((1,1)),H,v)


def test_square_root_recursion_matches_native_with_cross_terms_and_bias():
    from supermimic.badminton.g1_ddp import riccati,root_riccati
    rng=np.random.default_rng(411)
    n,x,z=13,5,8
    f=rng.normal(size=(n,x,z))*.27
    b=rng.normal(size=(n,x))
    h=rng.normal(size=(n+1,z,z))
    h=h@h.swapaxes(1,2)+np.eye(z)*.38
    g=rng.normal(size=(n+1,z))
    for a,v in zip(riccati(f,b,h,g),root_riccati(f,b,h,g),strict=True):
        np.testing.assert_allclose(a,v,rtol=1.e-9,atol=1.e-11)


def test_carried_solution_uses_uncommitted_suffix_and_keeps_task_immutable():
    from supermimic.badminton.g1_ddp import shift_window
    x=np.zeros((9,71))
    u=np.zeros((8,29))
    old=dict(X=np.tile(np.arange(8)[:,None],(1,71)),U=np.tile(np.arange(7)[:,None],(1,29)))
    y,w=shift_window(x,u,old,3)
    np.testing.assert_array_equal(y[:,0],[3,4,5,6,7,0,0,0,0])
    np.testing.assert_array_equal(w[:,5],[3,4,5,6,0,0,0,0])
    y[:]=2.
    assert not x.any() and not u.any() and old['X'][4,1]==4
    with pytest.raises(ValueError):
        shift_window(x,u,old,9)


def test_velocity_and_commands_with_carried_guess_still_reproduce_free_dynamics(plant):
    from supermimic.badminton.g1_ddp import Objective,run
    model,q=plant
    n=21
    p=dict(t=np.arange(n)*.01,q=np.tile(q,(n,1)),v=np.zeros((n,35)),hits=np.zeros((n,8)),
           tau=np.zeros((n,35)))
    obj=Objective(model,p)
    inp=obj.X.copy()
    roll,_=run(obj,commit=5,loops=2,horizon=11,carry=True)
    np.testing.assert_array_equal(inp,obj.X)
    assert len(roll['q'])==n
    d=mujoco.MjData(model.m)
    d.qpos[:]=q
    for j,u in enumerate(roll['ctrl']):
        d.ctrl[model.mot.a]=u
        mujoco.mj_step(model.m,d,nstep=20)
        np.testing.assert_allclose(d.qvel,roll['v'][j+1],atol=2e-9)

@pytest.mark.parametrize('different_u',[False,True])
def test_batched_foot_placements_match_independent_feedback_rollouts(plant,different_u):
    model,q=plant
    rng=np.random.default_rng(9620)
    n,b=9,4
    x=np.r_[q,np.zeros(35)]
    warm=np.zeros(35)
    X=np.tile(x,(b,n+1,1))
    X[:,1:,:2]+=rng.normal(size=(b,n,2))*.04
    U=np.tile(q[7:],(b,n,1))
    if different_u:
        U+=rng.normal(size=(b,n,29))*.002
    steps=np.full(n,20.)
    gain=rng.normal(size=(n,29,70))*.005
    gain[:,:,:2]*=51.
    feed=rng.normal(size=(n,29))*.002
    alpha=rng.normal(size=b)
    out=model.shoot(x,warm,X,U if different_u else U[0],steps,gain,feed,alpha,.6)
    assert np.linalg.norm(out[0][0,-1]-out[0][1,-1])>.001
    for i in range(b):
        check=model.shoot(x,warm,X[i],U[i],steps,gain,feed,[alpha[i]],.6)
        for a,c in zip(out,check,strict=True):
            np.testing.assert_allclose(a[i],c[0],rtol=0.,atol=1.e-12)
    with pytest.raises(ValueError):
        model.shoot(x,warm,X[:-1],U,steps,gain,feed,alpha,.6)


def test_shared_swing_prefix_is_exact_with_contacts_warmstart_and_feedback(plant):
    from supermimic.badminton.g1_aim import swing_batch
    from supermimic.badminton.g1_skills import equilibrium
    model,_=plant
    q,u=equilibrium(model.m,model.mot,'left',[-3.65,-.48])
    n=13
    batch=27
    rng=np.random.default_rng(2031)
    state=np.r_[q,rng.normal(0.,.03,35)]
    warm=rng.normal(0.,2.,35)
    path=np.tile(state,(n+1,1))
    ctrl=np.broadcast_to(u,(batch,n,29)).copy()
    ctrl[:6,2:,:]+=rng.normal(0,.004,(6,n-2,29))
    ctrl[6:19,-4:,15:22]+=rng.normal(0,.01,(13,4,7))
    ctrl[19:,-1,15:22]+=rng.normal(0,.03,(8,7))
    ticks=np.arange(n)%3+17
    gain=rng.normal(0,.016,(n,29,70))
    expected=model.shoot(state,warm,path,ctrl,ticks,gain,np.zeros_like(ctrl[0]),np.zeros(batch),.34)
    actual=swing_batch(model,state,warm,path,ctrl,ticks,gain,.34)
    for a,b in zip(actual,expected,strict=True):
        np.testing.assert_array_equal(a,b)
    # A single changed prefix must not borrow another candidate's state.
    ctrl[-1,0,14]+=.00005
    actual=swing_batch(model,state,warm,path,ctrl,ticks,gain,.34)
    assert np.max(abs(actual[0][-1]-expected[0][-1]))>1.e-8


def test_cross_takeoff_preview_includes_braking_before_committing_the_push():
    from supermimic.badminton.g1_ddp import landing_horizons
    t=np.arange(301,dtype=float)*.01
    load=np.zeros((len(t),2,4,3))
    load[...,2]=42.
    load[105:159]=0.
    load[237:243]=0.  # a short unloading during the next stride
    h=landing_horizons(t,load,57,.31)
    assert h[10]==57 and h[50]+50==190
    assert h[104]+104==190 and h[130]+130==190
    assert h[157]==57 and h[180]==57
    assert h[-1]==1
    # A carried linearization tail always fits in the next window.
    assert np.all(np.diff(np.arange(len(h))+h)>=0)


def test_landing_preview_respects_seconds_with_irregular_knots_and_final_air():
    from supermimic.badminton.g1_ddp import landing_horizons
    t=np.arange(120)*.02
    t[39:]+=.001
    f=np.full((120,2,4,3),41.)
    f[30:60]=0.
    f[-12:]=0.
    h=landing_horizons(t,f,24,.23)
    assert h[6]+6==72 and h[62]==24
    assert h[97]+97==len(t)-1
    with pytest.raises(ValueError):
        landing_horizons(t,f[:40],24,.21)
    with pytest.raises(ValueError):
        landing_horizons(t,f,24,-1.)

def test_shared_prefix_keeps_reserved_recoil_during_follow_through(plant):
    from supermimic.badminton.g1_aim import swing_batch
    from supermimic.badminton.g1_skills import equilibrium
    model,_=plant
    q,u=equilibrium(model.m,model.mot,'left',[-3.65,-.48])
    n,contact,batch=20,16,17
    rng=np.random.default_rng(124)
    state=np.r_[q,rng.normal(0.,.03,35)]
    warm=rng.normal(0.,2.,35)
    path=np.tile(state,(n+1,1))
    ctrl=np.broadcast_to(u,(batch,n,29)).copy()
    ctrl[1:7,2:contact,:]+=rng.normal(0,.004,(6,contact-2,29))
    ctrl[7:,contact-4:contact,15:22]+=rng.normal(0,.01,(batch-7,4,7))
    ticks=np.arange(n)%3+17
    gain=rng.normal(0,.016,(n,29,70))
    recoils=np.zeros((n,35))
    recoils[contact]=rng.normal(0.,.4,35)
    ref=model.shoot(state,warm,path,ctrl,ticks,gain,np.zeros_like(ctrl[0]),np.zeros(batch),.34,recoils)
    out=swing_batch(model,state,warm,path,ctrl,ticks,gain,.34,recoil=recoils,contact=contact)
    for a,b in zip(out,ref,strict=True):
        np.testing.assert_array_equal(a,b)
    no_recoil=swing_batch(model,state,warm,path,ctrl,ticks,gain,.34)[0]
    np.testing.assert_array_equal(out[0][:,:contact+1],no_recoil[:,:contact+1])
    assert np.linalg.norm(out[0][:,contact+1:]-no_recoil[:,contact+1:])>.1

def test_bridge_blends_to_a_feasible_motor_reference_without_replacing_the_plant(plant):
    from supermimic.badminton.g1_ddp import bridge,Model
    model,q=plant
    n=19
    x=np.tile(np.r_[q,np.zeros(35)],(n+1,1))
    u=np.zeros((n,29))
    k=np.zeros((n,29,70))
    past=dict(X=x.copy(),U=u.copy(),K=k.copy())
    past['X'][:,0]=np.arange(n+1)*.01
    past['K'][:]=np.arange(n)[:,None,None]
    past['U'][:]=np.arange(n)[:,None]
    xp,up,kp=bridge(x,u,k,(past,5))
    np.testing.assert_array_equal(xp[:15],past['X'][5:])
    np.testing.assert_array_equal(up[:14],past['U'][5:])
    np.testing.assert_array_equal(kp[:14],past['K'][5:])
    np.testing.assert_array_equal(kp[14:],0.)
    np.testing.assert_array_equal(xp[15:],x[15:])
    for a,b in ((xp,x),(up,u),(kp,k)):
        assert not np.shares_memory(a,b)
    # The objective can have an irregular last interval. Crop an inherited
    # long preview rather than reading future reference states past the end.
    part=bridge(x[:4],u[:3],k[:3],(past,5))
    np.testing.assert_array_equal(part[0],past['X'][5:9])
    with pytest.raises(ValueError):
        bridge(x,u,k,(past,0))


def test_bridge_nominal_tail_robust_to_fallen_initial_candidate(plant,monkeypatch):
    from supermimic.badminton.g1_ddp import Objective,window
    model,q=plant
    n=12
    p=dict(t=np.arange(n)*.01,q=np.tile(q,(n,1)),v=np.zeros((n,35)),hits=np.zeros((n,8)),
           tau=np.zeros((n,35)))
    obj=Objective(model,p)
    original=obj.X.copy()
    native=model.shoot
    seen=[]
    def simulate(*a,**kw):
        x,u,w=native(*a,**kw)
        if not seen:
            x[:,-1,0]+=2.
        seen.append(a[2].copy())
        return x,u,w
    monkeypatch.setattr(model,'shoot',simulate)
    gains=np.zeros((n-1,29,70))
    state=original[0].copy()
    state[0]+=.015
    best,history=window(obj,0,state,np.zeros(35),loops=1,initial_gain=gains,
                        use_bridge=True)
    np.testing.assert_array_equal(seen[1],original)
    np.testing.assert_array_equal(obj.X,original)
    np.testing.assert_array_equal(best['X'][0],state)
    assert best['cost']<history[0][0]


def test_anchor_penalty_matches_directional_derivative_and_fades_before_tail(plant):
    from supermimic.badminton.g1_ddp import Objective,TailCost
    model,q=plant
    n=53
    p=dict(t=np.arange(n)*.01,q=np.tile(q,(n,1)),v=np.zeros((n,35)),hits=np.zeros((n,8)),
           tau=np.zeros((n,35)))
    obj=Objective(model,p)
    anchor=TailCost(obj,weight=3.,seconds=.2)
    n=35
    x=obj.X[:n].copy()
    x[:,0]+=.02
    x[:,7]+=.04
    x[:,38]-=.11
    h=np.zeros((n,99,99))
    g=np.zeros((n,99))
    val=anchor(0,x,h,g)
    np.testing.assert_allclose(val[:14],0.)
    assert val[-1]>val[-8]>0.
    assert not g[:14].any()
    dx=np.zeros_like(x)
    dx[:,[0,7,38]]=[.021,-.037,-.19]
    eps=1.e-6
    plus,minus=anchor(0,np.stack([x+eps*dx,x-eps*dx]))
    expected=g[:,[0,6,37]]@np.array([.021,-.037,-.19])
    np.testing.assert_allclose((plus-minus)/(4*eps),expected,rtol=1.e-6,atol=1.e-7)
    assert np.all(h.diagonal(axis1=1,axis2=2)>=0.)
    with pytest.raises(ValueError):
        TailCost(obj,weight=-1.,seconds=.2)


@pytest.mark.parametrize("minimum,n_max",[(1.,2),(.75,6),(.50,6),(.35,6),(.13,9),(.03,9),(-1.,9)])
def test_balance_short_search_preserves_best_quadratic_step(minimum,n_max):
    from supermimic.badminton.g1_ddp import balance_search
    calls=[]
    def evaluate(a):
        calls.extend(a.tolist())
        return (a-minimum)**2, (a[:,None], (a+1.)[:,None], (a+2.)[:,None])
    proposal=balance_search(evaluate,minimum**2)
    if minimum<0:
        assert proposal is None
    else:
        a,c,(x,u,w)=proposal
        assert a==minimum and c==pytest.approx(0.)
        np.testing.assert_allclose([x[0],u[0],w[0]],[a,a+1.,a+2.])
    assert 0<len(calls)<=n_max and len(calls)==len(set(calls))


def test_balance_search_handles_an_unstable_full_step():
    from supermimic.badminton.g1_ddp import balance_search
    def evaluate(a):
        costs=np.where(a>.50,np.inf,(a-.03)**2)
        return costs, (a[:,None],a[:,None],a[:,None])
    assert balance_search(evaluate,.0009)[0]==.03


def test_joining_an_approach_to_an_existing_landing_changes_only_the_solver_reference():
    from supermimic.badminton.g1_ddp import landing_reference
    n=125
    q=np.zeros((n+1,36))
    q[:,3]=1.
    tail=dict(t=np.arange(n+1)*.01,q=q,v=np.zeros((n+1,35)),K=np.zeros((n,29,70)),
              ctrl=np.zeros((n,29)),steps=np.full(n,20),hits=np.zeros((n+1,8)),
              recoil=np.zeros((n,35)))
    tail['hits'][81,0]=1.
    early={k:v[:70].copy() for k,v in tail.items()}
    early['q'][:,3]=-1.
    early['q'][:,0]=2.
    early['K'][:]=1.
    early['ctrl'][:]=2.
    out=landing_reference(tail,early,.32,.54)
    assert out['q'][0,0]==2. and out['q'][43,0]==pytest.approx(1.)
    np.testing.assert_allclose(np.linalg.norm(out['q'][:,3:7],axis=1),1.)
    np.testing.assert_array_equal(out['q'][54:],q[54:])
    np.testing.assert_array_equal(out['q'][:33],early['q'][:33])
    np.testing.assert_array_equal(out['ctrl'][:32],early['ctrl'][:32])
    np.testing.assert_array_equal(out['K'][54:],tail['K'][54:])
    np.testing.assert_array_equal(tail['ctrl'],0.)
    np.testing.assert_array_equal(out['recoil'],tail['recoil'])
    for a,b in [(.21,.75),(.34,.26),(-.09,.58)]:
        with pytest.raises(ValueError):
            landing_reference(tail,early,a,b)
    early['hits'][45,0]=1.
    with pytest.raises(ValueError):
        landing_reference(tail,early,.32,.52)
    early['hits'][45,0]=0.
    early['t'][11]+=.001
    with pytest.raises(ValueError):
        landing_reference(tail,early,.32,.52)


def test_limb_clearance_excludes_foot_pads_and_anticipates_ground(plant):
    from supermimic.badminton.g1_ddp import BodyCost
    model,q=plant
    m=model.m
    d=mujoco.MjData(m)
    d.qpos[:]=q
    mujoco.mj_fwdPosition(m,d)
    obj=BodyCost(model,0.,0.,0.,0.,limb=.032)
    assert np.all(obj.margins[model.mot.foot_capsules]==0.)
    assert obj.margins[m.geom('near/left_hand_collision').id]==.032
    assert obj.margins[m.geom('near/shaft').id]==.032
    active=np.flatnonzero(obj.margins)
    assert np.all(np.isin(m.geom_type[active],[mujoco.mjtGeom.mjGEOM_SPHERE,
                                                mujoco.mjtGeom.mjGEOM_CAPSULE]))
    axis=d.geom_xmat[active,8]
    rise=abs(axis)*m.geom_size[active,1]+m.geom_size[active,0]
    low=np.min(d.geom_xpos[active,2]-rise)-d.geom_xpos[obj.floor,2]
    x=np.r_[q,np.zeros(35)][None,:]
    x[0,2]+=.01-low
    H,g=np.zeros((1,99,99)),np.zeros((1,99))
    assert obj(x,H,g)[0]>0. and g[0,2]<0. and H[0,2,2]>0.
    eps=1.e-6
    for j in (2,3,4,6,8,13,29):
        tangent=np.eye(35)[j]
        plus=x.copy()
        minus=x.copy()
        mujoco.mj_integratePos(m,plus[0,:36],tangent,eps)
        mujoco.mj_integratePos(m,minus[0,:36],tangent,-eps)
        np.testing.assert_allclose((obj(plus)-obj(minus))/(4*eps),g[:,j],rtol=1.e-5,atol=1.e-5)
    x[0,2]+=.025
    assert obj(x)[0]==0.
    with pytest.raises(ValueError):
        BodyCost(model,0.,0.,0.,0.,limb=-.01)


def test_limb_clearance_allows_a_flat_foot_and_guards_the_braces(plant):
    from supermimic.badminton.g1_ddp import BodyCost
    model,q=plant
    m=model.m
    d=mujoco.MjData(m)
    d.qpos[:]=q
    mujoco.mj_fwdPosition(m,d)
    obj=BodyCost(model,0.,0.,0.,0.,limb=.057)
    pads=model.mot.foot_capsules.ravel()
    lower=d.geom_xpos[pads,2]-m.geom_size[pads,0]-abs(d.geom_xmat[pads,8])*m.geom_size[pads,1]
    x=np.r_[q,np.zeros(35)][None,:]
    x[0,2]+=d.geom_xpos[obj.floor,2]-lower.min()-.001
    assert obj(x)[0]==0.
    assert obj.margins[m.geom('near/right_hand_collision').id]==.057
    for foot in ('left','right'):
        k=m.geom(f'near/{foot}_linkage_brace_collision').id
        assert 0.<obj.margins[k]<.03
    x[0,2]-=.05
    assert obj(x)[0]>0.


def test_feasibility_continuation_changes_only_the_solver_seed(plant):
    from supermimic.badminton.g1_defect import contract
    model,q=plant
    state=np.r_[q,np.zeros(35)]
    state[2]+=.25
    warm=np.zeros(35)
    steps=np.array([5,8,10,7,9])
    K=np.zeros((5,29,70))
    U=np.tile(q[7:],(5,1))
    X=np.tile(state,(6,1))
    X[:,0]+=.15
    X[2:,1]+=.025
    recoil=np.zeros((5,35))
    recoil[2,0]=.2
    shift=np.full(U.shape,.01)
    _,pred=model.linearize(X[:-1,:36],X[:-1,36:]+recoil,U,steps)
    gap=model.diff(X[1:],pred)
    saved=X.copy()
    a,b=contract(model,state,warm,X,U,steps,K,shift,recoil,gap,.6,.4)
    assert a[0,0]==pytest.approx(state[0]+.09)
    assert np.allclose(b,U+.004)
    _,y=model.linearize(a[:-1,:36],a[:-1,36:]+recoil,b,steps)
    assert np.allclose(model.diff(a[1:],y),.6*gap,atol=1.e-7)
    x,u=contract(model,state,warm,X,U,steps,K,shift,recoil,gap,.6,1.)
    real,command,_=model.shoot(state,warm,X,U,steps,K,shift,[1.],.6,recoil)
    assert np.allclose(x,real[0],atol=1.e-11)
    assert np.allclose(u,command[0])
    assert np.array_equal(saved,X)


def test_window_with_defects_publishes_only_continuous_physics(plant):
    from supermimic.badminton.g1_ddp import Objective,window
    model,q=plant
    x=np.tile(np.r_[q,np.zeros(35)],(10,1))
    x[:,2]+=.34
    x[3:,0]-=.2
    plan=dict(t=np.arange(10)*.005,q=x[:,:36],v=x[:,36:],hits=np.zeros((10,8)),tau=np.zeros((10,35)))
    obj=Objective(model,plan)
    state=x[0].copy()
    state[0]+=.08
    warm=np.zeros(35)
    best,_=window(obj,0,state,warm,horizon=9,loops=2,close_gaps=2)
    pred,_,w=model.shoot(state,warm,x,best['U'],obj.steps,np.zeros((9,29,70)),
                         np.zeros((9,29)),[0.],.6,obj.recoil)
    np.testing.assert_allclose(pred[0],best['X'],atol=1.e-10)
    np.testing.assert_allclose(w[0],best['warm'],atol=1.e-9)

def test_contact_segments_preserve_the_rollout_and_improve_touchdown_linearization(plant):
    from supermimic.badminton.g1_ddp import Model
    base,q=plant
    model=Model(base.m,base.mot,threads=2,contact_segments=True)
    d=mujoco.MjData(model.m)
    d.qpos[:]=q
    mujoco.mj_forward(model.m,d)
    fs=np.asarray(model.mot.foot_capsules).ravel()
    foot=(d.geom_xpos[fs,2]-model.m.geom_size[fs,0]
          -abs(d.geom_xmat[fs,8])*model.m.geom_size[fs,1]).min()
    n=4
    Q=np.tile(q,(n,1))
    Q[:,2]+=np.array([.0026,.0064,.0093,.28])-foot
    V=np.zeros((n,35))
    V[:,2]=-1.4
    U=Q[:,7:].copy()
    steps=np.full(n,20)
    coarse,x=base.linearize(Q,V,U,steps)
    adaptive,y=model.linearize(Q,V,U,steps)
    full,z=base.linearize(Q,V,U,steps,pieces=20)
    np.testing.assert_allclose(x,y,atol=1.e-10,rtol=1.e-10)
    np.testing.assert_allclose(x,z,atol=1.e-10,rtol=1.e-10)
    np.testing.assert_allclose(coarse[-1],adaptive[-1],atol=1.e-10)
    assert np.linalg.norm(adaptive[:-1]-full[:-1])<.65*np.linalg.norm(coarse[:-1]-full[:-1])
    dense,_=model.linearize(Q,V,U,steps,pieces=20)
    np.testing.assert_allclose(full,dense,atol=1.e-7)


def test_centered_recoil_does_not_use_the_unreachable_lever_arm(plant):
    from supermimic.badminton.g1_ddp import centered_targets, Objective
    from supermimic.badminton.g1_fit import stroke_speed
    from supermimic.badminton.g1_rally import MASS, reaction, required_speed
    model,q=plant
    d=mujoco.MjData(model.m)
    d.qpos[:]=q
    mujoco.mj_fwdPosition(model.m,d)
    n=np.array([1.,0.,0.])
    mid=d.site_xpos[model.site].copy()
    incoming=np.array([-5.,0.,-1.])
    outgoing=np.array([52.,0.,-1.])
    e=dict(time=.01,side=0,point=mid+[.017,.56,.45],normal=n,
           incoming=incoming,outgoing=outgoing)
    _,kick,response=reaction(model.m,d,model.site,n,mid)
    wanted=required_speed(incoming,outgoing,n,response)
    assert abs(stroke_speed(model.m,d,model.site,e)-wanted)>1.
    assert stroke_speed(model.m,d,model.site,e,centered=True)==pytest.approx(wanted)
    hit=np.zeros((3,8))
    hit[1]=np.r_[-1.,e['point'],n,51.]
    prior=dict(q=np.tile(q,(3,1)),t=np.arange(3)*.01,hits=hit.copy(),
               tau=np.zeros((3,35)),v=np.zeros((3,35)))
    plan=centered_targets(model,prior,[e],0)
    np.testing.assert_array_equal(prior['hits'],hit)
    np.testing.assert_array_equal(plan['hits'][:,:7],hit[:,:7])
    assert plan['hits'][1,7]==pytest.approx(wanted)
    np.testing.assert_allclose(plan['nominal_contact'][1],mid)
    obj=Objective(model,plan,recoil=True)
    np.testing.assert_allclose(obj.recoil[1],-kick*MASS*((outgoing-incoming)@n))
    for wrong in [[],[dict(e,time=.018)],[dict(e,side=1)]]:
        with pytest.raises(ValueError):
            centered_targets(model,prior,wrong,0)
