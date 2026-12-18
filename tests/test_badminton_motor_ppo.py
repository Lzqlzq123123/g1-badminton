import numpy as np
import torch


def test_motion_window_has_measured_root_and_is_independent_of_q_sign():
    from supermimic.badminton.motor_ppo import observation
    n=6
    q=torch.zeros(n,36)
    q[:,3]=1.
    q[:,2]=.8
    v=torch.zeros(n,35)
    ref=q[:,None].repeat(1,4,1)
    refv=v[:,None].repeat(1,4,1)
    z=torch.zeros(n,29)
    x=observation(q,v,ref,refv,z,z)
    neg=q.clone()
    neg[:,3:7]*=-1.
    torch.testing.assert_close(x,observation(neg,v,ref,refv,z,z))
    neg[:,0]+=1.
    assert (abs(x-observation(neg,v,ref,refv,z,z))>.9).any()


def test_reference_at_reset_is_stable_and_train_split_is_checked(tmp_path):
    from supermimic.badminton.motor_ppo import provenance
    import json,pytest
    file=tmp_path/'r.json'
    file.write_text(json.dumps(dict(split='test',near='lin_dan',far='lee_chong_wei')))
    with pytest.raises(ValueError):
        provenance(file,'left',train=True)
    assert provenance(file,'right',train=False)=='far'


def test_fall_or_large_pose_error_cannot_earn_a_positive_finish():
    from supermimic.badminton.motor_ppo import quality
    q=torch.zeros(4,36)
    q[:,2]=.8
    q[:,3]=1.
    ref=q.clone()
    q[1,2]=.29
    q[2,0]=2.
    q[3,0]=.48
    v=torch.zeros(4,35)
    pos=torch.zeros(4,3)
    n=pos.clone()
    n[:,0]=1.
    z=torch.zeros(4,29)
    rew,failed,_=quality(q,v,ref,v,pos,n,pos,n,z,z,torch.ones(4))
    assert list(failed)==[False,True,True,False]
    assert rew[1]<0 and rew[2]<0 and rew[3]<rew[0]

def test_motion_pool_keeps_every_future_window_inside_its_clip():
    from types import SimpleNamespace
    from supermimic.badminton.motor_ppo import Motion
    from supermimic.representations import goal_window_indices
    def clip(n,value):
        a=object.__new__(Motion)
        a.device='cpu';a.hand='left';a.n=n
        a.steps=torch.tensor([1,3,7,15])
        a.valid=torch.arange(2,n-2)
        for name in ['q','v','spot','axis','activity']:
            setattr(a,name,torch.full((n,),value))
        a.ref=SimpleNamespace(motion_ends=torch.tensor([n]),joint_pos=a.q)
        return a
    a=clip(14,1)
    a.extend([clip(20,2),clip(18,3)])
    assert a.n==52
    t=torch.tensor([0,12,14,33,34,51])
    for ix in (a.look(t),goal_window_indices(a.ref,t)):
        assert torch.all(a.q[ix]==a.q[t,None])
    assert torch.all(a.valid>=2)
    assert a.begins.tolist()==[2,16,36]
    assert a.last[t].tolist()==[13,13,33,33,51,51]

def test_half_turn_of_the_court_preserves_residual_features():
    from supermimic.badminton.motor_ppo import observation
    torch.manual_seed(417)
    n=5
    q=torch.randn(n,36)
    q[:,3:7]=torch.nn.functional.normalize(q[:,3:7])
    v=torch.randn(n,35)
    x=q[:,None].repeat(1,4,1)
    x[:,:,:3]+=torch.randn(n,4,3)
    w=torch.randn(n,4,35)
    base,last=torch.randn(2,n,29)
    def rotate(q,v):
        y,u=q.clone(),v.clone()
        y[...,:2]*=-1.
        y[...,3:7]=torch.stack([-q[...,6],-q[...,5],q[...,4],q[...,3]],-1)
        u[...,:2]*=-1.
        return y,u
    fy,fv=rotate(q,v)
    fx,fw=rotate(x,w)
    a=observation(q,v,x,w,base,last)
    b=observation(fy,fv,fx,fw,base,last,-torch.ones(n))
    torch.testing.assert_close(a,b,atol=1.e-5,rtol=1.e-5)

def test_takeoff_curriculum_only_starts_on_ground_in_current_clip():
    from supermimic.badminton.motor_ppo import takeoff_window
    feet=np.zeros((130,2))
    feet[70:78,0]=.24
    w,pre=takeoff_window(feet,np.arange(128))
    assert not pre.size and not w.any()
    feet[64:87,:]=.26
    w,pre=takeoff_window(feet,np.arange(6,128))
    assert w[73]>.98 and w[9]==0. and w[92]>.1
    assert len(pre)>5 and 7<=pre.min()<=pre.max()<54
    assert np.all(feet[pre].min(1)<.01)
    w,pre=takeoff_window(feet[60:],np.arange(60))
    assert not pre.size


def test_reward_requires_both_soles_and_a_real_pelvis_rise():
    from supermimic.badminton.motor_ppo import agility_bonus
    q=torch.zeros(6,36);q[:,2]=1.;q[:,3]=1.
    ref=q.clone()
    v=torch.zeros(6,35)
    target=torch.tensor([[.22,.25,.62]]).expand(6,3)
    feet=target.clone()
    feet[1,0]=0. # one-foot support
    q[2,2]=.79 # artificial leg tuck
    feet[3,2]=.10 # no lateral separation
    q[4,1]=1.2
    v[5,2]=-2. # hard landing instead of a soft recovery
    value=agility_bonus(q,v,ref,torch.zeros_like(v),feet,target,torch.ones(6))
    assert torch.isfinite(value).all() and (value[0]>value[1:]).all()
    grounded=target*0.
    q[:,2]=.72
    still=agility_bonus(q,v,q,v,grounded,grounded,torch.zeros(6))
    fake=agility_bonus(q,v,q,v,feet,grounded,torch.zeros(6))
    assert (still>fake).all()


def test_sole_geometry_matches_native_foot_capsules():
    import mujoco
    from supermimic.badminton.mimic_motor import build
    from supermimic.badminton.motor_ppo import foot_state
    m,d,mot=build('right')
    d.qpos[8]+=.15
    mujoco.mj_forward(m,d)
    j=torch.tensor(mot.foot_capsules,dtype=torch.long)
    foot=foot_state(torch.tensor(d.geom_xpos[None]),torch.tensor(d.geom_xmat.reshape(1,-1,3,3)),
                    j,torch.tensor(m.geom_size[mot.foot_capsules]))
    np.testing.assert_allclose(foot[0,:2],mot.sole_clearance(d),atol=1.e-8)
    assert foot[0,2]>0.

def test_interrupt_keeps_the_current_update_and_does_not_hide_signal():
    import signal
    from supermimic.badminton.motor_ppo import SaveOnStop
    old=signal.getsignal(signal.SIGTERM)
    guard=SaveOnStop()
    with guard:
        assert not guard.requested
        signal.raise_signal(signal.SIGTERM)
        assert guard.requested
    assert signal.getsignal(signal.SIGTERM)==old
    assert guard.reason==signal.SIGTERM


def test_stride_preview_responds_to_running_and_landing_with_no_next_rally_leak():
    from supermimic.badminton.motor_ppo import stride_preview
    q=torch.zeros(2,36)
    q[:,2]=.82
    q[:,3]=1.
    v=torch.zeros(2,35)
    # Opposite half-courts represent the same change of direction.
    q[1,3]=0.
    q[1,6]=1.
    q[:,0]=torch.tensor([-2.,2.])
    v[:,0]=torch.tensor([1.,-1.])
    markers=torch.zeros(18,18)
    markers[:9,0]=torch.linspace(-2.,-.5,9)
    markers[:9,2]=.82
    markers[:9,3]=1.
    markers[:9,6:15]=markers[:9,:3].repeat(1,3)
    markers[:9,7]=.3
    markers[:9,8]=.15
    markers[:,15:17]=.02
    markers[9:]=markers[:9]
    markers[9:,:15].view(9,5,3)[:,:,:2]*=-1.
    starts=torch.tensor([0,9])
    ends=torch.tensor([8]*9+[17]*9)
    times=torch.tensor([0,5,11,24,45])
    def look():
        return stride_preview(q,v,markers,starts,ends,times)
    a=look()
    torch.testing.assert_close(a[0],a[1])
    assert a.shape==(2,5*21)
    # A landing change in this clip, even near the end, is visible.
    markers[8,8]=.03
    b=look()
    assert (abs(b[0]-a[0])>.05).any()
    torch.testing.assert_close(a[1],b[1])
    markers[9:]+=1.
    torch.testing.assert_close(b[0],look()[0])
    v[0,0]=-.5
    assert (abs(b[0]-look()[0])>.1).any()


def test_preview_extension_preserves_actor_critic_and_adam_history():
    from supermimic.badminton.motor_ppo import Residual,restore_residual
    import pytest
    old=Residual(40)
    optim=torch.optim.Adam(old.parameters(),lr=.003)
    x=torch.randn(6,40)
    loss=sum(a.square().mean() for a in old(x))
    loss.backward()
    optim.step()
    record={'policy':old.state_dict(),'optim':optim.state_dict(),'config':{'width':40}}
    wide=Residual(62)
    new=torch.optim.Adam(wide.parameters(),lr=.004)
    restore_residual(wide,new,record,True)
    for a,b in zip(old(x),wide(torch.cat([x,torch.randn(6,22)],1)),strict=True):
        torch.testing.assert_close(a,b)
    for name in ('actor','critic'):
        prev=optim.state[getattr(old,name)[0].weight]
        now=new.state[getattr(wide,name)[0].weight]
        for key in ('exp_avg','exp_avg_sq'):
            torch.testing.assert_close(prev[key],now[key][:,:40])
            assert torch.count_nonzero(now[key][:,40:])==0
    assert record['policy']['actor.0.weight'].shape[1]==40
    with pytest.raises(ValueError):
        restore_residual(wide,new,record,False)


def test_braking_reward_prefers_closing_over_running_past_the_same_mark():
    from supermimic.badminton.motor_ppo import intercept_bonus
    q=torch.zeros(4,36)
    v=torch.zeros(4,35)
    goal=q.clone()
    aim=v.clone()
    # Four situations at the same separation, with different relative speeds.
    goal[:,0]=.42
    v[:,0]=torch.tensor([1.5,0.,-1.5,5.])
    r=intercept_bonus(q,v,goal,aim,torch.ones(4))
    assert r[0]>r[1]>r[2] and r[0]>r[3]
    still=intercept_bonus(q,v,q,aim,torch.ones(4))
    assert still[1]>still[0]>still[3]
    assert torch.isfinite(still).all()


def test_motor_head_warm_start_preserves_pd_targets_then_can_exceed_old_residual():
    import pytest
    from supermimic.badminton.motor_ppo import Residual,restore_residual
    torch.manual_seed(193)
    old=Residual(39)
    prev=torch.optim.Adam(old.parameters(),lr=.002)
    x=torch.randn(12,39)
    loss=sum(z.square().mean() for z in old(x))
    loss.backward()
    prev.step()
    sample={'policy':old.state_dict(),'optim':prev.state_dict(),'config':{'width':39}}
    wide=Residual(39,boost=True)
    opt=torch.optim.Adam(wide.parameters(),lr=.003)
    restore_residual(wide,opt,sample,True)
    torch.testing.assert_close(old.actor(x).tanh(),wide.command(wide(x)[0]))
    torch.testing.assert_close(wide.predict(x),old.predict(x))
    torch.testing.assert_close(prev.state[old.actor[0].weight]['exp_avg'],
                               opt.state[wide.actor[0].weight]['exp_avg'])
    assert len(opt.param_groups[0]['params'])==len(list(wide.parameters()))
    with torch.no_grad():
        wide.drive[-1].bias[0]=10.
    assert (wide.predict(x)[:,0]>3.).all()
    newloss=sum(y.square().mean() for y in wide(x))
    newloss.backward()
    opt.step()
    copy=Residual(39,boost=True)
    again=torch.optim.Adam(copy.parameters())
    newer=dict(policy=wide.state_dict(),optim=opt.state_dict(),config=dict(width=39,boost=True))
    restore_residual(copy,again,newer,True)
    torch.testing.assert_close(copy.predict(x),wide.predict(x))
    with pytest.raises(ValueError):
        restore_residual(old,prev,newer,True)


def test_sprint_reset_precedes_acceleration_and_never_passes_an_invalid_state():
    from supermimic.badminton.motor_ppo import sprint_approach
    speed=np.zeros((100,3))
    speed[52:69,0]=3.8
    valid=np.setdiff1d(np.arange(90),np.arange(32,36))
    resets=sprint_approach(speed,valid)
    assert len(resets)>7 and np.isin(resets,valid).all()
    assert min(resets)>=12 and max(resets)<52
    assert np.all((speed[resets,:2]**2).sum(1)<4.)
    speed[52:,0]=0.
    speed[55,0]=4.6
    assert len(sprint_approach(speed,valid))==0


def test_speed_bonus_rewards_speed_in_the_correct_direction_then_braking():
    from supermimic.badminton.motor_ppo import pursuit_bonus
    ref=torch.zeros(5,35)
    ref[:,0]=3.5
    v=torch.zeros_like(ref)
    v[:,0]=torch.tensor([3.5,1.8,0.,-2.,6.])
    fast=pursuit_bonus(v,ref)
    assert fast[0]>fast[1]>fast[2]>fast[3]
    assert fast[0]>fast[-1]
    slow=pursuit_bonus(v,torch.zeros_like(ref))
    assert slow[2]>slow[1]>slow[4]
    assert torch.isfinite(slow).all()
