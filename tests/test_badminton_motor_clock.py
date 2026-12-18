from types import SimpleNamespace
import pytest
import torch

from supermimic.badminton.motor_clock import (Clock, clock_frames, compile_requests, 
                                             fold_rewards, advantages, update)


def test_time_shifts_respect_each_original_rally_and_end():
    ends = torch.tensor([5, 13, 20])
    table = clock_frames(ends, torch.tensor([0, 4, -3]))
    assert table.shape == (20, 3)
    torch.testing.assert_close(table[:,0],torch.arange(20))
    assert table[1,1] == 24 and table[12,1] == 32
    assert table[5,2] == 45 and table[13,2] == 53
    with pytest.raises(ValueError):
        clock_frames(torch.tensor([5,4,20]),torch.tensor([1]))


def test_compile_requests_preserves_motion_boundaries_targets_and_latents():
    t=torch.arange(18,dtype=torch.float32)
    q=torch.zeros(18,36)
    q[:,0]=t*.04
    q[8:,0]+=5.
    v=torch.zeros(18,35)
    markers=torch.zeros(18,15)
    ref=SimpleNamespace(root_pos_w=q[:,:3],root_lin_vel_w=v[:,:3],
                        motion_ends=torch.tensor([8,18]),code=t.clone())
    src=SimpleNamespace(n=18,q=q,v=v,markers=markers,ref=ref,
                        turn=t,phase=t,face_goals=t,arm_gain=t, jump_cues=t)
    original=q.clone()
    compiled,times=compile_requests(src,((0.,0.,0),(.08,.1,3),(.08,0.,-3)))
    assert compiled.command_ref.motion_ends.tolist()==[8,18,26,36,44,54]
    assert compiled.last[times[8,1]]==35
    assert compiled.last[times[17,2]]==53
    assert compiled.command_ref.code[times[9,2]]==8.
    assert not hasattr(src,'command_q')
    torch.testing.assert_close(src.q,original)
    assert compiled.command_q[times[0,1],0] < 1.
    assert compiled.command_q[times[8,2],0] > 4.
    torch.testing.assert_close(compiled.arm_gain[times[:,0]],t)


def test_partial_macro_step_and_advantage_do_not_leak_from_new_point():
    r=torch.tensor([[1.,2.],[2.,1.],[100.,1.]])
    done=torch.tensor([[False,False],[True,False],[False,False]])
    total,discount=fold_rewards(r,done,.9)
    torch.testing.assert_close(total,torch.tensor([2.8,3.71]))
    torch.testing.assert_close(discount,torch.tensor([0.,.729]))
    a,y=advantages(torch.stack((total,total)),torch.stack((discount,discount)),
                   torch.ones(3,2),.8)
    assert a[0,0].item()==pytest.approx(1.8)
    assert y[1,1].item()==pytest.approx(4.439)
    assert a[0,1]>a[1,1]


def test_only_timing_policy_receives_gradients():
    torch.manual_seed(121)
    x=torch.randn(112,39)
    clock=Clock(39,6)
    opt=torch.optim.AdamW(clock.parameters(),lr=3e-4)
    with torch.no_grad():
        logits,value=clock(x)
        action=torch.multinomial(logits.softmax(1),1).flatten()
        assert logits.shape==(112,6) and value.shape==(112,)
        advantage=action.float()-2.5
    stats=update(clock,opt,x,action,logits,advantage,value+advantage,32,3,.008)
    assert torch.isfinite(torch.stack(stats)).all()
    assert (clock(x)[0]-logits).abs().max()>0.
    assert clock(x)[0][:,5].mean()>clock(x)[0][:,0].mean()


def test_timing_policy_ties_choose_unchanged_motion_and_no_previous_after_reset():
    from supermimic.badminton.motor_clock import decide,policy_state
    z=torch.randn(5,12)
    prev=torch.tensor([-1,0,1,3,2])
    s=policy_state(z,prev,4)
    assert (s[0,12:]==0.).all()
    torch.testing.assert_close(s[1:,12:].argmax(1),prev[1:])
    logits=torch.zeros(5,4)
    assert decide(logits,prev,.0).tolist()==[0]*5
    roi=logits.clone()
    roi[:,3]=.3
    assert decide(roi,prev,.35).tolist()==[3,0,1,3,2]
    torch.testing.assert_close(roi[:,3],torch.full((5,),.3))
    with pytest.raises(ValueError):
        decide(logits,prev,-.1)
