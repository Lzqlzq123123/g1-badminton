import numpy as np
import pytest


def test_g1_clip_world_twist_and_quaternion_order():
    from supermimic.badminton.mimic_bank import convert
    t=np.arange(31)/30.
    q=np.zeros((len(t),36))
    q[:,0]=1.2*t
    q[:,2]=.78
    q[:,5]=np.sin(t/2)
    q[:,6]=np.cos(t/2)
    q[12:16,3:7]*=-1.
    q[:,12]=.4*t
    clip=convert(q,30)
    assert clip["joint_pos"].shape==(51,29)
    np.testing.assert_allclose(clip['root_quat_w'][0],[1.,0.,0.,0.],atol=1e-6)
    np.testing.assert_allclose(clip["root_ang_vel_w"][:,2],1.,atol=1e-4)
    np.testing.assert_allclose(clip["root_lin_vel_w"][:,0],1.2,atol=1e-5)
    np.testing.assert_allclose(clip["joint_vel"][:,5],.4,atol=1e-5)
    assert np.all((clip["root_quat_w"][1:]*clip["root_quat_w"][:-1]).sum(1)>0)
    q[15,2]=np.nan
    with pytest.raises(ValueError):
        convert(q,30)


def test_motion_selection_only_uses_training_sources():
    from supermimic.badminton.mimic_bank import select
    rows=[{"clip":str(i),"source":str(i),"split":split,"seconds":2.,
           "skills":[skill]} for i,(split,skill) in enumerate([("train","running"),
               ("train","fast_lateral"),("holdout","sprint"),("train","jump_candidate"),("train","turn_left")])]
    result=select(rows,4)
    assert set(r["clip"] for r in result)=={"0","1","3","4"}
    assert select(rows,4)==result

def test_tracking_and_live_velocity_tasks_both_trained():
    from supermimic.badminton.mimic_train import settings
    cfg=settings(.30)
    assert cfg.representation=='gencoord'
    assert cfg.slot_mix=={"motion":.70,"velocity":.30}
    assert cfg.tasks.velocity.lin_vel_x_range[1]>=3.
    assert cfg.tasks.velocity.lin_vel_y_range[0]<=-1.6
    assert cfg.tasks.velocity.window_frames<=15
    with pytest.raises(ValueError):
        settings(1.25)
