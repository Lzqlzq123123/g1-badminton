"""Collision-checked initial states for the G1 video tracking curriculum."""
from dataclasses import fields

import mujoco
import numpy as np
import torch
from mjlab.tasks.tracking.mdp.commands import MotionCommand,MotionCommandCfg


def valid_frames(model,qpos,ends):
    """Filter initializations only. Never skip a reference frame during play."""
    data=mujoco.MjData(model)
    ok=np.ones(len(qpos),dtype=bool)
    ok[np.asarray(ends)-1]=False
    for i in np.flatnonzero(ok):
        data.qpos[:]=qpos[i]
        mujoco.mj_fwdPosition(model,data)
        for c in data.contact:
            floor=0 in model.geom_bodyid[c.geom]
            if c.dist < (-.0015 if floor else -.0001):
                ok[i]=False
                break
    return np.flatnonzero(ok)


class CheckedMotion(MotionCommand):
    def __init__(self,cfg,env):
        super().__init__(cfg,env)
        mot=self.motion
        lower,upper=self.robot.data.soft_joint_pos_limits[0].unbind(-1)
        q=torch.cat([mot.root_pos_w,mot.root_quat_w,mot.joint_pos.clamp(lower,upper)],1)
        if env.sim.mj_model.nq!=36 or len(q)>100000:
            raise ValueError("Expected a single G1 and a specialized tracking bank")
        good=valid_frames(env.sim.mj_model,q.cpu().numpy(),mot.motion_ends.cpu().numpy())
        if not len(good):
            raise ValueError("No valid motion states for initialization")
        self.valid=torch.as_tensor(good,device=self.device)
        print('Checked reference initializers',len(good),'of',len(q),flush=True)

    def _uniform_sampling(self,env_ids):
        choice=torch.randint(len(self.valid),(len(env_ids),),device=self.device)
        self.time_steps[env_ids]=self.valid[choice]
        self.metrics['sampling_entropy'][:]=1.
        self.metrics['sampling_top1_prob'][:]=1./len(self.valid)
        self.metrics['sampling_top1_bin'][:]=.5


class CheckedMotionCfg(MotionCommandCfg):
    @classmethod
    def from_original(cls,cfg):
        return cls(**{f.name:getattr(cfg,f.name) for f in fields(cfg) if f.init})

    def build(self,env):
        return CheckedMotion(self,env)
