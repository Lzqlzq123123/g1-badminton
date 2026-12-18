"""Full 29-joint closed-loop G1 control, using trained SuperMimic encoders."""
import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
import torch
from torch import nn
from mjlab.utils.lab_api.math import quat_apply_inverse

from .footwork import JOINTS


def state(q,v):
    # MuJoCo free-joint angular velocity is already in the link frame.
    down=torch.zeros_like(v[:,:3])
    down[:,2]=-1.
    return torch.cat([q[:,2:3],quat_apply_inverse(q[:,3:7],down),
        quat_apply_inverse(q[:,3:7],v[:,:3]),v[:,3:6],q[:,7:],v[:,6:]],1)


class MotorMap:
    def __init__(self,m,side):
        self.model=m
        self.pelvis=m.body(side+'/pelvis').id
        self.foot_capsules=np.array([[m.geom(f'{side}/{leg}_foot{i}_collision').id
            for i in range(1,8)] for leg in ('left','right')])
        self.a=np.array([m.actuator(f'{side}/{k}_joint').id for k in JOINTS])
        joints=np.array([m.joint(f'{side}/{k}_joint').id for k in JOINTS])
        self.q=m.jnt_qposadr[joints]
        self.dq=m.jnt_dofadr[joints]
        root=m.body_jntadr[self.pelvis]
        self.root=m.jnt_qposadr[root]
        self.base=m.jnt_dofadr[root]
        assert np.array_equal(m.actuator_trnid[self.a,0],joints)
        assert np.array_equal(self.q,self.root+7+np.arange(29))
        assert np.array_equal(self.dq,self.base+6+np.arange(29))

    def inputs(self,d):
        # Use the pose *after* the latest integration step.
        q=d.qpos[self.root:self.root+36]
        v=d.qvel[self.base:self.base+35]
        return state(torch.tensor(q[None],dtype=torch.float32),torch.tensor(v[None],dtype=torch.float32))

    def sole_clearance(self,d):
        ids=self.foot_capsules
        return (d.geom_xpos[ids,2]-self.model.geom_size[ids,0]
                -self.model.geom_size[ids,1]*np.abs(d.geom_xmat[ids,8])).min(1)

    def loads(self,d):
        load=np.zeros(2)
        force=np.zeros(6)
        floor=self.model.geom('floor').id
        for i in range(d.ncon):
            c=d.contact[i]
            g,h=c.geom
            other=h if g==floor else g if h==floor else -1
            if c.efc_address<0 or other<0:
                continue
            for foot in range(2):
                if other in self.foot_capsules[foot]:
                    mujoco.mj_contactForce(self.model,d,i,force)
                    load[foot]+=max(0.,force[0])
        return load


def build(hand='right',dt=.0005):
    from mjlab.scene import Scene
    from .scene import make_scene_cfg
    from .curved_net import field_profile,select_net
    with select_net('bwf'):
        cfg=field_profile(make_scene_cfg(1,hands=(hand,)))
        del cfg.entities['shuttle']
        make=cfg.spec_fn
        def court(spec):
            make(spec)
            for sensor in list(spec.sensors):
                if sensor.objname=='shuttle/cork':
                    spec.delete(sensor)
        cfg.spec_fn=court
        m=Scene(cfg,device='cpu').compile()
    m.opt.timestep=dt
    d=mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m,d,0)
    mujoco.mj_forward(m,d)
    return m,d,MotorMap(m,'near')


class MimicMotor(nn.Module):
    """No reference motion file is needed for the velocity path."""
    def __init__(self,record):
        super().__init__()
        from supermimic.models import MultiEncoderAE
        from supermimic.tasks.task_spec import TaskSpec
        meta=record['meta']
        cfg=meta['runner']
        if (meta['joints']!=[j+'_joint' for j in JOINTS] or meta['sensor']!=68 or
            cfg['history_length']!=1 or meta['actions']!=29):
            raise ValueError('Incompatible actor')
        motion_dim=record["actor"]["encoders.motion.0.weight"].shape[1]
        self.spatial=cfg.get('spatial_tracking',False)
        if motion_dim!=(670 if self.spatial else 640):
            raise ValueError('Motion observation width is inconsistent with the checkpoint')
        tasks=[TaskSpec(k,n,None) for k,n in (('motion',motion_dim),('velocity',3))]
        self.actor=MultiEncoderAE(68,29,tasks,{'velocity':1.},cfg['latent_dim'],
            tuple(cfg['actor_hidden_dims']),cfg['latent_bc_weight'],1)
        self.actor.load_state_dict(record['actor'])
        self.register_buffer('scale',torch.tensor(meta['scale']).view(1,29))
        self.register_buffer('offset',torch.tensor(meta['offset']).view(1,29))
        self.eval().requires_grad_(False)

    @classmethod
    def load(cls,path,device='cpu'):
        return cls(torch.load(path,map_location='cpu',weights_only=True)).to(device)

    def encode(self,name,goal):
        return self.actor.encoders[name](self.actor.goal_normalizers[name](goal))

    def decode(self,representation,latent):
        x=self.actor.obs_normalizer(representation)
        a=self.actor.decoder(torch.cat([latent.tanh(),x],1))
        return a*self.scale+self.offset

    def forward(self,representation,cmd):
        return self.decode(representation,self.encode('velocity',cmd))


def events(clearance,load,speed):
    flight=(clearance.min(1)>.01)&(load.max(1)<1.)
    edges=np.where(np.diff(np.r_[False,flight,False]))[0]
    duration=edges[1::2]-edges[::2]
    return {'flight_frames':int(flight.sum()),'longest_flight_s':float(duration.max(initial=0)*.02),
        'running_flight_frames':int((flight&(speed>=1.6)).sum()),
        'peak_two_foot_clearance_m':float(clearance.min(1).max())}


@torch.no_grad()
def evaluate(path,hand,n,seed,folder):
    from .deadline_native import courses,LoadedSlip,summarize
    net=MimicMotor.load(path)
    m,start,a=build(hand)
    start.qpos[a.q]=net.offset.numpy()[0]
    start.ctrl[a.a]=start.qpos[a.q]
    mujoco.mj_forward(m,start)
    meter=LoadedSlip(m,a)
    d=mujoco.MjData(m)
    rows=[]
    samples=[]
    def step(command):
        d.ctrl[a.a]=net(a.inputs(d),torch.as_tensor(command,dtype=torch.float32).reshape(1,3))[0].numpy()
        mujoco.mj_step(m,d,nstep=40)
        return d.qpos[2]<.53 or d.xmat[a.pelvis,8]<.67
    mujoco.mj_copyData(d,m,start)
    for _ in range(32):
        if step([0.,0.,0.]):
            break
    settled=mujoco.MjData(m)
    mujoco.mj_copyData(settled,m,d)
    for i,course in enumerate(courses(seed,n)):
        mujoco.mj_copyData(d,m,settled)
        failed=False
        for j,(x,y,heading,ticks) in enumerate(course):
            goal=settled.qpos[:2]+[x,y]
            dep=goal-d.qpos[:2]
            reverse=bool(dep@d.qvel[:2]<-.12)
            peak=slip=weight=0.
            fall=False
            for tick in range(ticks if not failed else 0):
                eta=(ticks-tick)*.02
                yaw=np.arctan2(d.xmat[a.pelvis,3],d.xmat[a.pelvis,0])
                c,s=np.cos(yaw),np.sin(yaw)
                delta=goal-d.qpos[:2]
                v=(delta-.24*d.qvel[:2])*(1.65/max(.3,min(.95,eta-.13)))
                cmd=np.array([c*v[0]+s*v[1],c*v[1]-s*v[0],3.2*np.arctan2(np.sin(heading-yaw),np.cos(heading-yaw))])
                cmd=np.clip(cmd,[-2.2,-2.5,-3.5],[3.5,2.5,3.5])
                fall=bool(step(cmd))
                peak=max(peak,np.linalg.norm(d.qvel[:2]))
                ds,load=meter.measure(d)
                slip+=ds
                weight+=load
                samples.append(np.r_[i,j,cmd,d.qpos,d.qvel,d.ctrl,a.sole_clearance(d),a.loads(d)])
                if fall:
                    failed=True
                    break
            yaw=np.arctan2(d.xmat[a.pelvis,3],d.xmat[a.pelvis,0])
            err=np.linalg.norm(goal-d.qpos[:2])
            hit=not failed and err<.36 and np.linalg.norm(d.qvel[:2])<1.5 and np.cos(heading-yaw)>.8 and d.xmat[a.pelvis,8]>.91
            rows.append(dict(case=i,stage=j,goal=[x,y],eta=ticks*.02,error=float(err),fall=fall,
                reverse=reverse,span=float(np.linalg.norm(dep)),hit=bool(hit),speed=float(peak),
                slip=slip/max(weight,1.),load_ns=weight*.02,unavailable=failed and not fall))
    payload=summarize(rows)
    sl=np.array(samples)
    payload.update(events(sl[:,-4:-2],sl[:,-2:],np.linalg.norm(sl[:,41:43],axis=1)))
    payload.update(weighted_slip=sum(r['slip']*r['load_ns'] for r in rows)/max(1.,sum(r['load_ns'] for r in rows)),
        hit_by_stage=[sum(r['hit'] for r in rows if r['stage']==i) for i in range(5)],initial_z=float(settled.qpos[2]))
    np.savez_compressed(folder/(path.stem+'.npz'),case=sl[:,0],stage=sl[:,1],cmd=sl[:,2:5],
        qpos=sl[:,5:41],qvel=sl[:,41:76],ctrl=sl[:,76:105],sole=sl[:,-4:-2],load=sl[:,-2:])
    (folder/(path.stem+'.json')).write_text(json.dumps(dict(model=str(path),hand=hand,seed=seed,rows=rows,
                                                        summary=payload),indent=2,allow_nan=False))
    print(path.name,json.dumps(payload),flush=True)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--models',nargs='+',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--hand',default='right')
    ap.add_argument('--n',type=int,default=16)
    ap.add_argument('--seed',type=int,default=68177)
    a=ap.parse_args()
    torch.set_num_threads(1)
    a.out.mkdir(exist_ok=False,parents=True)
    for path in a.models:
        evaluate(path,a.hand,a.n,a.seed,a.out)


if __name__=='__main__':
    main()
