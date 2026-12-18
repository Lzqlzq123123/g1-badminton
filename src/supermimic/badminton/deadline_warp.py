"""MuJoCo Warp timed footwork curriculum. Does not score badminton points."""
import mujoco
import numpy as np
import torch

from .footwork import G1Footwork,JOINTS
from .scene import make_scene_cfg

def build_g1(dt,hand="right"):
    from mjlab.scene import Scene
    from .curved_net import field_profile
    cfg=field_profile(make_scene_cfg(1,hands=(hand,)))
    del cfg.entities["shuttle"]
    base=cfg.spec_fn
    def without_ball(spec):
        base(spec)
        for s in list(spec.sensors):
            if s.objname=="shuttle/cork":
                spec.delete(s)
    cfg.spec_fn=without_ball
    m=Scene(cfg,device="cpu").compile()
    m.opt.timestep=dt
    w=G1Footwork(m,"near")
    # Match the live native court's arm motors, preserving all force limits.
    for i,(joint,_) in enumerate(m.actuator_trnid):
        if i not in w.actuators:
            k,b=(32.,.75) if "wrist" in m.joint(joint).name else (105.,2.8)
            m.actuator_gainprm[i,0]=k
            m.actuator_biasprm[i,1:3]=[-k,-b]
            m.actuator_ctrlrange[i]=m.jnt_range[joint]+m.actuator_forcerange[i]/k
    d=mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m,d,0)
    mujoco.mj_forward(m,d)
    ids=m.actuator_trnid[:,0]
    ready=d.qpos[m.jnt_qposadr[ids]]+d.qfrc_bias[m.jnt_dofadr[ids]]/m.actuator_gainprm[:,0]
    for _ in range(32):
        ctrl=ready.copy()
        w.apply(d,np.zeros(3),ctrl)
        d.ctrl[:]=np.clip(ctrl,*m.actuator_ctrlrange.T)
        mujoco.mj_step(m,d,nstep=round(.02/dt))
    mujoco.mj_forward(m,d)
    return m,d,w,ready


from .deadline import commands,perception,pursuit,settlement
from .load_measure import SoleLoad
from .power_motor import BatchedG1Motor
import mujoco_warp as mw
import warp as wp


class Court:
    """Only actuator targets affect a running world. Resets follow falls or timeouts."""
    def __init__(self,n=4096,dt=.002,hand='right',course='base'):
        self.course=course
        self.device=dev=torch.device('cuda:0')
        self.n=n
        self.stride=round(.02/dt)
        if self.stride%5 or abs(self.stride*dt-.02)>1e-8:
            raise ValueError('Need 20 ms decisions and groups of 5 solver steps')
        m,d,w,ready=build_g1(dt,hand)
        self.walk=w
        self.hand=hand
        self.motor=BatchedG1Motor().to(dev).eval()
        wp.init()
        self.stream=wp.stream_from_torch(torch.cuda.current_stream(dev))
        if course=="stop":
            self.meter=SoleLoad(m,n,w.foot_capsules,self.stream)
        with wp.ScopedStream(self.stream):
            self.model=mw.put_model(m)
            # At touchdown multiple capsules on both feet and joint limits
            # can be active in the same world. Leave capacity beyond 320.
            self.data=data=mw.put_data(m,d,nworld=n,nconmax=96,njmax=768)
            mw.forward(self.model,data)
        tensor=lambda a:torch.as_tensor(a,device=dev,dtype=torch.float32)
        self.q=wp.to_torch(data.qpos)
        self.v=wp.to_torch(data.qvel)
        self.ctrl=wp.to_torch(data.ctrl)
        self.rot=wp.to_torch(data.xmat)[:,w.pelvis]
        self.gp=wp.to_torch(data.geom_xpos)
        self.gm=wp.to_torch(data.geom_xmat)
        self.foot=torch.as_tensor(w.foot_capsules.astype(np.int64),device=dev)
        self.size=tensor(m.geom_size[w.foot_capsules,:2])
        self.qids=torch.as_tensor(w.q.astype(np.int64),device=dev)
        self.vids=torch.as_tensor(w.dq.astype(np.int64),device=dev)
        self.aids=torch.as_tensor(w.actuators.astype(np.int64),device=dev)
        self.max_tau=tensor(m.actuator_forcerange[:,1]).clamp_min(.1)
        self.torque=wp.to_torch(data.actuator_force)
        self.lo,self.hi=tensor(m.actuator_ctrlrange).unbind(1)
        self.ready=tensor(ready)[None].expand(n,-1)
        self.hist=tensor(w.history)[None].repeat(n,1,1)
        self.last=tensor(w.action)[None].repeat(n,1)
        self.prev=torch.zeros(n,19,device=dev)
        self.target=self.q[:,:2].clone()
        self.eta=torch.zeros(n,device=dev)
        self.heading=torch.zeros_like(self.eta)
        self.age=torch.zeros_like(self.eta)
        self.span=torch.zeros_like(self.eta)
        self.reverse=torch.zeros_like(self.eta,dtype=torch.bool)
        self.overflows=torch.zeros((),device=dev,dtype=torch.long)
        self.overflow=wp.to_torch(data.overflow)
        self.control_count=self.physics_count=0
        self.initial={}
        for key in ('qpos','qvel','ctrl','qacc_warmstart','xmat','geom_xpos','geom_xmat','time'):
            v=wp.to_torch(getattr(data,key))
            self.initial[key]=v[:1].clone()
        self.start_hist=self.hist[:1].clone()
        self.start_last=self.last[:1].clone()
        self.difficulty=0.
        self.set_goal(self.age==0)
        with wp.ScopedStream(self.stream):
            # Compile outside capture, restore the exact CPU standing pose.
            mw.step(self.model,data)
        self.capture_stream=wp.Stream("cuda:0")
        torch.cuda.synchronize(dev)
        with wp.ScopedStream(self.capture_stream):
            with wp.ScopedCapture(device="cuda:0",stream=self.capture_stream,force_module_load=False) as cap:
                for _ in range(5):
                    mw.step(self.model,data)
            self.graph=cap.graph
        self.restore(self.age==0)

    def restore(self,mask):
        for k,v in self.initial.items():
            buf=wp.to_torch(getattr(self.data,k))
            buf.copy_(torch.where(mask.view(-1,*[1]*(buf.ndim-1)),v,buf))
        self.hist=torch.where(mask[:,None,None],self.start_hist,self.hist)
        self.last=torch.where(mask[:,None],self.start_last,self.last)
        self.prev=torch.where(mask[:,None],0.,self.prev)
        self.age=torch.where(mask,0.,self.age)

    def set_goal(self,mask):
        r=torch.rand(self.n,8,device=self.device)
        # Alternate lateral lunges, reversals, fore/aft and oblique approaches.
        theta=6.283185*r[:,0]
        theta=torch.where(r[:,1]<.28,1.57+.45*(r[:,0]-.5)+3.14159*(r[:,2]<.5),theta)
        unit=torch.stack((theta.cos(),theta.sin()),1)
        vel=self.v[:,:2]
        moving=vel.norm(dim=1)>.35
        reverse=moving&(r[:,1]>.69)
        unit=torch.where(reverse[:,None],torch.nn.functional.normalize(-vel+.24*unit,dim=1),unit)
        radius=.22+(1.30+1.95*self.difficulty)*r[:,3]
        target=self.q[:,:2]+unit*radius[:,None]
        target[:,0].clamp_(-6.2,-.65)
        target[:,1].clamp_(-2.25,2.25)
        delta=target-self.q[:,:2]
        distance=delta.norm(dim=1)
        # Distance and arrival time vary independently in the hard curriculum.
        eta=(.52+.46*r[:,4]+(.40-.24*self.difficulty)*distance).clamp(.48,1.66)
        if self.course=="stop":
            target,eta=pursuit(self.q[:,:2],vel,r,self.difficulty)
            delta=target-self.q[:,:2]
            distance=delta.norm(dim=1)
        ang=.65*torch.atan2(delta[:,1],delta[:,0].abs()+.38)
        ang=torch.where(r[:,5]>.5,.35*(2*r[:,6]-1.),ang)
        if self.difficulty>.5:
            ang=torch.where(r[:,7]<.15,1.25*(r[:,0]*2-1),ang)
        self.target=torch.where(mask[:,None],target,self.target)
        self.eta=torch.where(mask,eta,self.eta)
        self.heading=torch.where(mask,ang,self.heading)
        self.span=torch.where(mask,distance,self.span)
        self.reverse=torch.where(mask,moving&((delta*vel).sum(1)<-.12),self.reverse)

    def feet(self):
        p=self.gp[:,self.foot]
        clearance=(p[:,:,:,2]-self.size[:,:,0]-self.size[:,:,1]*self.gm[:,self.foot,2,2].abs()).amin(2)
        return p.mean(2),clearance

    def observe(self):
        feet,clear=self.feet()
        self.joints=self.q[:,self.qids]
        self.vel=self.v[:,self.vids]
        obs,self.err,self.speed,self.angle=perception(self.joints,self.vel,self.rot,
            self.v[:,:6],clear,feet-self.q[:,None,:3],self.prev,self.target-self.q[:,:2],
            self.heading,self.eta)
        self.foot_pre=feet
        self.clear_pre=clear
        return obs

    @torch.no_grad()
    def advance(self,raw):
        self.observe()
        action=.45*self.prev+.55*raw.clamp(-3.,3.)
        cmd,h,delta=commands(self.err,self.speed,self.angle,self.eta,action)
        lower,self.hist,self.last=self.motor.gait_step(self.joints,self.vel,self.v[:,3:6],
            -self.rot[:,2,:],cmd,self.hist,self.last,height=h)
        self.ctrl.copy_(self.ready)
        self.ctrl[:,self.aids]=lower+delta
        self.ctrl.clamp_(self.lo,self.hi)
        prev_dist=self.err.norm(dim=1)
        change=(action-self.prev).square().mean(1)
        self.prev=action
        for _ in range(self.stride//5):
            wp.capture_launch(self.graph,stream=self.stream)
        self.overflows+=self.overflow.ne(0).sum()
        self.control_count+=self.n
        self.physics_count+=self.n*self.stride
        feet,clear=self.feet()
        # A clearance-based slip surrogate used in training only. Native
        # evaluation uses actual sole contact and loaded material velocities.
        foot_speed=(feet-self.foot_pre)[:,:,:2].norm(dim=2)*50.
        slip=(foot_speed*((clear<.004)&(self.clear_pre<.004))).sum(1)
        if self.course=="stop":
            self.load,slip=self.meter.read(self.data)
        error=self.target-self.q[:,:2]
        dist=error.norm(dim=1)
        speed=self.v[:,:2].norm(dim=1)
        yaw=torch.atan2(self.rot[:,1,0],self.rot[:,0,0])
        aim=(yaw-self.heading).cos()
        up=self.rot[:,2,2]
        z=self.q[:,2]
        torque=(self.torque/self.max_tau).abs()
        self.eta-=.02
        self.age+=.02
        bad=~torch.isfinite(self.q).all(1)|~torch.isfinite(self.v).all(1)
        fall=(z<.53)|(up<.67)|bad
        end=(self.age>8.)|fall
        due=self.eta<=0
        close=torch.exp(-3.*dist.square())
        hit=(dist<.36)&(speed<1.5)&(aim>.80)&(up>.91)&~fall
        late=((.28-self.eta)*4.).clamp(0.,1.)
        # Dense approach reward plus arrival at the requested time. All
        # scores are relative to the current target, never the next one.
        reward=3.6*(prev_dist-dist).clamp(-.13,.13)+.06*close-.013*dist.clamp(max=3.)
        reward+=late*(.15*close+.04*aim-.047*(speed-.45).relu()*close)
        reward+=due*(1.4*close+1.3*hit-.27*(speed-1.1).relu()-.48*(1.-aim))
        reward-=.032*slip.clamp(max=3.)+.08*(1.-aim)+.68*(.98-up).relu()+.12*(.66-z).relu()
        reward-=.012*change+.009*action.square().mean(1)+.045*(torque.amax(1)-.89).relu()
        reward-=.01*self.v[:,3:6].square().mean(1).clamp(max=15)
        if self.course=="stop":
            reward+=settlement(error,self.v[:,:2],self.eta)
            reward-=.08*slip.clamp(max=3.)
            reward+=due*(.65*hit-.72*(speed-.58).relu().clamp(max=2.))
        reward=torch.where(fall,-10.,reward)
        stats=torch.stack((due,due&hit,fall,due*dist,speed,slip,up,
                  due&(self.span>1.),due&(self.span>1.)&hit,due&self.reverse,
                  due&self.reverse&hit,cmd[:,1].abs(),delta.abs().amax(1),bad),dim=1)
        self.restore(end)
        self.set_goal(end|due)
        return self.observe(),reward,end,stats
