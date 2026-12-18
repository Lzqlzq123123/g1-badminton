"""Model-free residual tracking on top of a frozen, full-body SuperMimic actor.

Training rewards are measured *after* MuJoCo Warp physics. No shuttle is used
for this tracking task. A separate native court assay evaluates physical play.
"""
import argparse
import json
import signal
from pathlib import Path
from time import monotonic

import mujoco
import numpy as np
import torch
from torch import nn

from .deadline import log_probability,update
from .motor_experts import burst_stats,finish_rollout,summarize
from .mimic_motor import MimicMotor,build,state
from .mimic_track import demo,motion_goal


def provenance(path,hand,train):
    info=json.loads(path.read_text())
    if train and info['split']!='train':
        raise ValueError('This rally is sealed for evaluation')
    if 'augmentation' in info:
        if (not train or info['augmentation']!='paired_jump_v1' or
                info.get('use')!='motion_only' or info.get('clock_hz')!=50):
            raise ValueError('Augmented motion is reserved for motor training')
        return {'left':'near','right':'far'}[hand]
    if 'single_hand' in info:
        if hand!=info['single_hand']:
            raise ValueError('A motion-only example cannot be assigned to the opponent')
        who={'right':'lee_chong_wei','left':'lin_dan'}[hand]
        side,=[s for s in ('near','far') if info[s]==who]
        return side
    return 'near' if (info['near']=='lin_dan')==(hand=='left') else 'far'


def observation(q,v,ref,refv,base,last,turn=None):
    # In-court coordinates. Canonicalize the relative rotation in the
    # measured root frame to remain continuous across yaw wraparound.
    from mjlab.utils.lab_api.math import quat_conjugate,quat_mul
    rot=q[:,None,3:7].expand(-1,ref.shape[1],-1)
    rel=quat_mul(quat_conjugate(rot),ref[:,:,3:7])
    rel=rel[:,:,1:]*torch.sign(rel[:,:,:1])
    body=state(q,v)
    pos=ref[:,:,:3]-q[:,None,:3]
    velocity=refv[:,:,:6]-v[:,None,:6]
    if turn is not None:
        # The free joint's angular velocity and the body observation are
        # already local. Rotate only the court XY components after a side swap.
        pos[:,:,:2]*=turn[:,None,None]
        velocity[:,:,:2]*=turn[:,None,None]
    window=torch.cat([2.*pos,2.*rel,velocity*.42,ref[:,:,7:]-q[:,None,7:],refv[:,:,6:]*.13],-1)
    return torch.cat([body[:,:4],body[:,4:10]*.45,body[:,10:39],body[:,39:]*.15,
                      window.flatten(1),base-q[:,7:],last],1).clamp(-5.,5.)


STRIDE_STEPS=(0,5,11,20,31,45)


def stride_preview(q,v,markers,frame,last,steps):
    """Express upcoming support, racket and braking cues in the pelvis frame.

    Markers come from the requested pose sequence. The preview never consumes
    future measured poses, actual ball positions or frames from the next point.
    """
    from mjlab.utils.lab_api.math import quat_apply_inverse
    idx=torch.minimum(frame[:,None]+steps,last[frame,None])
    tau=(idx-frame[:,None]).unsqueeze(-1)*.02
    m=markers[idx]
    position=m[:,:,:3]-q[:,None,:3]
    speed=m[:,:,3:6]-v[:,None,:3]
    drift=(position-tau*v[:,None,:3])/(.28+1.24*tau)
    # Both foot centres and the sweet spot relative to the desired pelvis.
    pose=m[:,:,6:15].unflatten(-1,(3,3))-m[:,:,None,:3]
    xyz=torch.cat([(position/(.4+1.7*tau)).unsqueeze(2),(.46*speed).unsqueeze(2),
                   drift.unsqueeze(2),pose*1.7],2)
    local=quat_apply_inverse(q[:,None,None,3:7].expand(*xyz.shape[:-1],4),xyz)
    cues=torch.cat([local.flatten(2),m[:,:,15:17]*6.,m[:,:,17:18]],-1)
    return cues.flatten(1).clamp(-4.,4.)


def intercept_bonus(q,v,ref,refv,activity):
    """Prioritise arriving at the target and braking in time for contact."""
    gap=ref[:,:2]-q[:,:2]
    error=refv[:,:2]-v[:,:2]
    late=(gap+.26*error).square().sum(1)
    close=gap.square().sum(1)
    return ((.39+.27*activity)/(1.+late/.35**2)+(.23+.32*activity)/(1.+close/.27**2)
            -.24*close.clamp_max(1.6))


def quality(q,v,ref,refv,spot,normal,target,axis,action,last,activity):
    def kernel(x,scale):
        return (1.+(x/scale).square().sum(-1)).rsqrt()
    xy=(q[:,:2]-ref[:,:2]).norm(dim=1)
    height=(q[:,2]-ref[:,2]).abs()
    ori=1.-(q[:,3:7]*ref[:,3:7]).sum(1).abs().clamp_max(1.)
    pose=(q[:,7:]-ref[:,7:]).square().mean(1)
    wrist=(spot-target).norm(dim=1)
    angle=(normal*axis).sum(1).clamp(-1.,1.)
    reward=.27/(1.+(xy/.32).square())+.135*kernel(v[:,:3]-refv[:,:3],1.36)
    reward+=.07/(1.+(height/.086).square())+.065/(1.+ori*58.)+.10/(1.+pose/.078)
    reward+=.1*kernel(spot-target,.39)+.06*angle
    reward+=activity*(.42*kernel(spot-target,.132)+.095*angle)
    reward-=.17*xy.clamp_max(2.)+.026*action.square().mean(-1)+.018*(last-action).square().mean(-1)
    reward-=.004*(v[:,6:].abs()-24.).relu().square().mean(1)
    fallen=(q[:,2]<.34)|(ori>.26)|(xy>1.40)|(height>.38)|(v[:,6:].abs().amax(-1)>70.)
    reward=torch.where(fallen,-2.,reward)
    return reward,fallen,torch.stack([xy,wrist,angle,pose.sqrt(),height],1)


def foot_state(pos,rotation,indices,size):
    """Lower endpoints of the actual 14 foot capsules and horizontal stance."""
    feet=pos[:,indices]
    soles=(feet[...,2]-size[...,0]-size[...,1]*rotation[:,indices,2,2].abs()).amin(-1)
    spacing=(feet[:,1,:,:2]-feet[:,0,:,:2]).mean(1).norm(dim=-1,keepdim=True)
    return torch.cat([soles,spacing],dim=1)


def takeoff_window(soles,valid):
    """Highlight sustained jumps and reset on approach, never at the apex."""
    feet=np.asarray(soles)
    if feet.ndim!=2 or feet.shape[1]!=2:
        raise ValueError('Expected separate left and right soles')
    low=feet.min(1)
    blocks=np.diff(np.r_[0,(low>.097).astype(int),0])
    t=np.arange(len(low))
    focus=np.zeros(len(low))
    starts=np.zeros(len(low),dtype=bool)
    for a,b in zip(np.flatnonzero(blocks>0),np.flatnonzero(blocks<0),strict=True):
        if b-a<4 or low[a:b].max()<.125:
            continue
        distance=np.maximum(0.,np.maximum(a-t,t-b+1))
        focus=np.maximum(focus,np.exp(-.5*(distance/9.)**2))
        starts|=(t>=a-54)&(t<a-11)&(low<.01)
    focus[focus<1.e-4]=0.
    return focus,np.intersect1d(valid,np.flatnonzero(starts))


def agility_bonus(q,v,ref,refv,feet,desired,phase):
    """Shape bilateral clearance only together with the reference base motion."""
    def match(e,tol):
        return 1./(1.+(e/tol).square())
    z=match(q[:,2]-ref[:,2],.081)
    vz=match(v[:,2]-refv[:,2],.94)
    soles=match(feet[:,:2]-desired[:,:2],.074).mean(1)
    both=match(feet[:,:2].amin(1)-desired[:,:2].amin(1),.068)
    stance=match(feet[:,2]-desired[:,2],.133)
    placement=match((q[:,:2]-ref[:,:2]).norm(dim=1),.56)
    # During approach and recovery reward leg opening as well as foot height.
    # Raising the knees alone cannot satisfy the root height or velocity term.
    running=(refv[:,:2].norm(dim=1)/2.4).clamp(max=1.)
    rhythm=(.045+.078*running)*(.43*stance+.57*soles)
    air=.17*z+.14*vz+.12*soles+.35*both*z+.06*stance
    return (rhythm+phase*air)*(.5+.5*placement)


def sprint_approach(velocity,valid):
    """Sample preparation before a sustained burst, independently per clip."""
    speed=np.linalg.norm(velocity[:,:2],axis=1)
    moving=speed>=2.5
    edges=np.diff(np.r_[0,moving.astype(int),0])
    use=np.zeros(len(speed),bool)
    for a,b in zip(np.flatnonzero(edges==1),np.flatnonzero(edges==-1),strict=True):
        if b-a>=6:
            use[max(a-37,0):max(a-8,0)]=True
    return np.intersect1d(np.flatnonzero(use&(speed<2.)),valid)


def pursuit_bonus(v,refv):
    """Reward keeping pace with the intended velocity through changes of direction."""
    speed2=refv[:,:2].square().sum(1)
    error=(v[:,:2]-refv[:,:2]).square().sum(1)
    emphasis=.18+.94*speed2/(speed2+3.5)
    return emphasis*(1./(1.+error/.77**2)-.13*(error+.11).sqrt().clamp_max(7.))


def control_range():
    # Relative to Motion.scale. The wider hip, ankle and trunk offsets
    # reflect the observed PD requirements. Actuator force limits stay fixed.
    return [4.,3.2,2.8,2.5,3.7,2.7]*2+[2.6,3.9,3.45]+[2.2,2.25,1.65,1.55,1.45,1.65,1.25]*2


class Residual(nn.Module):
    def __init__(self,width,boost=False,experts=0,takeoff=False,run=False):
        super().__init__()
        def network(out):
            return nn.Sequential(nn.Linear(width,384),nn.ELU(),nn.Linear(384,256),nn.ELU(),
                                 nn.Linear(256,128),nn.ELU(),nn.Linear(128,out))
        self.actor=network(29)
        self.critic=network(1)
        nn.init.orthogonal_(self.actor[-1].weight,.012)
        nn.init.zeros_(self.actor[-1].bias)
        self.logstd=nn.Parameter(torch.full((29,),-1.13))
        self.drive=None
        if boost:
            self.register_buffer('gain',torch.tensor(control_range()),persistent=False)
            self.drive=nn.Sequential(nn.Linear(width,512),nn.SiLU(),nn.Linear(512,256),nn.SiLU(),
                                     nn.Linear(256,192),nn.SiLU(),nn.Linear(192,29))
            nn.init.zeros_(self.drive[-1].weight)
            nn.init.zeros_(self.drive[-1].bias)
        self.specialist=None
        if experts:
            if not boost:
                raise ValueError('Gated motor experts need the expanded motor range')
            from .motor_experts import GatedCorrection
            self.specialist=GatedCorrection(width,experts)
        self.takeoff=None
        if takeoff:
            if not boost:
                raise ValueError('Takeoff training needs full-range control')
            from .motor_takeoff import Takeoff
            self.takeoff=Takeoff(width)
        self.run=None
        if run:
            if not takeoff:
                raise ValueError('Adapt running after training the takeoff policy')
            from .motor_run import Run
            self.run=Run(width)

    def isolate_run(self):
        if self.run is None:
            raise ValueError('No running branch')
        self.isolate_takeoff()
        self.takeoff.requires_grad_(False)

    def isolate_takeoff(self):
        if self.takeoff is None:
            raise ValueError('No takeoff branch')
        for branch in (self.actor,self.drive,self.specialist):
            if branch is not None:
                branch.requires_grad_(False)

    def mean(self,x):
        mu=self.actor(x)
        if self.drive is None:
            return mu
        # Inverting the new squash at initialization retains every old
        # deterministic PD command, including nearly saturated joints.
        out=self.gain*torch.atanh(mu.tanh()/self.gain)+self.drive(x)
        if self.specialist is not None:
            out=out+self.specialist(x)
        if self.takeoff is not None:
            out=out+self.takeoff(x)
        if self.run is not None:
            out=out+self.run(x)
        return out

    def command(self,raw):
        return raw.tanh() if self.drive is None else self.gain*(raw/self.gain).tanh()

    def predict(self,x):
        return self.command(self.mean(x))

    def forward(self,x):
        return self.mean(x),self.logstd.clamp(-2.7,-.55).exp(),self.critic(x).squeeze(1)


def restore_residual(model,optim,record,preview,jump=False,racket=False,sole=False):
    """Keep learned actions and Adam moments exactly when adding new inputs."""
    cfg=record['config']
    delta=model.actor[0].in_features-cfg['width']
    experts=model.specialist.count if model.specialist is not None else 0
    old_experts=cfg.get('experts',0)
    old_takeoff=cfg.get('takeoff_expert',False)
    old_run=cfg.get('run_expert',False)
    if old_run and model.run is None:
        raise ValueError('Cannot drop the trained running branch')
    if model.run is not None and not old_takeoff:
        raise ValueError('Resume a jump-trained model before adding running corrections')
    if old_takeoff and (model.takeoff is None or delta or experts!=old_experts):
        raise ValueError('Do not drop a takeoff expert or change its inputs')
    if model.takeoff is not None and not (preview and jump and racket):
        raise ValueError('Takeoff expert needs jump, foot and racket preview channels')
    old_sole=bool(cfg.get('sole',0.))
    add_sole=sole and not old_sole
    if old_sole and not sole:
        raise ValueError('Cannot remove the sole feedback channels')
    if add_sole:
        from .motor_sole import WIDTH as SOLE_WIDTH
        if delta!=SOLE_WIDTH or not (cfg.get('spring') and cfg.get('preview') and
                                     cfg.get('racket') and preview and jump and racket):
            raise ValueError('Add sole sensors to an existing full preview')
    if old_experts and (old_experts!=experts or (delta and not add_sole)):
        raise ValueError('Cannot change or remove existing motor experts')
    if experts and not (preview and jump and racket):
        raise ValueError('Motor experts require foot, jump and racket previews')
    new_jump=jump and not cfg.get('spring',0.)
    from .motor_face import WIDTH
    has_face=bool(cfg.get('racket',0.))
    cues=WIDTH if racket and not has_face else 0
    other=0 if add_sole else delta-cues
    if (other<0 or (other and (not preview or cfg.get('preview',False) and not new_jump))
            or new_jump and cfg.get('preview',False) and other!=8
            or not jump and cfg.get('spring',0.) or not racket and has_face):
        raise ValueError('Incompatible tracking observations')
    def extend_input(weight):
        if add_sole:
            from .motor_experts import GatedCorrection
            n=GatedCorrection.preview
            return torch.cat([torch.nn.functional.pad(weight[:,:-n],(0,delta)),weight[:,-n:]],1)
        if has_face:
            # Earlier features come before the final racket channels.
            return torch.cat([torch.nn.functional.pad(weight[:,:-WIDTH],(0,other)),
                              weight[:,-WIDTH:]],1)
        return torch.nn.functional.pad(weight,(0,delta))
    weights=dict(record['policy'])
    if delta:
        layers=['actor','critic']+(['drive'] if cfg.get('boost',False) else [])
        if old_experts:
            layers.append('specialist.trunk')
        for name in (layer+'.0.weight' for layer in layers):
            weights[name]=extend_input(weights[name])
    expanded=model.drive is not None and not cfg.get('boost',False)
    if model.drive is None and cfg.get('boost',False):
        raise ValueError('Cannot drop the trained motor correction branch')
    history=record['optim']
    added=[]
    if expanded:
        added.append('drive')
    if experts and not old_experts:
        added.append('specialist')
    if model.takeoff is not None and not old_takeoff:
        added.append('takeoff')
    if model.run is not None and not old_run:
        added.append('run')
    if added:
        count=0
        for name in added:
            layer=getattr(model,name)
            weights.update({name+'.'+k:v for k,v in layer.state_dict().items()})
            count+=len(list(layer.parameters()))
        group,=history['param_groups']
        params,=optim.state_dict()['param_groups']
        if group['params']!=params['params'][:-count]:
            raise ValueError('Incompatible motor optimizer')
        history=dict(history,param_groups=[dict(group,params=params['params'])])
    model.load_state_dict(weights)
    optim.load_state_dict(history)
    if delta:
        for key in (model.get_submodule(layer)[0].weight for layer in layers):
            state=optim.state[key]
            for name in ('exp_avg','exp_avg_sq','max_exp_avg_sq'):
                if name in state:
                    state[name]=extend_input(state[name])


class Motion:
    def __init__(self,m,base,source,fit,hand,clip,device='cpu',train=False,align=False,agility=None,
                 preview=False,jump=False,racket=False,task_gain=0.,momentum=False,sole=False):
        self.device=device
        self.hand=hand
        self.base=base
        name=f'point_{clip:03d}'
        self.side=side=provenance(source/(name+'.json'),hand,train)
        file=fit/f'{name}_{side}.npz'
        data=np.load(file)
        x=data['x']
        self.sources=[(file,0,len(x))]
        self.ref=ref=demo(x,50,device=device)
        self.n=len(x)
        self.last=torch.full((self.n,),self.n-1,dtype=torch.long,device=device)
        swap=align and ((side=='near')!=(hand=='left'))
        self.turn=torch.full((self.n,),-1. if swap else 1.,device=device)
        from mjlab.utils.lab_api.math import quat_apply_inverse
        angular=quat_apply_inverse(ref.root_quat_w,ref.root_ang_vel_w)
        self.q=torch.cat([ref.root_pos_w,ref.root_quat_w,ref.joint_pos],1)
        self.v=torch.cat([ref.root_lin_vel_w,angular,ref.joint_vel],1)
        self.steps=torch.tensor([1,3,7,15],device=device)
        self.preview=preview
        if jump and not preview:
            raise ValueError('Jump features require foot previews')
        if preview:
            if agility is None:
                raise ValueError('Stride preview requires foot geometry')
            self.stride_steps=torch.tensor(STRIDE_STEPS,device=device)
        if sole:
            if not (preview and jump and racket):
                raise ValueError('Sole feedback requires the full preview')
            from .motor_sole import Sole
            self.sole=Sole(m,agility.foot_capsules,device)
            self.sole_goals=self.sole.state(self.q,self.v)
        # Residuals are additive 29-dimensional PD targets.
        self.scale=torch.tensor([.29,.20,.31,.31,.31,.20]*2+[.29,.24,.27]+
                                [.49,.36,.46,.48,.35,.25,.25]*2,device=device)
        self.site=m.site('near/sweet_spot').id
        d=mujoco.MjData(m)
        spot,normal,valid,foot=[],[],[],[]
        support=[]
        centres=[]
        if momentum and not jump:
            raise ValueError('Mass tracking requires jump and foot cues')
        if not 0.<=task_gain<=1.5:
            raise ValueError('Invalid task-space gain')
        self.task_gain=task_gain
        if task_gain:
            from .motor_face import arm_jacobian,damped_inverse
            jac=[]
        for i,q in enumerate(self.q.detach().cpu().numpy()):
            d.qpos[:]=q
            mujoco.mj_fwdPosition(m,d)
            if momentum:
                centres.append(d.subtree_com[agility.pelvis].copy())
            if task_gain:
                jac.append(arm_jacobian(m,d,hand))
            spot.append(d.site_xpos[self.site].copy())
            normal.append(d.site_xmat[self.site].reshape(3,3)[:,2].copy())
            if agility is not None:
                centers=d.geom_xpos[agility.foot_capsules].mean(1)
                if preview:
                    support.append(centers.reshape(6))
                foot.append(np.r_[agility.sole_clearance(d),np.linalg.norm(centers[0,:2]-centers[1,:2])])
            if i>=self.n-10: continue
            if all(c.dist>=(-.004 if 0 in m.geom_bodyid[c.geom] else -.0001) for c in d.contact):
                valid.append(i)
        self.valid=torch.tensor(valid,dtype=torch.long,device=device)
        self.bursts=torch.as_tensor(sprint_approach(self.v[:,:2].cpu().numpy(),valid),
                                    dtype=torch.long,device=device)
        if train and len(valid)<8:
            raise ValueError('No valid G1 reset frames')
        self.spot=torch.as_tensor(np.array(spot),dtype=torch.float32,device=device)
        self.axis=torch.as_tensor(np.array(normal),dtype=torch.float32,device=device)
        speed=np.linalg.norm(np.gradient(np.array(spot),axis=0)*50.,axis=-1)
        activity=np.clip((speed-3.)/10.,0.,1.)
        if 'impact' in data:
            activity=np.maximum(activity,data['impact'])
        self.activity=torch.as_tensor(activity,dtype=torch.float32,device=device)
        if racket or task_gain:
            from .motor_face import Face,targets
            self.sensor=Face(m,device)
            if racket:
                self.racket=self.sensor
            if task_gain:
                self.arm_gain=torch.tensor(damped_inverse(jac),device=device,dtype=torch.float32)
            self.face_goals=targets(self.spot,self.axis,self.activity)
        if agility is not None:
            feet=np.asarray(foot)
            weight,launch=takeoff_window(feet[:,:2],valid)
            self.feet=torch.as_tensor(feet,dtype=torch.float32,device=device)
            if preview:
                limbs=torch.as_tensor(np.array(support),device=device,dtype=torch.float32)
                self.markers=torch.cat([self.q[:,:3],self.v[:,:3],limbs,self.spot,
                                        self.feet[:,:2],self.activity[:,None]],1)
            self.jump=torch.as_tensor(weight,dtype=torch.float32,device=device)
            self.launch=torch.as_tensor(launch,dtype=torch.long,device=device)
            if jump:
                from .motor_jump import schedule,cues
                table=schedule(self.q[:,2].cpu().numpy(),feet[:,:2])
                self.phase=torch.as_tensor(table,device=device)
                self.jump_cues=cues(self.phase)
                if momentum:
                    from .motor_momentum import goals
                    plan=goals(centres,table,self.q[:,2].cpu().numpy())
                    self.mass_goal=torch.as_tensor(plan,device=device)

    def extend(self,others):
        """Group training rallies while keeping all look-ahead and resets local."""
        from types import SimpleNamespace
        pool=[self,*others]
        if any(c.hand!=self.hand or c.n<2 or not len(c.valid) for c in pool):
            raise ValueError('Empty motion or inconsistent handedness')
        sizes=[c.n for c in pool]
        ends=np.cumsum(sizes)
        starts=[0,*ends[:-1].tolist()]
        if hasattr(self,'sources'):
            self.sources=[(file,k+j,n) for c,k in zip(pool,starts,strict=True)
                          for file,j,n in c.sources]
        valid=[c.valid+k for c,k in zip(pool,starts,strict=True)]
        self.main_valid=self.valid
        self.valid=torch.cat(valid)
        if hasattr(self,'bursts'):
            self.bursts=torch.cat([c.bursts+k for c,k in zip(pool,starts,strict=True)])
        self.begins=torch.stack([idx[0] for idx in valid])
        self.last=torch.as_tensor(np.repeat(ends-1,sizes),device=self.device)
        fields={name:torch.cat([getattr(c.ref,name) for c in pool])
                for name in vars(self.ref) if name!='motion_ends'}
        self.ref=SimpleNamespace(motion_ends=torch.as_tensor(ends,device=self.device),**fields)
        if hasattr(self,'turn'):
            self.turn=torch.cat([c.turn for c in pool])
        if hasattr(self,'markers'):
            self.markers=torch.cat([c.markers for c in pool])
        if hasattr(self,'sole'):
            self.sole_goals=torch.cat([c.sole_goals for c in pool])
        if hasattr(self,'face_goals'):
            self.face_goals=torch.cat([c.face_goals for c in pool])
        if hasattr(self,'arm_gain'):
            if any(c.task_gain!=self.task_gain for c in pool):
                raise ValueError('All motion clips must use the same arm servo')
            self.arm_gain=torch.cat([c.arm_gain for c in pool])
        if hasattr(self,'phase'):
            self.phase=torch.cat([c.phase for c in pool])
            self.jump_cues=torch.cat([c.jump_cues for c in pool])
        if hasattr(self,'mass_goal'):
            self.mass_goal=torch.cat([c.mass_goal for c in pool])
        if hasattr(self,'feet'):
            self.launch=torch.cat([c.launch+k for c,k in zip(pool,starts,strict=True)])
            self.feet=torch.cat([c.feet for c in pool])
            self.jump=torch.cat([c.jump for c in pool])
        for name in ('q','v','spot','axis','activity'):
            setattr(self,name,torch.cat([getattr(c,name) for c in pool]))
        self.n=sum(sizes)

    def look(self,frame):
        return torch.minimum(frame[:,None]+self.steps,self.last[frame,None])

    def features(self,q,v,frame,base,last,*,with_command=False):
        idx=self.look(frame)
        targets=getattr(self,'command_q',self.q)[idx]
        velocity=getattr(self,'command_v',self.v)
        if hasattr(self,'anticipation'):
            targets[:,:,:2]+=self.anticipation[frame,None]
        x=observation(q,v,targets,velocity[idx],base,last,self.turn[frame])
        if hasattr(self,'sole'):
            from .motor_sole import features
            # Keep all original preview channels at the end for the router.
            x=torch.cat([x,features(q,self.sole.state(q,v),self.sole_goals,frame,self.last)],1)
        if self.preview:
            markers=getattr(self,'command_markers',self.markers)
            x=torch.cat([x,stride_preview(q,v,markers,frame,self.last,self.stride_steps)],1)
        if hasattr(self,'jump_cues'):
            x=torch.cat([x,self.jump_cues[frame]],1)
        if hasattr(self,'sensor'):
            reading=self.sensor.state(q,v)
        if hasattr(self,'racket'):
            from .motor_face import preview
            x=torch.cat([x,preview(q,reading,self.face_goals,frame,self.last,self.racket.steps)],1)
        if with_command and hasattr(self,'arm_gain'):
            from .motor_face import servo
            base=base+servo(self.arm_gain[frame],reading,self.face_goals[frame],self.hand,self.task_gain)
        return (x,base) if with_command else x

    @torch.no_grad()
    def observe(self,q,v,frame,last):
        goal=motion_goal(getattr(self,'command_ref',self.ref),frame,q[:,3:7],q[:,:3])
        base=self.base.decode(state(q,v),self.base.encode('motion',goal))
        return self.features(q,v,frame,base,last,with_command=True)


class Parallel:
    def __init__(self,args):
        import warp as wp
        wp.init()
        device=self.device=torch.device('cuda:0')
        self.worlds=n=args.worlds
        self.stride=args.substeps
        m,d,w=build(args.hand,.02/self.stride)
        if not args.native_bed:
            m.geom('near/strings').solref[:]=[.014,.95]
        m.opt.iterations=60
        m.opt.tolerance=1.e-6
        base=MimicMotor.load(args.base,device)
        self.agility=args.agility
        self.takeoffs=args.takeoffs
        self.braking=args.braking
        self.pursuit=args.pursuit
        self.spring=args.spring
        self.lift=getattr(args,'lift',0.)
        self.racket=args.racket
        self.sole_weight=getattr(args,'sole',0.)
        self.momentum=getattr(args,'momentum',0.)
        self.teacher=None
        self.teacher_start=args.teacher_start
        self.sprints=args.sprints
        self.beginnings=args.beginnings
        opts=dict(train=True,align=args.align,preview=args.preview,jump=bool(args.spring),racket=bool(args.racket),
                  task_gain=getattr(args,'task_gain',0.),
                  momentum=bool(self.momentum),
                  sole=bool(self.sole_weight),
                  agility=w if self.agility or self.takeoffs or args.preview else None)
        self.motion=Motion(m,base,args.source,args.fit,args.hand,args.clip,device,**opts)
        clips=[Motion(m,base,args.source,args.fit,args.hand,j,device,**opts) for j in args.pool]
        clips.extend(Motion(m,base,args.individual,args.individual,args.hand,j,device,**opts)
                     for j in args.extra)
        self.motion.extend(clips)
        if getattr(args,'request_tau',0.) or getattr(args,'request_lead',0.):
            from .motor_turn import condition
            condition(self.motion,args.request_tau,args.request_lead)
        self.priority=None
        self.prioritize=getattr(args,'prioritize',0.)
        if self.prioritize:
            from .motor_curriculum import Priority
            self.priority=Priority(self.motion.last,self.motion.valid)
        self.interval=None
        self.interval_weight=getattr(args,'interval_speed',0.)
        self.sprint_weight=args.stride_speed
        self.step_weight=getattr(args,'swing_step',0.)
        if self.sprint_weight:
            from .motor_sprint import goals
            motion=self.motion
            centres=motion.markers[:,6:12].reshape(-1,2,3)
            self.sprint_goal=goals(motion.q,centres,motion.last)
            if self.step_weight:
                from .motor_step import goals as step_goals
                self.step_goal=step_goals(centres,motion.feet[:,:2],motion.last)
        if getattr(args,'run_offset',0.):
            from .motor_sprint import anticipation
            self.motion.anticipation=anticipation(self.motion.q,self.motion.last,args.run_offset)
        if self.sprints and not len(self.motion.bursts):
            raise ValueError('No safe sprint approaches for this hand')
        if self.takeoffs and not len(self.motion.launch):
            raise ValueError('No eligible pre-jump frames for this hand')
        self.mix=args.mix if clips else 0.
        self.capture_physics(m,d,w)
        if self.interval_weight:
            from .motor_curriculum import Interval
            self.interval=Interval(self.q)
        self.reset(self.age==0)

    def capture_physics(self,m,d,w):
        """Identical MuJoCo Warp stepping for video and dynamics-fit targets."""
        import warp as wp
        import mujoco_warp as mw
        n,device=self.worlds,self.device
        self.stream=wp.stream_from_torch(torch.cuda.current_stream(device))
        with wp.ScopedStream(self.stream):
            self.model=mw.put_model(m)
            self.data=data=mw.put_data(m,d,nworld=n,nconmax=96,njmax=768)
            mw.forward(self.model,data)
            mw.step(self.model,data)
            mw.fwd_kinematics(self.model,data)
        def field(key):
            return wp.to_torch(getattr(data,key))
        self.q,self.v,self.ctrl=field('qpos'),field('qvel'),field('ctrl')
        self.spot=field('site_xpos')[:,self.motion.site]
        self.axis=field('site_xmat')[:,self.motion.site,:,2]
        if self.momentum:
            self.centre=field('subtree_com')[:,w.pelvis]
        if self.agility:
            self.geom_pos=field('geom_xpos')
            self.geom_rot=field('geom_xmat')
            self.capsules=torch.as_tensor(w.foot_capsules,dtype=torch.long,device=device)
            self.size=torch.as_tensor(m.geom_size[w.foot_capsules],dtype=torch.float32,device=device)
        self.clear=(field('qacc_warmstart'),field('time'))
        self.overflow=field('overflow')
        self.mask=int(mw.OverflowType.ALL)^int(mw.OverflowType.ITERATIONS|mw.OverflowType.LS_ITERATIONS)
        self.act=torch.as_tensor(w.a,dtype=torch.long,device=device)
        self.frame=torch.zeros(n,dtype=torch.long,device=device)
        self.age=torch.zeros_like(self.frame)
        self.last=torch.zeros(n,29,device=device)
        self.capture_stream=wp.Stream('cuda:0')
        torch.cuda.synchronize(device)
        with wp.ScopedStream(self.capture_stream):
            with wp.ScopedCapture(device='cuda:0',stream=self.capture_stream,force_module_load=False) as cap:
                for _ in range(self.stride):
                    mw.step(self.model,data)
                mw.fwd_kinematics(self.model,data)
            self.graph=cap.graph

    def reset(self,mask,*,practice=False):
        motion=self.motion
        ix=motion.valid[torch.randint(len(motion.valid),(self.worlds,),device=self.device)]
        if self.mix:
            main=motion.main_valid[torch.randint(len(motion.main_valid),(self.worlds,),device=self.device)]
            ix=torch.where(torch.rand(self.worlds,device=self.device)<self.mix,main,ix)
        # Choose a safe beginning of this same rally on some resets.
        clip=torch.searchsorted(motion.ref.motion_ends,ix,right=True)
        ix=torch.where(torch.rand(self.worlds,device=self.device)<self.beginnings,motion.begins[clip],ix)
        if self.sprints:
            sprint=motion.bursts[torch.randint(len(motion.bursts),(self.worlds,),device=self.device)]
            ix=torch.where(torch.rand(self.worlds,device=self.device)<self.sprints,sprint,ix)
        if self.takeoffs:
            takeoff=motion.launch[torch.randint(len(motion.launch),(self.worlds,),device=self.device)]
            ix=torch.where(torch.rand(self.worlds,device=self.device)<self.takeoffs,takeoff,ix)
        if self.priority is not None:
            draw=self.priority.draw(self.worlds)
            ix=torch.where(torch.rand(self.worlds,device=self.device)<self.prioritize,draw,ix)
        q,v=motion.q[ix],motion.v[ix]
        previous=0.
        if self.teacher is not None and self.teacher_start and not practice:
            # These are ordinary initial states. No expert force or action
            # is ever applied to the student's physics after reset.
            j,x,y,z=self.teacher.starts_at(self.worlds)
            take=(torch.rand(self.worlds,device=self.device)<self.teacher_start)
            ix=torch.where(take,j,ix)
            q=torch.where(take[:,None],x,q)
            v=torch.where(take[:,None],y,v)
            previous=torch.where(take[:,None],z,0.)
        if practice:
            # Keep the normal long-horizon pool unchanged. Short rollouts
            # start before motion, with no assistance after the first tick.
            ix=torch.where(torch.rand(self.worlds,device=self.device)<self.takeoffs,takeoff,sprint)
            q,v=motion.q[ix],motion.v[ix]
            previous=0.
        self.frame=torch.where(mask,ix,self.frame)
        self.age=torch.where(mask,0,self.age)
        self.q.copy_(torch.where(mask[:,None],q,self.q))
        self.v.copy_(torch.where(mask[:,None],v,self.v))
        for a in self.clear:
            a.masked_fill_(mask.reshape(-1,*[1]*(a.ndim-1)),0.)
        self.last=torch.where(mask[:,None],previous,self.last)

    def observe(self):
        return self.motion.observe(self.q,self.v,self.frame,self.last)

    @torch.no_grad()
    def advance(self,command,raw,policy):
        import warp as wp
        z=policy.command(raw)
        r=self.motion
        if self.momentum:
            # The Warp graph updates the kinematic buffers in place.
            start_centre=self.centre.clone()
        if self.racket:
            # No site sample from the preceding point may enter a reset.
            previous=torch.where((self.age==0)[:,None],r.spot[self.frame],self.spot)
        if self.interval is not None:
            self.interval.begin(self.q)
        if self.step_weight:
            previous_feet=self.geom_pos[:,self.capsules].mean(2)
        self.ctrl[:,self.act]=command+r.scale*z
        wp.capture_launch(self.graph,stream=self.stream)
        self.frame=self.frame+1
        self.age=self.age+1
        k=self.frame
        penalty=policy.gain.sqrt() if policy.drive is not None else 1.
        rew,fallen,quality_values=quality(self.q,self.v,r.q[k],r.v[k],self.spot,self.axis,
            r.spot[k],r.axis[k],z/penalty,self.last/penalty,r.activity[k])
        self.tracking=quality_values,fallen
        if self.racket:
            from .motor_face import credit
            # Use identical 20 ms differences for measured and requested speed.
            bonus=credit(self.spot,self.axis,(self.spot-previous)*50.,r.spot[k],r.axis[k],
                         (r.spot[k]-r.spot[k-1])*50.,r.activity[k])
            rew=torch.where(fallen,rew,rew+self.racket*bonus)
        if self.sole_weight:
            from .motor_sole import credit
            bonus=credit(r.sole.state(self.q,self.v),r.sole_goals[k])
            rew=torch.where(fallen,rew,rew+self.sole_weight*bonus)
        if self.pursuit:
            bonus=pursuit_bonus(self.v,r.v[k])
            rew=torch.where(fallen,rew,rew+self.pursuit*bonus)
        if self.sprint_weight:
            from .motor_sprint import credit
            centres=self.geom_pos[:,self.capsules].mean(2)
            bonus=credit(self.q,self.v,centres,r.q[k],self.sprint_goal[k])
            rew=torch.where(fallen,rew,rew+self.sprint_weight*bonus)
        if self.agility:
            feet=foot_state(self.geom_pos,self.geom_rot,self.capsules,self.size)
            if self.step_weight:
                from .motor_step import credit
                step=credit(self.q,centres,previous_feet,feet[:,:2],r.q[k],self.step_goal[k])
                rew=torch.where(fallen|(self.age<=1),rew,rew+self.step_weight*step)
            bonus=agility_bonus(self.q,self.v,r.q[k],r.v[k],feet,r.feet[k],r.jump[k])
            rew=torch.where(fallen,rew,rew+self.agility*bonus)
            if self.spring:
                from .motor_jump import credit
                bonus=credit(self.q,self.v,feet,r.q[k],r.phase[k])
                rew=torch.where(fallen,rew,rew+self.spring*bonus)
            if self.momentum:
                from .motor_momentum import credit
                bonus=credit(self.centre,start_centre,feet,r.mass_goal[k])
                # On the first step the previous COM was in another episode.
                rew=torch.where(fallen|(self.age<=1),rew,rew+self.momentum*bonus)
                if self.lift:
                    from .motor_takeoff import impulse
                    bonus=impulse(self.centre,start_centre,feet,r.mass_goal[k],r.phase[k])
                    rew=torch.where(fallen|(self.age<=1),rew,rew+self.lift*bonus)
        if self.braking:
            bonus=intercept_bonus(self.q,self.v,r.q[k],r.v[k],r.activity[k])
            rew=torch.where(fallen,rew,rew+self.braking*bonus)
        if self.interval is not None:
            bonus=self.interval.finish(self.q,r.q,k,self.age)
            rew=torch.where(fallen,rew,rew+self.interval_weight*bonus)
        if self.priority is not None:
            from .motor_curriculum import difficulty
            score=difficulty(self.q,self.v,r.q[k],r.v[k],quality_values,r.activity[k],fallen)
            self.priority.observe(k,score)
        done=fallen|(k>=r.last[k])
        self.bursts=burst_stats(self.v,r.v[k],fallen)
        self.last=z
        limits=self.overflow.ne(0)
        broken=(self.overflow & self.mask).ne(0)
        metrics=torch.cat([quality_values.mean(0),torch.stack([rew.mean(),fallen.float().mean(),
                    self.age.float().mean(),limits.float().sum(),broken.float().sum()])])
        self.reset(done)
        return rew,done,metrics


class SaveOnStop:
    """Finish one atomic update and save it on a request to stop."""
    reason=None

    @property
    def requested(self):
        return self.reason is not None

    def __enter__(self):
        self.reason=None
        self.previous=signal.signal(signal.SIGTERM,self.request)
        return self

    def request(self,signum,frame):
        self.reason=signum

    def __exit__(self,*exc):
        signal.signal(signal.SIGTERM,self.previous)


def train(args,stop=None):
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('high')
    args.out.mkdir(exist_ok=False,parents=True)
    env=Parallel(args)
    obs,base=env.observe()
    width=obs.shape[1]
    model=Residual(width,boost=args.boost,experts=args.experts,
                   takeoff=args.takeoff_expert,run=args.run_expert).to(env.device)
    if args.run_expert:
        model.isolate_run()
    elif args.takeoff_expert:
        model.isolate_takeoff()
    optim=torch.optim.Adam(model.parameters(),lr=args.lr,fused=True)
    start=0
    if args.resume:
        state=torch.load(args.resume,map_location=env.device,weights_only=True)
        if (state['config']['hand']!=args.hand or state['config']['base']!=str(args.base)
                or state['config']['clip']!=args.clip):
            raise ValueError('Resume requires the same base, hand and training clip')
        restore_residual(model,optim,state,args.preview,jump=bool(args.spring),racket=bool(args.racket),
                         sole=bool(args.sole))
        for group in optim.param_groups:
            group['lr']=args.lr
        start=state['iteration']
        torch.cuda.set_rng_state(state['rng'].cpu())
    cfg=json.loads(json.dumps(vars(args),default=str))
    from .motor_counts import decisions
    initial_count=decisions(state['config'],start) if start else 0
    cfg['initial_decisions']=initial_count
    if env.priority is not None and args.resume and state.get('sampling') is not None:
        keys=('source','fit','clip','hand','pool','individual','extra')
        if all(cfg.get(k)==state['config'].get(k) for k in keys):
            env.priority.restore(state['sampling'])
    teacher=None
    if args.teachers:
        from .motor_distill import Supervision
        teacher=env.teacher=Supervision(env.motion,args.teachers,model.gain,args.out,
                                      args.teacher_weight,args.teacher_jitter)
        cfg.update(teacher_stats={key:teacher.info[key] for key in ('samples','clips','full')})
    cfg.update(device=torch.cuda.get_device_name(),width=width,initial=start,
               frames=env.motion.n,valid_states=len(env.motion.valid),
               sprint_states=len(env.motion.bursts))
    if hasattr(env.motion,'launch'):
        cfg.update(pre_jump_states=len(env.motion.launch),
                   jump_ticks=int((env.motion.jump>.5).sum().item()))
    if env.step_weight:
        cfg['swing_ticks']=int((env.step_goal[:,:,0].amax(1)>.25).sum())
        if not cfg['swing_ticks']:
            raise ValueError('No travelling steps in the selected references')
    if args.spring:
        cfg.update(launch_ticks=int((env.motion.phase[:,0]>.5).sum().item()))
        if not cfg['launch_ticks']:
            raise ValueError('No reference for powered takeoff')
    (args.out/'config.json').write_text(json.dumps(cfg,indent=2))
    begin=monotonic()
    for j in range(1,args.iterations+1):
        iteration=j+start
        batch=[]
        bursts=[]
        with torch.no_grad():
            for _ in range(args.horizon):
                mu,std,v=model(obs)
                u=mu+std*torch.randn_like(mu)
                logp=log_probability(u,mu,std)
                r,done,metrics=env.advance(base,u,model)
                bursts.append(env.bursts)
                batch.append((obs,u,logp,v,r,done,metrics))
                obs,base=env.observe()
            X,U,P,V,R,D,scores=(torch.stack(a) for a in zip(*batch))
            if scores[:,-1].any() or not torch.isfinite(scores).all():
                raise RuntimeError(f'Invalid Warp transition, statistics {scores.mean(0)}')
            gae=finish_rollout(env,iteration,args.practice,args.period,
                               R,V,D,model(obs)[2],args.gamma)
            if args.practice:
                obs,base=env.observe()
            if env.priority is not None:
                env.priority.refresh()
        if teacher is not None:
            teacher.prepare()
        auxiliary=teacher
        if getattr(args,'run_kl',0.):
            from .motor_step import Anchor
            auxiliary=Anchor(X.flatten(0,1),args.run_kl,teacher)
        stats=update(model,optim,X.flatten(0,1),U.flatten(0,1),P.flatten(),V.flatten(),
                     gae.flatten(),epochs=args.epochs,batch_size=args.batch,max_kl=.027,
                     auxiliary=auxiliary)
        if auxiliary is not teacher:
            stats['run_kl']=auxiliary.mean_kl()
        if teacher is not None:
            stats.update(teacher.stats())
        interrupted=stop is not None and stop.requested
        if j==1 or j%args.log==0 or j==args.iterations or interrupted:
            elapsed=monotonic()-begin
            count=args.worlds*args.horizon
            stats.update(summarize(torch.stack(bursts)))
            if model.specialist is not None:
                with torch.no_grad():
                    stats['routing']=model.specialist.route(X[-1]).mean(0).tolist()
            if env.priority is not None:
                stats['sampling_effective_fraction']=float(env.priority.effective())
            total=None if initial_count is None else initial_count+count*j
            row=dict(iteration=iteration,decisions=total,new_decisions=count*j,elapsed_s=elapsed,
                     sps=int(j*count/elapsed),**dict(zip(('xy','spot','axis','joints','height','reward',
                     'fail_rate','age','limited','overflow'),scores.mean(0).tolist(),strict=True)),**stats)
            message=json.dumps(row,allow_nan=False)
            print(message,flush=True)
            with (args.out/'train.jsonl').open('a') as f:
                print(message,file=f)
        if iteration%args.every==0 or j==args.iterations or interrupted:
            file=args.out/f'residual_{iteration:05d}.pt'
            temp=file.with_suffix('.tmp')
            torch.save(dict(policy=model.state_dict(),optim=optim.state_dict(),config=cfg,
                            sampling=env.priority.state() if env.priority is not None else None,
                            iteration=iteration,rng=torch.cuda.get_rng_state()),temp)
            temp.replace(file)
            if interrupted:
                print('Saved on stop',stop.reason,file,flush=True)
                raise SystemExit(128+stop.reason)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('source','fit','base','out'):
        p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--hand',choices=('left','right'),required=True)
    p.add_argument('--clip',type=int,default=71)
    p.add_argument('--pool',type=int,nargs='*',default=[])
    p.add_argument('--individual',type=Path,help='Optional verified single-player motion directory')
    p.add_argument('--extra',type=int,nargs='+',default=[])
    p.add_argument('--align',action='store_true',help='Rotate residual court features after a change of ends')
    p.add_argument('--preview',action='store_true',help='Add body-relative support and braking cues up to 0.9 s')
    p.add_argument('--sole',type=float,default=0.,help='Use heel and forefoot feedback plus ground and slip rewards')
    p.add_argument('--braking',type=float,default=0.,help='Reward for closing the gap and braking near impact')
    p.add_argument('--beginnings',type=float,default=.08,help='Reset fraction at clip starts before takeoff sampling')
    p.add_argument('--mix',type=float,default=.28,help='Extra reset probability on primary clip')
    p.add_argument('--seed',type=int,default=261216)
    p.add_argument('--worlds',type=int,default=4096)
    p.add_argument('--iterations',type=int,default=120)
    p.add_argument('--epochs',type=int,default=3)
    p.add_argument('--substeps',type=int,default=10)
    p.add_argument('--native-bed',action='store_true')
    p.add_argument('--agility',type=float,default=0.,help='Stride, takeoff and landing reward weight')
    p.add_argument('--prioritize',type=float,default=0.,
                   help='Fraction of resets starting before difficult actions in the same rally')
    p.add_argument('--interval-speed',type=float,default=0.,
                   help='Reward tracking the reference displacement over 240 ms')
    p.add_argument('--spring',type=float,default=0.,help='Add phase and velocity targets during takeoff and recovery')
    p.add_argument('--momentum',type=float,default=0.,help='Track whole-body COM and momentum through foot contacts')
    p.add_argument('--racket',type=float,default=0.,help='Enable face feedback and weight racket tracking')
    p.add_argument('--task-gain',type=float,default=0.,help='Bounded shoulder to wrist task-space feedback')
    p.add_argument('--boost',action='store_true',help='Use an additional high-amplitude motor head')
    p.add_argument('--request-tau',type=float,default=0.,help='Smooth planar motor commands, in seconds')
    p.add_argument('--request-lead',type=float,default=0.,help='Planar feedforward, in seconds')
    p.add_argument('--run-offset',type=float,default=0.,
                   help='Seconds of translation lead in the residual policy input only')
    p.add_argument('--experts',type=int,default=0,help='Preview-routed whole-body correction heads')
    p.add_argument('--practice',type=float,default=0.,help='Fraction of short sprint and jump rollouts')
    p.add_argument('--period',type=int,default=3,help='Rollouts per practice window')
    p.add_argument('--takeoff-expert',action='store_true',
                   help='Freeze the resumed motion policy and train a jump-specific correction')
    p.add_argument('--run-expert',action='store_true',
                   help='Train a bounded running correction on a frozen jump policy')
    p.add_argument('--run-kl',type=float,default=0.,
                   help='Penalty for changing the frozen gait outside the running correction')
    p.add_argument('--swing-step',type=float,default=0.,
                   help='Track lift and speed of each moving foot while the other supports')
    p.add_argument('--lift',type=float,default=0.,help='Reachable apex and landing reward')
    p.add_argument('--teachers',type=Path,nargs='+',help='50 Hz solved training examples')
    p.add_argument('--teacher-start',type=float,default=0.,help='Fraction of resets on solved states')
    p.add_argument('--teacher-weight',type=float,default=.55,help='PD auxiliary loss coefficient')
    p.add_argument('--teacher-jitter',type=float,default=1.,help='Local feedback augmentation scale')
    p.add_argument('--sprints',type=float,default=0.,help='Resets ahead of sustained acceleration')
    p.add_argument('--stride-speed',type=float,default=0.,
                   help='Longitudinal speed, braking and step timing reward')
    p.add_argument('--pursuit',type=float,default=0.,help='Direction and speed tracking weight')
    p.add_argument('--takeoffs',type=float,default=0.,help='Probability of resetting on a jump approach')
    p.add_argument('--horizon',type=int,default=32)
    p.add_argument('--batch',type=int,default=8192)
    p.add_argument('--lr',type=float,default=.00019)
    p.add_argument('--gamma',type=float,default=.985)
    p.add_argument('--resume',type=Path)
    p.add_argument('--every',type=int,default=30)
    p.add_argument('--log',type=int,default=5)
    args=p.parse_args()
    if not 0.<=args.lift<=20. or (args.lift and not args.momentum):
        p.error('Require a lift reward in [0,20] and COM tracking when positive')
    if args.run_expert and not (args.takeoff_expert and args.sprints and args.stride_speed):
        p.error('Running expert requires a takeoff expert, sprint sampling and stride reward')
    if not 0.<=args.run_kl<=.1 or (args.run_kl and not args.run_expert):
        p.error('A running KL penalty in (0,.1] requires --run-expert')
    if not 0.<=args.swing_step<=12. or (args.swing_step and not (
            args.agility and args.stride_speed and args.preview)):
        p.error('Step credit needs agility, preview and stride speed, with weight at most 12')
    if args.takeoff_expert and not (args.resume and args.boost and args.preview and
                                    args.spring and args.racket and args.takeoffs):
        p.error('Resume a full-range motion policy with jump, racket and takeoff sampling')
    if not 0.<=args.sole<=10. or (args.sole and not (args.preview and args.spring and args.racket)):
        p.error('Use --preview --spring --racket with a sole weight in [0,10]')
    if args.experts and not (2<=args.experts<=8 and args.boost and args.preview and
                             args.spring and args.racket):
        p.error('Use 2 to 8 motor experts with --boost --preview --spring and --racket')
    if (not 0.<=args.practice<=1. or args.period<1 or
            (args.practice and not (args.sprints and args.takeoffs))):
        p.error('Practice needs both sprint and takeoff starts and a positive period')
    if not 0.<=args.prioritize<=1. or not 0.<=args.interval_speed<=10.:
        p.error('Use a priority fraction in [0,1] and interval speed weight in [0,10]')
    if not np.isfinite(args.momentum) or args.momentum<0. or (args.momentum and not args.spring):
        p.error('Momentum tracking requires --spring and a finite nonnegative coefficient')
    if not np.isfinite(args.racket) or args.racket<0.:
        p.error('Use a finite nonnegative racket weight')
    if not 0.<=args.task_gain<=1.5:
        p.error('Use an arm feedback gain in [0,1.5]')
    if not 0.<=args.stride_speed or (args.stride_speed and (not args.agility or not args.preview)):
        p.error('Stride speed reward requires --preview and --agility')
    if ((args.teachers and not args.boost) or (args.teacher_start and not args.teachers)
            or not 0.<=args.teacher_start<=1. or not 0.<=args.teacher_jitter<=2.
            or not 0.<=args.teacher_weight):
        p.error('Teacher supervision requires --boost, eligible clips and valid coefficients')
    if args.clip in args.pool or len(set(args.pool))!=len(args.pool) or not 0.<=args.mix<=1.:
        p.error('Training rally IDs must be distinct and mix must be in [0, 1]')
    if (bool(args.individual)!=bool(args.extra) or len(set(args.extra))!=len(args.extra)
            or set(args.extra).intersection([args.clip,*args.pool])):
        p.error('Each additional individual training window must be unique and have a source')
    if args.agility<0. or not 0.<=args.takeoffs<=1.:
        p.error('Invalid footwork reward or reset probability')
    if not 0.<=args.spring or (args.spring and (not args.preview or not args.agility)):
        p.error('Jump shaping requires --preview and --agility')
    if not 0.<=args.sprints<=1. or args.pursuit<0.:
        p.error('Invalid sprint reset probability or speed reward')
    if not 0.<=args.beginnings<=1. or not 0.<=args.braking:
        p.error('Invalid start probability or braking reward')
    with SaveOnStop() as stop:
        train(args,stop)


if __name__=='__main__':
    main()
