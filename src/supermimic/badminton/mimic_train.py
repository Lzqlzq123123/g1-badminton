"""Local SuperMimic GenCoord updates with independently retained checkpoints."""
import argparse
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
from time import monotonic

import torch


def tracking_spec(hand):
    """No shuttle is present in the motor curriculum. Use compliant contact
    with the robot for the training string bed, retaining shape and inertia.
    The gameplay model and the independent motor test use the original bed.
    """
    from .scene import racket_g1_spec
    spec=racket_g1_spec(hand)
    spec.geom('strings').solref=[.014,.95]
    return spec


def court_reward(bodies,ref,ref_velocity):
    """Differentiable stance, limb and vertical impulse terms for G1.

    Use a sole-centre proximity surrogate in the learned world model.
    The independent evaluation uses contact forces and material-point slips.
    """
    p,rot,v,w=bodies
    feet=rot[:,3:7:3]
    offset=feet[...,0]*.029-feet[...,2]*.035
    contact=p[:,3:7:3]+offset
    tangent=v[:,3:7:3]+torch.linalg.cross(w[:,3:7:3],offset)
    close=torch.sigmoid((.015-contact[...,2].detach())/.010)
    skate=1.-(1.+tangent[...,:2].square().sum(-1)/.36).rsqrt()
    relative=p-p[:,:1]-(ref-ref[:,:1])
    foot=((relative[:,3:7:3]/.18).square().sum(-1)+1.).rsqrt().mean(1)
    reach=((relative[:,10:14:3]/.24).square().sum(-1)+1.).rsqrt().mean(1)
    stance=(((p[:,0,2]-ref[:,0,2])/.095).square()+1.).rsqrt()
    lift=(((v[:,0,2]-ref_velocity[:,0,2])/1.12).square()+1.).rsqrt()
    return (1.15*foot+.82*reach+.78*stance+.55*lift-.80*(skate*close).sum(1))


def pursuit(bodies,ref,ref_velocity):
    # Maintain a useful gradient after a long reversal, even when the
    # sweet spot is too far away for a narrow accuracy kernel to respond.
    p,_,v,_=bodies
    lag=p[:,0,:2]-ref[:,0,:2]
    drift=v[:,0,:2]-ref_velocity[:,0,:2]
    d=(.09**2+lag.square().sum(-1)).sqrt()-.09
    speed=(.47**2+drift.square().sum(-1)).sqrt()-.47
    return 2.8/(1.+d/.85)+1.9/(1.+speed/1.2)+3.6/(1.+d/3.6)


def chase_reward(bodies,ref,ref_velocity):
    return court_reward(bodies,ref,ref_velocity)+pursuit(bodies,ref,ref_velocity)


def racket_reward(bodies,ref,ref_velocity,orientation,reference_spin,wrist,weight=1.):
    """Rigid wrist-to-string transform, in the court frame and in metres.

    Position tracking has a wide capture region and a much sharper finishing
    term. Angular velocity contributes through the lever arm to the actual
    surface speed. Fast reference swings receive extra weight.
    """
    from mjlab.utils.lab_api.math import matrix_from_quat
    p,R,v,w=bodies
    def features(pos,rot,vel,spin):
        offset=rot[:,:,0]*.075+rot[:,:,2]*.525
        return pos+offset,rot[:,:,0],vel+torch.linalg.cross(spin,offset)
    here,n,u=features(p[:,wrist],R[:,wrist],v[:,wrist],w[:,wrist])
    goal,N,U=features(ref[:,wrist],matrix_from_quat(orientation[:,wrist]),
                      ref_velocity[:,wrist],reference_spin[:,wrist])
    def near(diff,r):
        return (1.+(diff/r).square().sum(-1)).rsqrt()
    error=here-goal
    stance=p[:,0]-ref[:,0]
    speed=U.square().sum(-1,keepdim=True)
    activity=1.-.61/(1.+speed[:,0]/21.)
    contact=1.6*near(error,.39)+2.2*near(error,.108)
    contact+=.86*near(error-stance,.205)+.84*near(n-N,.43)
    contact+=1.21*near(u-U,2.24+.16*(speed+1.).sqrt())
    return weight*(activity*contact+1.56*near(stance,.21))


def settings(velocity):
    from supermimic.runners.supermimic_runner import SuperMimicRunnerCfg
    from supermimic.tasks.task_spec import TasksCfg,VelocityTaskCfg
    if not 0.<velocity<1.:
        raise ValueError('Both tasks need non-empty slots')
    return SuperMimicRunnerCfg(
        slot_mix={"motion":1.-velocity,"velocity":velocity},
        dynamics_hidden_dims=(1024,1024,1024),
        actor_hidden_dims=(1024,512,256),
        tasks=TasksCfg(velocity=VelocityTaskCfg(lin_vel_x_range=(-2.25,4.5),
            lin_vel_y_range=(-2.8,2.8),ang_vel_z_range=(-4.5,4.5),window_frames=1,
            command_noise=(.18,.16,.3))),
        sampling_mode='uniform',buffer_size=512)


def optimizers(r):
    return [*r.world_model_learner.optimizers,*r.policy_learner.actor_optimizers,
            *r.policy_learner.critic_optimizers]


def save(r,folder,step,updates,meta):
    path=folder/f'mimic_{step:06d}.pt'
    if path.exists():
        raise FileExistsError(path)
    tmp=path.with_suffix('.part')
    bundle=dict(meta=meta,step=step,updates=updates,world=r._wm.bundle(),
        actor=r.policy_learner.actor.state_dict(),critic=r.policy_learner.critic.state_dict(),
        optimizers=[o.state_dict() for o in optimizers(r)],cpu_rng=torch.get_rng_state(),
        cuda_rng=torch.cuda.get_rng_state())
    torch.save(bundle,tmp)
    tmp.replace(path)


def widen_motion(x,fill):
    """Leave the old controller invariant until position weights are updated."""
    assert x.shape[-1]==640
    middle=x.new_full((*x.shape[:-1],30),fill)
    return torch.cat([x[...,:580],middle,x[...,580:]],-1)


def enable_spatial(data):
    actor=data['actor']
    for key in ('encoders.motion.0.weight','goal_normalizers.motion._mean',
                'goal_normalizers.motion._var','goal_normalizers.motion._std'):
        actor[key]=widen_motion(actor[key],float(key.endswith(('_var','_std'))))
    for opt in data['optimizers']:
        for state in opt['state'].values():
            for key,val in state.items():
                if torch.is_tensor(val) and val.shape==actor['encoders.motion.0.weight'][:,:640].shape:
                    state[key]=widen_motion(val,0.)


def restore(r,path):
    data=torch.load(path,map_location=r.device,weights_only=True)
    if r.cfg.spatial_tracking and not data['meta']['runner'].get('spatial_tracking',False):
        enable_spatial(data)
    r._wm.load_bundle(data['world'])
    r.policy_learner.actor.load_state_dict(data['actor'])
    r.policy_learner.critic.load_state_dict(data['critic'])
    for optimizer,state in zip(optimizers(r),data['optimizers'],strict=True):
        optimizer.load_state_dict(state)
    torch.set_rng_state(data['cpu_rng'].cpu())
    torch.cuda.set_rng_state(data['cuda_rng'].cpu())
    return data['step'],data['updates']


def train(args):
    import warp as wp
    from mujoco_warp import OverflowType
    from supermimic.runners.supermimic_runner import SuperMimicRunner,Ratio,sample_start
    from supermimic.scripts.train import TrainConfig,create_env,setup_device
    from supermimic.utils.helpers import extract_action_scale_offset
    task='SuperMimic-GenCoord-G1'
    torch.set_num_threads(1)
    device=setup_device('cuda:0')
    torch.manual_seed(args.seed)
    args.out.mkdir(parents=True,exist_ok=False)
    cfg=settings(args.velocity)
    cfg.spatial_tracking=args.spatial
    cfg.policy.horizon=args.horizon
    cfg.policy.batch_size=args.batch
    cfg.wm.num_batches=args.wm_batches
    cfg.replay_ratio=args.ratio
    cfg.max_iterations=args.steps
    ec=TrainConfig.from_task(task).env
    if args.hand:
        from dataclasses import replace
        from functools import partial
        from .scene import racket_g1_spec,g1
        robot=ec.scene.entities['robot']
        robot.spec_fn=partial(racket_g1_spec if args.native_bed else tracking_spec,args.hand)
        robot.collisions=(replace(g1.FULL_COLLISION,disable_other_geoms=False),)
    ec.seed=args.seed
    ec.commands['motion'].motion_file=str(args.bank.resolve())
    ec.commands['motion'].sampling_mode=cfg.sampling_mode
    ec.sim.njmax=768
    ec.sim.nconmax=96
    if args.hand:
        ec.sim.contact_sensor_maxmatch=1024
        # String-bed contacts are substantially faster than shoe contacts.
        # Keep the 50 Hz controller while also resolving the compliant racket.
        ec.sim.mujoco.timestep=.02/args.substeps
        ec.decimation=args.substeps
        ec.commands['motion'].pose_range={'yaw':(-.08,.08)}
        ec.commands['motion'].joint_position_range=(0.,0.)
        ec.commands['motion'].velocity_range={}
        from .mimic_reset import CheckedMotionCfg
        ec.commands['motion']=CheckedMotionCfg.from_original(ec.commands['motion'])
    ec.sim.mujoco.iterations=75 if args.hand else 40
    ec.sim.mujoco.ls_iterations=50
    ec.sim.mujoco.tolerance=1.e-6
    env=create_env(ec,args.worlds,device)
    try:
        r=SuperMimicRunner(env,cfg,task,registry_name=None,device=device)
        if args.court:
            names=ec.commands['motion'].body_names
            expected=['pelvis','left_ankle_roll_link','right_ankle_roll_link',
                      'left_wrist_yaw_link','right_wrist_yaw_link']
            assert [names[k] for k in (0,3,6,10,13)]==expected
            r._representation.supplemental_reward=chase_reward if args.pursuit else court_reward
            r.wm_env.max_step_reward+=(3.30+8.3*args.pursuit)*env.unwrapped.step_dt
        if args.racket:
            if not args.hand or not args.court:
                raise ValueError('Racket tracking requires a hand and the court tracking task')
            r._representation.implement_reward=partial(racket_reward,wrist=10 if args.hand=='left' else 13,
                                                       weight=args.racket_weight)
            r.wm_env.max_step_reward+=8.27*args.racket_weight*env.unwrapped.step_dt
        action_scale,action_offset=extract_action_scale_offset(env)
        assert env.num_actions==29 and r.motion.fps==50 and abs(env.unwrapped.step_dt-.02)<1e-6
        start=updates=0
        if args.resume:
            start,updates=restore(r,args.resume)
        if args.actor_lr:
            for optimizer in r.policy_learner.actor_optimizers:
                for group in optimizer.param_groups:
                    group['lr']=args.actor_lr
        meta=json.loads(json.dumps(dict(task=task,args=vars(args),runner=asdict(cfg),
            actions=env.num_actions,sensor=r._representation.rep_state_dim,
            scale=action_scale.tolist(),offset=action_offset.tolist(),
            joints=r.motion.fk.joint_names,frames=r.motion.time_step_total,
            clips=len(r.motion.motion_names),initial_step=start,initial_updates=updates,
            device=torch.cuda.get_device_name(),dt=env.unwrapped.step_dt,
            manifest=sha256((args.bank/'manifest.jsonl').read_bytes()).hexdigest()),default=str))
        (args.out/'config.json').write_text(json.dumps(meta,indent=2))
        env.reset()
        r._seed_sim_history()
        flags=wp.to_torch(env.unwrapped.sim.wp_data.overflow)
        limits=int(OverflowType.ITERATIONS|OverflowType.LS_ITERATIONS)
        ratio=Ratio(env.num_envs*cfg.replay_ratio/(cfg.wm.num_batches*cfg.wm.batch_size*cfg.wm.horizon))
        start_time=monotonic()
        losses={}
        print('Tracking',meta['clips'],meta['frames'],env.num_envs,meta['actions'],flush=True)
        for step in range(start+1,start+args.steps+1):
            r.step()
            if (flags & ~limits).any():
                modes=[OverflowType(int(value)).name for value in flags.unique().tolist() if int(value)&~limits]
                raise RuntimeError(f'Warp capacity exceeded at step {step}: {modes}')
            for _ in range(ratio(step-start-1)):
                if r.replay_buffer.num_transitions<cfg.wm.horizon:
                    continue
                batches=(r.replay_buffer.sample(cfg.wm.horizon,cfg.wm.batch_size) for _ in range(cfg.wm.num_batches))
                starts=(sample_start(r.replay_buffer,cfg.history_length,cfg.policy.batch_size)
                        for _ in range(cfg.policy.num_batches))
                losses.update(r.world_model_learner.update(batches))
                losses.update(r.policy_learner.update(starts))
                updates+=1
            if step%args.log==0 or step in (start+1,start+args.steps):
                mean=lambda a:sum(a)/max(len(a),1)
                out=dict(step=step,updates=updates,decisions=env.num_envs*step,wall_s=monotonic()-start_time,
                    max_joint_rate=float(env.unwrapped.scene['robot'].data.joint_vel.abs().amax()),
                    solver_limited_worlds=int((flags&limits).ne(0).sum()),
                    episode_return=float(mean(r.logger.rewbuffer)),episode_steps=float(mean(r.logger.lenbuffer)),
                    **{k:float(v.mean()) for k,v in losses.items()})
                if not torch.isfinite(env.unwrapped.scene['robot'].data.joint_pos).all():
                    raise RuntimeError('Invalid G1 physics')
                r.logger.ep_extras.clear()
                line=json.dumps(out,allow_nan=False)
                print(line,flush=True)
                with (args.out/'steps.jsonl').open('a') as f:
                    print(line,file=f)
            if step%args.every==0 or step==start+args.steps:
                save(r,args.out,step,updates,meta)
    finally:
        env.close()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',required=True,type=Path)
    p.add_argument('--bank',required=True,type=Path)
    p.add_argument('--resume',type=Path)
    p.add_argument('--seed',type=int,default=26121692)
    p.add_argument('--worlds',type=int,default=4096)
    p.add_argument('--steps',type=int,default=8000)
    p.add_argument('--horizon',type=int,default=16)
    p.add_argument('--batch',type=int,default=4096)
    p.add_argument('--ratio',type=int,default=12)
    p.add_argument('--wm-batches',type=int,default=6)
    p.add_argument('--log',type=int,default=20)
    p.add_argument('--every',type=int,default=500)
    p.add_argument('--velocity',type=float,default=.32)
    p.add_argument('--spatial',action='store_true')
    p.add_argument('--court',action='store_true')
    p.add_argument('--racket',action='store_true')
    p.add_argument('--racket-weight',type=float,default=1.)
    p.add_argument('--pursuit',action='store_true')
    p.add_argument('--actor-lr',type=float)
    p.add_argument('--hand',choices=['left','right'])
    p.add_argument('--native-bed',action='store_true')
    p.add_argument('--substeps',type=int,default=20)
    train(p.parse_args())


if __name__=='__main__':
    main()
