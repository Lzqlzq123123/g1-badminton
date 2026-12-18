"""Evaluate uninterrupted 50 Hz SuperMimic tracking on the racket-equipped G1.

A video supplies goals and the first free-joint state. From that point on the
only simulation inputs are the 29 PD set points. No resets on individual shots.
"""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation
import torch

from supermimic.representations import (
    assemble_anchor_window, motion_anchor_window, motion_goal_window,
)

from .mimic_bank import convert
from .mimic_motor import build, events, MimicMotor


def sampled_path(item, fps=50):
    from scipy.interpolate import CubicHermiteSpline
    t=item['t']
    grid=np.arange(int(np.floor((t[-1]-t[0])*fps+1.e-9))+1)/fps+t[0]
    return CubicHermiteSpline(t,item['x'],item['v'])(grid)


def video_arrays(x, fps):
    if x.ndim != 2 or x.shape[1] != 35:
        raise ValueError("Expected XYZ, roll pitch yaw and 29 G1 joints")
    rows = np.column_stack([x[:, :3], Rotation.from_euler('xyz', x[:, 3:6]).as_quat(), x[:, 6:]])
    values = convert(rows, fps)
    values['root_pos_w'][:, :2] += x[0, :2]
    return values


def demo(x, fps, device='cpu'):
    items = video_arrays(x, fps)
    count = len(items['root_pos_w'])
    return SimpleNamespace(motion_ends=torch.tensor([count], device=device),
                           **{k: torch.as_tensor(a, device=device) for k, a in items.items()})


def initial(ref, i):
    def frame(name):
        return getattr(ref, name)[i].detach().cpu().double().numpy()
    quat = frame('root_quat_w')
    quat /= np.linalg.norm(quat)
    omega = Rotation.from_quat(quat, scalar_first=True).inv().apply(frame('root_ang_vel_w'))
    q = np.r_[frame('root_pos_w'), quat, frame('joint_pos')]
    v = np.r_[frame('root_lin_vel_w'), omega, frame('joint_vel')]
    return q, v


def motion_goal(ref, t, quat, measured_position=None):
    content = motion_goal_window(ref, t)
    pos, rot = motion_anchor_window(ref, t)
    if measured_position is not None:
        rel, ori = assemble_anchor_window(measured_position, quat, pos, rot)
        return torch.cat([content, rel, ori], 1)
    _, ori = assemble_anchor_window(pos[:, 0], quat, pos, rot)
    return torch.cat([content, ori], 1)


@torch.no_grad()
def track(scene, net, ref, start=0, stop=None, residual=None):
    m, d, mot = scene
    stop = min(len(ref.joint_pos), stop or len(ref.joint_pos))
    if not 0 <= start < stop - 1:
        raise ValueError('Too few reference frames')
    substeps = round(.02 / m.opt.timestep)
    assert abs(substeps * m.opt.timestep - .02) < 1e-8
    spot = m.site('near/sweet_spot').id
    mujoco.mj_resetData(m, d)
    d.qpos[:], d.qvel[:] = initial(ref, start)
    d.ctrl[mot.a] = d.qpos[mot.q]
    mujoco.mj_forward(m, d)
    steps = []
    failed = False
    prev = torch.zeros((1,29))
    command_ref=ref if residual is None else getattr(residual[0],'command_ref',ref)
    for i in range(start, stop):
        x = mot.inputs(d)
        failed = bool(x[0, 0] < .34 or x[0, 3] > -.25)
        attitude = torch.as_tensor(d.qpos[None, 3:7], dtype=torch.float32)
        root = torch.as_tensor(d.qpos[None, :3], dtype=torch.float32) if net.spatial else None
        goal = motion_goal(command_ref, torch.tensor([i]), attitude, root)
        command = net.decode(x, net.encode('motion', goal))
        if residual is not None:
            motion,policy = residual
            q = torch.tensor(d.qpos[None],dtype=torch.float32)
            v = torch.tensor(d.qvel[None],dtype=torch.float32)
            obs,command = motion.features(q,v,torch.tensor([i]),command,prev,with_command=True)
            prev = policy.predict(obs)
            command = command + motion.scale*prev
        target = command[0].numpy()
        if not np.isfinite(target).all():
            raise FloatingPointError('Nonfinite policy output')
        d.ctrl[mot.a] = target
        steps.append(dict(q=d.qpos.copy(), v=d.qvel.copy(), ctrl=target,
                          normal=d.site_xmat[spot].reshape(3,3)[:,2].copy(),
                          load=mot.loads(d), clearance=mot.sole_clearance(d),
                          spot=d.site_xpos[spot].copy(), index=i))
        if failed or i + 1 == stop:
            break
        mujoco.mj_step(m, d, nstep=substeps)
        if any(w.number for w in d.warning):
            raise RuntimeError(f'MuJoCo warning at frame {i}')
        mujoco.mj_forward(m, d)
    out = {key: np.stack([row[key] for row in steps]) for key in steps[0]}
    ran = slice(start, start + len(steps))
    goal_pos = ref.root_pos_w[ran].numpy()
    speed = np.linalg.norm(out['v'][:, :2], axis=1)
    miss = np.linalg.norm(goal_pos[:, :2] - out['q'][:, :2], axis=1)
    drift = np.flatnonzero(miss > .5)
    summary = dict(seconds=(len(steps)-1)/50., planned_s=(stop-start-1)/50.,
                   fall=failed, mean_xy_m=float(miss.mean()), final_xy_m=float(miss[-1]),
                   first_half_m_s=float(drift[0]/50.) if len(drift) else None,
                   joint_mae_rad=float(np.abs(out['q'][:, 7:]-ref.joint_pos[ran].numpy()).mean()),
                   peak_mps=float(speed.max()), p95_mps=float(np.quantile(speed, .95)),
                   **events(out['clearance'], out['load'], speed))
    return summary, out


def subjects(meta, hand=None):
    """Evaluate just the fitted players, including single-athlete examples."""
    hands = {'lin_dan': 'left', 'lee_chong_wei': 'right'}
    sides = (meta['side'],) if 'single_hand' in meta else ('near', 'far')
    for side in sides:
        athlete_hand = hands[meta[side]]
        if meta.get('single_hand', athlete_hand) != athlete_hand:
            raise ValueError('Fitted player and hand disagree')
        if hand is None or athlete_hand == hand:
            yield side, athlete_hand


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', type=Path, required=True)
    p.add_argument('--fit', type=Path, required=True)
    p.add_argument('--models', type=Path, nargs='+', required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--ids', nargs='+', type=int, default=[71, 97, 30])
    p.add_argument('--fps', type=int, default=25)
    p.add_argument('--hand', choices=('left', 'right'))
    p.add_argument('--residual', action='store_true')
    p.add_argument('--request-tau',type=float,help='Override the planar command smoothing time')
    p.add_argument('--request-lead',type=float,help='Override the feedforward time')
    p.add_argument('--run-offset',type=float,
                   help='Override the residual policy translation lead in seconds')
    p.add_argument('--task-gain', type=float,help='Override the saved arm servo gain for ablation')
    p.add_argument('--align', action=argparse.BooleanOptionalAction, default=None)
    args = p.parse_args()
    if any(x is not None and (not args.residual or not 0.<=x<=.16)
           for x in (args.request_tau,args.request_lead)):
        p.error('Planar filters require --residual and times in [0,.16] s')
    if args.task_gain is not None and (not args.residual or not 0.<=args.task_gain<=1.5):
        p.error('Use --residual and an arm feedback gain in [0,1.5]')
    args.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    scenes = {hand: build(hand) for hand in ('left', 'right')}
    records = []
    for path in args.models:
        if args.residual:
            from .motor_ppo import Motion
            from .motor_pool import load_actor
            pack = torch.load(path,map_location='cpu',weights_only=True)
            cfg = pack['config']
            if args.fps!=50 or args.hand!=cfg['hand']:
                raise ValueError('Specify --hand and --fps 50 for residual testing')
            actor = MimicMotor.load(cfg['base'])
            policy = load_actor(pack)
        else:
            actor = MimicMotor.load(path)
        for i in args.ids:
            stem = f'point_{i:03d}'
            meta = json.loads((args.source/(stem+'.json')).read_text())
            for side, hand in subjects(meta, args.hand):
                x = np.load(args.fit/f'{stem}_{side}.npz')['x']
                ref = demo(x, args.fps)
                motion = None
                if args.residual:
                    aligned=cfg.get('align',False) if args.align is None else args.align
                    preview=cfg.get('preview',False)
                    gain=cfg.get('task_gain',0.) if args.task_gain is None else args.task_gain
                    motion = Motion(scenes[hand][0],actor,args.source,args.fit,hand,i,align=aligned,
                                    agility=scenes[hand][2] if preview else None,preview=preview,
                                    task_gain=gain,sole=bool(cfg.get('sole',0.)),
                                    jump=bool(cfg.get('spring',0.)),racket=bool(cfg.get('racket',0.)))
                    tau=cfg.get('request_tau',0.) if args.request_tau is None else args.request_tau
                    ff=cfg.get('request_lead',0.) if args.request_lead is None else args.request_lead
                    if tau or ff:
                        from .motor_turn import condition
                        condition(motion,tau,ff)
                    lead=cfg.get('run_offset',0.) if args.run_offset is None else args.run_offset
                    if lead:
                        from .motor_sprint import anticipation
                        motion.anticipation=anticipation(motion.q,motion.last,lead)
                summary, trace = track(scenes[hand], actor, ref,
                                       residual=(motion,policy) if motion is not None else None)
                if motion is not None:
                    n=len(trace['spot'])
                    error=np.linalg.norm(trace['spot']-motion.spot[:n].numpy(),axis=-1)
                    angle=np.sum(trace['normal']*motion.axis[:n].numpy(),axis=-1)
                    summary.update(mean_spot_m=float(error.mean()),
                                   mean_face_deg=float(np.degrees(np.arccos(angle.clip(-1.,1.))).mean()))
                row = dict(model=str(path), clip=i, side=side, hand=hand, **summary)
                if args.residual:
                    row['align']=aligned
                    row['task_gain']=gain
                    row['run_offset']=lead
                    row.update(request_tau=tau,request_lead=ff)
                print(json.dumps(row, allow_nan=False), flush=True)
                records.append(row)
                np.savez_compressed(args.out/f'{path.parent.name}_{path.stem}_{stem}_{side}.npz', **trace)
    (args.out/'metrics.json').write_text(json.dumps(records, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
