"""Build a weighted training bank for fast changes of direction, lunges and jumps.

Rows are sampled only from the training bank. Materialized sampling weights
are explicitly marked as repeats, not counted as unique demonstrations.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np
from scipy.ndimage import uniform_filter1d


def ranked_spans(velocity, height, ends):
    """Use measured peak runs and changes of direction, not activity tags."""
    scores = {}
    for i, (a, b) in enumerate(zip(np.r_[0, ends[:-1]], ends, strict=True)):
        if b-a < 60 or np.min(height[a:b]) < .4 or np.max(height[a:b]) > 1.40:
            continue
        v = uniform_filter1d(velocity[a:b].astype(float), size=9, mode='nearest', axis=0)
        peak = np.linalg.norm(v[:, :2], axis=1).max()
        if peak > 6.8 or abs(v[:, 2]).max() > 4.9:
            continue
        turn = np.linalg.norm(v[25:, :2] - v[:-25, :2], axis=1).max()
        lift = min(max(0., (height[a:b].max() - .81) * 6), 2.)
        scores[i] = float(peak + .45 * turn + lift)
    return scores


def prepare(base, out, seed, fit=None, source=None, ids=(), fps=25,
            hand=None, fraction=.45, max_rows=720, copies=3):
    rng = np.random.default_rng(seed)
    keys = ['joint_pos','joint_vel','root_pos_w','root_quat_w','root_lin_vel_w','root_ang_vel_w']
    bank = {k: np.load(base/(k+'.npy'), mmap_mode='r') for k in keys}
    ends = np.load(base/'motion_ends.npy')
    assert np.load(base/'fps.npy') == 50
    rows = [json.loads(s) for s in (base/'manifest.jsonl').read_text().splitlines()]
    if len(rows) != len(ends) or any(r['split']!='train' for r in rows):
        raise ValueError("Need a train-only motion bank")
    scores = ranked_spans(bank['root_lin_vel_w'], bank['root_pos_w'][:, 2], ends)
    best = sorted(scores, key=scores.get, reverse=True)[:max_rows]
    keep = rng.choice(list(scores), min(max_rows//3,len(scores)), replace=False)
    ordered = list(dict.fromkeys(best+list(keep)))
    output, records = [], []
    for i in ordered:
        a, b = (ends[i-1] if i else 0), ends[i]
        rec = rows[i]
        data = {k: bank[k][a:b] for k in keys}
        n = copies if scores[i] > 3.25 else 1
        if rec['source'].startswith('lafan1/'):
            n = 1
        for j in range(n):
            output.append(data)
            records.append(dict(rec, category='locomotion', copy=j, skill_score=scores[i]))

    if fit:
        from .mimic_track import video_arrays
        if not (source and ids and 0 < fraction < 1):
            raise ValueError("Need paired training provenance, video ids and a fraction in (0,1)")
        clips = []
        for i in ids:
            name = f'point_{i:03}'
            meta = json.loads((source/(name+'.json')).read_text())
            if meta['split'] != 'train':
                raise ValueError(f'Trial {name} is sealed')
            for side in ('near','far'):
                handed = 'left' if meta[side]=='lin_dan' else 'right'
                if hand and handed != hand:
                    continue
                path = fit/f'{name}_{side}.npz'
                data = video_arrays(np.load(path)['x'], fps)
                data['root_pos_w'][:, :2] -= data['root_pos_w'][0,:2].copy()
                info = dict(source=f"fine_badminton/match07/{name}", clip=path.stem,
                            frames=len(data['joint_pos']), split='train', category='video',
                            hand=handed, sha256=hashlib.sha256(path.read_bytes()).hexdigest())
                clips.append((data, info))
        target = int(sum(r['frames'] for r in records) * fraction / (1. - fraction))
        total = sum(rec['frames'] for _,rec in clips)
        if not total:
            raise ValueError("No qualifying video trials")
        for j in range(max(1, round(target/total))):
            for data, rec in clips:
                records.append(dict(rec, copy=j))
                output.append(data)
    out.mkdir(exist_ok=False,parents=True)
    for key in keys:
        np.save(out/(key+'.npy'),np.concatenate([d[key] for d in output]))
    counts = np.cumsum([r['frames'] for r in records])
    np.save(out/'motion_ends.npy',counts)
    for name in ('joint_names.json','fps.npy'):
        shutil.copyfile(base/name,out/name)
    names = [r['clip']+'#'+str(r['copy']) for r in records]
    if len(set(names)) != len(names):
        raise ValueError("Nonunique motion slots")
    (out/'motion_names.json').write_text(json.dumps(names))
    (out/'manifest.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in records))
    v = np.load(out/'root_lin_vel_w.npy')
    speed = np.linalg.norm(v[:, :2],axis=1)
    result = dict(unique=Counter(r['category'] for r in records if r['copy']==0),
                  slots=len(records), frames=len(v), speed_gt_1_6=float((speed>1.6).mean()),
                  speed_gt_3=float((speed>3).mean()),
                  video_fraction=sum(r['frames'] for r in records if r['category']=='video')/len(v))
    (out/'summary.json').write_text(json.dumps(result,indent=2))
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--source', type=Path)
    p.add_argument('--fit', type=Path)
    p.add_argument('--fps', type=int, default=25)
    p.add_argument('--hand', choices=['left','right'])
    p.add_argument('--fraction', type=float, default=.45)
    p.add_argument('--max-rows', type=int, default=720)
    p.add_argument('--copies', type=int, default=3)
    p.add_argument('--seed', type=int, default=30614462)
    p.add_argument('--ids', nargs='+', type=int)
    print(prepare(**vars(p.parse_args())))


if __name__=='__main__':
    main()
