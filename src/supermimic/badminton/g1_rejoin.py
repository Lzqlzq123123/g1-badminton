"""Join verified non-overlapping match slices without mutating the source runs."""

import argparse
import json
import math
import os
from pathlib import Path
import shutil
import tempfile


# Newly added opt-in arguments were disabled in old matches. Any other
# setting change, including a new argument with unknown semantics, must fail.
_DEFAULTS = dict(swing_braking=0., swing_budget=0., swing_clock=1, swing_chain=False,
                 follow_through=0, joint_brake=0., guard_racket=0., selective_brake=0.,
                 capture_weight=0., feedback_preview=0., check_follow=0, restep=0, settle=False,
                 opening_slots=None, steady_service=False)
_SLICE = {'points', 'start_point', 'out'}
_OPENING = {'seed', 'first', 'feed_at', 'origin', 'perturb', 'initial'}


def _settings(obj):
    return {k: v for k, v in (_DEFAULTS | obj).items() if k not in _SLICE}


def _read(path):
    return json.loads(path.read_text())


def _verify(folder, row, settings):
    if not (folder/'pair.npz').is_file() or not (folder/'metrics.json').is_file():
        raise ValueError(f'Missing simulation data in {folder}')
    m = _read(folder/'metrics.json')
    cfg = m['config']
    saved = _settings(cfg)
    if (any(k not in saved or saved[k] != v for k, v in settings.items() if k not in _OPENING)
            or saved.keys()-settings.keys()-_OPENING):
        raise ValueError(f'Point settings mismatch in {folder}')
    expected = dict(n=row['n'], seed=cfg['seed'], slot=cfg['feed_at'], duration=m['duration'],
                    hits=m['contacts'], cross=m['net_crossings'], **m['point'])
    if (row != expected or cfg['first'] != row['opening_receiver'] or m['fault'] != row['fault']
            or not math.isfinite(row['duration']) or row['duration'] < 0
            or not 0 <= row['cross'] <= row['hits']):
        raise ValueError(f'Result mismatch in {folder}')


def rejoin(folders, out, points):
    """Require one complete point per seed. Only interrupted attempts may repeat."""
    out = Path(out)
    if out.exists() or out.is_symlink():
        raise FileExistsError(out)
    if points <= 0:
        raise ValueError('Expected a positive point count')
    config = None
    accepted, openings, discarded = {}, {}, []
    for raw in folders:
        folder = Path(raw).resolve()
        opts = _read(folder/'settings.json')
        settings = _settings(opts)
        if config is None:
            config = settings
        if settings != config:
            diff = [k for k in settings.keys() | config.keys()
                    if k not in settings or k not in config or settings[k] != config[k]]
            raise ValueError(f'Different settings {sorted(diff)} in {folder}')
        start = opts.get('start_point', 0)
        rows = (folder/'points.jsonl').read_text().splitlines()
        if len(rows) > opts['points']:
            raise ValueError(f'Too many points in {folder}')
        for i, line in enumerate(rows, start=start):
            r = json.loads(line)
            src = folder/f'p{i:03d}'
            opening = (r['opening_receiver'], r['slot'])
            if (r['n'] != i or r['seed'] != config['seed']*10000+i or i not in range(points)
                    or opening != openings.setdefault(i, opening)):
                raise ValueError(f'Wrong opening in {src}')
            if r['fault'] == 'interrupted':
                if r['winner'] is not None or i != start+len(rows)-1:
                    raise ValueError(f'Invalid interrupted point in {src}')
                discarded.append(str(src))
                continue
            if i in accepted:
                raise ValueError(f'Duplicate complete point {i}')
            _verify(src, r, config)
            accepted[i] = (r, src)
    if set(accepted) != set(range(points)):
        raise ValueError(f'Missing points {sorted(set(range(points))-set(accepted))}')
    rows = [accepted[i][0] for i in range(points)]
    decided = [r for r in rows if r['winner'] is not None]
    summary = dict(attempted=len(rows), decided=len(decided),
                   wins=[sum(r['winner'] == j for r in decided) for j in range(2)],
                   contacts=sum(r['hits'] for r in rows), crosses=sum(r['cross'] for r in rows),
                   post_falls=sum(any(r['post_falls']) for r in rows),
                   mean_contacts=sum(r['hits'] for r in decided)/len(decided) if decided else None)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix='.'+out.name+'-', dir=out.parent))
    try:
        source = {}
        for i, (_, src) in sorted(accepted.items()):
            source[i] = str(src)
            (tmp/src.name).symlink_to(os.path.relpath(src, tmp), target_is_directory=True)
        (tmp/'points.jsonl').write_text(''.join(json.dumps(r, allow_nan=False)+'\n' for r in rows))
        for name, value in [('settings', dict(config, points=points, start_point=0, out=str(out))),
                            ('summary', summary), ('source', dict(points=source, interrupted=discarded))]:
            (tmp/f'{name}.json').write_text(json.dumps(value, indent=2, allow_nan=False))
        tmp.rename(out)
    finally:
        if tmp.exists():
            shutil.rmtree(tmp)
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folders', nargs='+', type=Path)
    parser.add_argument('--points', required=True, type=int)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    print(rejoin(args.folders, args.out, args.points))
