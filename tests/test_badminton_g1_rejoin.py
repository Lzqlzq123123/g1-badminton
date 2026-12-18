import json
import pytest

from supermimic.badminton.g1_rejoin import rejoin


def batch(path, start, count, interrupted=False, options=None):
    path.mkdir()
    settings = dict(seed=765, near=['fore'], far=['back'], start_point=start, points=count,
                    out=str(path), actors='v21', threads=2)
    settings.update(options or {})
    (path/'settings.json').write_text(json.dumps(settings))
    with (path/'points.jsonl').open('w') as f:
        for n in range(start, start+count):
            stop = interrupted and n == start + count - 1
            point = dict(fault='interrupted' if stop else 'ground', winner=None if stop else n % 2,
                         opening_receiver=n % 2, post_falls=[False, False])
            row = dict(n=n, seed=7650000+n, slot=0, hits=n+1, cross=n+1, duration=1.5, **point)
            print(json.dumps(row), file=f)
            dst = path/f'p{n:03}'
            dst.mkdir()
            (dst/'pair.npz').write_bytes(b'pair')
            info = dict(config=dict(settings, seed=row['seed'], feed_at=0, first=n % 2),
                        contacts=n+1, net_crossings=n+1, duration=1.5, fault=point['fault'], point=point)
            (dst/'metrics.json').write_text(json.dumps(info))
    return path


def test_rejoin_discards_only_interrupted_and_preserves_original(tmp_path):
    a = batch(tmp_path/'old', 0, 3, interrupted=True)
    b = batch(tmp_path/'new', 2, 2, options={'swing_braking': 0., 'swing_clock': 1})
    old = (a/'points.jsonl').read_bytes()
    out = tmp_path/'combined'
    summary = rejoin([b, a], out, 4)
    assert summary['contacts'] == 10 and summary['wins'] == [2, 2]
    assert summary['mean_contacts'] == 2.5
    assert (out/'p002').resolve() == b/'p002'
    assert (a/'points.jsonl').read_bytes() == old
    assert [json.loads(s)['n'] for s in (out/'points.jsonl').read_text().splitlines()] == list(range(4))
    assert json.loads((out/'settings.json').read_text())['points'] == 4
    assert json.loads((out/'summary.json').read_text()) == summary
    with pytest.raises(FileExistsError):
        rejoin([a, b], out, 4)


@pytest.mark.parametrize('issue', ['gap', 'overlap', 'speed', 'thread', 'seed', 'metrics', 'wrong_contact',
                                   'input', 'feed', 'missing', 'incomplete', 'resume_slot'])
def test_inconsistent_batches_block_publication(tmp_path, issue):
    a = batch(tmp_path/'first', 0, 2, interrupted=True)
    start = 2 if issue == 'gap' else 0 if issue == 'overlap' else 1
    options = {'speed': {'swing_clock': 4}, 'thread': {'threads': 3}, 'input': {'actors': 'v15'}}.get(issue)
    b = batch(tmp_path/'second', start, 3-start, options=options)
    if issue == 'missing':
        (b/'p001/pair.npz').unlink()
    if issue == 'incomplete':
        (b/'points.jsonl').write_text((b/'points.jsonl').read_text().splitlines()[0])
    if issue in ('seed', 'resume_slot'):
        f = a/'points.jsonl'
        rows = [json.loads(s) for s in f.read_text().splitlines()]
        rows[int(issue=='resume_slot')]['seed' if issue == 'seed' else 'slot'] += 1
        f.write_text(''.join(json.dumps(r)+'\n' for r in rows))
    if issue in ('metrics', 'wrong_contact', 'feed'):
        f = b/'p001/metrics.json'
        obj = json.loads(f.read_text())
        if issue == 'metrics':
            obj['config']['swing_budget'] = 9.
        if issue == 'wrong_contact':
            obj['contacts'] += 1
        if issue == 'feed':
            obj['config']['first'] = 0
        f.write_text(json.dumps(obj))
    out = tmp_path/'combined'
    with pytest.raises(ValueError):
        rejoin([a, b], out, 3)
    assert not out.exists()
