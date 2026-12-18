import json

import pytest


def write(root,name,**updates):
    d=root/name
    d.mkdir()
    cfg=dict(initial=0,worlds=4096,horizon=32,iterations=400,hand='right',resume=None)
    cfg.update(updates)
    (d/'config.json').write_text(json.dumps(cfg))
    return d,cfg


def test_counts_respect_resume_iteration_and_horizon_changes(tmp_path):
    from supermimic.badminton.motor_counts import decisions,report
    first,_=write(tmp_path,'A')
    second,cfg=write(tmp_path,'B',initial=80,horizon=48,resume=str(first/'residual_00080.pt'))
    current,c=write(tmp_path,'C',initial=85,worlds=64,resume=str(second/'residual_00085.pt'))
    assert decisions(cfg,81)==4096*(80*32+48)
    expected=4096*(80*32+5*48)+64*32
    assert decisions(c,86)==expected
    (current/'train.jsonl').write_text(json.dumps(dict(iteration=86,decisions=1,elapsed_s=9.7))+'\n')
    row=report(current)
    assert row['decisions']==expected and row['new_decisions']==2048
    assert row['logged_decisions']==1 and row['iteration']==86
    assert row['elapsed_s']==9.7


def test_unknown_history_is_not_applied_retroactively(tmp_path):
    from supermimic.badminton.motor_counts import decisions
    _,cfg=write(tmp_path,'A',initial=7,resume=str(tmp_path/'absent'/'residual_00007.pt'))
    assert decisions(cfg,9) is None
    assert decisions(dict(cfg,initial_decisions=1200),9)==1200+2*4096*32
    with pytest.raises(ValueError):
        decisions(cfg,6)
    with pytest.raises(ValueError):
        decisions(cfg,408)


def test_refuse_inconsistent_hand_and_cyclic_history(tmp_path):
    from supermimic.badminton.motor_counts import decisions
    d,c=write(tmp_path,'A',initial=7,resume=str(tmp_path/'A'/'residual_00007.pt'))
    with pytest.raises(ValueError):
        decisions(c,8)
    _,bad=write(tmp_path,'B',hand='left',initial=7,resume=str(d/'residual_00007.pt'))
    with pytest.raises(ValueError):
        decisions(bad,8)
