from pathlib import Path

import numpy as np
import pytest

from supermimic.badminton.g1_reproduce import command, differences


def test_native_keeps_the_already_sampled_opening_and_seed(tmp_path):
    cfg=dict(near=['a','b'],far=['c','d'],first=1,feed_at=1,seed=974110000,
             points=18,start_point=13,opening_slots=[1,0],out='old',
             fast_aim=True,cooperate=False,perturb=[0.,.013,-.002,0.,0.,0.],
             seconds=48.,policy='ppo',actors='team.pt')
    target=tmp_path/'fresh'
    module,flags=command(cfg,target)
    from supermimic.badminton.g1_exchange import parser
    opts=parser().parse_args(flags)
    assert module.endswith('.g1_exchange')
    assert opts.first==opts.feed_at==1 and opts.seed==974110000
    assert opts.out==target and opts.near==[Path('a'),Path('b')]
    assert opts.fast_aim and not opts.cooperate and opts.seconds==48.
    assert opts.perturb==cfg['perturb'] and cfg['out']=='old'


def test_guided_restores_settings_without_reading_any_trajectory(tmp_path):
    cfg=dict(plans=['a','b'],source='opening',pupils=['x','y'],
             aim=True,save_inputs=True,serve_offset=[.001,0.,-.012],
             fraction=.739,stop=None,net_buffer=.025)
    module,flags=command(cfg,tmp_path/'new',limit=.75)
    from supermimic.badminton.g1_rally import parser
    opts=parser().parse_args(flags)
    assert module.endswith('.g1_rally')
    assert opts.plans==[Path('a'),Path('b')] and opts.aim and opts.save_inputs
    assert opts.stop==.75 and opts.net_buffer==.025
    assert opts.pupils==[Path('x'),Path('y')] and opts.serve_offset==cfg['serve_offset']
    assert cfg['stop'] is None


def test_fail_closed_on_unrecognised_simulation_options(tmp_path):
    with pytest.raises(ValueError,match='unknown'):
        command(dict(plans=['a','b'],source='opening',unknown=True),tmp_path/'fresh')
    with pytest.raises(ValueError):
        command(dict(near=['a'],far=['b']),tmp_path/'fresh',limit=-1)


def test_report_swapped_players_and_unmatched_lengths():
    a=dict(q=np.array([[1.,2.],[3.,4.]]),ball=np.zeros((3,3)),t=np.arange(2))
    b=dict(q=a['q'][::-1],ball=a['ball'][:2],t=a['t'].copy())
    rows=differences(a,b)
    assert rows['q']['max_abs']==2 and not rows['q']['exact']
    assert not rows['ball']['exact'] and rows['ball']['max_abs'] is None
    assert rows['t']['exact'] and rows['t']['max_abs']==0.
    assert not differences(a,dict(q=a['q']))['ball']['exact']
