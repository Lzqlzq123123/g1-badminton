"""Paired competition uses the same serve and preserves each policy's own prior."""
from types import SimpleNamespace as Box
from pathlib import Path

import pytest


def test_opponent_is_delegated_to_far_only(monkeypatch):
    from supermimic.badminton import g1_match as game
    built=[]
    class Demo:
        def __init__(self,options):
            self.book=Box(names=['original'],initial=[0])
            built.append(options.actors)
            assert getattr(options,'far_actors',None) is None
            self.file=options.actors
        def propose(self,planner,side,*args):
            return self.file,planner,side,args
    monkeypatch.setattr(game,'Coach',Demo)
    args=Box(actors=Path('A'),far_actors=Path('B'))
    duel=game.opponents(args)
    assert duel.book.initial==[0]
    assert built==[Path('A'),Path('B')]
    assert duel.propose('p',0,17,25)==(Path('A'),'p',0,(17,25))
    assert duel.propose('p',1,22,34)==(Path('B'),'p',1,(22,34))
    assert args.actors==Path('A') and args.far_actors==Path('B')
    assert isinstance(game.opponents(Box(actors=Path('A'))),Demo)
    assert built[-1]==Path('A')


def test_opponent_in_reproduction():
    from supermimic.badminton.g1_reproduce import command
    settings=dict(actors='a.pt',far_actors='b.pt',near=['s1'],far=['s2'])
    _,flags=command(settings,'copy')
    assert flags[flags.index('--actors')+1]=='a.pt'
    assert flags[flags.index('--far-actors')+1]=='b.pt'


def test_single_policy_training_blocks_cross_play(tmp_path):
    from supermimic.badminton.g1_live_ppo import on_policy
    a=tmp_path/'actor'
    assert on_policy(dict(actors=a),a)
    assert on_policy(dict(actors=a,far_actors=a),a)
    assert not on_policy(dict(actors=a,far_actors=tmp_path/'other'),a)
    assert not on_policy(dict(actors=a,near_policy='prior'),a)


def stage(a,b,seed,winner=0,legal=True):
    return dict(actors=[a,b],opening='released',seed=seed,valid_serve=legal,winner=winner,
                hits=5,cross=4,shots={'Serve':1,'Lift':4},fault='ground',
                post_falls=[False,False],duration=4.,failures=[1,0],decisions=[3,2],
                coverage_m=[1.,3.])


def test_crossplay_counts_sides_and_excludes_follow_on_motion():
    from supermimic.badminton.g1_scorebench import compare
    records=[stage(a,b,k,0,k!=2) for k in (1,2,3) for a in ('a','b') for b in ('a','b')]
    records[-2]['winner']=1
    summary=compare(records,'a','b')
    assert summary['paired']==3 and summary['valid_pairs']==2
    assert summary['excluded']==[2]
    assert summary['crossplay']==dict(decided=4,wins=[3,1],undecided=0,
                                      challenger_advantage=[0,-2])
    assert summary['ab']['contacts']==10 and summary['ab']['coverage_m']==[2.,6.]
    assert summary['ab']['shots']=={'Lift':8,'Serve':2}
    assert summary['ab']['decisions']==[6,4]


@pytest.mark.parametrize('fault',['swapped','duplicate','partial','inconsistent','different'])
def test_never_pool_unmatched_games(fault):
    from supermimic.badminton.g1_scorebench import compare
    records=[stage(a,b,100) for a in ('a','b') for b in ('a','b')]
    if fault=='swapped':
        records[1]['actors'].reverse()
    if fault=='duplicate':
        records.append(records[0])
    if fault=='partial':
        records.pop()
    if fault=='inconsistent':
        records[0]['valid_serve']=False
    if fault=='different':
        records[2]['opening']='other drop'
    with pytest.raises(ValueError):
        compare(records,'a','b')


def test_signature_checks_actual_impact_and_kinematics():
    from supermimic.badminton.g1_scorebench import signature
    import copy
    run=dict(config=dict(out='/test',actors='a',seed=123,far_actors=None,perturb=[.03]),
              service=dict(server=0,score=1,stations=[1.,2.],release=[0.,1.]),
              hits=[dict(outgoing=[8.,0.,1.]),dict(outgoing=[-10.,2.,3.])])
    other=copy.deepcopy(run)
    other['config'].update(actors='b',out='other')
    other['hits'][1]['outgoing'][0]=-.2
    assert signature(run)==signature(other)
    other['config']['perturb']=[.04]
    assert signature(run)!=signature(other)
    other['config']['perturb']=[.03]
    other['hits'][0]['outgoing'][1]+=.005
    assert signature(run)!=signature(other)
