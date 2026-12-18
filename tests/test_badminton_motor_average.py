"""Policy averaging never mixes athletes or changes the observation interface."""
import copy
import torch
import pytest

from supermimic.badminton.motor_average import combine


def record(tick):
    return dict(config=dict(hand='left',base='base.pt',width=640,clip=71,source='training',
                            align=True,preview=True,spring=2.,boost=True,racket=1.,task_gain=.41),
                iteration=tick,optim=dict(step=tick),rng=torch.arange(3),
                policy={'actor.0.weight':torch.tensor([float(tick),2.]),
                        'critic.0.weight':torch.tensor([100.+tick])})


def test_mean_does_not_average_critic_or_inherit_training_moments():
    records=[record(i) for i in [500,650,800]]
    result=combine(records)
    torch.testing.assert_close(result['policy']['actor.0.weight'],torch.tensor([650.,2.]))
    torch.testing.assert_close(result['policy']['critic.0.weight'],torch.tensor([900.]))
    assert result['averaged_iterations']==[500,650,800]
    assert result['iteration']==800
    assert 'optim' not in result and 'rng' not in result
    assert records[-1]['policy']['actor.0.weight'][0]==800.


@pytest.mark.parametrize('field,value',[('base','another'),('hand','right'),('width',540),
                    ('racket',0.),('align',False),('task_gain',.61),('clip',19)])
def test_interface_must_be_identical(field,value):
    a,b=record(20),record(30)
    b['config'][field]=value
    with pytest.raises(ValueError):
        combine([a,b])


def test_invalid_or_unordered_series():
    a,b=record(20),record(30)
    for batch in ([b],[b,a],[a,copy.deepcopy(a)]):
        with pytest.raises(ValueError):
            combine(batch)
    b['policy']['actor.0.weight'][0]=torch.nan
    with pytest.raises(ValueError):
        combine([a,b])
