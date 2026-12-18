"""Combine only compatible, independently frozen whole-body policies."""
import copy

import pytest
import torch


@pytest.fixture
def member():
    from supermimic.badminton.motor_ppo import Residual
    torch.manual_seed(5)
    net=Residual(10,boost=True)
    return dict(config=dict(base='base-a',hand='left',width=10,boost=True,task_gain=.415,
                spring=1.,racket=4.,preview=True,align=True),iteration=10,policy=net.state_dict())


def test_no_op_and_unrelated_models(member):
    from supermimic.badminton.motor_pool import combine,load_actor
    x=torch.randn((9,10))
    y=load_actor(member).predict(x)
    for how in ('weights','actions'):
        state=combine([member,member],[.5,.5],how)
        torch.testing.assert_close(load_actor(state).predict(x),y)
        assert 'optimizer' not in state
    for k,v in [('base','other'),('hand','right'),('task_gain',0.),('width',11),('spring',0.)]:
        other=copy.deepcopy(member)
        other['config'][k]=v
        with pytest.raises(ValueError):
            combine([member,other],[.1,.9],'actions')
    for weights in ([0.,0.],[-.2,1.2],[float('nan'),1.],[.3]):
        with pytest.raises(ValueError):
            combine([member,member],weights,'actions')


def test_mean_is_formed_after_each_policy_limits_its_motor_output(member):
    from supermimic.badminton.motor_pool import combine,load_actor
    other=copy.deepcopy(member)
    other['policy']['drive.6.bias'].add_(5.)
    x=torch.randn((3,10))
    y,z=[load_actor(t).predict(x)for t in (member,other)]
    mean=load_actor(combine([member,other],[.62,.38],'actions')).predict(x)
    torch.testing.assert_close(mean,.62*y+.38*z)
    swa=combine([member,other],[.62,.38],'weights')
    torch.testing.assert_close(swa['policy']['drive.6.bias'],torch.full((29,),1.9))
    assert not torch.allclose(load_actor(swa).predict(x),mean)
    assert not member['policy']['drive.6.bias'].any()
