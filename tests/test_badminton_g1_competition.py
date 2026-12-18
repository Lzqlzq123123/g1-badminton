import pytest
import torch

from supermimic.badminton.g1_competition import blend,force_move


def test_large_movement_reward_cannot_erase_point_loss():
    side=torch.tensor([0,0,1,1,0,1,1,0])
    point=torch.tensor([1.,-1.,1.,-1.,1.,-1.,1.,-1.])
    rally=torch.tensor([4.,-5.,3.,-1.,.3,.6,6.,2.])
    a=blend(point,rally,side,.75)
    b=blend(point,rally*10_000.,side,.75)
    torch.testing.assert_close(a,b,atol=2.e-5,rtol=2.e-5)
    assert (a*point>0.).all()
    torch.testing.assert_close(blend(point,rally,side,1.),point)
    with pytest.raises(ValueError):
        blend(point,rally,side,1.2)


def test_each_players_advantage_is_centered_and_singletons_are_safe():
    who=torch.tensor([0,0,0,1])
    game=torch.tensor([3.,2.,1.,-97.])
    practice=torch.tensor([1.,2.,3.,.14])
    d=blend(game,practice,who,.5)
    assert torch.isfinite(d).all() and d.abs().max()<1.e-5


def test_only_the_receiver_reached_by_a_legal_ball_earns_run_credit():
    # Same deep ball addressed to a planted opponent or a moving opponent.
    root=torch.tensor([[[-2.,1.],[-4.2,1.]],[[1.,1.],[4.,1.]]])
    previous=torch.tensor([0,1,0,0,-1,1,0])
    side=torch.tensor([0,0,0,0,0,1,1])
    flight=torch.tensor([[1.,.58],[1.,.58],[1.,1.4],[-1.,.42],[1.,.63],[0.,.71],[1.,.73]])
    done=torch.tensor([False,False,False,True,False,True,False])
    out=force_move(root,side,previous,flight,done)
    assert out[0]>out[2]>out[1]
    assert out[6]>0.
    assert not out[3:6].count_nonzero()
    assert (out.abs()<=1.).all()

def test_balance_responds_to_measured_point_rate_and_can_resume():
    from supermimic.badminton.g1_competition import PointRate
    p=PointRate(.38,.06)
    for _ in range(25):
        p.update(.5)
    assert .12<=p.share<.38
    restored=PointRate(.38,.06,p.state())
    for _ in range(100):
        restored.update(.002)
        p.update(.002)
    assert p.state()==restored.state() and .38<p.share<=.72
    stable=PointRate(.34,.076)
    for _ in range(12):
        stable.update(.076)
    assert stable.share==pytest.approx(.34)
    for invalid in (-.1,float('nan'),1.2):
        with pytest.raises(ValueError):
            stable.update(invalid)
    with pytest.raises(ValueError):
        PointRate(.42,.09,p.state())
