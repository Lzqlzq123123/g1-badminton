"""The two G1s need not learn the same emergency receiving motion."""
from pathlib import Path
import pytest


def test_asymmetric_fallback_only_in_trained_hand():
    from supermimic.badminton.g1_variants import per_hand
    common=[Path('retreat'),Path('lunge')]
    right=Path('late_right')
    left=Path('low_left')
    files,urgent=per_hand('right',common,[left,right],[common[1],left])
    assert files==[Path('retreat_right'),Path('lunge_right'),right]
    assert urgent==['lunge_right']
    files,urgent=per_hand('left',common,[left,right],[common[1],left])
    assert files[-1]==left and urgent==['lunge_left','low_left']
    assert per_hand('left',[],[right],[])==([],[])


def test_asymmetric_fallback_checks_paths():
    from supermimic.badminton.g1_variants import per_hand
    p=Path('x')
    for extra,pickups in [([Path('x_right')],[]),([Path('wrong_side')],[]),
                          ([],[Path('y')]),([],[p,p])]:
        with pytest.raises(ValueError):
            per_hand('right',[p],extra,pickups)
