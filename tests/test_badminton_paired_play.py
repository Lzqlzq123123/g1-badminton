import numpy as np
import pytest


def test_openings_vary_real_stance_and_balance_server_parity():
    from supermimic.badminton.deadline_play import opening
    cases=[opening(j) for j in range(261216000,261216256)]
    assert { (s, b[s]%2) for s,b,offsets,launch in cases} == {(0,0),(0,1),(1,0),(1,1)}
    assert len(set(o for _,_,o,_ in cases))==256
    assert len(set(l for _,_,_,l in cases))==256
    assert max(abs(x) for _,_,o,l in cases for x in (*o,*l))<=.20
    assert all(opening(i+261216000)==v for i,v in enumerate(cases))


def test_interception_gate_requires_time_balance_and_need():
    from supermimic.badminton.deadline_play import activation
    assert activation(.32,1.,1.,'rush')==0
    assert 0<activation(.45,1.,1.,'rush')<1
    assert activation(.75,1.3,.98,'rush')==1.
    assert activation(.9,.25,.99,'rush')==0
    assert activation(.9,1.6,.88,'rush')==0
    with pytest.raises(ValueError):
        activation(.7,1.,.99,'unsupported')
