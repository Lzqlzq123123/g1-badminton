"""Only the local quadratic search model can be sparsified."""
import numpy as np
import pytest

from supermimic.badminton.g1_sparse import select, interpolate


def segment(n=34):
    x = np.zeros((n+1,71))
    impulse = np.zeros((n,35))
    steps = np.full(n,20)
    return x,impulse,steps


def test_keep_edges_recoil_timing_and_vertical_impacts():
    x,p,h = segment()
    p[9,20] = 1.
    h[15] = 12
    x[23:,38] = .51
    idx = select(x,p,h,3)
    assert {0,1,8,9,10,14,15,16,21,22,23,33} <= set(idx)
    assert np.all(np.diff(idx)>0) and np.max(np.diff(idx))<=3
    assert len(idx)<26
    assert len(select(x,p,h,1))==34


def test_interpolation_recovers_a_time_linear_map_but_retains_knot_values():
    x,p,h = segment()
    idx = select(x,p,h,3)
    values = np.arange(len(h))[:,None,None] * np.array([[[2.,3.],[4.,-1.]]])
    calc = interpolate(idx,values[idx],len(h))
    np.testing.assert_allclose(calc,values,atol=1.e-10)
    np.testing.assert_array_equal(calc[idx],values[idx])
    with pytest.raises(ValueError):
        interpolate(idx[1:],values[idx[1:]],len(h))
    with pytest.raises(ValueError):
        select(x,p,h,0)
    with pytest.raises(ValueError):
        select(x,p[:-1],h,2)
