import numpy as np
import pytest

from bs import bs_price


@pytest.mark.parametrize("kind,sign", [("call", 1), ("put", -1)])
def test_deterministic(kind, sign):
    s = np.array([[90], [100]])
    t = np.array([0, 1])
    np.testing.assert_allclose(bs_price(s, 100, t, .05, 0, kind),
                               np.maximum(sign*(s-100*np.exp(-.05*t)), 0))


@pytest.mark.parametrize("i,x", enumerate([0, -1, -1, np.nan, -.2]))
def test_invalid(i, x):
    args = [100, 100, 1, 0, .2]
    args[i] = x
    with pytest.raises(ValueError):
        bs_price(*args)
