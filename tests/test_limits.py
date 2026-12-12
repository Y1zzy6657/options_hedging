import numpy as np
import pytest

from bs import bs_price, bs_delta, bs_greeks, bs_vega


@pytest.mark.parametrize("kind,sign", [("call", 1), ("put", -1)])
def test_deterministic(kind, sign):
    s = np.array([[90], [100]])
    t = np.array([0, 1])
    np.testing.assert_allclose(bs_price(s, 100, t, .05, 0, kind),
                               np.maximum(sign*(s-100*np.exp(-.05*t)), 0))


@pytest.mark.parametrize("i,x", list(enumerate([0, -1, -1, np.nan, -.2])))
def test_invalid(i, x):
    args = [100, 100, 1, 0, .2]
    args[i] = x
    with pytest.raises(ValueError):
        bs_price(*args)


@pytest.mark.parametrize("kind,offset", [("call", 0), ("put", -1)])
def test_boundary_greeks(kind, offset):
    args = ([90, 100, 110], 100, 0, .05, .2, kind)
    g = bs_greeks(*args)
    for delta in [bs_delta(*args), g["delta"]]:
        np.testing.assert_equal(delta, np.array([0, .5, 1]) + offset)
    np.testing.assert_equal(g["gamma"], [0, np.nan, 0])
    assert np.isnan(g["theta"]).all()
    assert np.all(g["rho"] == 0)
    assert bs_vega(100, 100, 1, 0, 0) == pytest.approx(100/np.sqrt(2*np.pi))


@pytest.mark.parametrize("name,x,error", [
    ("N", 0, ValueError), ("N", True, TypeError), ("N", 1.2, TypeError),
    ("T", 0, ValueError), ("sigma", 0, ValueError), ("r", np.nan, ValueError),
])
def test_tree_inputs(name, x, error):
    from trees import crr_price
    args = dict(S=100, K=100, T=1, r=0, sigma=.2, N=5)
    args[name] = x
    with pytest.raises(error, match=name):
        crr_price(**args)


def test_iv_bracket_and_residual():
    from iv import implied_vol
    assert np.isnan(implied_vol(5, 100, 100, 1, np.nan))
    assert np.isnan(implied_vol(99, 100, 100, .001, 0))
    for kind in ("call", "put"):
        args = (100, 120, .25, .02)
        price = bs_price(*args, .05, kind)
        iv, err = implied_vol(price, *args, kind, return_residual=True)
        assert abs(err) < 1e-12
        assert abs(iv - .05) < (1e-4 if kind == "put" else 1e-8)


def test_zero_rate_cost_is_turnover():
    from hedge import delta_hedge
    args = dict(sigma_imp=.2, sigma_real=.2, n_rebalance=504, n_paths=100, seed=4)
    gross, detail = delta_hedge(**args, return_details=True)
    for cost in [.01, .05]:
        net = delta_hedge(**args, cost_per_share=cost)
        np.testing.assert_allclose(net, gross - cost*detail["shares_traded"], rtol=0, atol=1e-11)
