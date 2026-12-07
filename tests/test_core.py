"""核心函数的自检。运行：pytest（几秒钟）。"""
import numpy as np
import pytest

from bs import bs_greeks, bs_price
from hedge import delta_hedge
from iv import implied_vol
from mc import mc_price
from trees import crr_price

S, K, T, R, SIGMA = 100.0, 100.0, 1.0, 0.05, 0.2


def test_prices_and_parity():
    call, put = bs_price(S, K, T, R, SIGMA, "call"), bs_price(S, K, T, R, SIGMA, "put")
    assert call == pytest.approx(10.4506, abs=5e-5)
    assert put == pytest.approx(5.5735, abs=5e-5)
    assert call - put == pytest.approx(S - K * np.exp(-R * T), abs=1e-10)


def test_price_at_expiry_is_intrinsic():
    assert bs_price(110, 100, 0.0, R, SIGMA, "call") == 10.0
    assert bs_price(110, 100, 0.0, R, SIGMA, "put") == 0.0


def test_greeks_reference_values():
    gc, gp = bs_greeks(S, K, T, R, SIGMA, "call"), bs_greeks(S, K, T, R, SIGMA, "put")
    assert gc["delta"] == pytest.approx(0.6368, abs=5e-5)
    assert gp["delta"] == pytest.approx(-0.3632, abs=5e-5)
    assert gc["gamma"] == pytest.approx(0.01876, abs=5e-6)
    assert gc["vega"] == pytest.approx(37.52, abs=5e-3)
    assert gc["theta"] == pytest.approx(-6.414, abs=5e-4)
    assert gp["theta"] == pytest.approx(-1.658, abs=5e-4)
    assert gc["rho"] == pytest.approx(53.23, abs=5e-3)


@pytest.mark.parametrize("kind", ["call", "put"])
@pytest.mark.parametrize("spot", [80.0, 100.0, 125.0])
def test_greeks_match_finite_differences(kind, spot):
    g = bs_greeks(spot, K, T, R, SIGMA, kind)
    h = 1e-3

    def p(s=spot, t=T, r=R, v=SIGMA):
        return bs_price(s, K, t, r, v, kind)

    assert (p(s=spot + h) - p(s=spot - h)) / (2 * h) == pytest.approx(g["delta"], abs=1e-6)
    assert (p(s=spot + 0.01) - 2 * p() + p(s=spot - 0.01)) / 1e-4 == pytest.approx(g["gamma"], abs=1e-6)
    k = 1e-4   # 中心差分的截断误差是 O(步长^2)，步长取 1e-3 时 rho 的相对误差约 1e-5，不够用
    assert (p(v=SIGMA + k) - p(v=SIGMA - k)) / (2 * k) == pytest.approx(g["vega"], rel=1e-5)
    assert -(p(t=T + k) - p(t=T - k)) / (2 * k) == pytest.approx(g["theta"], rel=1e-5)
    assert (p(r=R + k) - p(r=R - k)) / (2 * k) == pytest.approx(g["rho"], rel=1e-5)


def test_black_scholes_pde():
    """Theta + 1/2 sigma^2 S^2 Gamma + r S Delta - r V = 0。"""
    for kind in ("call", "put"):
        for spot in (70.0, 100.0, 140.0):
            g = bs_greeks(spot, K, T, R, SIGMA, kind)
            v = bs_price(spot, K, T, R, SIGMA, kind)
            residual = g["theta"] + 0.5 * SIGMA**2 * spot**2 * g["gamma"] + R * spot * g["delta"] - R * v
            assert abs(residual) < 1e-10


def test_binomial_tree():
    assert crr_price(S, K, T, R, SIGMA, 10) == pytest.approx(10.2534, abs=5e-5)
    assert crr_price(S, K, T, R, SIGMA, 100) == pytest.approx(10.4306, abs=5e-5)
    assert crr_price(S, K, T, R, SIGMA, 1000) == pytest.approx(10.4486, abs=5e-5)
    assert crr_price(S, K, T, R, SIGMA, 1000, "put", american=True) == pytest.approx(6.0896, abs=5e-5)
    # 无分红时美式看涨不该提前行权
    assert crr_price(S, K, T, R, SIGMA, 500, american=True) == pytest.approx(crr_price(S, K, T, R, SIGMA, 500), abs=1e-12)


def test_monte_carlo_within_two_standard_errors():
    price, se = mc_price(S, K, T, R, SIGMA, 1_000_000, seed=0)
    assert se == pytest.approx(0.0147, abs=5e-4)
    assert abs(price - bs_price(S, K, T, R, SIGMA)) < 2 * se


def test_monte_carlo_error_shrinks_like_inverse_sqrt_n():
    _, se_small = mc_price(S, K, T, R, SIGMA, 10_000, seed=0)
    _, se_large = mc_price(S, K, T, R, SIGMA, 1_000_000, seed=0)
    assert se_small / se_large == pytest.approx(10.0, rel=0.05)


def test_implied_vol_checkpoint():
    sigma, n_iter, method = implied_vol(10.4506, S, K, T, R, sigma0=0.5, full_output=True)
    assert sigma == pytest.approx(0.2, abs=1e-5)
    assert method == "newton" and n_iter <= 4


@pytest.mark.parametrize("strike,kind", [(150, "call"), (200, "call"), (300, "call"), (50, "put"), (20, "put")])
@pytest.mark.parametrize("true_sigma", [0.2, 0.8])
def test_implied_vol_deep_otm_round_trip(strike, kind, true_sigma):
    price = bs_price(100, strike, 0.25, 0.02, true_sigma, kind)
    got = implied_vol(price, 100, strike, 0.25, 0.02, kind)
    if price == 0.0:
        assert np.isnan(got)                 # 浮点下价格已经是 0，没有信息可以反解
    else:
        assert got == pytest.approx(true_sigma, abs=1e-6)


def test_implied_vol_no_solution_returns_nan():
    assert np.isnan(implied_vol(4.0, 100, 95, 1.0, 0.05, "call"))    # 低于内在价值下限 9.63
    assert np.isnan(implied_vol(101.0, 100, 95, 1.0, 0.05, "call"))  # 高于上限 S
    assert np.isnan(implied_vol(0.0, 100, 150, 1.0, 0.05, "call"))
    assert np.isnan(implied_vol(np.nan, 100, 100, 1.0, 0.05))


def test_delta_hedge_experiment_a():
    for sigma_real, mean, std in ((0.15, 1.00, 0.46), (0.20, 0.00, 0.44), (0.25, -0.99, 0.69)):
        pnl = delta_hedge(0.2, sigma_real, 63)
        assert pnl.shape == (5000,)
        assert pnl.mean() == pytest.approx(mean, abs=0.03)
        assert pnl.std(ddof=1) == pytest.approx(std, abs=0.02)


def test_delta_hedge_error_scales_like_inverse_sqrt_n():
    coarse = delta_hedge(0.2, 0.2, 63).std(ddof=1)
    fine = delta_hedge(0.2, 0.2, 252).std(ddof=1)
    assert coarse / fine == pytest.approx(2.0, rel=0.06)


def test_delta_hedge_costs_reduce_pnl_by_cost_times_shares():
    free = delta_hedge(0.2, 0.2, 63, n_paths=2000)
    paid, det = delta_hedge(0.2, 0.2, 63, n_paths=2000, cost_per_share=0.01, return_details=True)
    np.testing.assert_allclose(free - paid, 0.01 * det["shares_traded"], atol=1e-12)
