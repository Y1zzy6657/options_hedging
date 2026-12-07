"""Delta 对冲模拟：卖出一张欧式看涨期权，按固定频率用股票对冲到到期。"""
import numpy as np

from bs import bs_delta, bs_price


def delta_hedge(sigma_imp, sigma_real, n_rebalance, n_paths=5000, seed=1,
                S0=100.0, K=100.0, T=0.25, r=0.0, mu=None, cost_per_share=0.0,
                return_details=False):
    """返回每条路径的最终盈亏 = 现金 + 股票持仓市值 − 期权到期赔付。

    sigma_imp   定价和计算 Delta 用的波动率（卖出期权时收到 BS(sigma_imp) 的权利金）
    sigma_real  股价实际的波动率（几何布朗运动）
    n_rebalance 到期前的再平衡次数：在 t = 0, dt, ..., T - dt 这 n 个时点把持股调到当时的 Delta
    mu          股价的实际漂移率，默认等于 r（对冲后的盈亏几乎不受它影响）
    cost_per_share  每买卖一股付的交易成本（建仓、每次调仓、到期平仓都收）
    return_details=True 时返回 (盈亏, {"shares_traded": 每条路径的总成交股数, "S_T": 到期股价})
    """
    rng = np.random.default_rng(seed)
    dt = T / n_rebalance
    mu = r if mu is None else mu
    drift = (mu - 0.5 * sigma_real**2) * dt
    vol = sigma_real * np.sqrt(dt)
    growth = np.exp(r * dt)

    S = np.full(n_paths, float(S0))
    shares = np.full(n_paths, float(bs_delta(S0, K, T, r, sigma_imp)))
    traded = np.abs(shares)
    # 期初：收权利金，买入 Delta 股
    cash = bs_price(S0, K, T, r, sigma_imp) - shares * S - cost_per_share * traded

    for i in range(1, n_rebalance + 1):
        S = S * np.exp(drift + vol * rng.standard_normal(n_paths))
        cash = cash * growth
        if i < n_rebalance:                      # 到期那一刻不再调仓
            new_shares = bs_delta(S, K, T - i * dt, r, sigma_imp)
            trade = new_shares - shares
            cash -= trade * S + cost_per_share * np.abs(trade)
            traded += np.abs(trade)
            shares = new_shares

    # 到期：卖掉股票，赔付期权
    traded = traded + np.abs(shares)
    pnl = cash + shares * S - cost_per_share * np.abs(shares) - np.maximum(S - K, 0.0)
    if return_details:
        return pnl, {"shares_traded": traded, "S_T": S}
    return pnl
