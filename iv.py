"""隐含波动率：先用牛顿法，走不通时退回二分法。"""
import numpy as np

from bs import bs_price, bs_vega

SIGMA_LO, SIGMA_HI = 1e-6, 10.0  # 二分法的搜索区间（年化波动率 0.0001% 到 1000%）


def implied_vol(price, S, K, T, r, kind="call", sigma0=0.5, tol=1e-8, max_iter=50, full_output=False):
    """从期权价格反解 Black-Scholes 隐含波动率。

    无解时返回 NaN：价格不高于"波动率为 0 时的价格"（即低于内在价值），
    或者不低于价格上限（看涨是 S，看跌是 K e^{-rT}）。
    full_output=True 时返回 (sigma, 迭代次数, 方法)，方法是 "newton" / "bisect" / "none"。
    """
    def done(sigma, n_iter, method):
        return (sigma, n_iter, method) if full_output else sigma

    if not (np.isfinite(price) and T > 0 and S > 0 and K > 0):
        return done(np.nan, 0, "none")

    disc_K = K * np.exp(-r * T)
    lower = max(S - disc_K, 0.0) if kind == "call" else max(disc_K - S, 0.0)
    upper = S if kind == "call" else disc_K
    if price <= lower or price >= upper:
        return done(np.nan, 0, "none")

    def f(sigma):
        return bs_price(S, K, T, r, sigma, kind) - price

    # ---- 牛顿法 ----
    # 收敛条件看 sigma 的步长，不看价格误差：深度虚值期权的价格本身可能只有 1e-12，
    # "价格误差 < 1e-8" 在任何 sigma 下都成立，会把错误的 sigma 当成解。
    sigma = sigma0
    for i in range(1, max_iter + 1):
        diff = f(sigma)
        vega = bs_vega(S, K, T, r, sigma)
        if vega < 1e-10:          # Vega 接近 0，牛顿步会飞出去
            break
        sigma_new = sigma - diff / vega
        if not (SIGMA_LO < sigma_new < SIGMA_HI):   # 跳出了合理范围
            break
        if abs(sigma_new - sigma) < tol:
            return done(sigma_new, i, "newton")
        sigma = sigma_new

    # ---- 二分法：价格对 sigma 单调递增，区间内一定只有一个根 ----
    lo, hi = SIGMA_LO, SIGMA_HI
    if f(lo) > 0 or f(hi) < 0:
        return done(np.nan, 0, "none")
    for i in range(1, 201):
        mid = 0.5 * (lo + hi)
        if f(mid) > 0:
            hi = mid
        else:
            lo = mid
        if hi - lo < tol:
            return done(0.5 * (lo + hi), i, "bisect")
    return done(0.5 * (lo + hi), 200, "bisect")
