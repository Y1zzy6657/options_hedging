"""隐含波动率：先用牛顿法，走不通时退回二分法。"""
import numpy as np

from bs import bs_price, bs_vega

SIGMA_LO, SIGMA_HI = 1e-6, 10.0  # 二分法的搜索区间（年化波动率 0.0001% 到 1000%）


def implied_vol(price, S, K, T, r, kind="call", sigma0=0.5, tol=1e-8, max_iter=50, full_output=False,
                return_residual=False):
    """从期权价格反解 Black-Scholes 隐含波动率。

    无解时返回 NaN：价格不高于"波动率为 0 时的价格"（即低于内在价值），
    或者不低于价格上限（看涨是 S，看跌是 K e^{-rT}）。
    full_output=True 时返回 (sigma, 迭代次数, 方法)，方法是 "newton" / "bisect" / "none"。
    return_residual=True 另附有符号回代价格误差。
    """
    def done(sigma, n_iter, method):
        result = (sigma, n_iter, method) if full_output else (sigma,)
        if return_residual:
            residual = bs_price(S, K, T, r, sigma, kind) - price if np.isfinite(sigma) else np.nan
            return (*result, residual)
        return result if full_output else sigma

    if kind not in ("call", "put"):
        raise ValueError("invalid option kind")
    if (not np.isfinite([price, S, K, T, r, sigma0, tol]).all()
            or min(T, S, K, sigma0, tol) <= 0
            or not isinstance(max_iter, (int, np.integer)) or isinstance(max_iter, bool)
            or max_iter < 0):
        return done(np.nan, 0, "none")

    disc_K = K * np.exp(-r * T)
    lower = max(S - disc_K, 0.0) if kind == "call" else max(disc_K - S, 0.0)
    upper = S if kind == "call" else disc_K
    if not np.isfinite(disc_K) or price <= lower or price >= upper:
        return done(np.nan, 0, "none")

    # Solve for the OTM time value to avoid repeated ITM cancellation.
    side = ("put" if kind == "call" else "call") if lower else kind
    target = price - lower

    def f(sigma):
        return bs_price(S, K, T, r, sigma, side) - target

    def matches(sigma):
        residual = bs_price(S, K, T, r, sigma, kind) - price
        return np.isfinite(residual) and abs(residual) <= tol

    lo, hi = SIGMA_LO, SIGMA_HI
    left, right = f(lo), f(hi)
    if not (np.isfinite([left, right]).all() and left <= 0 <= right):
        return done(np.nan, 0, "none")

    # ---- 牛顿法 ----
    # 收敛条件看 sigma 的步长，不看价格误差：深度虚值期权的价格本身可能只有 1e-12，
    # "价格误差 < 1e-8" 在任何 sigma 下都成立，会把错误的 sigma 当成解。
    sigma = np.clip(sigma0, lo, hi)
    for i in range(1, max_iter + 1):
        diff = f(sigma)
        vega = bs_vega(S, K, T, r, sigma)
        if vega < 1e-10:          # Vega 接近 0，牛顿步会飞出去
            break
        sigma_new = sigma - diff / vega
        if not (SIGMA_LO < sigma_new < SIGMA_HI):   # 跳出了合理范围
            break
        if abs(sigma_new - sigma) < tol and matches(sigma_new):
            return done(sigma_new, i, "newton")
        sigma = sigma_new

    # ---- 二分法：价格对 sigma 单调递增，区间内一定只有一个根 ----
    for i in range(1, 201):
        mid = 0.5 * (lo + hi)
        value = f(mid)
        if not np.isfinite(value):
            return done(np.nan, i, "none")
        if value > 0:
            hi = mid
        else:
            lo = mid
        if hi - lo < tol and matches(0.5 * (lo + hi)):
            return done(0.5 * (lo + hi), i, "bisect")
    return done(np.nan, 200, "none")
