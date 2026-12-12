"""Black-Scholes 欧式期权定价和希腊字母（无分红）。

所有函数都支持 numpy 数组输入（逐元素计算）。
"""
import numpy as np
from scipy.stats import norm


def _d1_d2(S, K, T, r, sigma):
    sqrt_T = np.sqrt(T)
    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * sqrt_T)
    d2 = d1 - sigma * sqrt_T
    return d1, d2


def _check_kind(kind):
    if kind not in ("call", "put"):
        raise ValueError(f"kind 只能是 'call' 或 'put'，收到 {kind!r}")


def _inputs(S, K, T, r, sigma):
    args = [np.asarray(x, dtype=float) for x in (S, K, T, r, sigma)]
    for name, x in zip(("S", "K", "T", "r", "sigma"), args):
        if not np.isfinite(x).all():
            raise ValueError(f"{name} must be finite")
        if name in ("S", "K") and np.any(x <= 0):
            raise ValueError(f"{name} must be positive")
        if name in ("T", "sigma") and np.any(x < 0):
            raise ValueError(f"{name} must be nonnegative")
    return args


def bs_price(S, K, T, r, sigma, kind="call"):
    """欧式期权价格。T 以年为单位，sigma 为年化波动率。

    T = 0 时返回内在价值。
    """
    _check_kind(kind)
    S, K, T, r, sigma = _inputs(S, K, T, r, sigma)
    strike = np.where(T == 0, K, K * np.exp(-r * T))
    limit = np.maximum(S - strike if kind == "call" else strike - S, 0.0)
    alive = (T > 0) & (sigma > 0)
    # 在已到期的位置用占位值避免除以 0，最后再用确定性价格覆盖
    T_safe = np.where(alive, T, 1.0)
    sig_safe = np.where(alive, sigma, 1.0)
    d1, d2 = _d1_d2(S, K, T_safe, r, sig_safe)
    disc = np.exp(-r * T_safe)
    if kind == "call":
        price = S * norm.cdf(d1) - K * disc * norm.cdf(d2)
    else:
        price = K * disc * norm.cdf(-d2) - S * norm.cdf(-d1)
    out = np.where(alive, price, limit)
    return float(out) if out.ndim == 0 else out


def _greek_args(S, K, T, r, sigma):
    S, K, T, r, sigma = _inputs(S, K, T, r, sigma)
    scale = sigma * np.sqrt(T)
    if np.all(scale > 0):
        d1, d2 = _d1_d2(S, K, T, r, sigma)
    else:
        gap = S - K * np.exp(-r * T)
        limit = np.where(gap == 0, 0., np.copysign(np.inf, gap))
        d1 = np.where(scale == 0, limit,
                      (np.log(S/K) + (r + .5*sigma**2)*T) / np.where(scale == 0, 1, scale))
        d2 = d1 - scale
    return S, K, T, r, sigma, d1, d2


def bs_delta(S, K, T, r, sigma, kind="call"):
    """只算 Delta（对冲模拟里每一步都要用，单独写一个省时间）。"""
    _check_kind(kind)
    S, K, T, r, sigma, d1, _ = _greek_args(S, K, T, r, sigma)
    return norm.cdf(d1) if kind == "call" else norm.cdf(d1) - 1.0


def bs_vega(S, K, T, r, sigma):
    S, K, T, r, sigma, d1, _ = _greek_args(S, K, T, r, sigma)
    return S * norm.pdf(d1) * np.sqrt(T)


def bs_greeks(S, K, T, r, sigma, kind="call"):
    """返回 dict：delta, gamma, vega, theta, rho。

    单位：vega 对应 sigma 变动 1.00（不是 1 个百分点）；theta 是每年（除以 365 得每天）；
    rho 对应 r 变动 1.00。gamma 和 vega 对看涨、看跌相同。
    """
    _check_kind(kind)
    S, K, T, r, sigma, d1, d2 = _greek_args(S, K, T, r, sigma)
    sqrt_T = np.sqrt(T)
    disc = np.exp(-r * T)
    pdf_d1 = norm.pdf(d1)

    singular = (T == 0) | (sigma == 0)
    kink = singular & (d1 == 0)
    gamma = np.where(kink, np.nan, pdf_d1 / np.where(singular, 1., S * sigma * sqrt_T))
    vega = S * pdf_d1 * sqrt_T
    decay = -S * pdf_d1 * sigma / (2.0 * np.where(T == 0, 1., sqrt_T))  # theta 里看涨、看跌共有的一项
    if kind == "call":
        delta = norm.cdf(d1)
        theta = decay - r * K * disc * norm.cdf(d2)
        rho = K * T * disc * norm.cdf(d2)
    else:
        delta = norm.cdf(d1) - 1.0
        theta = decay + r * K * disc * norm.cdf(-d2)
        rho = -K * T * disc * norm.cdf(-d2)
    theta = np.where((T == 0) | kink, np.nan, theta)
    rho = np.where(kink & (T > 0), np.nan, rho)
    return {"delta": delta, "gamma": gamma, "vega": vega, "theta": theta, "rho": rho}
