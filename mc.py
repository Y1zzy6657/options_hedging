"""蒙特卡洛定价（欧式期权，一步直接模拟到期价格）。"""
import numpy as np


def mc_price(S, K, T, r, sigma, n_paths, seed=0, kind="call"):
    """返回 (价格, 标准误)。

    S_T = S * exp((r - sigma^2/2) T + sigma sqrt(T) Z)，Z ~ N(0, 1)；
    价格 = exp(-rT) * 平均赔付，标准误 = 贴现赔付的样本标准差 / sqrt(n_paths)。
    """
    if kind not in ("call", "put"):
        raise ValueError(f"kind 只能是 'call' 或 'put'，收到 {kind!r}")
    rng = np.random.default_rng(seed)
    z = rng.standard_normal(n_paths)
    s_T = S * np.exp((r - 0.5 * sigma**2) * T + sigma * np.sqrt(T) * z)
    payoff = np.maximum(s_T - K, 0.0) if kind == "call" else np.maximum(K - s_T, 0.0)
    discounted = np.exp(-r * T) * payoff
    return float(discounted.mean()), float(discounted.std(ddof=1) / np.sqrt(n_paths))
