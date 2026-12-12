"""CRR 二叉树定价（欧式和美式）。"""
import numpy as np


def crr_price(S, K, T, r, sigma, N, kind="call", american=False):
    """Cox-Ross-Rubinstein 二叉树。

    u = exp(sigma*sqrt(dt))，d = 1/u，风险中性概率 q = (exp(r*dt) - d) / (u - d)。
    从到期日的 N+1 个节点倒推回今天；american=True 时每个节点和立即行权的价值取较大者。
    """
    if kind not in ("call", "put"):
        raise ValueError(f"kind 只能是 'call' 或 'put'，收到 {kind!r}")
    if isinstance(N, bool) or not isinstance(N, (int, np.integer)):
        raise TypeError("N must be an integer")
    if N < 1:
        raise ValueError("N must be at least 1")
    for name, value in dict(S=S, K=K, T=T, r=r, sigma=sigma).items():
        if not np.isfinite(value) or (name != "r" and value <= 0):
            raise ValueError(f"{name} must be finite" + ("" if name == "r" else " and positive"))
    dt = T / N
    u = np.exp(sigma * np.sqrt(dt))
    d = 1.0 / u
    q = (np.exp(r * dt) - d) / (u - d)
    if not 0.0 < q < 1.0:
        raise ValueError("风险中性概率不在 (0, 1) 内：步长太大，请增大 N")
    disc = np.exp(-r * dt)
    sign = 1.0 if kind == "call" else -1.0

    # 第 n 层的节点 j（上涨 j 次）的股价是 S * u^j * d^(n-j) = S * u^(2j-n)
    j = np.arange(N + 1)
    values = np.maximum(sign * (S * u ** (2 * j - N) - K), 0.0)

    for n in range(N - 1, -1, -1):
        values = disc * (q * values[1:] + (1.0 - q) * values[:-1])
        if american:
            stock = S * u ** (2 * np.arange(n + 1) - n)
            values = np.maximum(values, sign * (stock - K))
    return float(values[0])
