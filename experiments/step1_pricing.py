"""第 1 步：三种方法定价，对照检查点，并用有限差分验证希腊字母。

运行：python experiments/step1_pricing.py
"""
import numpy as np

from _common import AQUA, BLUE, INK_2, ORANGE, SERIES, plt, save
from bs import bs_greeks, bs_price
from mc import mc_price
from trees import crr_price

S, K, T, r, sigma = 100.0, 100.0, 1.0, 0.05, 0.2
failures = []


def check(name, got, ref, tol):
    ok = abs(got - ref) <= tol
    if not ok:
        failures.append(name)
    print(f"  {name:<28s} {got:>10.4f}   参考 {ref:>9.4f}   {'通过' if ok else '不符 ✗'}")


print("== Black-Scholes 价格和平价关系 ==")
call = bs_price(S, K, T, r, sigma, "call")
put = bs_price(S, K, T, r, sigma, "put")
check("看涨价格", call, 10.4506, 5e-5)
check("看跌价格", put, 5.5735, 5e-5)
check("C - P", call - put, 4.8771, 5e-5)
check("S - K e^{-rT}", S - K * np.exp(-r * T), 4.8771, 5e-5)
print(f"  平价关系两边之差: {abs((call - put) - (S - K * np.exp(-r * T))):.2e}")

print("== 希腊字母（解析公式）==")
gc = bs_greeks(S, K, T, r, sigma, "call")
gp = bs_greeks(S, K, T, r, sigma, "put")
check("Delta 看涨", gc["delta"], 0.6368, 5e-5)
check("Delta 看跌", gp["delta"], -0.3632, 5e-5)
check("Gamma", gc["gamma"], 0.01876, 5e-6)
check("Vega", gc["vega"], 37.52, 5e-3)
check("Theta 看涨（每年）", gc["theta"], -6.414, 5e-4)
check("Theta 看跌（每年）", gp["theta"], -1.658, 5e-4)
check("Rho 看涨", gc["rho"], 53.23, 5e-3)
print(f"  Vega 每 1 个百分点: {gc['vega'] / 100:.4f}；Theta 每天: 看涨 {gc['theta'] / 365:.4f}，看跌 {gp['theta'] / 365:.4f}")

print("== 希腊字母：有限差分 vs 解析 ==")
# 中心差分。theta 的定义是对日历时间求导，T 是剩余期限，所以 theta = -dV/dT。
hS, hv, hT, hr = 1e-2, 1e-4, 1e-4, 1e-4
for kind, g in (("call", gc), ("put", gp)):
    def p(S_=S, T_=T, r_=r, v_=sigma):
        return bs_price(S_, K, T_, r_, v_, kind)

    fd = {
        "delta": (p(S_=S + hS) - p(S_=S - hS)) / (2 * hS),
        "gamma": (p(S_=S + hS) - 2 * p() + p(S_=S - hS)) / hS**2,
        "vega": (p(v_=sigma + hv) - p(v_=sigma - hv)) / (2 * hv),
        "theta": -(p(T_=T + hT) - p(T_=T - hT)) / (2 * hT),
        "rho": (p(r_=r + hr) - p(r_=r - hr)) / (2 * hr),
    }
    for name, val in fd.items():
        diff = abs(val - g[name])
        ok = diff < 1e-4 * max(1.0, abs(g[name]))
        if not ok:
            failures.append(f"有限差分 {name} {kind}")
        print(f"  {name:<6s}{kind:<5s} 解析 {g[name]:>10.6f}   差分 {val:>10.6f}   差 {diff:.1e}   {'通过' if ok else '不符 ✗'}")

print("== 二叉树 ==")
for n, ref in ((10, 10.2534), (100, 10.4306), (1000, 10.4486)):
    check(f"CRR 看涨 N={n}", crr_price(S, K, T, r, sigma, n), ref, 5e-5)
am_put = crr_price(S, K, T, r, sigma, 1000, "put", american=True)
check("美式看跌 N=1000", am_put, 6.0896, 5e-5)
check("欧式看跌 N=1000", crr_price(S, K, T, r, sigma, 1000, "put"), put, 3e-3)
print(f"  提前行权的价值: {am_put - put:.4f}")
am_call = crr_price(S, K, T, r, sigma, 1000, "call", american=True)
print(f"  美式看涨 N=1000: {am_call:.4f}（无分红时不该提前行权，应等于欧式的 {crr_price(S, K, T, r, sigma, 1000):.4f}）")

print("== 蒙特卡洛 ==")
mc, se = mc_price(S, K, T, r, sigma, 1_000_000, seed=0)
z = (mc - call) / se
ok = abs(z) < 2
if not ok:
    failures.append("蒙特卡洛")
print(f"  100 万条路径: {mc:.4f} ± {se:.4f}（标准误），偏离解析解 {z:+.2f} 倍标准误   {'通过' if ok else '不符 ✗'}")

# ---------- 图 1：两种数值方法怎样收敛到解析解 ----------
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))

ns = np.unique(np.round(np.logspace(1, 3.3, 60)).astype(int))
err = np.array([crr_price(S, K, T, r, sigma, int(n)) - call for n in ns])
even = ns % 2 == 0
ax1.plot(ns[even], np.abs(err[even]), color=BLUE, marker="o", ms=4, lw=1.5, label="N 为偶数")
ax1.plot(ns[~even], np.abs(err[~even]), color=ORANGE, marker="o", ms=4, lw=1.5, label="N 为奇数")
ax1.plot(ns, 2.0 / ns, color=INK_2, lw=1, ls="--", label="参考线：1/N")
ax1.set_xscale("log")
ax1.set_yscale("log")
ax1.set_xlabel("步数 N")
ax1.set_ylabel("|二叉树价格 − 解析解|")
ax1.set_title("二叉树：误差按 1/N 缩小，奇数步和偶数步各走一条线")
ax1.legend()

paths = np.array([10**k for k in (3, 3.5, 4, 4.5, 5, 5.5, 6)]).astype(int)
est = [mc_price(S, K, T, r, sigma, int(n), seed=0) for n in paths]
vals = np.array([e[0] for e in est])
ses = np.array([e[1] for e in est])
ax2.axhline(call, color=INK_2, lw=1, ls="--", label="解析解 10.4506")
ax2.errorbar(paths, vals, yerr=2 * ses, color=BLUE, marker="o", lw=1.5, capsize=3, label="蒙特卡洛估计 ± 2 倍标准误")
ax2.legend(loc="lower right")
ax2.set_xscale("log")
ax2.set_xlabel("路径数")
ax2.set_ylabel("看涨价格")
ax2.set_title("蒙特卡洛：路径数加 100 倍，误差棒只短 10 倍")
save(fig, "step1_convergence.png")

# ---------- 图 2：希腊字母随股价和剩余期限的变化 ----------
fig, axes = plt.subplots(1, 3, figsize=(13, 3.9))
grid = np.linspace(60, 140, 321)
for (name, title), ax in zip((("delta", "Delta：平值附近从 0 爬到 1"),
                              ("gamma", "Gamma：集中在平值，越临近到期越尖"),
                              ("vega", "Vega：期限越长越大")), axes):
    for t, color in zip((1.0, 0.25, 1 / 12), SERIES):
        label = {1.0: "T = 1 年", 0.25: "T = 3 个月", 1 / 12: "T = 1 个月"}[t]
        ax.plot(grid, bs_greeks(grid, K, t, r, sigma)[name], color=color, label=label)
    ax.set_title(title, fontsize=11)
    ax.set_xlabel("股价 S（行权价 K = 100）")
axes[0].legend()
save(fig, "step1_greeks.png")

print()
if failures:
    raise SystemExit(f"有 {len(failures)} 项不符: {failures}")
print("第 1 步全部检查点通过。")
