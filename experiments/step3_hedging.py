"""第 3 步：Delta 对冲模拟。

实验 A：每天对冲一次，改变真实波动率 —— 盈亏均值约等于 Vega × (隐含 − 真实)
实验 B：真实 = 隐含，改变对冲频率 —— 盈亏标准差约等于 sqrt(pi/4) × Vega × sigma / sqrt(N)
扩展  ：每股 0.01 的交易成本下，找让"平均盈亏 − 标准差"最大的对冲频率

运行：python experiments/step3_hedging.py
"""
import numpy as np
import pandas as pd

from _common import AQUA, BLUE, DATA_DIR, INK, INK_2, ORANGE, plt, save
from bs import bs_greeks, bs_price
from hedge import delta_hedge

S0 = K = 100.0
T, r, SIGMA_IMP = 0.25, 0.0, 0.2
N_DAILY = 63

premium = bs_price(S0, K, T, r, SIGMA_IMP)
vega = bs_greeks(S0, K, T, r, SIGMA_IMP)["vega"]
print(f"权利金 {premium:.3f}（参考 3.988），Vega {vega:.2f}（参考 19.92）")
assert abs(premium - 3.988) < 5e-4 and abs(vega - 19.92) < 5e-3

# ------------------------------------------------------------ 实验 A
print("\n== 实验 A：每天对冲一次（63 次），改变真实波动率 ==")
ref_A = {0.15: (1.00, 0.46), 0.20: (0.00, 0.44), 0.25: (-0.99, 0.69)}
print(f"  {'真实波动率':<8s}{'平均盈亏':>8s}{'参考':>7s}{'标准差':>8s}{'参考':>7s}{'Vega×差':>9s}{'C(隐含)−C(真实)':>15s}")
pnl_A = {}
for sigma_real, (ref_mean, ref_std) in ref_A.items():
    pnl = delta_hedge(SIGMA_IMP, sigma_real, N_DAILY)
    pnl_A[sigma_real] = pnl
    se = pnl.std(ddof=1) / np.sqrt(len(pnl))
    first_order = vega * (SIGMA_IMP - sigma_real)
    exact = premium - bs_price(S0, K, T, r, sigma_real)
    print(f"  {sigma_real:<12.2f}{pnl.mean():>+9.3f}{ref_mean:>+9.2f}{pnl.std(ddof=1):>10.3f}{ref_std:>9.2f}"
          f"{first_order:>+10.3f}{exact:>+14.3f}")
    assert abs(pnl.mean() - ref_mean) < 0.02 + 3 * se, "实验 A 均值和参考表不符"
    assert abs(pnl.std(ddof=1) - ref_std) < 0.03, "实验 A 标准差和参考表不符"

fig, ax = plt.subplots(figsize=(8.6, 4.4))
bins = np.linspace(-4.5, 3.0, 91)
notes = {0.15: "真实 15% < 隐含：赚", 0.20: "真实 20% = 隐含：不赚不亏", 0.25: "真实 25% > 隐含：亏"}
for (sigma_real, pnl), color in zip(pnl_A.items(), (BLUE, ORANGE, AQUA)):
    ax.hist(pnl, bins=bins, color=color, alpha=0.30, linewidth=0)
    ax.hist(pnl, bins=bins, color=color, histtype="step", linewidth=1.6,
            label=f"{notes[sigma_real]}（均值 {pnl.mean():+.2f}）")
    ax.axvline(pnl.mean(), color=color, lw=1.2, ls="--")
ax.legend(loc="upper left", title="隐含波动率固定 20%，虚线是均值", title_fontsize=9, alignment="left")
ax.set_xlabel("对冲后的最终盈亏（权利金 3.99）")
ax.set_ylabel("路径数（共 5000 条）")
ax.set_title("实验 A：无成本、零漂移下，波动率差影响平均盈亏")
save(fig, "step3_expA.png")

# ------------------------------------------------------------ 实验 B
print("\n== 实验 B：真实 = 隐含 = 0.2，改变对冲频率 ==")
ref_B = {3: 1.86, 13: 0.92, 63: 0.44, 252: 0.22, 1008: 0.11}
coef = np.sqrt(np.pi / 4) * vega * SIGMA_IMP
print(f"  {'再平衡次数':<8s}{'平均盈亏':>8s}{'标准差':>8s}{'参考':>7s}{'公式':>7s}")
std_B = {}
for n, ref_std in ref_B.items():
    pnl = delta_hedge(SIGMA_IMP, SIGMA_IMP, n)
    std_B[n] = pnl.std(ddof=1)
    print(f"  {n:<12d}{pnl.mean():>+9.3f}{std_B[n]:>10.3f}{ref_std:>9.2f}{coef / np.sqrt(n):>9.2f}")
    assert abs(std_B[n] - ref_std) < 0.05 * ref_std + 0.01, "实验 B 标准差和参考表不符"
slope = np.polyfit(np.log(list(std_B)), np.log(list(std_B.values())), 1)[0]
print(f"  log(标准差) 对 log(N) 回归的斜率: {slope:.3f}（理论 −0.5）")

fig, ax = plt.subplots(figsize=(7.2, 4.4))
ns = np.array(list(std_B))
grid = np.geomspace(2.5, 1300, 100)
ax.plot(grid, coef / np.sqrt(grid), color=INK_2, lw=1.2, ls="--", label=r"公式 $\sqrt{\pi/4}\cdot\mathcal{V}\sigma/\sqrt{N}$")
ax.plot(ns, list(std_B.values()), color=BLUE, marker="o", ms=7, lw=0, label="模拟（每点 5000 条路径）")
for n, s in std_B.items():
    ax.annotate(f"{s:.2f}", (n, s), textcoords="offset points", xytext=(8, 6), fontsize=9, color=INK)
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xticks(ns, [str(n) for n in ns])
ax.minorticks_off()
ax.set_xlabel("再平衡次数 N（63 = 每天一次）")
ax.set_ylabel("盈亏标准差")
ax.set_title("实验 B：对冲频率提高 4 倍，误差只减半")
ax.legend()
save(fig, "step3_expB.png")

# ------------------------------------------------------------ 扩展：交易成本
print("\n== 扩展：加入交易成本，找最优对冲频率 ==")
N_GRID = [3, 6, 13, 21, 32, 63, 126, 252, *range(504, 2017, 126), 4032, 8064, 16128]
COSTS = (0.01, 0.05)
LAMBDAS = (0.5, 1.0, 2.0)
# Predefined range: min/max of the five seed-wise argmaxes (ties to smaller N).
rows = []
for seed in range(1, 6):
    for n in N_GRID:
        # At r=0 the same path pays c times total turnover, including liquidation.
        gross, det = delta_hedge(SIGMA_IMP, SIGMA_IMP, n, n_paths=20000,
                                 seed=seed, return_details=True)
        for cost in COSTS:
            pnl = gross - cost * det["shares_traded"]
            for lam in LAMBDAS:
                rows.append(dict(seed=seed, N=n, cost=cost, risk=lam, mean=pnl.mean(),
                                 std=pnl.std(ddof=1), shares=det["shares_traded"].mean(),
                                 objective=pnl.mean() - lam * pnl.std(ddof=1)))
    print("seed", seed, flush=True)
runs = pd.DataFrame(rows)
winners = runs.loc[runs.groupby(["seed", "cost", "risk"]).objective.idxmax()]
print(winners.groupby(["cost", "risk"]).N.value_counts())
summary = runs.groupby(["cost", "risk", "N"]).objective.agg(["mean", "std"])
summary["wins"] = winners.groupby(["cost", "risk", "N"]).size().reindex(summary.index, fill_value=0)
summary.to_csv(DATA_DIR / "step3_objectives.csv")
res = runs[runs.risk == 1].groupby(["N", "cost"], as_index=False)[["mean", "std", "shares"]].mean()
res.to_csv(DATA_DIR / "step3_cost_grid.csv", index=False)

# 总成交股数 ≈ a + kappa * sqrt(N)：每次调仓的股数 ∝ Gamma × 这一步的股价变动 ∝ 1/sqrt(N)，一共 N 次
base = res[res["cost"] == COSTS[0]]
kappa, a0 = np.polyfit(np.sqrt(base["N"]), base["shares"], 1)
print(f"  平均总成交股数 ≈ {a0:.2f} + {kappa:.3f}·√N（建仓和平仓约 1 股，其余是调仓）")
print(f"  {'N':>6s}{'成交股数':>8s}" + "".join(f"{f'均值(c={c})':>13s}{'标准差':>7s}{'均值−标准差':>10s}" for c in COSTS))
for n in N_GRID:
    line = f"  {n:>6d}{base[base['N'] == n]['shares'].iloc[0]:>10.2f}"
    for cost in COSTS:
        x = res[(res["N"] == n) & (res["cost"] == cost)].iloc[0]
        line += f"{x['mean']:>+14.3f}{x['std']:>9.3f}{x['mean'] - x['std']:>+13.3f}"
    print(line)

print("  最优频率（目标 = 平均盈亏 − λ × 标准差；括号里是近似公式 N* = λ·b/(c·κ)，b = 标准差公式的系数）")
best = {}
for cost in COSTS:
    sub = res[res["cost"] == cost]
    for lam in LAMBDAS:
        obj = sub["mean"] - lam * sub["std"]
        n_best = int(sub.loc[obj.idxmax(), "N"])
        best[(cost, lam)] = n_best
        print(f"    成本 {cost:.2f}/股，λ = {lam}: N = {n_best}，约每天 {n_best / 63:.1f} 次，目标值 {obj.max():+.3f}"
              f"（公式 N* ≈ {lam * coef / (cost * kappa):.0f}）")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.4))
ax1.plot(base["N"], coef / np.sqrt(base["N"]), color=INK_2, lw=1.2, ls="--", label=r"无成本时的公式 $\propto 1/\sqrt{N}$")
ax1.plot(base["N"], base["std"], color=BLUE, marker="o", ms=4, label="风险：盈亏标准差")
ax1.plot(base["N"], COSTS[0] * base["shares"], color=ORANGE, marker="o", ms=4, label="平均交易成本 = 0.01 × 成交股数")
ax1.text(700, 0.0165, "成本本身也随路径波动，\n所以对冲太勤时标准差反而回升", fontsize=9, color=INK, va="bottom")
ax1.set_xscale("log")
ax1.set_yscale("log")
ax1.set_xlabel("再平衡次数 N（63 = 每天一次）")
ax1.set_title("每股成本 0.01：对冲越勤，误差越小，成本越高")
ax1.legend(loc="upper center")

for cost, color in zip(COSTS, (BLUE, ORANGE)):
    sub = res[res["cost"] == cost]
    obj = sub["mean"] - sub["std"]
    ax2.plot(sub["N"], obj, color=color, marker="o", ms=4, label=f"每股成本 {cost:.2f}")
    n_best = best[(cost, 1.0)]
    ax2.plot([n_best], [obj.max()], marker="o", ms=11, mfc="none", mec=color, mew=2, lw=0)
    wins = winners[(winners.cost == cost) & (winners.risk == 1)].N
    ax2.annotate(f"种子最优范围\nN={wins.min()}–{wins.max()}", (n_best, obj.max()), textcoords="offset points",
                 xytext=(0, -34), ha="center", fontsize=9, color=INK)
ax2.set_xscale("log")
ax2.set_ylim(-2.2, 0.1)
ax2.set_xlabel("再平衡次数 N（63 = 每天一次）")
ax2.set_ylabel("平均盈亏 − 标准差")
ax2.set_title("两者相加有一个最优频率；成本越高，最优频率越低")
ax2.legend(loc="lower left")
save(fig, "step3_cost.png")

print("\n第 3 步：实验 A、B 和参考表吻合。")
