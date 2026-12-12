"""第 4 步：在 SPY 真实历史上回放"卖期权 + 每日 Delta 对冲"。

规则（2010 年至今，每月一笔）：
    每月第一个交易日收盘：卖出一张 30 天后到期的平值看涨期权（K = 当天收盘价），
    用 VIX/100 当隐含波动率、13 周国库券利率当无风险利率，按 Black-Scholes 定价收权利金。
    之后每个交易日收盘把持股调到当天的 Delta（波动率始终用建仓日的 VIX）。
    到期日（建仓日 + 30 个日历日，不是交易日就往前取）收盘结算。
    盈亏按建仓日股价的百分比报告，这样 2010 年和 2026 年的月份可以直接比较。
    不计交易成本。股价用复权收盘价，相当于持股期间分红再投资。

运行：
    python experiments/step4_replay.py            # 联网更新数据并缓存到 data/
    python experiments/step4_replay.py --offline  # 只用 data/ 里的缓存
"""
import argparse

import numpy as np
import pandas as pd

from _common import BLUE, DATA_DIR, INK, INK_2, ORANGE, RED, plt, save
from bs import bs_delta, bs_price, bs_vega

START = "2010-01-01"
EVENTS = {"2015-08": "2015 年 8 月\n人民币贬值引发抛售", "2018-02": "2018 年 2 月\n波动率末日", "2020-03": "2020 年 3 月\n新冠"}


def load_data(offline):
    path = DATA_DIR / "spy_vix_daily.csv"
    if not offline:
        import yfinance as yf

        cols = {}
        for name, ticker, field in (("spy", "SPY", "Adj Close"), ("spy_raw", "SPY", "Close"),
                                    ("vix", "^VIX", "Close"), ("irx", "^IRX", "Close")):
            s = yf.Ticker(ticker).history(start="2009-12-15", auto_adjust=False)[field]
            s.index = pd.DatetimeIndex(s.index.date)
            cols[name] = s
        df = pd.DataFrame(cols)
        df.index.name = "date"
        df.to_csv(path)
        print(f"  数据已缓存：data/{path.name}")
    df = pd.read_csv(path, index_col="date", parse_dates=True)
    df["irx"] = df["irx"].ffill()
    df = df.dropna(subset=["spy"]).loc["2009-12-15":]
    print("有 SPY 无 VIX 的交易日", df.vix.isna().sum())
    return df


def replay(df, live_vol=False, vol_scale=1.0):
    """返回每月一行的结果表。

    live_vol=True 时每天用当天的 VIX 算 Delta；vol_scale 把 VIX 乘一个系数再定价
    （VIX 比平值隐含波动率高，见 README）。两个都是稳健性检查用的。
    """
    dates = df.index
    first_days = df.loc[START:].groupby([df.loc[START:].index.year, df.loc[START:].index.month]).head(1).index
    rows = []
    for entry in first_days:
        target = entry + pd.Timedelta(days=30)
        if target > dates[-1]:
            break                                   # 这一笔还没到期，不算
        expiry = dates[dates <= target][-1]
        window = df.loc[entry:expiry]
        if pd.isna(window.vix.iloc[0]):
            continue  # no entry quote: do not shift the entry forward
        if live_vol:
            window = window.assign(vix=window.vix.ffill())
        T0 = (expiry - entry).days / 365.0
        S0 = window["spy"].iloc[0]
        sigma = vol_scale * window["vix"].iloc[0] / 100.0
        r = window["irx"].iloc[0] / 100.0

        premium = bs_price(S0, S0, T0, r, sigma)
        shares = float(bs_delta(S0, S0, T0, r, sigma))
        cash = premium - shares * S0
        prev = entry
        for day, row in window.iloc[1:].iterrows():
            cash *= np.exp(r * (day - prev).days / 365.0)
            prev = day
            if day < expiry:
                tau = (expiry - day).days / 365.0
                vol = vol_scale * row["vix"] / 100.0 if live_vol else sigma
                new_shares = float(bs_delta(row["spy"], S0, tau, r, vol))
                cash -= (new_shares - shares) * row["spy"]
                shares = new_shares
        S_T = window["spy"].iloc[-1]
        pnl = cash + shares * S_T - max(S_T - S0, 0.0)

        log_ret = np.log(window["spy"]).diff().dropna()
        realized = np.sqrt((log_ret**2).sum() / T0)       # 和 T0 用同一个日历时间口径年化
        rows.append({
            "entry": entry, "expiry": expiry, "days": (expiry - entry).days,
            "implied": sigma, "realized": realized, "r": r,
            "premium_pct": 100 * premium / S0,
            "pnl_pct": 100 * pnl / S0,
            "vega_pred_pct": 100 * float(bs_vega(S0, S0, T0, r, sigma)) * (sigma - realized) / S0,
            "spy_ret_pct": 100 * (S_T / S0 - 1),
        })
    return pd.DataFrame(rows).set_index("entry")


def nw_t(values, lag=6):
    """Bartlett HAC t for a constant, autocovariances divided by n."""
    x = np.asarray(values, dtype=float)
    n = len(x)
    if not 0 <= lag < n:
        raise ValueError("lag must be between 0 and n-1")
    z = x - x.mean()
    ss = z @ z + 2 * sum((1 - k / (lag + 1)) * (z[k:] @ z[:-k])
                         for k in range(1, lag + 1))
    return x.sum() / np.sqrt(ss)


def block_ci(values):
    """Circular moving blocks of six months, percentile interval."""
    x = np.asarray(values)
    n = len(x)
    starts = np.random.default_rng(42).integers(n, size=(10000, (n + 5) // 6))
    idx = ((starts[..., None] + np.arange(6)) % n).reshape(10000, -1)
    return np.quantile(x[idx[:, :n]].mean(axis=1), [.025, .975])


def describe(res, label):
    p = res["pnl_pct"]
    skew = ((p - p.mean()) ** 3).mean() / p.std(ddof=0) ** 3
    print(f"  [{label}] {len(p)} 个月：赚钱月份 {100 * (p > 0).mean():.1f}%，均值 {p.mean():+.3f}%，中位数 {p.median():+.3f}%，"
          f"标准差 {p.std():.3f}%，偏度 {skew:+.2f}，最好 {p.max():+.2f}%，最差 {p.min():+.2f}%，累计 {p.sum():+.1f}%")
    return skew


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()

    df = load_data(args.offline)
    print(f"== SPY / VIX 日线：{df.index[0]:%Y-%m-%d} 至 {df.index[-1]:%Y-%m-%d}，{len(df)} 个交易日 ==")
    res = replay(df)
    res.to_csv(DATA_DIR / "step4_monthly.csv")
    p = res["pnl_pct"]

    print(f"  第一笔 {res.index[0]:%Y-%m-%d}，最后一笔 {res.index[-1]:%Y-%m-%d}（到期 {res['expiry'].iloc[-1]:%Y-%m-%d}）")
    skew = describe(res, "主结果")
    overlap = (res.expiry - res.index.to_series().shift(-1)).dt.days
    print("重叠数、最长天数", (overlap > 0).sum(), overlap.max(), "自相关", p.autocorr())
    print("NW", {k: float(nw_t(p, k)) for k in (3, 6, 12)}, "CI", block_ci(p))
    t_stat = p.mean() / (p.std() / np.sqrt(len(p)))
    print(f"  IID t 值 {t_stat:.2f}；月度均值/标准差 × √12 = {p.mean() / p.std() * np.sqrt(12):.2f}")
    print(f"  平均权利金 {res['premium_pct'].mean():.2f}%（占股价）；平均每月赚到权利金的 {100 * p.mean() / res['premium_pct'].mean():.1f}%")

    gap = res["implied"] - res["realized"]
    print(f"  波动率风险溢价：VIX 平均 {100 * res['implied'].mean():.2f}%，事后真实波动率平均 {100 * res['realized'].mean():.2f}%，"
          f"差 {100 * gap.mean():+.2f} 个点；VIX 高于真实波动率的月份占 {100 * (gap > 0).mean():.1f}%")
    corr = np.corrcoef(res["pnl_pct"], res["vega_pred_pct"])[0, 1]
    print(f"  盈亏和 Vega×(隐含−真实) 的相关系数 {corr:.3f}；后者均值 {res['vega_pred_pct'].mean():+.3f}%")

    print("  最差的 5 个月：")
    for entry, row in res.nsmallest(5, "pnl_pct").iterrows():
        print(f"    {entry:%Y-%m-%d} 建仓：盈亏 {row['pnl_pct']:+.2f}%（权利金 {row['premium_pct']:.2f}%），VIX {100 * row['implied']:.1f} → 真实 {100 * row['realized']:.1f}，"
              f"SPY 当月 {row['spy_ret_pct']:+.1f}%")
    print("  标出的三个时点：")
    for key in EVENTS:
        row = res.loc[key].iloc[0]
        rank = int((p < row["pnl_pct"]).sum()) + 1
        print(f"    {key}：盈亏 {row['pnl_pct']:+.2f}%（第 {rank} 差），VIX {100 * row['implied']:.1f} → 真实 {100 * row['realized']:.1f}，SPY 当月 {row['spy_ret_pct']:+.1f}%")
    worst = p.min()
    print(f"  最差一个月亏掉的钱，相当于 {abs(worst) / p.mean():.0f} 个平均月的盈利、{abs(worst) / p.median():.0f} 个中位数月的盈利")

    print("  稳健性：")
    describe(replay(df, live_vol=True), "每天用当天 VIX 算 Delta")
    describe(res.loc[:"2019-12"], "2010–2019")
    describe(res.loc["2020-01":], "2020 至今")

    # VIX 是按整条微笑算出来的（包含很贵的虚值看跌），比平值隐含波动率高。
    # 把定价波动率打个折，看结论对这个假设有多敏感。
    print("  敏感性：定价波动率 = 系数 × VIX")
    for scale in (1.0, 0.95, 0.90, 0.85, 0.80):
        q = replay(df, vol_scale=scale)["pnl_pct"]
        print(f"    系数 {scale:.2f}: 赚钱月份 {100 * (q > 0).mean():.1f}%，均值 {q.mean():+.3f}%，NW6 {nw_t(q):+.3f}，IID {q.mean() / (q.std() / np.sqrt(len(q))):+.2f}，"
              f"最差 {q.min():+.2f}%，累计 {q.sum():+.1f}%")
    lo_s, hi_s = 0.5, 1.0
    for _ in range(25):
        mid = 0.5 * (lo_s + hi_s)
        if replay(df, vol_scale=mid)["pnl_pct"].mean() > 0:
            hi_s = mid
        else:
            lo_s = mid
    print(f"    平均盈亏刚好为 0 的系数：{0.5 * (lo_s + hi_s):.3f}（真实波动率均值 / VIX 均值 = {res['realized'].mean() / res['implied'].mean():.3f}）")

    # ---------------- 图 1：分布 + 累计 ----------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.7), gridspec_kw={"width_ratios": [1, 1.25]})
    lo = np.floor(p.min() * 4) / 4
    bins = np.arange(lo, p.max() + 0.25, 0.125)
    ax1.hist(p[p >= 0], bins=bins, color=BLUE, linewidth=0.6, edgecolor="#fcfcfb", label=f"赚钱的月份（{(p > 0).sum()} 个）")
    ax1.hist(p[p < 0], bins=bins, color=ORANGE, linewidth=0.6, edgecolor="#fcfcfb", label=f"亏钱的月份（{(p <= 0).sum()} 个）")
    top = ax1.get_ylim()[1]
    for (key, text), frac, ha in zip(EVENTS.items(), (0.50, 0.36, 0.22), ("right", "right", "left")):
        x = res.loc[key, "pnl_pct"].iloc[0]
        ax1.annotate(f"{text.split(chr(10))[0]}：{x:+.2f}%", (x, 1), xytext=(x, top * frac), ha=ha, fontsize=9, color=INK,
                     arrowprops={"arrowstyle": "-", "color": INK_2, "lw": 0.8, "relpos": (1.0 if ha == "right" else 0.0, 0)})
    ax1.set_xlabel("单月盈亏（占建仓日股价的 %）")
    ax1.set_ylabel("月份数")
    ax1.set_title(f"NW(6) t={nw_t(p):.2f}：{100 * (p > 0).mean():.0f}% 的月份小赚，左尾很长（偏度 {skew:+.1f}）")
    ax1.legend(loc="upper left")

    cum = p.cumsum()
    ax2.plot(res["expiry"], cum, color=BLUE, lw=2)
    ax2.axhline(0, color=INK_2, lw=0.8)
    for (key, text), (offset, ha) in zip(EVENTS.items(), (((8, -44), "left"), ((-8, 14), "right"), ((8, -44), "left"))):
        row = res.loc[key].iloc[0]
        y = cum.loc[key].iloc[0]
        ax2.plot([row["expiry"]], [y], marker="o", ms=8, color=RED, mec="#fcfcfb", mew=2, lw=0)
        ax2.annotate(f"{text}\n当月 {row['pnl_pct']:+.2f}%", (row["expiry"], y), textcoords="offset points", xytext=offset,
                     fontsize=9, color=INK, ha=ha)
    ax2.set_ylabel("累计盈亏（各月百分比直接相加）")
    ax2.set_title(f"累计曲线：平时慢慢爬，最差的一个月跌掉 {abs(worst) / p.mean():.0f} 个平均月的盈利")
    fig.text(0.01, -0.03, f"SPY 复权日线和 VIX（yfinance），{res.index[0]:%Y-%m} 至 {res.index[-1]:%Y-%m}，共 {len(res)} 笔；"
             "每月初卖 30 天平值看涨并每日 Delta 对冲，用 VIX 定价，不计交易成本。", fontsize=8.5, color=INK_2, ha="left")
    fig.tight_layout()
    save(fig, "step4_replay.png")

    # ---------------- 图 2：盈亏来自哪里 ----------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.5))
    ax1.scatter(100 * gap, p, s=16, color=BLUE, alpha=0.6, linewidths=0)
    xs = np.array([100 * gap.min(), 100 * gap.max()])
    avg_vega_pct = (res["vega_pred_pct"] / (100 * gap)).median()        # 每 1 个波动率点对应的盈亏（%）
    ax1.plot(xs, avg_vega_pct * xs, color=INK_2, lw=1.2, ls="--", label=r"一阶近似：$\mathcal{V}\times(\sigma_{imp}-\sigma_{real})$")
    for key, text in EVENTS.items():
        row = res.loc[key].iloc[0]
        ax1.plot([100 * (row["implied"] - row["realized"])], [row["pnl_pct"]], marker="o", ms=8, color=RED, mec="#fcfcfb", mew=2, lw=0)
        ax1.annotate(text.split("\n")[0], (100 * (row["implied"] - row["realized"]), row["pnl_pct"]), textcoords="offset points",
                     xytext=(-10, -3) if key != "2020-03" else (10, -3), ha="right" if key != "2020-03" else "left", fontsize=9, color=INK)
    ax1.text(-30, -4.4, "大跌的月份亏得比直线少：\n股价远离行权价之后 Gamma 变小，\n后面再怎么波动也伤不到这张期权", fontsize=9, color=INK, va="top")
    ax1.axhline(0, color=INK_2, lw=0.8)
    ax1.axvline(0, color=INK_2, lw=0.8)
    ax1.set_xlabel("建仓日 VIX − 之后 30 天的真实波动率（波动率点）")
    ax1.set_ylabel("单月盈亏（%）")
    ax1.set_title(f"盈亏大致等于波动率之差乘以 Vega（相关系数 {corr:.2f}）")
    ax1.legend(loc="upper left")

    ax2.plot(res.index, 100 * res["implied"], color=BLUE, lw=1.6, label="建仓日 VIX（隐含）")
    ax2.plot(res.index, 100 * res["realized"], color=ORANGE, lw=1.6, label="之后 30 天的真实波动率")
    ax2.set_ylabel("年化波动率（%）")
    ax2.set_title(f"VIX 在 {100 * (gap > 0).mean():.0f}% 的月份高于事后真实波动率，平均高 {100 * gap.mean():.1f} 个点")
    ax2.legend(loc="upper left")
    fig.tight_layout()
    save(fig, "step4_vrp.png")


if __name__ == "__main__":
    main()
