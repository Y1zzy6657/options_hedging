"""第 2 步：隐含波动率求解器的检查 + SPY 波动率微笑。

运行：
    python experiments/step2_smile.py            # 联网拉最新期权链，并把快照存进 data/
    python experiments/step2_smile.py --offline  # 不联网，用 data/ 里最新的一份快照

价格来源：
    盘中（美东 9:30–16:00）bid/ask 有效，用中间价 (bid+ask)/2，去掉 bid = 0 的合约。
    收盘后 yfinance 把 bid/ask 清零，这时退回"收盘前 45 分钟内的最后成交价"，结果只能算近似，
    脚本会在输出和图上注明。想要严格按中间价的版本，盘中重跑一次即可。
"""
import argparse
import json

import numpy as np
import pandas as pd

from _common import DATA_DIR, INK_2, plt, save
from bs import bs_delta, bs_price
from iv import implied_vol

TARGET_DAYS = (7, 14, 45, 105)      # 想要的几个期限（天），各取最接近的周五到期日
FRESH_MINUTES = 45                   # 收盘后模式：只用最后 45 分钟内成交过的合约
MIN_PRICE = 0.05                     # 价格太低时一个最小报价单位就是很大的相对误差
FIT_MIN_DELTA = 0.05                 # 二次拟合只用 |Delta| >= 0.05 的合约
ORDINAL_BLUES = ["#0d366b", "#1c5cab", "#3987e5", "#86b6ef"]   # 到期日由近到远：由深到浅
COLS = ["expiry", "kind", "strike", "lastPrice", "bid", "ask", "volume", "openInterest",
        "impliedVolatility", "lastTradeDate"]


# ---------------------------------------------------------------- 求解器检查
def solver_checks():
    print("== 求解器检查 ==")
    sigma, n_iter, method = implied_vol(10.4506, 100, 100, 1.0, 0.05, sigma0=0.5, full_output=True)
    print(f"  价格 10.4506，从 0.5 出发：sigma = {sigma:.4f}，{method} 迭代 {n_iter} 次")
    assert abs(sigma - 0.2) < 1e-4 and n_iter <= 4

    # 深度虚值：先用已知 sigma 算价格，再反解，必须还原，且不能抛异常
    worst, used = 0.0, {"newton": 0, "bisect": 0, "none": 0}
    for K in (20, 50, 80, 100, 120, 150, 200, 300):
        for kind in ("call", "put"):
            otm = (kind == "call" and K >= 100) or (kind == "put" and K <= 100)
            for true_sigma in (0.05, 0.2, 0.8, 2.0):
                for T in (0.02, 0.25, 2.0):
                    price = bs_price(100, K, T, 0.02, true_sigma, kind)
                    got, _, method = implied_vol(price, 100, K, T, 0.02, kind, full_output=True)
                    used[method] += 1
                    if otm and method != "none":
                        worst = max(worst, abs(got - true_sigma))
    print(f"  192 组参数往返：牛顿 {used['newton']}，二分 {used['bisect']}，无解 {used['none']}"
          f"（价格在浮点精度下已等于 0 或内在价值）；虚值合约还原的最大误差 {worst:.1e}")
    assert worst < 1e-6
    below = implied_vol(4.0, 100, 95, 1.0, 0.05)       # 内在价值下限是 100 - 95 e^{-0.05} = 9.63
    print(f"  价格低于内在价值：返回 {below}")
    assert np.isnan(below)


# ---------------------------------------------------------------- 数据
def fetch_snapshot():
    import yfinance as yf

    ticker = yf.Ticker("SPY")
    now = pd.Timestamp.now(tz="UTC")
    spot = float(ticker.history(period="1d", interval="1m")["Close"].iloc[-1])
    try:
        r = float(yf.Ticker("^IRX").history(period="5d")["Close"].iloc[-1]) / 100.0   # 13 周国库券
    except Exception as exc:
        raise RuntimeError("Cannot fetch ^IRX") from exc
    if not np.isfinite(r):
        raise ValueError("Nonfinite ^IRX")
    fridays = [e for e in ticker.options if pd.Timestamp(e).day_of_week == 4]
    days = np.array([(pd.Timestamp(e, tz="UTC") - now).days for e in fridays])
    chosen = []
    for target in TARGET_DAYS:
        ok = np.where(days >= 4)[0]
        e = fridays[ok[np.argmin(np.abs(days[ok] - target))]]
        if e not in chosen:
            chosen.append(e)
    frames = []
    for e in chosen:
        chain = ticker.option_chain(e)
        for kind, df in (("call", chain.calls), ("put", chain.puts)):
            frames.append(df.assign(expiry=e, kind=kind)[COLS])
    chain = pd.concat(frames, ignore_index=True)
    stamp = now.strftime("%Y%m%d_%H%MUTC")
    chain.to_csv(DATA_DIR / f"spy_chain_{stamp}.csv", index=False)
    meta = {"fetched_at": now.isoformat(), "spot": spot, "r": r, "expiries": chosen}
    (DATA_DIR / f"spy_chain_{stamp}.json").write_text(json.dumps(meta, indent=2))
    print(f"  快照已存：data/spy_chain_{stamp}.csv")
    return chain, meta


def load_snapshot():
    files = sorted(DATA_DIR.glob("spy_chain_*.csv"))
    if not files:
        raise SystemExit("data/ 里没有期权链快照，先联网跑一次（不带 --offline）")
    chain = pd.read_csv(files[-1])
    meta = json.loads(files[-1].with_suffix(".json").read_text())
    print(f"  读取快照：data/{files[-1].name}")
    return chain, meta


# ---------------------------------------------------------------- 微笑
def build_smiles(chain, meta):
    chain = chain.copy()
    chain["lastTradeDate"] = pd.to_datetime(chain["lastTradeDate"], utc=True)
    spot, r = meta["spot"], meta["r"]

    if not np.isfinite(r):
        raise ValueError("Nonfinite snapshot rate")
    chain = chain.loc[~(chain["ask"] < chain["bid"])]
    quoted = (chain["bid"] > 0) & (chain["ask"] > 0)
    if quoted.mean() > 0.5:
        mode = "mid"
        quote_time = pd.Timestamp(meta["fetched_at"])
        chain = chain[quoted].assign(price=lambda d: 0.5 * (d["bid"] + d["ask"]))
    else:
        mode = "last"
        quote_time = chain["lastTradeDate"].max()
        fresh = chain["lastTradeDate"] >= quote_time - pd.Timedelta(minutes=FRESH_MINUTES)
        chain = chain[fresh].assign(price=lambda d: d["lastPrice"])
    chain = chain[chain["price"] >= MIN_PRICE]

    rows = []
    for expiry, grp in chain.groupby("expiry"):
        expire_at = pd.Timestamp(f"{expiry} 16:00", tz="America/New_York")
        T = (expire_at - quote_time).total_seconds() / (365 * 86400)

        # 用平值附近的看涨看跌平价反推远期价格 F：C - P = e^{-rT} (F - K)。
        # 这样分红和"现货价与期权报价不同步"都被吸收进 F，不用另外估计。
        calls = grp[grp["kind"] == "call"].set_index("strike")["price"]
        puts = grp[grp["kind"] == "put"].set_index("strike")["price"]
        both = pd.concat([calls, puts], axis=1, keys=["c", "p"]).dropna()
        near = both[np.abs(both.index / spot - 1) < 0.02]
        F = float(np.median(near.index + np.exp(r * T) * (near["c"] - near["p"])))
        S_eff = F * np.exp(-r * T)                    # 扣掉分红现值之后的"有效现货价"

        otm = grp[((grp["kind"] == "put") & (grp["strike"] < F)) | ((grp["kind"] == "call") & (grp["strike"] >= F))]
        for _, o in otm.iterrows():
            sigma = implied_vol(o["price"], S_eff, o["strike"], T, r, o["kind"])
            if np.isnan(sigma):
                continue
            rows.append({
                "expiry": expiry, "T": T, "F": F, "kind": o["kind"], "strike": o["strike"],
                "price": o["price"], "iv": sigma, "iv_yf": o["impliedVolatility"],
                "m": np.log(o["strike"] / F) / np.sqrt(T),
                "delta": float(bs_delta(S_eff, o["strike"], T, r, sigma, o["kind"])),
            })
    return pd.DataFrame(rows), mode, quote_time


def fit_smiles(smiles):
    """每个到期日拟合 iv = a + b m + c m^2，返回每个到期日一行的结果表。"""
    out = []
    for expiry, g in smiles.groupby("expiry"):
        core = g[np.abs(g["delta"]) >= FIT_MIN_DELTA]
        c, b, a = np.polyfit(core["m"], core["iv"], 2)
        resid = core["iv"] - (a + b * core["m"] + c * core["m"] ** 2)
        T = g["T"].iloc[0]
        out.append({
            "expiry": expiry, "days": T * 365, "F": g["F"].iloc[0], "n": len(core),
            "a": a, "b": b, "c": c, "r2": 1 - resid.var() / core["iv"].var(),
            "m_lo": core["m"].min(), "m_hi": core["m"].max(),
            # 行权价每低 1%，隐含波动率高多少个波动率点（按行权价看的斜率 = b / sqrt(T)）
            "skew_per_1pct": -b / np.sqrt(T),
        })
    return pd.DataFrame(out)


def plot_smiles(smiles, fits, mode, quote_time):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8))
    expiries = list(fits["expiry"])
    for expiry, color in zip(expiries, ORDINAL_BLUES):
        g = smiles[smiles["expiry"] == expiry].sort_values("strike")
        f = fits[fits["expiry"] == expiry].iloc[0]
        core = g[np.abs(g["delta"]) >= FIT_MIN_DELTA]
        label = f"{expiry[5:]} 到期（{f['days']:.0f} 天）"

        ax1.plot(core["strike"], 100 * core["iv"], color=color, lw=1.6, marker="o", ms=2.5, label=label)

        ax2.scatter(core["m"], 100 * core["iv"], color=color, s=9, alpha=0.55, linewidths=0)
        mm = np.linspace(f["m_lo"], f["m_hi"], 200)
        ax2.plot(mm, 100 * (f["a"] + f["b"] * mm + f["c"] * mm**2), color=color, lw=2, label=label)

    F0 = fits["F"].iloc[0]
    ax1.axvline(F0, color=INK_2, lw=0.8, ls="--")
    ax1.text(F0, ax1.get_ylim()[1], " 平值", va="top", fontsize=9, color=INK_2)
    ax1.set_xlabel("行权价 K（平值左边用虚值看跌，右边用虚值看涨）")
    ax1.set_ylabel("隐含波动率（%）")
    ax1.set_title("SPY 波动率偏斜：左高右低，到期越近越陡")
    ax1.legend(title="到期日", title_fontsize=9)

    ax2.axvline(0, color=INK_2, lw=0.8, ls="--")
    ax2.set_xlabel(r"标准化价值度  $m = \ln(K/F)\,/\sqrt{T}$")
    ax2.set_ylabel("隐含波动率（%）")
    ax2.set_title("按 m 画：点是市场，线是二次拟合")

    source = "买卖中间价" if mode == "mid" else f"收盘前 {FRESH_MINUTES} 分钟内的最后成交价（收盘后 bid/ask 已清零，近似）"
    fig.text(0.01, -0.02, f"数据：yfinance SPY 期权链，报价时点 {quote_time.tz_convert('America/New_York'):%Y-%m-%d %H:%M} 美东；价格用{source}。",
             fontsize=8.5, color=INK_2, ha="left")
    fig.tight_layout()
    save(fig, "step2_smile.png")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--offline", action="store_true", help="不联网，用 data/ 里最新的快照")
    args = parser.parse_args()

    solver_checks()

    print("== SPY 期权链 ==")
    chain, meta = load_snapshot() if args.offline else fetch_snapshot()
    smiles, mode, quote_time = build_smiles(chain, meta)
    fits = fit_smiles(smiles)
    print(f"  现货 {meta['spot']:.2f}，无风险利率 {meta['r']:.2%}，定价模式：{'中间价' if mode == 'mid' else '最后成交价（收盘后的退路）'}")
    print("  二次拟合 iv = a + b m + c m^2（只用 |Delta| >= 0.05 的虚值合约）")
    print(f"  {'到期日':<10s}{'天数':>5s}{'远期 F':>9s}{'合约数':>6s}{'平值 a':>8s}{'斜率 b':>8s}{'曲率 c':>8s}{'R²':>7s}{'行权价低 1% 的 IV 增量':>18s}")
    for _, f in fits.iterrows():
        print(f"  {f['expiry']:<12s}{f['days']:>6.0f}{f['F']:>10.2f}{f['n']:>8.0f}{f['a']:>10.2%}{f['b']:>10.3f}{f['c']:>10.3f}"
              f"{f['r2']:>8.3f}{f['skew_per_1pct']:>14.2f} 个波动率点")

    core = smiles[np.abs(smiles["delta"]) >= FIT_MIN_DELTA]
    if mode == "mid":
        diff = (core["iv"] - core["iv_yf"]).abs()
        print(f"  和 yfinance 的 impliedVolatility 列比：差的中位数 {diff.median():.4f}，90% 分位 {diff.quantile(0.9):.4f}"
              f"（{len(core)} 个合约）")
    else:
        print(f"  yfinance 的 impliedVolatility 列在 bid/ask 清零时是无效值（中位数 {core['iv_yf'].median():.4f}），"
              "这一项核对要在盘中重跑才有意义。")

    smiles.to_csv(DATA_DIR / "step2_smile_points.csv", index=False)
    fits.to_csv(DATA_DIR / "step2_smile_fits.csv", index=False)
    plot_smiles(smiles, fits, mode, quote_time)


if __name__ == "__main__":
    main()
