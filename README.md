# Option Pricing and Delta Hedging

Black-Scholes, binomial-tree and Monte Carlo pricers plus an implied-volatility solver, written from scratch, then used on simulations and real SPY data to answer one question: **after you sell an option and delta-hedge it, what exactly are you being paid for?**

Three findings:

1. **The volatility gap explains mean hedged PnL in this simulation.** Selling at 20% implied vol earns +1.00 on average when realised vol is 15% and loses −0.99 when it is 25%: close to Vega × the vol gap (19.92 × 0.05 = 0.996).
2. **Hedging error shrinks like 1/√N.** Going from 63 to 1,008 rebalances (16×) cuts the PnL standard deviation from 0.44 to 0.11 (4×). With a cost of 0.01 per share, seed-wise grid optima span 12–18 rebalances per day at λ = 1.
3. **Selling volatility on SPY looks very profitable, but the result hinges on the pricing assumption.** Over 203 months (2010–2026), pricing at VIX gives 82% winning months and a strongly left-skewed distribution (skew −1.7). Because VIX often sits above at-the-money implied vol, scaling the pricing vol by 0.85 makes the average profit essentially disappear.

The full write-up, with every derivation, is in Chinese: [README.zh-CN.md](README.zh-CN.md).

**Related experiment** — [Factor Lab](https://github.com/Y1zzy6657/factor_lab) tests whether better volatility forecasts help size a portfolio out of sample.

## Run

```bash
python3.11 -m venv .venv && .venv/bin/pip install -r requirements.txt

.venv/bin/python -m pytest                       # 51 tests
.venv/bin/python experiments/step1_pricing.py    # step 1 checkpoints
.venv/bin/python experiments/step2_smile.py      # step 2, downloads the SPY option chain
.venv/bin/python experiments/step3_hedging.py    # step 3, multi-seed scan
.venv/bin/python experiments/step4_replay.py     # step 4, downloads SPY and VIX daily bars
```

Steps 2 and 4 cache what they download in `data/`; add `--offline` to read only the cache. Downloaded market data is not committed.

| File | Contents |
|---|---|
| `bs.py` | `bs_price`, `bs_greeks` |
| `trees.py` | `crr_price`, European and American |
| `mc.py` | `mc_price`, returns (price, standard error) |
| `iv.py` | `implied_vol`: Newton's method with a bisection fallback |
| `hedge.py` | `delta_hedge`: terminal PnL per path |
| `experiments/` | one script per step, with reference assertions in steps 1–3 |
| `tests/` | pytest checks |

## Step 1: three pricing methods

Parameters $S=K=100,\ T=1,\ r=0.05,\ \sigma=0.2$. Every value matches the reference: call/put 10.4506 / 5.5735, put–call parity exact, all five Greeks within $10^{-6}$ of central finite differences. The binomial tree converges as $1/N$ (10.2534 → 10.4306 → 10.4486 for $N$ = 10, 100, 1000), Monte Carlo as $1/\sqrt n$ (10.4697 ± 0.0147 with one million paths). The American put is worth 0.516 more than the European one; the American call equals the European call, since early exercise never pays without dividends.

![Convergence](figures/step1_convergence.png)

## Step 2: implied volatility and the SPY smile

The solver recovers $\sigma$ from 192 price grids (strikes 20–300, vols 5–200%, maturities one week to two years) without an exception; deep out-of-the-money prices with no information left return NaN. One bug worth noting: a convergence test on the *price* error fails for deep OTM options, whose price is ~$10^{-12}$; testing the step in $\sigma$ fixes it.

On an intraday SPY chain (2026-12-04, four expiries), using OTM options only and forwards backed out from put–call parity:

| Expiry | Days | ATM IV | Slope $b$ | Curvature $c$ | $R^2$ | IV points per 1% lower strike |
|---|---|---|---|---|---|---|
| 2026-12-11 | 7 | 17.32% | −0.182 | 0.042 | 0.998 | 1.30 |
| 2026-12-18 | 14 | 17.25% | −0.227 | 0.070 | 0.997 | 1.15 |
| 2027-01-15 | 42 | 16.28% | −0.254 | 0.094 | 0.998 | 0.75 |
| 2027-03-19 | 105 | 16.88% | −0.282 | 0.072 | 0.997 | 0.53 |

Fit: $\sigma_{imp} = a + b\,m + c\,m^2$ with $m=\ln(K/F)/\sqrt{T}$. Shorter expiries are steeper per strike; in $m$ the slopes are close but not identical. Against yfinance's `impliedVolatility` column the median absolute difference is 1.6 vol points, likely from different forward and rate inputs.

![SPY smile](figures/step2_smile.png)

## Step 3: delta-hedging simulation

Short one ATM call, $S_0=K=100$, $T=0.25$, $r=0$, priced at $\sigma_{imp}=0.2$ (premium 3.988, Vega 19.92), 5,000 paths per run.

**Realised vol varies, daily hedging:** mean PnL +1.001 / +0.005 / −0.993 for $\sigma_{real}$ = 0.15 / 0.20 / 0.25. For a self-financing hedge without costs under GBM with μ = r, the discounted stock is a martingale. Thus $E[e^{-rT}\mathrm{PnL}_T]=D$ and $E[\mathrm{PnL}_T]=e^{rT}D$, where $D=C(\sigma_{imp})-C(\sigma_{real})$. Vega times the volatility gap approximates D to first order. Individual paths depend on Gamma exposure and discrete hedge errors. The integral below assumes continuous hedging at r = 0.

$$\text{PnL}=\tfrac12\int_0^T\Gamma_tS_t^2\,(\sigma_{imp}^2-\sigma_{real}^2)\,dt$$

**Hedge frequency varies, realised = implied:** PnL standard deviation 1.855, 0.915, 0.439, 0.220, 0.110 for $N$ = 3, 13, 63, 252, 1008; the log–log slope is −0.485 (theory −0.5), matching $\sqrt{\pi/4}\,\mathcal V\sigma/\sqrt N$ for large $N$.

**With transaction costs,** total shares traded grow like $\sqrt N$, so the optimum of "mean − λ·std" is $N^*\approx\lambda b/(c\kappa)$: a scaling approximation. Unexpectedly, hedging far more often makes the standard deviation rise again, because the cost itself is random: paths that linger near the strike rebalance more and pay more.

Seeds 1–5 each use 20,000 paths per frequency, with spacing 126 between 504 and 2016. The predefined range spans seed-wise grid maximizers (ties go to smaller N). It measures seed sensitivity only. [All objective means, across-seed sample SDs and win counts](data/step3_objectives.csv).

| Cost | λ | N range | N × wins |
|---|---|---|---|
| 0.01 | 0.5 | 504–630 | 504×4, 630×1 |
| 0.01 | 1.0 | 756–1134 | 756×1, 882×2, 1008×1, 1134×1 |
| 0.01 | 2.0 | 1260–1764 | 1260×3, 1512×1, 1764×1 |
| 0.05 | 0.5 | 126–126 | 126×5 |
| 0.05 | 1.0 | 126–252 | 126×2, 252×3 |
| 0.05 | 2.0 | 252–252 | 252×5 |

![Costs](figures/step3_cost.png)

## Step 4: SPY replay, 2010–2026

Each month, sell a 30-day ATM call at the close, priced at VIX/100, delta-hedge daily at the close, settle at expiry. PnL is in % of the entry price, no costs.

| Metric | Value |
|---|---|
| Winning months | 82.3% (167 / 203) |
| Monthly mean / median | +0.370% / +0.409% |
| Std / skew | 0.571% / −1.66 |
| Best / worst month | +1.95% / −2.87% (March 2020) |
| VIX vs. realised vol, mean | 18.55% vs. 14.77% |

Monthly PnL correlates 0.89 with $\mathcal V\times(\text{VIX}-\text{realised vol})$. Crash months lose less than that line predicts, because once the price runs away from the strike, Gamma vanishes.

**How far to trust it:** not far. VIX is built from the whole smile, including expensive OTM puts, so it can overstate ATM implied vol. Scaling the pricing vol:

| Pricing vol | Winning months | Monthly mean | NW(6) t (IID) |
|---|---|---|---|
| 1.00 × VIX | 82.3% | +0.370% | 8.31 (9.2) |
| 0.95 × VIX | 77.8% | +0.268% | 6.22 (6.9) |
| 0.90 × VIX | 71.9% | +0.166% | 3.95 (4.4) |
| 0.85 × VIX | 65.0% | +0.064% | 1.55 (1.7) |
| 0.80 × VIX | 56.2% | −0.037% | −0.89 (−1.0) |

The break-even factor is 0.818; on 2026-12-03 the ratio of SPY ATM IV to VIX was about 0.83. What survives is the direction (implied usually exceeds realised) and the shape (left skew), not the size. Other limits: a single strike understates crash risk, no costs or spreads, close-only hedging.

![Replay](figures/step4_replay.png)

## Four derivations (in the Chinese write-up)

1. Put–call parity from a no-arbitrage argument.
2. Why Theta and Gamma have opposite signs: $\Theta+\tfrac12\sigma^2S^2\Gamma+rS\Delta-rV=0$ ("Theta is the rent on Gamma").
3. Why hedging error scales as $1/\sqrt N$.
4. Why SPY has a volatility skew: spot–vol correlation, jumps, and demand for downside protection.

## Next

Step 5, quoting options as a market maker with Delta and Vega inventory: see [ROADMAP.md](ROADMAP.md).

Step 4 inference concerns mean PnL per entry as a percentage of spot. Adjacent trades overlap 54 times (up to 3 days), lag-one correlation 0.135. Bartlett Newey–West t at lags 3/6/12 is 8.29/8.31/8.05. The 95% percentile interval is [0.283%, 0.458%] from 10,000 circular bootstrap samples (seed 42, uniform six-month blocks with replacement, truncated to 203 months). This measures sampling uncertainty conditional on the proxy price.

BS requires finite inputs, positive spot and strike, nonnegative maturity and volatility. At expiry use intrinsic value. With zero volatility discount the strike before taking the payoff.

At expiry or zero volatility compare spot with discounted strike. Call Delta is 0/½/1 below/at/above it, put Delta subtracts one. Gamma is zero except at the kink (NaN). Vega uses the right derivative. Theta is NaN at expiry and at the kink. Rho is zero at expiry and undefined (NaN) at a pre-expiry kink.

CRR requires an integer N ≥ 1, finite rate and strictly positive finite S, K, T and σ.

IV inversion brackets the time value, checks the volatility step or bracket width and reprices within tolerance. Use `return_residual=True` to append the signed error. With tiny Vega the quoted price can lose volatility information.

The proxy spans SPX strikes and can differ from SPY ATM IV. Adjusted closes define strikes, hedges and settlement on a synthetic total-return asset. Actual SPY options reference ex-dividend prices, so dividends change forwards and Delta. Same-close fills assume immediate execution. The snapshot has zero SPY days missing VIX. Keep all SPY dates, skip entries without VIX and carry the latest VIX for live hedges only.

Step 2 rejects crossed quotes and stops on rate failure. The intraday midpoint snapshot and the after-hours last-trade approximation are separate samples.
