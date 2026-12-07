# Roadmap（原 options-mm 计划）

> 状态（2026-12-06）：O1–O4 已在本仓库完成（见 README）。剩下 O5 期权做市和 O6 Prosperity 期权题。

# 期权定价与期权做市（第 6 步，计划）

接在 market-making-sim 后面：从"给一只股票做市"升级到"给期权做市"。
Optiver、IMC、SIG、Citadel Securities 等主要都是期权做市商，面试里期权和 Greeks 是高频考点；
IMC Prosperity 往届也出过期权题。

代码自己写。每一步只写需求和预期结果，做完一步打勾再往下。
只依赖 numpy / scipy / pandas / matplotlib（O2、O4 需要 yfinance 拉期权链和历史价格）。

## 进度

| 阶段 | 内容 | 状态 |
|---|---|---|
| O1 | Black-Scholes 定价 + Greeks | ⬜ |
| O2 | 隐含波动率 + 真实期权链上的微笑曲线 | ⬜ |
| O3 | Delta 对冲模拟：对冲频率与误差、gamma scalping | ⬜ |
| O4 | 波动率风险溢价：历史数据上的跨式 + 对冲 | ⬜ |
| O5 | 期权做市：按 delta / vega 库存调整报价 | ⬜ |
| O6（可选） | 拿 Prosperity 往届期权题练手 | ⬜ |

## O1 Black-Scholes 定价 + Greeks
需求：欧式看涨、看跌价格；delta、gamma、vega、theta、rho 的解析式；蒙特卡洛定价作为对照。
自检（写成 pytest）：
- 看涨看跌平价：C − P = S − K·e^(−rT)，误差 < 1e-10
- 每个 Greek 和有限差分的结果一致（相对误差 < 1e-4）
- 蒙特卡洛价格的误差随路径数按 1/√N 缩小
- 平值近似：r=0 时 ATM 看涨 ≈ 0.4·S·σ·√T
预期结果：一张图画出 delta、gamma、vega 随标的价格和到期时间的变化。

## O2 隐含波动率 + 微笑曲线
需求：用 Brent 或牛顿法从市场价格反解隐含波动率；拉 SPY 的期权链，画不同行权价的隐含波动率（微笑 / 偏斜）和不同到期日的期限结构。
自检：用 O1 的价格反解，必须还原出原来的 σ；深度实值、虚值、价格低于内在价值的报价要能识别并剔除。
预期结果：SPY 呈现左偏（低行权价的隐含波动率更高）。在 README 里解释为什么。
注意：在国内时 yfinance 可能访问不了，这一步在美国做或先把数据存到本地。

## O3 Delta 对冲模拟
需求：GBM 生成价格路径，卖出一个看涨期权后按不同频率做 delta 对冲（每天、每周、每 N 步），记录对冲后的盈亏。
自检：
- 对冲误差的标准差大约按 1/√(对冲次数) 下降
- 实际波动率 = 定价波动率时，对冲后盈亏均值接近 0
预期结果：
- 一张"对冲频率 vs 误差标准差"的图
- 实际波动率 ≠ 隐含波动率时，验证 gamma scalping 公式：每步盈亏 ≈ ½·Γ·S²·(σ_实际² − σ_隐含²)·Δt，模拟结果和公式对上

## O4 波动率风险溢价
需求：在 SPY 历史数据上，每月买入平值跨式（用 VIX 近似隐含波动率定价）并每日 delta 对冲，到期结算；统计隐含波动率和之后实际波动率的差。
预期结果：长期看隐含波动率高于实际波动率（卖波动率平均赚钱），但在大跌时亏得很多。说明这和做市的风险收益结构有什么相似之处。
防自欺：用 VIX 定价是近似，要在 README 写清楚这个假设的局限。

## O5 期权做市
需求：复用 market-making-sim 的框架。标的按 GBM 走，你同时对几个行权价的期权双边报价，理论价来自 O1；
库存不再只是"几张合约"，而是组合的 delta 和 vega。delta 用标的随时对冲，vega 库存通过调整报价偏斜来控制（类似 A-S 的库存偏斜）。
再加入"知情的波动率交易者"：他们知道未来实际波动率，带来逆向选择。
预期结果：和 M5、M6 一样的对比表（平均 PnL、标准差、夏普、vega 库存），说明 vega 偏斜在有知情者时的作用。

## 面试要能讲清楚的问题
1. 看涨看跌平价怎么推？违反了怎么套利？
2. delta、gamma、vega、theta 的直觉，以及它们之间的关系（gamma 和 theta 为什么一正一负）
3. 平值期权价格的快速估算：≈ 0.4·S·σ·√T
4. 为什么要 delta 对冲？对冲之后赚的是什么钱？
5. 为什么会有波动率微笑和偏斜？
6. 期权做市商的主要风险是什么？怎么管理？

---

## 补充：怎么开始、和 IMC 的衔接（2026-12-04）

### 为什么现在做
IMC Prosperity 4 的第 4 轮就是 12 种期权凭证（VOUCHER）。O1–O3 做完，比赛里的期权题就有现成工具；同时覆盖了期权做市商面试的高频考点。

### 时间安排
| 时间 | 阶段 | 每周 |
|---|---|---|
| 寒假后半段 | 读书 + O1 | 3 小时 |
| 2027 年 1–2 月 | O2、O3 | 3–4 小时 |
| 2027 年 3 月 | 把 O1–O3 的函数移植进 imc-prosperity/core/options.py | 2 小时 |
| 2027 年 5–6 月 | O4、O5（比赛之后） | 4–5 小时 |

### 先读什么
- Hull《Options, Futures, and Other Derivatives》：Black-Scholes、Greeks、delta 对冲的章节。
- Natenberg《Option Volatility and Pricing》：期权交易员入门经典，重点看波动率、Greeks 的直觉和价差策略。
- Sinclair《Volatility Trading》：O3、O4 的参考。

### 要掌握的公式
- 定价：$C = S\,N(d_1) - K e^{-rT} N(d_2)$，其中 $d_1 = \dfrac{\ln(S/K) + (r + \tfrac12\sigma^2)T}{\sigma\sqrt{T}}$，$d_2 = d_1 - \sigma\sqrt{T}$
- 看涨看跌平价：$C - P = S - K e^{-rT}$
- Greeks：$\Delta_C = N(d_1)$，$\Gamma = \dfrac{N'(d_1)}{S\sigma\sqrt{T}}$，$\text{Vega} = S\,N'(d_1)\sqrt{T}$
- Gamma 和 Theta 的关系（delta 中性组合）：$\Theta + \tfrac12 \sigma^2 S^2 \Gamma = r\,(V - S\Delta)$，所以买 gamma 就要付 theta
- 平值近似（$r=0$）：$C_{\text{ATM}} \approx 0.4\, S\,\sigma\sqrt{T}$
- 对冲后的盈亏：$d\Pi \approx \tfrac12 \Gamma S^2 (\sigma_{\text{实际}}^2 - \sigma_{\text{隐含}}^2)\,dt$
- 微笑拟合（Prosperity 往届队伍常用）：以 $m = \ln(K/S)/\sqrt{T}$ 为自变量，对隐含波动率做二次拟合 $\hat\sigma(m) = a m^2 + b m + c$，交易偏离拟合曲线的合约

### 第一周的任务卡（可复制）
```
在 options-mm 里做 O1：
1. 写 bs.py：欧式看涨、看跌价格，delta、gamma、vega、theta、rho 的解析式。
2. 写 tests/test_bs.py：看涨看跌平价误差 < 1e-10；每个 Greek 和有限差分对比，相对误差 < 1e-4；蒙特卡洛定价的误差随路径数按 1/√N 缩小；r=0 时平值看涨 ≈ 0.4·S·σ·√T。
3. 画一张图：delta、gamma、vega 随标的价格和剩余期限的变化。
我自己写代码，你只给分步需求、检查我的实现、指出错误。
```
