# Factor Regime Degradation — Systematic Equity Research

This repository implements a **lookahead-safe, transaction-cost-aware framework**
to study the behaviour and degradation of classical equity factors across
different **market regimes**.

Rather than evaluating factors solely on average performance, the project
focuses on understanding **when and why factor performance changes**, using
regime-based attribution and rolling diagnostics.

---

## Project Overview

The research pipeline is built around monthly rebalanced, market-neutral
long–short equity factor strategies applied to a large-cap US equity universe.

### Core research questions
- How do classical equity factors perform under different market conditions?
- Are factor returns stable, or do they degrade across regimes?
- How do trading frictions and turnover affect realised performance?
- Can regime dependence explain recent factor underperformance?

---

## Universe and Data

- **Universe:** Large-cap US equities (S&P 500–like)
- **Frequency:** Daily prices, monthly rebalancing
- **Price type:** Adjusted close (corporate-action adjusted)
- **Universe construction:** Static current constituents  
  *(results are subject to survivorship bias and treated as a controlled research environment)*

Data quality controls include:
- Removal of stocks with excessive missing data
- Limited forward-filling of short price gaps
- Explicit separation of signal formation and execution timing

---

## Implemented Factors

### Momentum (12–1)
- Trailing 12-month return
- One-month skip to mitigate short-term reversal effects
- Cross-sectional percentile ranking at each month-end

### Low Volatility
- 60-day realised volatility computed from daily returns
- Ranked cross-sectionally so lower volatility corresponds to higher signal strength

---

## Portfolio Construction

- **Rebalance frequency:** Monthly
- **Portfolio type:** Long–short, market neutral
- **Selection:** Top decile long / bottom decile short
- **Weighting:** Equal-weighted within each decile
- **Exposure:**  
  - Long leg sums to +1  
  - Short leg sums to −1  
  - Net exposure ≈ 0

All strategies are implemented with **t+1 execution** to avoid lookahead bias.

---

## Transaction Costs and Turnover

- Turnover measured as one-way absolute weight change at rebalancing
- Transaction costs applied discretely at rebalance dates
- Gross and net performance tracked separately

This ensures that reported results reflect **realistic trading frictions** rather
than frictionless backtests.

---

## Market Regime Analysis

Factor performance is analysed conditional on market regimes defined using
simple, interpretable rules:

### Regime dimensions
- **Market trend:** Bull vs bear (trailing 12-month market return)
- **Market volatility:** High vs low volatility (relative to long-run distribution)

For each regime, the analysis evaluates:
- Annualised return
- Annualised volatility
- Sharpe ratio
- Turnover
- Observation count

Rolling Sharpe ratios and regime-filtered diagnostics are used to study
**factor stability and degradation over time**.

> Regime classifications are used for explanatory analysis rather than
> real-time regime prediction.

---

## Repository Structure

```text
notebooks/
├── 01_data_pull.ipynb
│   └─ Universe definition, price cleaning, return construction
├── 02_factor_construction.ipynb
│   └─ Momentum & low-vol factor signals and portfolio weights
├── 03_backtest_long_short.ipynb
│   └─ Lookahead-safe backtesting with turnover and transaction costs
├── 04_regime_analysis.ipynb
│   └─ Regime-based performance attribution and diagnostics
outputs/
└── parquet and table outputs used across notebooks
