# Factor Signal Degradation Across Market Regimes (Python)

A compact, research-style pipeline for building and backtesting **monthly cross-sectional long–short equity factor strategies** (Momentum 12–1, Low Volatility), with **look-ahead safe execution (t → t+1)**, **turnover-based transaction costs**, and **regime-based performance analysis**.

---

## Project Goals
- Construct factor signals cross-sectionally on a large-cap US equity universe
- Form **dollar-neutral long–short decile** portfolios with monthly rebalance
- Backtest with:
  - Correct return compounding (daily → monthly)
  - No look-ahead bias (weights formed at month *t* traded in month *t+1*)
  - Transaction costs using **bps × turnover**
- Diagnose **signal degradation** and **regime dependence** (e.g., high/low volatility, bull/bear trend)


> **Note:** `outputs/tables/` contains intermediate artifacts to keep notebooks modular and reproducible.

---

## Data & Universe
- Universe: large-cap US equities (S&P 500–like)
- Inputs:
  - Daily close prices
  - Daily returns (from prices or vendor)
- Output frequency:
  - Factors built monthly at month-end
  - Portfolio rebalanced monthly

---

## Factor Definitions

### Momentum (12–1)
For month \( t \):
- Skip the most recent month to reduce short-term reversal effects  
- Compute trailing 12-month return ending at \( t-1 \)

Implementation idea:
- Use month-end prices, shift by 1 month, then 12-month percent change
- Convert to cross-sectional percentile ranks each month

### Low Volatility (60-day realized volatility)
- Compute rolling daily volatility over 60 trading days
- Sample volatility at month-end
- Multiply by -1 so **higher rank = “better” (lower vol)**

---

## Portfolio Construction (Decile Long–Short)
Each month:
- Rank stocks cross-sectionally (percentile rank in [0,1])
- Long top decile (≥ 90th percentile), short bottom decile (≤ 10th percentile)
- Equal weight within long and within short:
  - Sum(long weights) = +1
  - Sum(short weights) = −1
  - Net exposure ≈ 0 (dollar neutral)

Execution:
- **Weights formed at month t are applied to month t+1 returns** via `shift(1)`

---

## Transaction Costs
Transaction costs are modeled as:
- **cost (bps) × turnover**

Turnover per month:
- \( \sum_i |w_{t,i} - w_{t-1,i}| \)

Net PnL:
- `pnl_net = pnl_gross - (cost_bps / 1e4) * turnover`

---

## How to Run

### 1) Data Pull
Run:
- `notebooks/01_data_pull.ipynb`

Outputs:
- `outputs/tables/prices_daily.parquet`
- `outputs/tables/returns_daily.parquet`

### 2) Factor Construction
Run:
- `notebooks/02_factor_construction.ipynb`

Outputs:
- `factor_momentum.parquet`
- `factor_lowvol.parquet`
- (optional sanity plots)

### 3) Backtest (Long–Short)
Run:
- `notebooks/03_backtest_long_short.ipynb`

Outputs:
- Gross and net equity curves
- `weights_*.parquet`
- `pnl_monthly.parquet`
- `turnover_monthly.parquet`
- `perf_summary.csv`

### 4) Regime Analysis
Run:
- `notebooks/04_regime_analysis.ipynb`

Outputs:
- Regime-labelled performance (e.g., high/low vol, bull/bear)
- Rolling Sharpe / drawdown diagnostics
- Evidence of regime-dependent signal degradation

---

## Key Sanity Checks (What “Correct” Looks Like)
- Monthly returns are **compounded** from daily, not summed:
  - `(1 + returns_d).resample("ME").prod() - 1`
- Weight sums per month should be ~0 net:
  - `w.sum(axis=1)` near 0
- Look-ahead prevention:
  - portfolio return uses `w.shift(1) * returns_m`
- Gross vs Net:
  - net curve should be worse when turnover is high (especially momentum)

---

## Results Summary (High Level)
Typical observations from this type of setup:
- Momentum often shows stronger performance historically but can **decay in recent regimes**
- Low-vol can have lower turnover and different drawdown characteristics
- Costs materially impact high-turnover strategies (momentum)

(Your exact results depend on universe, survivorship handling, data source, etc.)

---

## Next Extensions (Optional, Interview-Friendly)
Pick **one** clean extension:
- Combine factors (equal-weight momentum + low-vol) to test robustness
- Add Information Coefficient (IC) time series and rolling IC
- Regime table: Sharpe/return by (high vs low vol) × (bull vs bear)

---

## Notes / Limitations
- This is a research backtest (not a production execution system)
- Results can vary with survivorship bias controls, corporate actions, delistings, and universe selection
- Costs are simplified; real slippage/market impact requires more detailed modeling

---

## Author
Aditya Kumbhar
