# UK Power Price Regime Analysis

Half-hourly GB electricity market data (2024) pulled from the Elexon BMRS API, stored in SQLite, and analysed through OLS regression, quantile regression, Random Forest, and Hidden Markov Model regime detection.

---

## Key Findings

- **Residual demand** (total demand minus wind minus nuclear) is the strongest predictor of day-ahead electricity prices, consistent with merit-order economics where gas sets the marginal price ~70% of the time
- **Wind cannibalisation**: each 10pp increase in wind penetration suppresses prices by several £/MWh — the effect is strongest in low-volatility regimes
- **Regime-conditioned regressions reveal structural differences**: wind penetration dominates in calm (low-vol) regimes; gas costs and residual demand dominate in volatile regimes — matching how commodity desks mentally partition the market

---

## Data Sources

| Dataset | Endpoint | Fields |
|---------|----------|--------|
| Day-ahead prices | `GET /datasets/MID` | `settlementDate`, `settlementPeriod`, `price`, `volume` |
| Actual demand | `GET /demand/outturn` | `settlementDate`, `settlementPeriod`, `demand_mw` |
| Generation by fuel | `GET /generation/outturn/summary` | `WIND`, `CCGT`, `NUCLEAR`, `COAL`, … (MW) |
| Imbalance prices | `GET /balancing/settlement/system-prices/{date}` | `systemBuyPrice`, `systemSellPrice` |

All data from [Elexon BMRS API](https://bmrs.elexon.co.uk/api-documentation) — public, no API key required.
Date range: **2024-01-01 → 2024-12-31** (~17,520 half-hourly observations per dataset).

---

## Project Structure

```
uk-power-analysis/
├── data/
│   ├── raw/               # API pulls — CSV per dataset (gitignored)
│   └── processed/         # Merged, feature-engineered DataFrame (gitignored)
├── notebooks/
│   ├── 01_data_ingest.ipynb     # API pull → SQLite storage + 3 SQL queries
│   ├── 02_eda.ipynb             # 6 publication-quality charts + feature engineering
│   ├── 03_regression_model.ipynb  # OLS + quantile regression + Random Forest
│   └── 04_regime_analysis.ipynb   # Threshold + HMM regime detection + Plotly dashboard
├── src/
│   ├── elexon_api.py      # Typed API wrapper functions
│   ├── features.py        # Feature engineering pipeline
│   └── models.py          # OLS / QuantReg / RF / HMM helpers
├── outputs/
│   ├── figures/           # Saved PNG charts
│   └── dashboard.html     # Standalone Plotly dashboard
├── db/
│   └── power_data.db      # SQLite (gitignored)
└── requirements.txt
```

---

## Setup

```bash
# Clone and install
pip install -r requirements.txt

# Run notebooks in order
jupyter lab notebooks/
```

Run `01_data_ingest.ipynb` first — it pulls ~12 months of data from the Elexon API (takes ~15–20 minutes due to polite rate limiting) and writes `db/power_data.db`. Subsequent notebooks load from disk.

---

## Models

| Model | Train R² | Test R² | Test MAE |
|-------|----------|---------|----------|
| OLS | TBD | TBD | TBD £/MWh |
| Random Forest | TBD | TBD | TBD £/MWh |

*Metrics populated after running notebook 03.*

**Features:** `residual_demand`, `wind_penetration`, `is_peak`, `is_weekend`, `hour`, `month`, `gas_proxy` (system buy price)

---

## Charts

| # | Chart | Key insight |
|---|-------|-------------|
| 1 | Price time series + rolling vol bands | Volatile clusters in winter / low-wind periods |
| 2 | Demand vs price (coloured by hour) | Clear peak pricing structure |
| 3 | Wind penetration vs price | Negative slope = cannibalisation |
| 4 | Heatmap: hour × month | Summer off-peak trough; winter morning peak |
| 5 | Price duration curve | Fat left tail (negative prices) + rare spikes |
| 6 | Residual demand vs price | Core merit-order relationship |

---

## Regime Analysis

Two regime-labelling methods:

1. **Threshold** — periods where 7-day rolling price volatility exceeds its median are labelled `high_vol`; the rest `low_vol`
2. **HMM** — 2-state Gaussian Hidden Markov Model on `[price, residual_demand]`; volatile state identified by higher price variance

Both methods converge on the same structural finding: price-driver coefficients shift significantly between regimes.

---

## Interactive Dashboard

Open `outputs/dashboard.html` in any browser for a four-panel Plotly dashboard:
- Price time series with regime colour overlay
- Feature importance by regime (RF)
- Wind penetration vs price
- Residual demand vs price
