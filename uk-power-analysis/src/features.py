"""
Feature engineering for UK power price analysis.

Takes a merged DataFrame (price + demand + generation + system prices) and
adds derived columns used by the regression and regime models.
"""

import numpy as np
import pandas as pd


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add derived features to the merged half-hourly DataFrame.

    Input columns expected:
        settlementDate, settlementPeriod, price, demand_mw,
        wind_mw, nuclear_mw, ccgt_mw, system_buy_price

    Returns the same DataFrame with additional columns added in-place.
    """
    df = df.copy()

    # ── Time features ──────────────────────────────────────────────────────
    dt = pd.to_datetime(df["settlementDate"])
    # Settlement periods are 1-48; period 1 = 00:00–00:30, period 2 = 00:30–01:00, …
    df["hour"] = (df["settlementPeriod"] - 1) // 2
    df["is_peak"] = df["hour"].between(7, 19).astype(int)
    df["day_of_week"] = dt.dt.dayofweek          # 0=Mon … 6=Sun
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
    df["month"] = dt.dt.month
    df["season"] = df["month"].map({
        12: "Winter", 1: "Winter", 2: "Winter",
        3: "Spring", 4: "Spring", 5: "Spring",
        6: "Summer", 7: "Summer", 8: "Summer",
        9: "Autumn", 10: "Autumn", 11: "Autumn",
    })

    # ── Demand / supply features ────────────────────────────────────────────
    # Residual demand: what thermal generators must cover after wind + nuclear
    wind = df.get("wind_mw", pd.Series(0, index=df.index))
    nuclear = df.get("nuclear_mw", pd.Series(0, index=df.index))
    df["residual_demand"] = df["demand_mw"] - wind - nuclear

    # Wind penetration (fraction of demand met by wind)
    df["wind_penetration"] = wind / df["demand_mw"].replace(0, np.nan)
    df["wind_penetration"] = df["wind_penetration"].clip(0, 1)

    # Thermal demand (what gas+coal+biomass must cover)
    df["thermal_demand"] = df["residual_demand"] - df.get("hydro_mw", 0)

    # ── Price features ──────────────────────────────────────────────────────
    # Log-price: reduces skew from spike days
    df["price_log"] = np.log(df["price"].clip(lower=0.01))

    # 7-day rolling price volatility (48 HH periods × 7 days)
    df["price_rolling_vol"] = (
        df["price"].rolling(window=48 * 7, min_periods=48).std()
    )

    # Price z-score over rolling 30-day window
    roll_30d = df["price"].rolling(window=48 * 30, min_periods=48)
    df["price_zscore"] = (df["price"] - roll_30d.mean()) / roll_30d.std().replace(0, np.nan)

    # Lagged price (previous period — useful for autocorrelation check)
    df["price_lag1"] = df["price"].shift(1)

    # ── Gas proxy feature ───────────────────────────────────────────────────
    # system_buy_price correlates with gas because CCGT is marginal ~70% of time
    if "system_buy_price" in df.columns:
        df["gas_proxy"] = df["system_buy_price"]
        df["gas_proxy_7d_ma"] = df["gas_proxy"].rolling(48 * 7, min_periods=48).mean()

    return df


def label_regimes_threshold(df: pd.DataFrame) -> pd.DataFrame:
    """
    Label high/low volatility regimes using 7-day rolling price volatility.

    Periods above the median rolling vol → "high_vol"; others → "low_vol".
    Drops rows where rolling vol could not be computed (first 7 days).
    """
    df = df.copy()
    if "price_rolling_vol" not in df.columns:
        df = build_features(df)

    vol_median = df["price_rolling_vol"].median()
    df["regime"] = np.where(
        df["price_rolling_vol"] > vol_median, "high_vol", "low_vol"
    )
    return df
