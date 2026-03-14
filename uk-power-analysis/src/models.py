"""
Model helpers for UK power price regime analysis.

Wraps statsmodels OLS/QuantReg and sklearn Random Forest with
consistent interfaces and evaluation utilities.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split


# ---------------------------------------------------------------------------
# OLS
# ---------------------------------------------------------------------------

def fit_ols(df: pd.DataFrame, features: list[str], target: str = "price"):
    """
    Fit an OLS model and return the fitted result object.

    Parameters
    ----------
    df       : DataFrame containing features and target, NaNs in features dropped.
    features : list of column names to use as regressors.
    target   : name of the dependent variable column.

    Returns
    -------
    result   : statsmodels RegressionResults
    """
    subset = df[[target] + features].dropna()
    X = sm.add_constant(subset[features])
    y = subset[target]
    return sm.OLS(y, X).fit()


# ---------------------------------------------------------------------------
# Quantile regression
# ---------------------------------------------------------------------------

def fit_quantile_regression(
    df: pd.DataFrame,
    features: list[str],
    quantiles: list[float] = (0.10, 0.50, 0.90),
    target: str = "price",
) -> dict[float, object]:
    """
    Fit quantile regression models at specified quantiles.

    Returns
    -------
    dict mapping quantile → fitted QuantRegResults
    """
    subset = df[[target] + features].dropna()
    X = sm.add_constant(subset[features])
    y = subset[target]
    return {q: sm.QuantReg(y, X).fit(q=q) for q in quantiles}


def quantile_coef_table(qr_results: dict[float, object]) -> pd.DataFrame:
    """
    Assemble a comparison table of coefficients across quantiles.

    Returns
    -------
    DataFrame indexed by feature name with one column per quantile.
    """
    frames = {}
    for q, res in qr_results.items():
        frames[f"q{int(q*100):02d}"] = res.params
    return pd.DataFrame(frames)


# ---------------------------------------------------------------------------
# Random Forest
# ---------------------------------------------------------------------------

def fit_random_forest(
    df: pd.DataFrame,
    features: list[str],
    target: str = "price",
    test_size: float = 0.20,
    n_estimators: int = 200,
    max_depth: int = 10,
    random_state: int = 42,
):
    """
    Fit a Random Forest regressor with a chronological train/test split.

    Returns
    -------
    model        : fitted RandomForestRegressor
    importances  : Series of feature importances sorted descending
    metrics      : dict with train_r2, test_r2, test_mae
    X_test, y_test, y_pred : for residual analysis
    """
    subset = df[[target] + features].dropna()
    X = subset[features].values
    y = subset[target].values

    # Chronological split (no shuffle — avoids data leakage)
    split_idx = int(len(X) * (1 - test_size))
    X_train, X_test = X[:split_idx], X[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]

    model = RandomForestRegressor(
        n_estimators=n_estimators,
        max_depth=max_depth,
        n_jobs=-1,
        random_state=random_state,
    )
    model.fit(X_train, y_train)

    y_pred_train = model.predict(X_train)
    y_pred_test = model.predict(X_test)

    importances = pd.Series(
        model.feature_importances_, index=features
    ).sort_values(ascending=False)

    metrics = {
        "train_r2": r2_score(y_train, y_pred_train),
        "test_r2": r2_score(y_test, y_pred_test),
        "test_mae": mean_absolute_error(y_test, y_pred_test),
    }

    return model, importances, metrics, X_test, y_test, y_pred_test


def ols_train_test_metrics(
    df: pd.DataFrame,
    features: list[str],
    target: str = "price",
    test_size: float = 0.20,
) -> dict:
    """
    Fit OLS and evaluate on chronological train/test split.

    Returns dict with train_r2, test_r2, test_mae.
    """
    subset = df[[target] + features].dropna()
    split_idx = int(len(subset) * (1 - test_size))
    train = subset.iloc[:split_idx]
    test = subset.iloc[split_idx:]

    X_train = sm.add_constant(train[features])
    model = sm.OLS(train[target], X_train).fit()

    X_test = sm.add_constant(test[features])
    # Ensure test has same columns (add const if missing)
    y_pred = model.predict(X_test)

    return {
        "train_r2": model.rsquared,
        "test_r2": r2_score(test[target], y_pred),
        "test_mae": mean_absolute_error(test[target], y_pred),
    }


# ---------------------------------------------------------------------------
# Hidden Markov Model
# ---------------------------------------------------------------------------

def fit_hmm(
    df: pd.DataFrame,
    n_components: int = 2,
    features: list[str] = ("price", "residual_demand"),
    n_iter: int = 200,
    random_state: int = 42,
) -> pd.Series:
    """
    Fit a Gaussian HMM on the supplied features and return regime labels.

    Parameters
    ----------
    df           : DataFrame containing the feature columns.
    n_components : number of latent states (default 2: calm/volatile).
    features     : columns to condition the HMM on.
    n_iter       : EM iterations.

    Returns
    -------
    labels : integer Series (0 or 1) aligned to the non-null rows of df.
    """
    try:
        from hmmlearn import hmm
    except ImportError:
        raise ImportError("hmmlearn is required: pip install hmmlearn")

    subset = df[list(features)].dropna()
    X = subset.values

    model = hmm.GaussianHMM(
        n_components=n_components,
        covariance_type="full",
        n_iter=n_iter,
        random_state=random_state,
    )
    model.fit(X)
    states = model.predict(X)

    # Label the more volatile state "high_vol" (higher price variance)
    state_price_std = {
        s: X[states == s, 0].std() for s in range(n_components)
    }
    volatile_state = max(state_price_std, key=state_price_std.get)
    labels = pd.Series(
        np.where(states == volatile_state, "high_vol", "low_vol"),
        index=subset.index,
        name="hmm_regime",
    )
    return labels
