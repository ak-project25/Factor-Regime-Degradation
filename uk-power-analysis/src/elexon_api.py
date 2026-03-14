"""
Elexon BMRS API wrapper.

All endpoints verified against the live API (base URL v1).
Data range intended: full calendar year, batched to avoid timeouts.
"""

import time
import requests
import pandas as pd
from datetime import date, timedelta


BASE_URL = "https://data.elexon.co.uk/bmrs/api/v1"
SLEEP_BETWEEN_REQUESTS = 0.3  # seconds — polite rate-limiting


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _date_range_chunks(start: str, end: str, chunk_days: int):
    """Yield (chunk_start, chunk_end) string pairs of at most chunk_days each."""
    s = date.fromisoformat(start)
    e = date.fromisoformat(end)
    current = s
    while current <= e:
        chunk_end = min(current + timedelta(days=chunk_days - 1), e)
        yield current.isoformat(), chunk_end.isoformat()
        current = chunk_end + timedelta(days=1)


def _date_range_months(start: str, end: str):
    """Yield (month_start, month_end) string pairs between start and end (≤28 days each)."""
    yield from _date_range_chunks(start, end, 28)


def _date_range_weeks(start: str, end: str):
    """Yield (week_start, week_end) string pairs of ≤7 days each."""
    yield from _date_range_chunks(start, end, 7)


def _get_json(url: str, params: dict) -> dict:
    """GET request with basic error handling."""
    resp = requests.get(url, params=params, timeout=30)
    resp.raise_for_status()
    return resp.json()


# ---------------------------------------------------------------------------
# Public API functions
# ---------------------------------------------------------------------------

def get_market_index(start_date: str, end_date: str) -> pd.DataFrame:
    """
    Pull half-hourly day-ahead prices from the Market Index Data (MID) dataset.

    Two data providers exist (APXMIDP, N2EXMIDP). We average price across
    providers per (settlementDate, settlementPeriod) to get a single series.

    Parameters
    ----------
    start_date, end_date : str  ISO-format dates, e.g. "2024-01-01"

    Returns
    -------
    DataFrame with columns: settlementDate, settlementPeriod, price, volume
    """
    frames = []
    for batch_start, batch_end in _date_range_weeks(start_date, end_date):
        print(f"  MID: fetching {batch_start} → {batch_end}")
        data = _get_json(
            f"{BASE_URL}/datasets/MID",
            {"from": batch_start, "to": batch_end, "format": "json"},
        )
        if data.get("data"):
            frames.append(pd.DataFrame(data["data"]))
        time.sleep(SLEEP_BETWEEN_REQUESTS)

    if not frames:
        return pd.DataFrame()

    df = pd.concat(frames, ignore_index=True)
    # Average across providers
    df = (
        df.groupby(["settlementDate", "settlementPeriod"], as_index=False)
        .agg(price=("price", "mean"), volume=("volume", "sum"))
    )
    return df.sort_values(["settlementDate", "settlementPeriod"]).reset_index(drop=True)


def get_demand(start_date: str, end_date: str) -> pd.DataFrame:
    """
    Pull half-hourly actual demand from /demand/outturn.

    Parameters
    ----------
    start_date, end_date : str  ISO-format dates

    Returns
    -------
    DataFrame with columns: settlementDate, settlementPeriod, demand_mw
    """
    frames = []
    for batch_start, batch_end in _date_range_months(start_date, end_date):
        print(f"  Demand: fetching {batch_start} → {batch_end}")
        data = _get_json(
            f"{BASE_URL}/demand/outturn",
            {"settlementDateFrom": batch_start, "settlementDateTo": batch_end, "format": "json"},
        )
        if data.get("data"):
            frames.append(pd.DataFrame(data["data"]))
        time.sleep(SLEEP_BETWEEN_REQUESTS)

    if not frames:
        return pd.DataFrame()

    df = pd.concat(frames, ignore_index=True)
    # Use initialTransmissionSystemDemandOutturn (grid-level demand, ~5% higher than metered)
    df = df.rename(columns={"initialTransmissionSystemDemandOutturn": "demand_mw"})[
        ["settlementDate", "settlementPeriod", "demand_mw"]
    ].drop_duplicates(subset=["settlementDate", "settlementPeriod"])
    return df.sort_values(["settlementDate", "settlementPeriod"]).reset_index(drop=True)


def get_generation(start_date: str, end_date: str) -> pd.DataFrame:
    """
    Pull half-hourly generation by fuel type from /generation/outturn/summary.

    Pivots the nested per-fuel-type list into wide format with one column per
    fuel type. Key columns: WIND, CCGT, NUCLEAR, COAL, BIOMASS.

    Parameters
    ----------
    start_date, end_date : str  ISO-format dates

    Returns
    -------
    DataFrame with columns: settlementDate, settlementPeriod, WIND, CCGT,
                            NUCLEAR, COAL, BIOMASS, (other fuel types)
    """
    frames = []
    for batch_start, batch_end in _date_range_weeks(start_date, end_date):
        print(f"  Generation: fetching {batch_start} → {batch_end}")
        data = _get_json(
            f"{BASE_URL}/generation/outturn/summary",
            {
                "startTime": f"{batch_start}T00:00Z",
                "endTime": f"{batch_end}T23:59Z",
                "format": "json",
            },
        )
        if isinstance(data, list):
            rows = []
            for record in data:
                start_time = record.get("startTime", "")
                sp = record.get("settlementPeriod")
                # Derive settlementDate from startTime (YYYY-MM-DD)
                settlement_date = start_time[:10] if start_time else None
                fuel_dict = {item["fuelType"]: item["generation"] for item in record.get("data", [])}
                fuel_dict["settlementDate"] = settlement_date
                fuel_dict["settlementPeriod"] = sp
                rows.append(fuel_dict)
            if rows:
                frames.append(pd.DataFrame(rows))
        time.sleep(SLEEP_BETWEEN_REQUESTS)

    if not frames:
        return pd.DataFrame()

    df = pd.concat(frames, ignore_index=True)
    df = df.drop_duplicates(subset=["settlementDate", "settlementPeriod"])
    df = df.sort_values(["settlementDate", "settlementPeriod"]).reset_index(drop=True)

    # Rename to lowercase snake_case for key fuel types
    rename_map = {
        "WIND": "wind_mw",
        "CCGT": "ccgt_mw",
        "NUCLEAR": "nuclear_mw",
        "COAL": "coal_mw",
        "BIOMASS": "biomass_mw",
        "NPSHYD": "hydro_mw",
        "OCGT": "ocgt_mw",
    }
    df = df.rename(columns=rename_map)

    # Ensure key columns exist (fill 0 if fuel absent)
    for col in rename_map.values():
        if col not in df.columns:
            df[col] = 0.0

    return df


def get_system_prices(start_date: str, end_date: str) -> pd.DataFrame:
    """
    Pull half-hourly system buy/sell (imbalance) prices.

    One API call per day; used as a gas-price proxy since CCGT is marginal
    the majority of dispatch intervals.

    Parameters
    ----------
    start_date, end_date : str  ISO-format dates

    Returns
    -------
    DataFrame with columns: settlementDate, settlementPeriod,
                            system_buy_price, system_sell_price, net_imbalance_vol
    """
    frames = []
    s = date.fromisoformat(start_date)
    e = date.fromisoformat(end_date)
    current = s
    while current <= e:
        day_str = current.isoformat()
        print(f"  System prices: fetching {day_str}")
        try:
            data = _get_json(
                f"{BASE_URL}/balancing/settlement/system-prices/{day_str}",
                {"format": "json"},
            )
            if data.get("data"):
                frames.append(pd.DataFrame(data["data"]))
        except Exception as exc:
            print(f"    Warning: could not fetch {day_str}: {exc}")
        current += timedelta(days=1)
        time.sleep(SLEEP_BETWEEN_REQUESTS)

    if not frames:
        return pd.DataFrame()

    df = pd.concat(frames, ignore_index=True)
    df = df.rename(columns={
        "systemBuyPrice": "system_buy_price",
        "systemSellPrice": "system_sell_price",
        "netImbalanceVolume": "net_imbalance_vol",
    })[["settlementDate", "settlementPeriod", "system_buy_price", "system_sell_price", "net_imbalance_vol"]]
    df = df.drop_duplicates(subset=["settlementDate", "settlementPeriod"])
    return df.sort_values(["settlementDate", "settlementPeriod"]).reset_index(drop=True)
