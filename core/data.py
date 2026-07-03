# ============================================
# core/data.py
# Data pipeline: free, keyless-where-possible, real-time overlay.
#
# Design note: the old preprocessing.py IQR-clipped "outliers" out of
# the series. That's wrong here — the biggest spikes (e.g. $30.57/MMBtu
# on 2026-01-26 during Winter Storm Fern) are real, verified prints, not
# sensor noise. Removing them would make the model blind to the exact
# events that matter most for a storage/trading tool. Instead we:
#   1. keep the raw series intact for display,
#   2. flag statistical spikes so the model can condition on them,
#   3. use robust (log-return, winsorized) stats for volatility so a
#      single day doesn't dominate risk estimates.
# ============================================
from __future__ import annotations
import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf
from fredapi import Fred

# Known, named market events — shown as chart annotations. This is the
# kind of domain-grounding a purely statistical model can't provide on
# its own; keep it short and update as new events are confirmed.
KNOWN_EVENTS = {
    "2021-02-16": "Winter Storm Uri",
    "2026-01-26": "Winter Storm Fern (all-time record)",
    "2026-01-22": "Late-Jan 2026 Arctic outbreak",
}


@st.cache_data(ttl=1800, show_spinner=False)
def fetch_fred(api_key: str) -> pd.DataFrame | None:
    if not api_key:
        return None
    try:
        fred = Fred(api_key=api_key)
        series = fred.get_series("DHHNGSP")
        df = pd.DataFrame({"Date": series.index, "Price": series.values})
        df["Date"] = pd.to_datetime(df["Date"])
        return df.dropna(subset=["Price"]).sort_values("Date").reset_index(drop=True)
    except Exception:
        return None


@st.cache_data(ttl=300, show_spinner=False)
def fetch_yfinance(period: str = "5y") -> pd.DataFrame | None:
    """NG=F futures — used both as historical fallback and as the
    near-real-time overlay for the live ticker (yfinance data is
    typically 15-20 min delayed, which is as close to 'real-time' as
    a free, keyless source gets)."""
    try:
        hist = yf.Ticker("NG=F").history(period=period)
        if hist.empty:
            return None
        df = hist.reset_index()[["Date", "Close"]].rename(columns={"Close": "Price"})
        df["Date"] = pd.to_datetime(df["Date"]).dt.tz_localize(None)
        return df.dropna(subset=["Price"]).sort_values("Date").reset_index(drop=True)
    except Exception:
        return None


@st.cache_data(ttl=300, show_spinner=False)
def fetch_live_quote() -> dict | None:
    """Latest intraday tick for the ticker tape — separate, short-TTL
    call so the rest of the historical pipeline isn't refetched every
    5 minutes."""
    try:
        t = yf.Ticker("NG=F")
        fast = t.fast_info
        price = float(fast["last_price"])
        prev_close = float(fast["previous_close"])
        change_pct = (price - prev_close) / prev_close * 100
        return {"price": price, "change_pct": change_pct}
    except Exception:
        return None


def get_unified_data(fred_api_key: str = "") -> tuple[pd.DataFrame, str]:
    """Returns (dataframe, source_label). FRED is the authoritative
    long-history spot-price backbone; yfinance fills in the last few
    days FRED hasn't published yet (FRED usually lags 1-2 days)."""
    fred_df = fetch_fred(fred_api_key)
    yf_df = fetch_yfinance()

    if fred_df is not None and yf_df is not None:
        cutoff = fred_df["Date"].max()
        gap = yf_df[yf_df["Date"] > cutoff]
        df = pd.concat([fred_df, gap], ignore_index=True)
        source = "FRED (Henry Hub spot) + live futures overlay"
    elif fred_df is not None:
        df = fred_df
        source = "FRED (Henry Hub spot)"
    elif yf_df is not None:
        df = yf_df
        source = "Yahoo Finance (NG=F futures)"
    else:
        return pd.DataFrame(columns=["Date", "Price"]), "unavailable"

    df["Price"] = df["Price"].interpolate(limit_direction="both")
    return df.sort_values("Date").reset_index(drop=True), source


def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["Returns"] = df["Price"].pct_change()
    df["LogReturn"] = np.log(df["Price"] / df["Price"].shift(1))
    df["MA_30"] = df["Price"].rolling(30, min_periods=1).mean()
    df["MA_90"] = df["Price"].rolling(90, min_periods=1).mean()
    df["Above_Trend"] = df["Price"] > df["MA_90"]

    # Robust rolling volatility: winsorize daily log-returns at the 1st/99th
    # percentile before annualizing, so a single record-breaking day (Fern)
    # doesn't single-handedly triple the risk estimate for months around it.
    lr = df["LogReturn"]
    lo, hi = lr.quantile(0.01), lr.quantile(0.99)
    lr_clipped = lr.clip(lo, hi)
    df["Volatility"] = lr_clipped.rolling(30, min_periods=5).std() * np.sqrt(252)

    # Spike flag: robust z-score on log returns (median/MAD, less
    # distorted by the very spikes it's trying to detect than mean/std).
    med = lr.median()
    mad = (lr - med).abs().median() * 1.4826 + 1e-9
    df["SpikeZ"] = (lr - med) / mad
    df["IsSpike"] = df["SpikeZ"].abs() > 5

    return df


def get_event_annotations(df: pd.DataFrame) -> list[dict]:
    """Match known named events to actual rows in the loaded series."""
    out = []
    for date_str, label in KNOWN_EVENTS.items():
        d = pd.to_datetime(date_str)
        match = df[df["Date"] == d]
        if not match.empty:
            out.append({"date": d, "price": float(match["Price"].iloc[0]), "label": label})
    return out
