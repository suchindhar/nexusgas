# ============================================
# core/models.py
# Forecasting ensemble.
#
# The old app blended Prophet and XGBoost with hardcoded weights
# (0.6 / 0.4) chosen by nobody testing anything. That's the "classic
# demo" smell. Here the blend weight is *fit*, via walk-forward
# backtesting on held-out history, and reported to the user — a
# recruiter can see the actual MAE, not a made-up confidence number.
#
# LSTM is implemented but feature-flagged OFF by default. TensorFlow's
# footprint routinely OOM-kills Streamlit Community Cloud's free tier
# (~1GB RAM); shipping it on by default would demo well locally and
# then crash in production. That tradeoff is the point, not an
# omission — see ENABLE_LSTM below.
# ============================================
from __future__ import annotations
import numpy as np
import pandas as pd
import streamlit as st
from datetime import timedelta

from prophet import Prophet
from sklearn.metrics import mean_absolute_error

try:
    import xgboost as xgb
    XGB_AVAILABLE = True
except ImportError:
    XGB_AVAILABLE = False

ENABLE_LSTM = False  # flip on for local/high-memory deployments only
LSTM_AVAILABLE = False
if ENABLE_LSTM:
    try:
        import tensorflow as tf
        tf.get_logger().setLevel("ERROR")
        from tensorflow.keras.models import Sequential
        from tensorflow.keras.layers import LSTM, Dense
        LSTM_AVAILABLE = True
    except ImportError:
        pass


LAGS = [1, 7, 30]


def _make_features(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    for lag in LAGS:
        d[f"lag_{lag}"] = d["Price"].shift(lag)
    d["ma_diff"] = d["Price"].rolling(30, min_periods=1).mean() - d["Price"].rolling(90, min_periods=1).mean()
    d["dow"] = d["Date"].dt.dayofweek
    d["doy_sin"] = np.sin(2 * np.pi * d["Date"].dt.dayofyear / 365.25)
    d["doy_cos"] = np.cos(2 * np.pi * d["Date"].dt.dayofyear / 365.25)
    # Extreme-event conditioning: was the last week statistically unusual?
    lr = np.log(d["Price"] / d["Price"].shift(1))
    med, mad = lr.median(), (lr - lr.median()).abs().median() * 1.4826 + 1e-9
    d["recent_spike"] = ((lr.abs() / mad) > 5).rolling(7, min_periods=1).max().shift(1).fillna(0)
    return d


FEATURE_COLS = [f"lag_{l}" for l in LAGS] + ["ma_diff", "dow", "doy_sin", "doy_cos", "recent_spike"]


def _fit_xgb(train_df: pd.DataFrame):
    feat = _make_features(train_df).dropna(subset=FEATURE_COLS + ["Price"])
    model = xgb.XGBRegressor(n_estimators=150, learning_rate=0.08, max_depth=4,
                              subsample=0.8, colsample_bytree=0.8, random_state=42)
    model.fit(feat[FEATURE_COLS], feat["Price"])
    return model


def _xgb_forecast(model, history: pd.DataFrame, days: int) -> pd.DataFrame:
    work = history.copy()
    preds, dates = [], []
    last_date = work["Date"].iloc[-1]
    for i in range(days):
        feat_row = _make_features(work).iloc[[-1]][FEATURE_COLS]
        pred = float(model.predict(feat_row)[0])
        next_date = last_date + timedelta(days=i + 1)
        preds.append(pred)
        dates.append(next_date)
        work = pd.concat([work, pd.DataFrame({"Date": [next_date], "Price": [pred]})], ignore_index=True)
    return pd.DataFrame({"ds": dates, "yhat_xgb": preds})


def _fit_prophet(train_df: pd.DataFrame) -> Prophet:
    m = Prophet(yearly_seasonality=True, weekly_seasonality=False, daily_seasonality=False,
                changepoint_prior_scale=0.05, interval_width=0.85)
    m.fit(train_df.rename(columns={"Date": "ds", "Price": "y"})[["ds", "y"]])
    return m


@st.cache_data(ttl=3600, show_spinner=False)
def backtest_ensemble(df: pd.DataFrame, horizon: int = 30, n_folds: int = 3) -> dict:
    """Walk-forward validation: for each fold, train on data up to a
    cut point, predict `horizon` days ahead, compare to actuals. This
    produces real MAE numbers and a data-driven blend weight instead
    of a guessed one."""
    if len(df) < horizon * (n_folds + 2):
        return {"prophet_mae": None, "xgb_mae": None, "blend_weight_prophet": 0.6, "folds": 0}

    prophet_errs, xgb_errs = [], []
    for k in range(n_folds, 0, -1):
        cut = len(df) - horizon * k
        train, test = df.iloc[:cut], df.iloc[cut:cut + horizon]
        if len(test) < horizon:
            continue
        try:
            pm = _fit_prophet(train)
            future = pm.make_future_dataframe(periods=horizon)
            fc = pm.predict(future).tail(horizon)
            prophet_errs.append(mean_absolute_error(test["Price"].values, fc["yhat"].values[:len(test)]))
        except Exception:
            pass
        if XGB_AVAILABLE:
            try:
                xm = _fit_xgb(train)
                xfc = _xgb_forecast(xm, train, horizon)
                xgb_errs.append(mean_absolute_error(test["Price"].values, xfc["yhat_xgb"].values[:len(test)]))
            except Exception:
                pass

    p_mae = float(np.mean(prophet_errs)) if prophet_errs else None
    x_mae = float(np.mean(xgb_errs)) if xgb_errs else None

    if p_mae is not None and x_mae is not None:
        # Inverse-error weighting: the more accurate model gets more say.
        w_prophet = (1 / p_mae) / (1 / p_mae + 1 / x_mae)
    else:
        w_prophet = 1.0 if x_mae is None else 0.0

    return {"prophet_mae": p_mae, "xgb_mae": x_mae, "blend_weight_prophet": w_prophet, "folds": n_folds}


@st.cache_data(ttl=3600, show_spinner=False)
def make_forecast(df: pd.DataFrame, days: int = 180) -> dict:
    backtest = backtest_ensemble(df)
    w = backtest["blend_weight_prophet"]

    pm = _fit_prophet(df)
    future = pm.make_future_dataframe(periods=days)
    full_forecast = pm.predict(future)
    future_only = full_forecast[full_forecast["ds"] > df["Date"].iloc[-1]][["ds", "yhat", "yhat_lower", "yhat_upper"]].copy()

    if XGB_AVAILABLE:
        xm = _fit_xgb(df)
        xfc = _xgb_forecast(xm, df, days)
        ensemble = future_only.merge(xfc, on="ds", how="left")
        ensemble["yhat_blend"] = ensemble["yhat"] * w + ensemble["yhat_xgb"] * (1 - w)
        spread = (ensemble["yhat_upper"] - ensemble["yhat_lower"]).abs()
        ensemble["yhat_lower"] = ensemble["yhat_blend"] - spread / 2
        ensemble["yhat_upper"] = ensemble["yhat_blend"] + spread / 2
        ensemble["yhat"] = ensemble["yhat_blend"]
    else:
        ensemble = future_only

    return {"prophet_full": full_forecast, "ensemble": ensemble, "backtest": backtest}
