# ============================================
# core/risk.py
# Monte Carlo (geometric Brownian motion) price-path simulation.
# Volatility input should come from data.add_indicators()'s winsorized
# estimate, not raw std, so one record day doesn't dominate every
# downstream risk number for months.
# ============================================
from __future__ import annotations
import numpy as np


def simulate_gbm(start_price: float, annual_vol: float, days: int = 90, sims: int = 1000, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    dt = 1 / 365
    paths = np.zeros((days, sims))
    paths[0, :] = start_price
    for t in range(1, days):
        z = rng.standard_normal(sims)
        paths[t, :] = paths[t - 1, :] * np.exp((-0.5 * annual_vol**2) * dt + annual_vol * np.sqrt(dt) * z)
    return paths


def risk_summary(paths: np.ndarray, start_price: float) -> dict:
    final = paths[-1, :]
    return {
        "prob_up": float(np.mean(final > start_price) * 100),
        "prob_down": float(np.mean(final <= start_price) * 100),
        "p5": float(np.percentile(final, 5)),
        "p50": float(np.percentile(final, 50)),
        "p95": float(np.percentile(final, 95)),
        "expected": float(np.mean(final)),
    }
