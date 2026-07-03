# NexusGas — Natural Gas Price Intelligence

A Streamlit application that forecasts Henry Hub natural gas prices with a
backtested Prophet + XGBoost ensemble, simulates price risk with Monte Carlo,
scores real-time news sentiment, and prices out storage/trading contracts —
built to run entirely on free, keyless (where possible) data sources.

## Why this version exists

This is a rewrite of an earlier prototype. Three concrete problems drove it:

1. **A crash in production.** The news page called `analyze_sentiment()`,
   which was never defined — a `NameError` on every load of that tab.
2. **A broken nav.** The old UI stacked a row of dead `<a href="/?page=...">`
   links on top of a working `st.tabs()` control. The links didn't route
   anywhere; clicking one just forced a full Streamlit rerun with no effect,
   which is what read as "loading twice."
3. **A misdiagnosed data spike.** The price chart showing $30+/MMBtu around
   January 26, 2026 looked like corrupted data. It isn't — Henry Hub spot
   prices hit an all-time record of **$30.57/MMBtu** that day during Winter
   Storm Fern, surpassing the 2021 Winter Storm Uri record. The fix wasn't
   to clip it out; it was to annotate it and make the model aware of it.

## Architecture

```
app.py                 UI, routing, page composition
core/
  data.py              FRED + Yahoo Finance pipeline, robust indicators,
                        event annotation
  models.py            Prophet + XGBoost ensemble, walk-forward backtest
  sentiment.py          Google News RSS + VADER sentiment (analyze_sentiment
                        fixed here, with a lexicon fallback)
  risk.py               Monte Carlo (GBM) simulation
  theme.py              Design system / CSS injection, single reusable
                        ticker + card components
```

## Engineering decisions worth reading before you demo this

- **Outliers aren't cleaned out — they're flagged.** The old pipeline used
  an IQR filter that would have clipped the Winter Storm Fern spike as
  noise. That's the single most important data point in the series for a
  storage/trading tool. Instead, `core/data.py` computes a robust
  (median/MAD) z-score to flag statistical spikes as a *feature* the model
  can condition on, and volatility is computed on winsorized log-returns so
  one record day doesn't distort every downstream risk number for months.
- **The Prophet/XGBoost blend weight is fit, not guessed.** `core/models.py`
  runs walk-forward backtesting (train up to a cut point, predict 30 days
  out, compare to what happened, repeat across folds) and derives the blend
  weight from each model's actual MAE. The Forecast tab shows that MAE in
  dollars, not a made-up confidence percentage.
- **LSTM is implemented but off by default.** `ENABLE_LSTM = False` in
  `core/models.py`. TensorFlow's memory footprint reliably exceeds Streamlit
  Community Cloud's free-tier RAM. Shipping it on by default would demo well
  locally and crash in the deployed version — the flag, and the reasoning
  for it, is the artifact worth showing a reviewer, not the model itself.
- **News uses Google News RSS, not NewsAPI, by default.** NewsAPI's free
  tier explicitly disallows production use and rate-limits at 100 req/day —
  a bad foundation for something a recruiter will actually click through.
  RSS is free, keyless, and has no such restriction. NewsAPI is kept as an
  optional secondary source if you set `NEWS_API_KEY`.
- **One navigation control.** `st.segmented_control` (falls back to
  `st.radio` on older Streamlit versions) driven by `st.session_state`.
  No dead links.

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env   # add your free FRED key (optional but recommended)
streamlit run app.py
```

Get a free FRED API key in under a minute:
https://fred.stlouisfed.org/docs/api/api_key.html

Without it, the app still runs — it falls back to Yahoo Finance (`NG=F`)
only, which has a shorter history but no key requirement.

## Deploying

Streamlit Community Cloud (free): push this repo to GitHub, connect it at
share.streamlit.io, add `FRED_API_KEY` under app secrets. No other config
needed — `requirements.txt` deliberately excludes TensorFlow so the default
deploy stays inside the free-tier memory limit.

## Known limitations

- Forecasts are statistical estimates from historical patterns; they don't
  and can't account for a not-yet-announced storm, pipeline outage, or
  geopolitical shock. Treat the Forecast tab as a planning input, not
  financial advice — the app says this in the UI too.
- FRED's DHHNGSP series typically lags 1–2 trading days; the live ticker
  overlay from Yahoo Finance fills that gap but reflects futures pricing
  (NG=F), which can diverge from spot on volatile days.
