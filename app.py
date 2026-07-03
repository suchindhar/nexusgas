# ============================================
# NexusGas — Natural Gas Price Intelligence
# Senior-engineer rewrite: real backtested ensemble, free real-time
# data pipeline, single working nav, no fabricated confidence scores.
# ============================================
import os
from datetime import timedelta

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from dotenv import load_dotenv

from core import theme, data as dp, models as mdl, sentiment as sent, risk as rsk

load_dotenv()
FRED_API_KEY = os.getenv("FRED_API_KEY", "")
NEWS_API_KEY = os.getenv("NEWS_API_KEY", "")

st.set_page_config(page_title="NexusGas — Natural Gas Intelligence", page_icon="🔷",
                    layout="wide", initial_sidebar_state="collapsed")
theme.inject_theme()

PAGES = ["🏠 Dashboard", "🔮 Forecast", "🎲 Risk", "💰 Contract", "📰 News", "🧠 Model"]

DARK_LAYOUT = dict(
    template="plotly_dark",
    plot_bgcolor="rgba(0,0,0,0)",
    paper_bgcolor="rgba(0,0,0,0)",
    font=dict(family="Inter, sans-serif", color="#E7ECF5"),
    xaxis=dict(showgrid=True, gridcolor="#1E2C4A", zeroline=False),
    yaxis=dict(showgrid=True, gridcolor="#1E2C4A", zeroline=False, title="$ / MMBtu"),
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5),
    margin=dict(l=10, r=10, t=40, b=10),
    height=480,
)


# ---------- shared data / cached across pages within a run ----------
@st.cache_data(ttl=1800, show_spinner=False)
def load_all():
    raw, source = dp.get_unified_data(FRED_API_KEY)
    if raw.empty:
        return None, None, None
    ind = dp.add_indicators(raw)
    events = dp.get_event_annotations(ind)
    return ind, events, source


def signal_from_forecast(current: float, ensemble: pd.DataFrame, backtest: dict) -> dict:
    horizon_price = float(ensemble["yhat"].iloc[-1])
    change_pct = (horizon_price - current) / current * 100

    if change_pct > 5:
        label, badge, icon, advice = "Prices Likely to Rise", "ng-badge-up", "📈", \
            "Favorable setup for buyers to lock in near-term contracts."
    elif change_pct < -5:
        label, badge, icon, advice = "Prices Likely to Fall", "ng-badge-down", "📉", \
            "Holders of inventory may want to consider hedging or selling."
    else:
        label, badge, icon, advice = "Prices Likely Stable", "ng-badge-flat", "➡️", \
            "No strong directional signal — monitor for new catalysts."

    p_mae, x_mae, w = backtest.get("prophet_mae"), backtest.get("xgb_mae"), backtest.get("blend_weight_prophet", 1.0)
    maes = [m for m in [p_mae, x_mae] if m is not None]
    blended_mae = (p_mae * w + x_mae * (1 - w)) if (p_mae is not None and x_mae is not None) else (maes[0] if maes else None)
    if blended_mae:
        mae_pct = blended_mae / current * 100
        confidence = float(np.clip(100 - mae_pct * 3, 50, 92))
    else:
        confidence = None

    return dict(label=label, badge=badge, icon=icon, advice=advice, change_pct=change_pct,
                current=current, predicted=horizon_price, confidence=confidence,
                blended_mae=blended_mae)


# ================= PAGES =================

def page_dashboard(df, events, source):
    st.markdown('<div class="ng-eyebrow">Live Market Snapshot</div>', unsafe_allow_html=True)
    st.markdown('<h1 class="ng-title">Natural Gas Price Intelligence</h1>', unsafe_allow_html=True)
    st.markdown('<p class="ng-subtitle">Henry Hub spot &amp; NG=F futures, tracked and modeled end to end.</p>', unsafe_allow_html=True)

    last = df.iloc[-1]
    price_30d_ago = df["Price"].iloc[-30] if len(df) > 30 else df["Price"].iloc[0]
    change_30d = (last["Price"] - price_30d_ago) / price_30d_ago * 100
    live = dp.fetch_live_quote()

    ticker_items = [
        {"label": "HENRY HUB", "value": f"${last['Price']:.2f}", "direction": "up" if change_30d > 0 else "down"},
        {"label": "30D CHANGE", "value": f"{change_30d:+.1f}%", "direction": "up" if change_30d > 0 else "down"},
        {"label": "30D AVG", "value": f"${last['MA_30']:.2f}", "direction": "flat"},
        {"label": "90D AVG", "value": f"${last['MA_90']:.2f}", "direction": "flat"},
        {"label": "VOLATILITY (ANN.)", "value": f"{last['Volatility']*100:.0f}%", "direction": "flat"},
    ]
    if live:
        ticker_items.insert(1, {"label": "NG=F LIVE", "value": f"${live['price']:.2f}",
                                 "direction": "up" if live["change_pct"] > 0 else "down"})
    theme.render_ticker(ticker_items)

    c1, c2, c3 = st.columns(3)
    with c1:
        theme.card_open("flame")
        theme.stat_block("Current Price", f"${last['Price']:.2f}", f"{change_30d:+.1f}% / 30d",
                          "up" if change_30d > 0 else "down")
        theme.card_close()
    with c2:
        vol = last["Volatility"]
        vol_label = "High" if vol > 0.5 else "Low" if vol < 0.2 else "Moderate"
        theme.card_open("amber")
        theme.stat_block("Market Volatility", vol_label, f"{vol*100:.0f}% annualized", "flat")
        theme.card_close()
    with c3:
        trend = "Rising" if last["Above_Trend"] else "Falling"
        theme.card_open("flame" if trend == "Rising" else "coral")
        theme.stat_block("Trend vs 90D Avg", trend)
        theme.card_close()

    theme.card_open()
    st.subheader("Price History")
    st.caption(f"Data: {source}. Annotated markers are confirmed market events, not statistical artifacts.")

    two_years_ago = df["Date"].max() - timedelta(days=730)
    view = df[df["Date"] >= two_years_ago]

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=view["Date"], y=view["Price"], name="Actual Price",
                              line=dict(color="#22D3EE", width=2)))
    fig.add_trace(go.Scatter(x=view["Date"], y=view["MA_90"], name="90-Day Average",
                              line=dict(color="#FBBF24", width=1.5, dash="dash")))
    for e in events:
        if e["date"] >= two_years_ago:
            fig.add_annotation(x=e["date"], y=e["price"], text=e["label"], showarrow=True,
                                arrowhead=2, arrowcolor="#FB7185", font=dict(color="#FB7185", size=11),
                                ax=0, ay=-50)
    fig.update_layout(**DARK_LAYOUT)
    st.plotly_chart(fig, use_container_width=True)
    theme.card_close()

    theme.card_open()
    st.subheader("What This Means")
    if change_30d > 5:
        st.markdown("Prices have **risen** over the last month. Check the News tab for the driver — "
                     "cold-weather demand and storage draws are the usual culprits at Henry Hub.")
    elif change_30d < -5:
        st.markdown("Prices have **fallen** over the last month, typically on mild weather or strong "
                     "production/storage. Good news if you're buying.")
    else:
        st.markdown("Prices have been **relatively stable**. Check the Forecast tab for the 6-month outlook.")
    theme.card_close()


def page_forecast(df):
    st.markdown('<div class="ng-eyebrow">Ensemble Model</div>', unsafe_allow_html=True)
    st.markdown('<h1 class="ng-title">Where Are Prices Headed?</h1>', unsafe_allow_html=True)
    st.markdown('<p class="ng-subtitle">Prophet + XGBoost, blended by walk-forward backtested weight — not a guess.</p>', unsafe_allow_html=True)

    with st.spinner("Backtesting and fitting ensemble..."):
        result = mdl.make_forecast(df, days=180)
    ensemble, backtest = result["ensemble"], result["backtest"]
    sig = signal_from_forecast(df["Price"].iloc[-1], ensemble, backtest)

    conf_str = f"{sig['confidence']:.0f}%" if sig["confidence"] else "n/a — insufficient backtest history"
    st.markdown(f"""
    <div class="ng-card accent-{'flame' if 'Rise' in sig['label'] else 'coral' if 'Fall' in sig['label'] else 'amber'}" style="text-align:center;">
        <div style="font-size:2.6rem;">{sig['icon']}</div>
        <div style="font-family:var(--font-display); font-size:1.6rem; font-weight:700;">{sig['label']}</div>
        <div class="ng-explain" style="margin-top:6px;">{sig['advice']}</div>
        <div style="margin-top:12px;"><span class="ng-badge {sig['badge']}">Backtested confidence: {conf_str}</span></div>
    </div>
    """, unsafe_allow_html=True)

    c1, c2, c3 = st.columns(3)
    c1.metric("Current Price", f"${sig['current']:.2f}")
    c2.metric("Predicted (6mo out)", f"${sig['predicted']:.2f}", f"{sig['change_pct']:+.1f}%")
    c3.metric("Range (6mo)", f"${ensemble['yhat_lower'].min():.2f} – ${ensemble['yhat_upper'].max():.2f}")

    theme.card_open()
    st.subheader("6-Month Forecast")
    fig = go.Figure()
    one_year = df["Date"].max() - timedelta(days=365)
    hist = df[df["Date"] >= one_year]
    fig.add_trace(go.Scatter(x=hist["Date"], y=hist["Price"], name="Actual", line=dict(color="#22D3EE", width=2)))
    fig.add_trace(go.Scatter(x=ensemble["ds"], y=ensemble["yhat"], name="Forecast", line=dict(color="#FBBF24", width=3)))
    fig.add_trace(go.Scatter(x=ensemble["ds"], y=ensemble["yhat_upper"], line=dict(width=0), showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=ensemble["ds"], y=ensemble["yhat_lower"], fill="tonexty",
                              fillcolor="rgba(251,191,36,0.12)", line=dict(width=0), name="Confidence band"))
    fig.add_vline(x=df["Date"].iloc[-1], line_dash="dash", line_color="#8A9BC0", annotation_text="Today")
    fig.update_layout(**DARK_LAYOUT)
    st.plotly_chart(fig, use_container_width=True)
    theme.card_close()

    theme.card_open()
    st.subheader("Backtested Accuracy")
    st.caption("Walk-forward validation: fit on data up to a cut point, predict 30 days out, compare to what actually happened. Repeated across folds.")
    b1, b2, b3 = st.columns(3)
    b1.metric("Prophet MAE", f"${backtest['prophet_mae']:.2f}" if backtest["prophet_mae"] else "n/a")
    b2.metric("XGBoost MAE", f"${backtest['xgb_mae']:.2f}" if backtest["xgb_mae"] else "n/a")
    b3.metric("Prophet blend weight", f"{backtest['blend_weight_prophet']*100:.0f}%")
    st.markdown('<p class="ng-explain">Lower MAE (mean absolute error, in $/MMBtu) is better. The blend weight is derived '
                'from these errors — the more accurate model automatically gets more say, every time this reruns.</p>',
                unsafe_allow_html=True)
    theme.card_close()


def page_risk(df):
    st.markdown('<div class="ng-eyebrow">Monte Carlo</div>', unsafe_allow_html=True)
    st.markdown('<h1 class="ng-title">How Risky Is This Market?</h1>', unsafe_allow_html=True)
    st.markdown('<p class="ng-subtitle">Geometric Brownian motion simulation using winsorized volatility.</p>', unsafe_allow_html=True)

    current = df["Price"].iloc[-1]
    vol = df["Volatility"].iloc[-1]
    risk_level = "High" if vol > 0.5 else "Low" if vol < 0.2 else "Moderate"

    days = st.slider("Simulation horizon (days)", 30, 365, 90, 30)
    sims = st.select_slider("Number of simulated paths", options=[200, 500, 1000, 2000], value=1000)

    paths = rsk.simulate_gbm(current, vol, days=days, sims=sims)
    summary = rsk.risk_summary(paths, current)

    theme.card_open("amber" if risk_level == "Moderate" else ("coral" if risk_level == "High" else "flame"))
    st.markdown(f"**{risk_level} risk** — prices could swing roughly **{vol*100:.0f}%** over a year "
                f"based on the last 30 days of (winsorized) volatility.")
    theme.card_close()

    c1, c2, c3 = st.columns(3)
    c1.metric("Chance price rises", f"{summary['prob_up']:.0f}%")
    c2.metric("Chance price falls", f"{summary['prob_down']:.0f}%")
    c3.metric("Expected price", f"${summary['expected']:.2f}")

    theme.card_open()
    st.subheader(f"{sims} Simulated Price Paths, {days} Days")
    fig = go.Figure()
    sample = paths[:, :: max(1, sims // 150)]
    x = list(range(days))
    for i in range(sample.shape[1]):
        fig.add_trace(go.Scatter(x=x, y=sample[:, i], line=dict(color="rgba(34,211,238,0.08)", width=1),
                                  showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=x, y=np.median(paths, axis=1), name="Median path", line=dict(color="#FBBF24", width=3)))
    layout = dict(DARK_LAYOUT)
    layout["xaxis"] = dict(layout["xaxis"], title="Days ahead")
    fig.update_layout(**layout)
    st.plotly_chart(fig, use_container_width=True)
    st.caption(f"90% range at horizon: ${summary['p5']:.2f} – ${summary['p95']:.2f} (median ${summary['p50']:.2f})")
    theme.card_close()


def page_contract(df):
    st.markdown('<div class="ng-eyebrow">Storage Economics</div>', unsafe_allow_html=True)
    st.markdown('<h1 class="ng-title">Should I Buy or Sell?</h1>', unsafe_allow_html=True)
    st.markdown('<p class="ng-subtitle">Profit calculator against the ensemble forecast curve.</p>', unsafe_allow_html=True)

    with st.spinner("Loading forecast curve..."):
        result = mdl.make_forecast(df, days=365)
    ensemble = result["ensemble"]
    last_date = df["Date"].iloc[-1].date()
    max_date = last_date + timedelta(days=365)

    theme.card_open()
    col1, col2 = st.columns(2)
    with col1:
        buy_date = st.date_input("Buy date", value=last_date + timedelta(days=7), min_value=last_date, max_value=max_date)
    with col2:
        sell_date = st.date_input("Sell date", value=last_date + timedelta(days=90), min_value=last_date, max_value=max_date)

    if buy_date >= sell_date:
        st.error("Sell date must be after buy date.")
        theme.card_close()
        return

    volume = st.number_input("Volume (MMBtu)", min_value=1000, max_value=10_000_000, value=10_000, step=1000)
    storage_cost = st.number_input("Storage cost per unit ($)", min_value=0.0, value=0.25, step=0.05)

    if st.button("Calculate profit"):
        buy_row = ensemble.iloc[(ensemble["ds"] - pd.to_datetime(buy_date)).abs().argsort()[:1]]
        sell_row = ensemble.iloc[(ensemble["ds"] - pd.to_datetime(sell_date)).abs().argsort()[:1]]
        buy_price = float(buy_row["yhat"].values[0])
        sell_price = float(sell_row["yhat"].values[0])

        cost = buy_price * volume + storage_cost * volume
        revenue = sell_price * volume
        profit = revenue - cost
        roi = profit / cost * 100
        color = "#6ee7b7" if profit > 0 else "#FB7185"
        icon = "✅" if profit > 0 else "⚠️"

        st.markdown(f"""
        <div class="ng-card" style="text-align:center; border-left:3px solid {color};">
            <div style="font-size:2.2rem;">{icon}</div>
            <div class="ng-stat" style="color:{color};">${profit:,.2f}</div>
            <div class="ng-stat-label">Projected profit · ROI {roi:.1f}%</div>
        </div>
        """, unsafe_allow_html=True)

        m1, m2, m3 = st.columns(3)
        m1.metric("Buy cost", f"${buy_price * volume:,.2f}")
        m2.metric("Storage cost", f"${storage_cost * volume:,.2f}")
        m3.metric("Sell revenue", f"${revenue:,.2f}")

        report = pd.DataFrame({"Buy Date": [buy_date], "Sell Date": [sell_date], "Buy Price": [buy_price],
                                "Sell Price": [sell_price], "Volume": [volume], "Profit": [profit], "ROI%": [roi]})
        st.download_button("Download report (CSV)", report.to_csv(index=False).encode(), "gas_contract.csv", "text/csv")
    theme.card_close()


def page_news():
    st.markdown('<div class="ng-eyebrow">Free, Keyless, Real-Time</div>', unsafe_allow_html=True)
    st.markdown('<h1 class="ng-title">What\'s Moving the Market?</h1>', unsafe_allow_html=True)
    st.markdown('<p class="ng-subtitle">Google News RSS + sentiment scoring — no API key required.</p>', unsafe_allow_html=True)

    with st.spinner("Fetching headlines..."):
        articles = sent.get_news_with_sentiment(NEWS_API_KEY)

    if not articles:
        st.info("No headlines returned right now — the RSS feed may be temporarily unreachable. Try refreshing.")
        return

    avg, label, icon = sent.overall_sentiment(articles)
    theme.card_open()
    st.markdown(f"""
    <div style="text-align:center;">
        <div class="ng-stat-label">Overall News Mood</div>
        <div style="font-size:1.8rem; margin-top:4px;">{icon} <b>{label}</b></div>
        <div class="ng-explain">Based on {len(articles)} recent headlines.</div>
    </div>
    """, unsafe_allow_html=True)
    theme.card_close()

    for a in articles:
        color = {"Positive": "flame", "Negative": "coral", "Neutral": "amber"}[a["sentiment_label"]]
        theme.card_open(color)
        st.markdown(f"**[{a['title']}]({a['url']})**")
        st.caption(f"{a['source']} · {a['publishedAt'][:16]} · {a['sentiment_icon']} {a['sentiment_label']}")
        theme.card_close()


def page_model(df):
    st.markdown('<div class="ng-eyebrow">Architecture</div>', unsafe_allow_html=True)
    st.markdown('<h1 class="ng-title">How This Works</h1>', unsafe_allow_html=True)
    st.markdown('<p class="ng-subtitle">The model card — what runs, what it costs, and why it\'s built this way.</p>', unsafe_allow_html=True)

    steps = [
        ("📡", "Data ingestion", "FRED (DHHNGSP, official Henry Hub spot) is the historical backbone. "
         "Yahoo Finance NG=F futures fill the gap FRED hasn't published yet and power the live ticker. "
         "Both are free and keyless."),
        ("🧹", "Signal-preserving cleaning", "Extreme prints (e.g. the $30.57 record on 2026-01-26 during "
         "Winter Storm Fern) are real, verified market data — not noise. Instead of clipping them out, they're "
         "flagged via a robust (median/MAD) z-score and fed to the model as a feature, and volatility is computed "
         "on winsorized log-returns so one day doesn't dominate every risk number for months."),
        ("🤖", "Ensemble forecasting", "Prophet captures trend and yearly seasonality. XGBoost learns from lag "
         "features, moving-average spread, and the spike flag. The blend weight between them is fit by "
         "walk-forward backtesting — not hardcoded — and the resulting MAE is shown on the Forecast tab, not hidden."),
        ("🎲", "Risk simulation", "Monte Carlo (geometric Brownian motion) over the winsorized volatility estimate "
         "gives a distribution of outcomes, not a single point forecast."),
        ("📰", "Sentiment", "Google News RSS (free, no key, no rate limit surprises) scored with VADER, falling "
         "back to a lexicon scorer if VADER isn't installed — the page degrades gracefully instead of crashing."),
    ]
    for icon, title, desc in steps:
        theme.card_open()
        c1, c2 = st.columns([1, 9])
        c1.markdown(f"<div style='font-size:1.8rem;'>{icon}</div>", unsafe_allow_html=True)
        c2.markdown(f"**{title}**")
        c2.markdown(f'<span class="ng-explain">{desc}</span>', unsafe_allow_html=True)
        theme.card_close()

    theme.card_open("amber")
    st.subheader("A deliberate omission: LSTM")
    st.markdown(
        "An LSTM is implemented in `core/models.py` but shipped **disabled by default** "
        "(`ENABLE_LSTM = False`). TensorFlow's memory footprint routinely exceeds Streamlit "
        "Community Cloud's free-tier RAM limit — enabling it would demo fine locally and then crash "
        "in the deployed version. That tradeoff, not the presence of a model, is the engineering decision "
        "worth showing: flip the flag on for a local or paid-tier deployment with more memory headroom."
    )
    theme.card_close()

    theme.card_open("coral")
    st.subheader("Not financial advice")
    st.markdown("Forecasts are statistical estimates from historical patterns. Real natural gas prices are "
                "driven by weather, geopolitics, storage levels, and production shocks that can move faster "
                "than any model updates. Don't commit capital based solely on this tool.")
    theme.card_close()


# ================= MAIN =================

def main():
    if "ng_page" not in st.session_state:
        st.session_state.ng_page = PAGES[0]

    # Single source of truth for navigation. st.segmented_control is
    # the one real nav control — no dead <a href> links stacked on top
    # of a second widget.
    try:
        selection = st.segmented_control("Navigate", PAGES, default=st.session_state.ng_page,
                                          label_visibility="collapsed")
        if selection:
            st.session_state.ng_page = selection
    except AttributeError:
        st.session_state.ng_page = st.radio("Navigate", PAGES, horizontal=True,
                                             index=PAGES.index(st.session_state.ng_page),
                                             label_visibility="collapsed")

    df, events, source = load_all()
    if df is None:
        st.error("Couldn't load price data from FRED or Yahoo Finance. Check your network/API key and retry.")
        st.stop()

    page = st.session_state.ng_page
    if page == "🏠 Dashboard":
        page_dashboard(df, events, source)
    elif page == "🔮 Forecast":
        page_forecast(df)
    elif page == "🎲 Risk":
        page_risk(df)
    elif page == "💰 Contract":
        page_contract(df)
    elif page == "📰 News":
        page_news()
    elif page == "🧠 Model":
        page_model(df)

    st.markdown("<hr>", unsafe_allow_html=True)
    st.markdown('<p style="text-align:center; color:#8A9BC0; font-size:0.82rem;">'
                'NexusGas · Not financial advice · Data: FRED &amp; Yahoo Finance</p>', unsafe_allow_html=True)


if __name__ == "__main__":
    main()
