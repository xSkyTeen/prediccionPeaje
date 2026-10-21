"""English Streamlit Interface (app/streamlit_app.py) — companion to the React Web UI.

Can run standalone against the local TollPredictor or via the FastAPI service (`API_URL`).
Run with:  streamlit run app/streamlit_app.py
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
import streamlit as st

from api.predictor import TollPredictor

st.set_page_config(page_title="Toll Flow Peru — MLOps Forecasting", page_icon="🛣️", layout="wide")


@st.cache_resource
def get_predictor() -> TollPredictor:
    return TollPredictor()


predictor = get_predictor()
tolls = predictor.tolls()
toll_names = [t["name"] for t in tolls]

st.title("🛣️ Toll Flow Peru — Vehicle Flow Forecasting & MLOps Monitor")
st.caption("MTC / Provías Nacional Open Data (2014–2026 I) · 73 Active Toll Plants · HistGradientBoostingRegressor")

with st.sidebar:
    st.header("Forecast Parameters")
    default_idx = toll_names.index("Camaná") if "Camaná" in toll_names else 0
    selected_toll = st.selectbox("Toll Plant (73 active)", toll_names, index=default_idx)
    selected_year = st.selectbox("Target Year", [2025, 2026, 2027], index=1)
    selected_month = st.selectbox(
        "Target Month",
        list(range(1, 13)),
        index=5,
        format_func=lambda m: pd.Timestamp(2026, m, 1).strftime("%B (%m)"),
    )
    predict_clicked = st.button("Predict Toll Flow", type="primary", use_container_width=True)

tab_pred, tab_info, tab_mon = st.tabs(["📈 Predictor", "🧠 Model Info", "📡 Monitoring & Drift"])

with tab_pred:
    res = predictor.predict(selected_toll, int(selected_year), int(selected_month))
    hist = predictor.toll_history(selected_toll, months=36)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Predicted Monthly Flow", f"{res['predicted_flow']:,} veh", res["period"])
    c2.metric("Confidence Interval", f"{res['lower']:,} – {res['upper']:,}")
    c3.metric("Same Month Last Year (LAG_12)", f"{res['same_month_last_year']:,}" if res["same_month_last_year"] else "—")
    c4.metric(f"Last Observed ({res['last_observed_period']})", f"{res['last_observed_flow']:,} veh")

    st.subheader(f"Historical Flow vs. Prediction — {res['toll_name']} ({res['toll_code']})")
    df_hist = pd.DataFrame(hist["points"]).rename(columns={"flow": "Historical Flow"})
    df_pred = pd.DataFrame(res["forecast_path"])[["period", "flow"]].rename(columns={"flow": "Predicted Flow"})
    df_chart = pd.merge(df_hist, df_pred, on="period", how="outer").sort_values("period").set_index("period")
    st.line_chart(df_chart)

    with st.expander("Inspect 11 Auto-Engineered Model Input Features", expanded=True):
        st.json(res["model_input"])

with tab_info:
    info = predictor.model_info()
    st.subheader(f"Model: {info['algorithm']} (`{info['version']}`)")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("R² Score (Test)", f"{info['metrics']['R2'] * 100:.2f}%")
    m2.metric("MAPE (%)", f"{info['metrics']['MAPE_%']:.2f}%")
    m3.metric("Test RMSE", f"{info['metrics']['RMSE']:,.0f}", f"-{info['improvement_vs_baseline_pct']}% vs baseline")
    m4.metric("Test MAE", f"{info['metrics']['MAE']:,.0f}")
    st.subheader("Benchmark Comparison")
    st.dataframe(pd.DataFrame(info["benchmarks"]), use_container_width=True)
    st.subheader("Optimized Hyperparameters")
    st.json(info["best_params"])

with tab_mon:
    mon = predictor.monitoring()
    st.subheader(f"Overall Status: {mon['overall_status'].upper()}")
    st.dataframe(pd.DataFrame(mon["drift"]), use_container_width=True)
    st.subheader("Rolling 12-Month National Performance")
    st.dataframe(pd.DataFrame(mon["performance"]["monthly"]), use_container_width=True)
