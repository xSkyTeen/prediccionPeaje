"""English Streamlit Interface (app/streamlit_app.py) — companion to the React Web UI.

Uses `UnsupervisedTollEngine` to explore operational PCA+KMeans toll clusters and
Isolation Forest multivariate temporal anomalies across Peru's 73 active toll stations.

Run with:  streamlit run app/streamlit_app.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
import streamlit as st

from api.unsupervised import UnsupervisedTollEngine

st.set_page_config(page_title="Toll Flow Peru — Unsupervised MLOps", page_icon="🛣️", layout="wide")


@st.cache_resource
def get_engine() -> UnsupervisedTollEngine:
    return UnsupervisedTollEngine()


engine = get_engine()
tolls = engine.tolls()
toll_names = [t["name"] for t in tolls]

st.title("🛣️ Toll Flow Peru — Unsupervised Clustering & Anomaly Detection")
st.caption(
    "MTC / Provías Nacional Open Data (2014–2026+) · 73 Active Toll Plants · PCA (2D) + K-Means & Isolation Forest"
)

with st.sidebar:
    st.header("Station & Period Inspector")
    default_idx = toll_names.index("Camaná") if "Camaná" in toll_names else 0
    selected_toll = st.selectbox("Toll Plant (73 active)", toll_names, index=default_idx)
    selected_year = st.selectbox("Evaluation Year", [2020, 2023, 2025, 2026], index=3)
    selected_month = st.selectbox(
        "Evaluation Month",
        list(range(1, 13)),
        index=2,
        format_func=lambda m: pd.Timestamp(2026, m, 1).strftime("%B (%m)"),
    )
    use_shock = st.checkbox("Simulate Custom Traffic Shock", value=False)
    shock_flow = st.number_input("Custom Flow (veh/mo)", min_value=0, value=15000, step=1000) if use_shock else None

tab_exp, tab_info, tab_mon = st.tabs(["🧭 Cluster & Anomaly Explorer", "🧠 Unsupervised Model Info", "📡 Monitoring & Drift"])

with tab_exp:
    res = engine.analyze(selected_toll, int(selected_year), int(selected_month), custom_flow=shock_flow)
    hist = engine.toll_history(selected_toll, months=72)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Operational Cluster", f"C{res['cluster']['cluster_id']} · {res['cluster']['cluster_name']}")
    c2.metric("Anomaly Score (0–100)", f"{res['anomaly_score']} / 100", "ANOMALY" if res["is_anomaly"] else "NORMAL")
    c3.metric("Evaluated Monthly Flow", f"{res['evaluated_flow']:,} veh", f"{res['anomaly']['dev_from_trend_pct']:+.1f}% vs 12M Med")
    c4.metric("Heavy Freight Share", f"{res['heavy_share_pct']}%", f"Driver: {res['primary_driver']}")

    st.subheader(f"Historical Flow & Isolation Forest Anomalies — {res['toll_name']} ({res['toll_code']})")
    df_hist = pd.DataFrame(hist["points"])[["period", "flow", "rolling_median"]].set_index("period")
    st.line_chart(df_hist)

    col_peers, col_anoms = st.columns(2)
    with col_peers:
        st.subheader("Top 5 Nearest Operational Peers (PCA 2D)")
        st.dataframe(pd.DataFrame(res["peer_tolls"]), use_container_width=True)
    with col_anoms:
        st.subheader(f"Detected Historical Anomalies ({len(hist['anomalies'])})")
        st.dataframe(pd.DataFrame(hist["anomalies"]), use_container_width=True)

with tab_info:
    info = engine.model_info()
    st.subheader(f"Bundle: {info['algorithm']} (`{info['version']}`)")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Silhouette Score", f"{info['metrics']['silhouette_score']:.4f}")
    m2.metric("Davies-Bouldin Index", f"{info['metrics']['davies_bouldin_index']:.4f}")
    m3.metric("Anomaly Separation Ratio", f"{info['metrics']['separation_ratio']:.2f}x")
    m4.metric("Apr-2020 COVID Recall (Unlabeled)", f"{info['metrics']['covid_apr2020_recall_pct']:.1f}%")
    st.subheader("Clustering Benchmark")
    st.dataframe(pd.DataFrame(info["clustering_benchmarks"]), use_container_width=True)
    st.subheader("Anomaly Detection Benchmark")
    st.dataframe(pd.DataFrame(info["anomaly_benchmarks"]), use_container_width=True)

with tab_mon:
    mon = engine.monitoring()
    st.subheader(f"Overall Status: {mon['overall_status'].upper()}")
    st.dataframe(pd.DataFrame(mon["drift"]), use_container_width=True)
    st.subheader("Rolling 12-Month National Anomaly Rate")
    st.dataframe(pd.DataFrame(mon["performance"]["monthly"]), use_container_width=True)
