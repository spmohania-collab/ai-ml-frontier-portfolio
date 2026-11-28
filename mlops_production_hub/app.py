from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from router_telemetry import (
    BASE_DIR,
    check_ollama_status,
    load_telemetry_df,
    route_inference,
)


st.set_page_config(
    page_title="MLOps Production Hub & Hybrid Model Router",
    page_icon="🚀",
    layout="wide",
)

# ---------------------------------------------------------------------------
# Sidebar: Hybrid Router & Ollama Detection
# ---------------------------------------------------------------------------
st.sidebar.title("🚀 MLOps Hybrid Router")
ollama = check_ollama_status()
if ollama["running"]:
    st.sidebar.success(f"Ollama Online ({len(ollama['models'])} local model(s))")
    local_model = st.sidebar.selectbox("Local Open-Weight Model", ollama["models"] or ["qwen2.5:7b"])
else:
    st.sidebar.warning("Local Ollama Not Running")
    st.sidebar.code("winget install Ollama.Ollama", language="powershell")
    st.sidebar.caption("Then run: `ollama pull qwen2.5:7b`")
    local_model = "qwen2.5:7b"

prefer_local = st.sidebar.toggle("Prefer Local Open-Weight ($0.00)", value=True)
gemini_key = st.sidebar.text_input(
    "Cloud Fallback: Gemini API Key",
    value=os.environ.get("GEMINI_API_KEY", ""),
    type="password",
)

# ---------------------------------------------------------------------------
# Main Header & Interactive Inference Router
# ---------------------------------------------------------------------------
st.title("🚀 Production MLOps, Hybrid Model Router & Deployment Hub")
st.caption("Local Ollama + Cloud Gemini Auto-Router • SQLite P50/P95 Telemetry • FastAPI + Docker Packaging")

tab_router, tab_obs, tab_deploy = st.tabs(
    [
        "🔀 Hybrid Inference Router",
        "📊 Telemetry & Cost-Savings (P50 / P95)",
        "🐳 FastAPI & Docker Production Pack",
    ]
)

with tab_router:
    prompt = st.text_area(
        "Send Prompt Through Hybrid Auto-Router",
        value="Summarize the top 3 ways INT8 quantization and KV-cache tuning cut LLM serving costs.",
        height=90,
    )
    if st.button("⚡ Route & Execute Inference", type="primary"):
        res = route_inference(
            prompt=prompt,
            prefer_local=prefer_local,
            local_model=local_model,
            gemini_api_key=gemini_key,
        )
        st.session_state.last_route_res = res

    if "last_route_res" in st.session_state:
        r = st.session_state.last_route_res
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Route Taken", r["route"])
        c2.metric("Model", r["model"])
        c3.metric("Latency", f"{r['latency_ms']:.1f} ms")
        c4.metric("Actual Cost", f"${r['actual_cost_usd']:.4f}")
        st.success(r["response"])

with tab_obs:
    df = load_telemetry_df()
    p50 = float(np.percentile(df["latency_ms"], 50)) if not df.empty else 0.0
    p95 = float(np.percentile(df["latency_ms"], 95)) if not df.empty else 0.0
    est_cloud_total = float(df["est_cloud_cost_usd"].sum())
    actual_total = float(df["actual_cost_usd"].sum())
    savings = est_cloud_total - actual_total
    err_rate = float((df["status_code"] != 200).mean() * 100.0) if not df.empty else 0.0

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("P50 Latency", f"{p50:.1f} ms")
    k2.metric("P95 Latency", f"{p95:.1f} ms")
    k3.metric("Total Cloud Savings", f"${savings:.4f}", f"Cloud Est: ${est_cloud_total:.4f}")
    k4.metric("Non-200 Error Rate (429/503)", f"{err_rate:.1f}%", f"{len(df)} total requests")

    ch1, ch2 = st.columns(2)
    with ch1:
        lat_summary = (
            df.groupby("route", as_index=False)["latency_ms"]
            .agg(
                P50=lambda s: float(np.percentile(s, 50)),
                P95=lambda s: float(np.percentile(s, 95)),
            )
            .melt(id_vars="route", var_name="Percentile", value_name="Latency (ms)")
        )
        fig_lat = px.bar(
            lat_summary,
            x="route",
            y="Latency (ms)",
            color="Percentile",
            barmode="group",
            title="Latency Percentiles (P50 vs P95) by Route",
        )
        st.plotly_chart(fig_lat, use_container_width=True)

    with ch2:
        cost_df = pd.DataFrame(
            {
                "Scenario": ["100% Cloud Baseline", "Actual Hybrid Router", "Net Cost Saved"],
                "USD": [est_cloud_total, actual_total, savings],
            }
        )
        fig_cost = px.bar(
            cost_df,
            x="Scenario",
            y="USD",
            color="Scenario",
            title="Estimated Cloud Cost vs. Hybrid Local Savings ($)",
            text_auto=".4f",
        )
        fig_cost.update_layout(showlegend=False)
        st.plotly_chart(fig_cost, use_container_width=True)

    st.dataframe(df.head(25), use_container_width=True, hide_index=True)

with tab_deploy:
    st.subheader("Production FastAPI (`api_server.py`) & Docker Packaging")
    d1, d2 = st.columns(2)
    with d1:
        st.markdown("**`Dockerfile`**")
        st.code((BASE_DIR / "Dockerfile").read_text(encoding="utf-8"), language="dockerfile")
        st.markdown("**`api_server.py` (`/health` & `/v1/infer`)**")
        st.code((BASE_DIR / "api_server.py").read_text(encoding="utf-8"), language="python")
    with d2:
        st.markdown("**`docker-compose.yml`**")
        st.code((BASE_DIR / "docker-compose.yml").read_text(encoding="utf-8"), language="yaml")
        st.info("Run `docker compose up --build` to launch FastAPI (`:8000`) + Telemetry UI (`:8529`).")
