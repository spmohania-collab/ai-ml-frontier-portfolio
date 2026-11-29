from __future__ import annotations

import asyncio
import concurrent.futures
import math
import random
import threading
import time

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st

st.set_page_config(
    page_title="High-Throughput LLM Serving & Load-Testing Lab",
    page_icon="⚡",
    layout="wide",
)

FASTAPI_PORT = 8536
FASTAPI_URL = f"http://127.0.0.1:{FASTAPI_PORT}"

# ---------------------------------------------------------------------------
# Embedded FastAPI Mock Inference Server (/v1/infer on port 8536)
# ---------------------------------------------------------------------------
def ensure_infer_server() -> None:
    try:
        if requests.get(f"{FASTAPI_URL}/health", timeout=0.4).status_code == 200:
            return
    except Exception:
        pass

    import importlib
    from pydantic import BaseModel
    import uvicorn

    FastAPI = getattr(importlib.import_module("fastapi"), "FastAPI")
    api = FastAPI(title="Mock vLLM /v1/infer Endpoint", version="1.0.0")

    class InferRequest(BaseModel):
        prompt: str = "Explain PagedAttention in one sentence."
        max_tokens: int = 48

    @api.get("/health")
    def health() -> dict:
        return {"status": "ok"}

    @api.post("/v1/infer")
    async def infer(req: InferRequest) -> dict:
        t0 = time.perf_counter()
        await asyncio.sleep(random.uniform(0.015, 0.055))
        return {
            "model": "vllm-paged-attention-sim",
            "output": f"Generated {req.max_tokens} tokens for: {req.prompt[:40]}",
            "server_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    def _serve() -> None:
        uvicorn.run(api, host="127.0.0.1", port=FASTAPI_PORT, log_level="warning")

    threading.Thread(target=_serve, daemon=True).start()
    for _ in range(25):
        try:
            if requests.get(f"{FASTAPI_URL}/health", timeout=0.4).status_code == 200:
                break
        except Exception:
            time.sleep(0.15)


# ---------------------------------------------------------------------------
# Tab 1 Simulator: PagedAttention vs. Naive Contiguous KV-Cache
# ---------------------------------------------------------------------------
def simulate_kv_cache(n_streams: int, max_ctx: int, block_size: int = 16, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(1, n_streams + 1):
        prompt_toks = int(rng.integers(32, max_ctx // 2))
        gen_toks = int(rng.integers(24, max_ctx // 3))
        actual_toks = min(max_ctx, prompt_toks + gen_toks)

        naive_alloc = max_ctx
        naive_waste = naive_alloc - actual_toks

        paged_blocks = math.ceil(actual_toks / block_size)
        paged_alloc = paged_blocks * block_size
        paged_waste = paged_alloc - actual_toks

        rows.append(
            {
                "Stream": f"Req-{i:02d}",
                "Actual KV Tokens": actual_toks,
                "Naive Allocated": naive_alloc,
                "Naive Waste": naive_waste,
                "Paged Allocated": paged_alloc,
                "Paged Waste": paged_waste,
                "Paged Blocks": paged_blocks,
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Tab 2 Simulator: Continuous Batching vs. Static Batching
# ---------------------------------------------------------------------------
def simulate_batching(max_rps: int, batch_size: int, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rps_levels = np.linspace(5, max_rps, 8, dtype=int)
    rows = []

    for rps in rps_levels:
        seq_lens = rng.integers(30, 260, size=batch_size * 4)
        static_util = float(np.mean(seq_lens) / np.max(seq_lens.reshape(-1, batch_size), axis=1).mean())
        cont_util = 0.93

        load_ratio = rps / max(batch_size * 0.85, 1.0)
        static_tps = round(min(rps, batch_size * 0.65) * 95.0 * static_util, 1)
        cont_tps = round(min(rps, batch_size * 1.45) * 95.0 * cont_util, 1)

        static_ttft = round(45.0 + 38.0 * (load_ratio ** 1.65), 1)
        cont_ttft = round(18.0 + 11.0 * (load_ratio ** 1.15), 1)

        static_p95 = round(320.0 + 290.0 * (load_ratio ** 1.8), 1)
        cont_p95 = round(110.0 + 65.0 * (load_ratio ** 1.2), 1)

        rows.append({"RPS": int(rps), "Mode": "Static Batching", "Tokens/Sec": static_tps, "TTFT (ms)": static_ttft, "P95 Latency (ms)": static_p95})
        rows.append({"RPS": int(rps), "Mode": "Continuous Batching (vLLM)", "Tokens/Sec": cont_tps, "TTFT (ms)": cont_ttft, "P95 Latency (ms)": cont_p95})

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Tab 3: Multi-Threaded Concurrent Load-Tester (/v1/infer)
# ---------------------------------------------------------------------------
def run_concurrent_load_test(virtual_users: int, reqs_per_user: int) -> dict:
    ensure_infer_server()
    total_reqs = virtual_users * reqs_per_user
    latencies_ms: list[float] = []
    successes = 0

    def _worker(_idx: int) -> tuple[float, bool]:
        t0 = time.perf_counter()
        try:
            resp = requests.post(
                f"{FASTAPI_URL}/v1/infer",
                json={"prompt": "Explain PagedAttention in one sentence.", "max_tokens": 48},
                timeout=5,
            )
            dt = (time.perf_counter() - t0) * 1000.0
            return dt, resp.status_code == 200
        except Exception:
            return (time.perf_counter() - t0) * 1000.0, False

    suite_start = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=virtual_users) as pool:
        for dt, ok in pool.map(_worker, range(total_reqs)):
            latencies_ms.append(dt)
            if ok:
                successes += 1
    total_s = max(time.perf_counter() - suite_start, 1e-4)

    return {
        "total_requests": total_reqs,
        "rps": round(total_reqs / total_s, 2),
        "p50_ms": round(float(np.percentile(latencies_ms, 50)), 2),
        "p95_ms": round(float(np.percentile(latencies_ms, 95)), 2),
        "p99_ms": round(float(np.percentile(latencies_ms, 99)), 2),
        "success_rate_pct": round(successes * 100.0 / max(total_reqs, 1), 2),
        "latencies": latencies_ms,
    }


# ---------------------------------------------------------------------------
# Streamlit UI
# ---------------------------------------------------------------------------
st.title("⚡ High-Throughput LLM Serving & Load-Testing Lab")
st.caption("PagedAttention KV-Cache · Continuous vs. Static Batching · Live FastAPI `/v1/infer` Stress Runner")

tab1, tab2, tab3 = st.tabs(
    [
        "🧱 1. PagedAttention KV-Cache",
        "🚀 2. Continuous vs. Static Batching",
        "🔥 3. Live Concurrent Load-Tester",
    ]
)

with tab1:
    c1, c2, c3 = st.columns(3)
    n_streams = c1.slider("Concurrent User Streams", min_value=1, max_value=64, value=16)
    max_ctx = c2.selectbox("Max Context Length (tokens)", options=[512, 1024, 2048], index=1)
    block_size = c3.selectbox("PagedAttention Block Size", options=[16, 32], index=0)

    kv_df = simulate_kv_cache(n_streams, max_ctx, block_size=block_size)
    naive_tot = int(kv_df["Naive Allocated"].sum())
    paged_tot = int(kv_df["Paged Allocated"].sum())
    capacity_boost = naive_tot / max(paged_tot, 1)
    naive_waste_pct = kv_df["Naive Waste"].sum() * 100.0 / max(naive_tot, 1)
    paged_waste_pct = kv_df["Paged Waste"].sum() * 100.0 / max(paged_tot, 1)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Naive KV-Cache Waste", f"{naive_waste_pct:.1f}%")
    m2.metric("PagedAttention Waste", f"{paged_waste_pct:.2f}%")
    m3.metric("Concurrent Batch Boost", f"{capacity_boost:.2f}x")
    m4.metric("Physical Blocks Used", f"{int(kv_df['Paged Blocks'].sum()):,}")

    col_left, col_right = st.columns(2)
    with col_left:
        fig_naive = go.Figure()
        fig_naive.add_trace(go.Bar(x=kv_df["Stream"], y=kv_df["Actual KV Tokens"], name="Used KV Tokens", marker_color="#10b981"))
        fig_naive.add_trace(go.Bar(x=kv_df["Stream"], y=kv_df["Naive Waste"], name="Wasted Fragmentation", marker_color="#ef4444"))
        fig_naive.update_layout(
            barmode="stack",
            title="Naive Contiguous KV-Cache (Internal Fragmentation)",
            template="plotly_dark",
            height=400,
            yaxis_title="Tokens",
        )
        st.plotly_chart(fig_naive, use_container_width=True, key="naive_kv_chart")

    with col_right:
        fig_paged = go.Figure()
        fig_paged.add_trace(go.Bar(x=kv_df["Stream"], y=kv_df["Actual KV Tokens"], name="Used KV Tokens", marker_color="#10b981"))
        fig_paged.add_trace(go.Bar(x=kv_df["Stream"], y=kv_df["Paged Waste"], name="Tail Block Waste", marker_color="#f59e0b"))
        fig_paged.update_layout(
            barmode="stack",
            title="PagedAttention Virtual Blocks (Near-Zero Waste)",
            template="plotly_dark",
            height=400,
            yaxis_title="Tokens",
            yaxis=dict(range=[0, max_ctx * 1.05]),
        )
        st.plotly_chart(fig_paged, use_container_width=True, key="paged_kv_chart")

with tab2:
    b1, b2 = st.columns(2)
    max_rps = b1.slider("Peak Arrival Traffic (RPS)", min_value=20, max_value=100, value=60, step=10)
    batch_sz = b2.slider("Max Batch Size", min_value=8, max_value=64, value=32, step=8)

    batch_df = simulate_batching(max_rps, batch_sz)
    p1, p2, p3 = st.columns(3)
    with p1:
        fig_tps = px.line(batch_df, x="RPS", y="Tokens/Sec", color="Mode", markers=True, title="Throughput (Tokens/Sec)")
        fig_tps.update_layout(template="plotly_dark", height=370)
        st.plotly_chart(fig_tps, use_container_width=True, key="tps_chart")
    with p2:
        fig_ttft = px.line(batch_df, x="RPS", y="TTFT (ms)", color="Mode", markers=True, title="Time-to-First-Token (TTFT)")
        fig_ttft.update_layout(template="plotly_dark", height=370)
        st.plotly_chart(fig_ttft, use_container_width=True, key="ttft_chart")
    with p3:
        fig_p95 = px.line(batch_df, x="RPS", y="P95 Latency (ms)", color="Mode", markers=True, title="P95 Tail Latency (ms)")
        fig_p95.update_layout(template="plotly_dark", height=370)
        st.plotly_chart(fig_p95, use_container_width=True, key="p95_chart")

with tab3:
    st.subheader("Live FastAPI `/v1/infer` Concurrent Stress Test (Port 8536)")
    s1, s2, s3 = st.columns([1, 1, 1])
    v_users = s1.slider("Virtual Concurrent Users", min_value=5, max_value=40, value=20, step=5)
    reqs_per_u = s2.slider("Requests per User", min_value=2, max_value=10, value=4, step=1)
    run_load = s3.button("🚀 Run Concurrent Load Test", type="primary", use_container_width=True)

    if run_load:
        with st.spinner(f"Running {v_users * reqs_per_u} concurrent requests across {v_users} threads..."):
            lt_res = run_concurrent_load_test(v_users, reqs_per_u)
        st.session_state.lt_res = lt_res

    if "lt_res" in st.session_state:
        res = st.session_state.lt_res
        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric("Throughput (RPS)", f"{res['rps']}")
        k2.metric("P50 Latency", f"{res['p50_ms']} ms")
        k3.metric("P95 Latency", f"{res['p95_ms']} ms")
        k4.metric("P99 Latency", f"{res['p99_ms']} ms")
        k5.metric("Success Rate %", f"{res['success_rate_pct']}%")

        c_l1, c_l2 = st.columns(2)
        with c_l1:
            fig_hist = px.histogram(
                x=res["latencies"],
                nbins=20,
                title="End-to-End Request Latency Distribution (ms)",
                labels={"x": "Latency (ms)"},
            )
            fig_hist.update_layout(template="plotly_dark", height=360)
            st.plotly_chart(fig_hist, use_container_width=True, key="lt_hist")
        with c_l2:
            pct_df = pd.DataFrame(
                {
                    "Percentile": ["P50", "P95", "P99"],
                    "Latency (ms)": [res["p50_ms"], res["p95_ms"], res["p99_ms"]],
                }
            )
            fig_pct = px.bar(pct_df, x="Percentile", y="Latency (ms)", color="Percentile", title="Tail Latency Percentiles")
            fig_pct.update_layout(template="plotly_dark", height=360, showlegend=False)
            st.plotly_chart(fig_pct, use_container_width=True, key="lt_pct")
    else:
        st.info("Click **Run Concurrent Load Test** to stress-test the local FastAPI `/v1/infer` endpoint.")
