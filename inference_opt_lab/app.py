from __future__ import annotations

import html
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from inference_engine import (
    calculate_kv_cache_vram,
    run_quantization_benchmark,
    run_speculative_decoding,
)

st.set_page_config(
    page_title="LLM Inference Optimization & Quantization Lab",
    page_icon="⚡",
    layout="wide",
)

st.title("⚡ LLM Inference Optimization, Quantization & Speculative Decoding Lab")
st.caption("PyTorch Dynamic INT8 Quantization • Draft-Target Speculative Decoding • GPU KV-Cache Scaling")

tab1, tab2, tab3 = st.tabs(
    [
        "1️⃣ Live Quantization Benchmark (FP32 vs INT8)",
        "2️⃣ Speculative Decoding Engine",
        "3️⃣ GPU KV-Cache & Memory Calculator",
    ]
)

# ---------------------------------------------------------------------------
# Tab 1: Live Model Quantization Benchmark (FP32 vs INT8)
# ---------------------------------------------------------------------------
with tab1:
    st.subheader("PyTorch Dynamic Quantization (`torch.ao.quantization.quantize_dynamic`)")
    c_ctrl1, c_ctrl2, c_ctrl3 = st.columns([1.2, 1.8, 1])
    with c_ctrl1:
        model_choice = st.selectbox("Causal Transformer", ["distilgpt2", "sshleifer/tiny-gpt2"], index=0)
    with c_ctrl2:
        seq_lengths = st.multiselect(
            "Sequence Lengths (Tokens)",
            options=[32, 64, 128, 256],
            default=[32, 64, 128, 256],
        )
    with c_ctrl3:
        st.write("")
        run_q = st.button("🚀 Run Quantization Benchmark", type="primary", use_container_width=True)

    if run_q or "quant_res" not in st.session_state:
        if not seq_lengths:
            st.warning("Select at least one sequence length.")
        else:
            with st.spinner(f"Benchmarking FP32 vs INT8 on {model_choice}..."):
                st.session_state.quant_res = run_quantization_benchmark(
                    model_name=model_choice,
                    seq_lengths=sorted(seq_lengths),
                )

    if "quant_res" in st.session_state:
        qr = st.session_state.quant_res
        st.info(f"Loaded Model: **{qr['model_loaded']}**")

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("FP32 Footprint", f"{qr['fp32_mb']:.2f} MB")
        m2.metric("INT8 Footprint", f"{qr['int8_mb']:.2f} MB", f"-{qr['size_reduction_pct']:.1f}%")
        m3.metric("Avg Logit Cosine Sim", f"{qr['avg_cosine_sim_pct']:.2f}%")
        bench_df = pd.DataFrame(qr["benchmarks"])
        avg_fp32_lat = bench_df["fp32_ms_per_tok"].mean()
        avg_int8_lat = bench_df["int8_ms_per_tok"].mean()
        m4.metric("Avg Latency (INT8 vs FP32)", f"{avg_int8_lat:.3f} ms/tok", f"FP32: {avg_fp32_lat:.3f}")

        ch1, ch2, ch3 = st.columns(3)
        with ch1:
            mem_df = pd.DataFrame(
                {"Precision": ["FP32", "INT8 (Dynamic)"], "Memory (MB)": [qr["fp32_mb"], qr["int8_mb"]]}
            )
            fig_mem = px.bar(
                mem_df,
                x="Precision",
                y="Memory (MB)",
                color="Precision",
                title="Model Memory Footprint (MB)",
                text_auto=".2f",
            )
            fig_mem.update_layout(showlegend=False, height=340)
            st.plotly_chart(fig_mem, use_container_width=True)

        with ch2:
            lat_melt = bench_df.melt(
                id_vars=["seq_len"],
                value_vars=["fp32_ms_per_tok", "int8_ms_per_tok"],
                var_name="Precision",
                value_name="Latency (ms/token)",
            )
            lat_melt["Precision"] = lat_melt["Precision"].replace(
                {"fp32_ms_per_tok": "FP32", "int8_ms_per_tok": "INT8"}
            )
            fig_lat = px.bar(
                lat_melt,
                x="seq_len",
                y="Latency (ms/token)",
                color="Precision",
                barmode="group",
                title="Inference Latency (ms/token)",
            )
            fig_lat.update_layout(height=340, xaxis_type="category")
            st.plotly_chart(fig_lat, use_container_width=True)

        with ch3:
            fig_sim = px.bar(
                bench_df,
                x="seq_len",
                y="cosine_sim_pct",
                title="Logit Cosine Similarity (%)",
                text_auto=".2f",
                range_y=[90, 100.5],
            )
            fig_sim.update_layout(height=340, xaxis_type="category", yaxis_title="Cosine Similarity (%)")
            st.plotly_chart(fig_sim, use_container_width=True)

# ---------------------------------------------------------------------------
# Tab 2: Speculative Decoding Engine
# ---------------------------------------------------------------------------
with tab2:
    st.subheader("Speculative Decoding: Tiny Draft (`sshleifer/tiny-gpt2`) + Target Verifier (`distilgpt2`)")
    sc1, sc2, sc3 = st.columns([2.2, 1, 1])
    with sc1:
        prompt_text = st.text_input(
            "Input Prompt",
            value="Large language model inference optimization reduces latency by",
        )
    with sc2:
        lookahead_k = st.slider("Lookahead K (Draft Tokens)", min_value=2, max_value=8, value=4)
    with sc3:
        max_tokens = st.slider("Tokens to Generate", min_value=12, max_value=40, value=24, step=4)

    run_spec = st.button("⚡ Run Speculative Decoding", type="primary")
    if run_spec or "spec_res" not in st.session_state:
        with st.spinner("Running Draft-Target Speculative Decoding & Baseline comparison..."):
            st.session_state.spec_res = run_speculative_decoding(
                prompt=prompt_text,
                max_new_tokens=max_tokens,
                lookahead_k=lookahead_k,
            )

    sr = st.session_state.spec_res
    s1, s2, s3, s4 = st.columns(4)
    s1.metric("Draft Acceptance Rate", f"{sr['acceptance_rate_pct']:.1f}%", f"{sr['total_accepted']}/{sr['total_drafted']} drafted")
    s2.metric("Effective Speedup Ratio", f"{sr['speedup_ratio']:.2f}x", f"vs Target-only baseline")
    s3.metric("Speculative Time", f"{sr['spec_time_s']:.3f}s")
    s4.metric("Target-Only Baseline", f"{sr['baseline_time_s']:.3f}s")

    st.markdown("**Token-Level Verification Trace (Green = Accepted Draft, Red = Rejected & Corrected by Target, Blue = Bonus):**")
    chips_html = []
    for item in sr["trace"]:
        tok_disp = html.escape(item["token_text"].replace("\n", "\\n")) or "&nbsp;"
        if item["status"] == "ACCEPTED":
            chips_html.append(
                f"<span style='background:#DCFCE7;color:#166534;border:1px solid #86EFAC;padding:3px 7px;margin:3px;border-radius:6px;display:inline-block;font-family:monospace;'>✓ {tok_disp}</span>"
            )
        elif item["status"] == "BONUS":
            chips_html.append(
                f"<span style='background:#DBEAFE;color:#1E40AF;border:1px solid #93C5FD;padding:3px 7px;margin:3px;border-radius:6px;display:inline-block;font-family:monospace;'>+ {tok_disp}</span>"
            )
        else:
            corr_disp = html.escape((item["corrected_to"] or "").replace("\n", "\\n"))
            chips_html.append(
                f"<span style='background:#FEE2E2;color:#991B1B;border:1px solid #FCA5A5;padding:3px 7px;margin:3px;border-radius:6px;display:inline-block;font-family:monospace;'>✗ {tok_disp} → <b>{corr_disp}</b></span>"
            )
    st.markdown("".join(chips_html), unsafe_allow_html=True)
    st.text_area("Final Verified Output Text", value=sr["generated_text"], height=90)

# ---------------------------------------------------------------------------
# Tab 3: GPU KV-Cache & Memory Scaling Calculator
# ---------------------------------------------------------------------------
with tab3:
    st.subheader("GPU KV-Cache & VRAM Scaling Calculator (7B – 70B Models)")
    vc1, vc2, vc3, vc4 = st.columns(4)
    with vc1:
        params_b = st.slider("Model Parameters (Billions)", min_value=7, max_value=70, value=13, step=1)
    with vc2:
        precision = st.selectbox("Weight Precision", options=["FP16", "INT8", "4-bit AWQ"], index=0)
    with vc3:
        ctx_k = st.slider("Context Length (k tokens)", min_value=4, max_value=128, value=32, step=4)
    with vc4:
        batch_sz = st.slider("Batch Size", min_value=1, max_value=64, value=8, step=1)

    vram = calculate_kv_cache_vram(
        params_billions=float(params_b),
        precision=precision,
        context_len=ctx_k * 1024,
        batch_size=batch_sz,
    )

    k_v1, k_v2, k_v3, k_v4 = st.columns(4)
    k_v1.metric("Model Weights VRAM", f"{vram['weights_gb']:.2f} GB")
    k_v2.metric("KV-Cache VRAM", f"{vram['kv_cache_gb']:.2f} GB", f"{vram['n_layers']} layers")
    k_v3.metric("Activation Overhead", f"{vram['overhead_gb']:.2f} GB")
    k_v4.metric("Total GPU Memory Required", f"{vram['total_gb']:.2f} GB")

    # Stacked bar across multiple batch sizes to visualize KV-Cache explosion
    batch_points = sorted(set([1, 4, 8, 16, 32, 64, batch_sz]))
    stack_rows = []
    for b in batch_points:
        res_b = calculate_kv_cache_vram(float(params_b), precision, ctx_k * 1024, b)
        stack_rows.append({"Batch Size": f"B={b}", "Component": "Weights VRAM", "GB": res_b["weights_gb"]})
        stack_rows.append({"Batch Size": f"B={b}", "Component": "KV-Cache VRAM", "GB": res_b["kv_cache_gb"]})
        stack_rows.append({"Batch Size": f"B={b}", "Component": "Runtime Overhead", "GB": res_b["overhead_gb"]})

    fig_vram = go.Figure()
    stack_df = pd.DataFrame(stack_rows)
    colors = {"Weights VRAM": "#1D4ED8", "KV-Cache VRAM": "#DC2626", "Runtime Overhead": "#64748B"}
    for comp in ["Weights VRAM", "KV-Cache VRAM", "Runtime Overhead"]:
        sub = stack_df[stack_df["Component"] == comp]
        fig_vram.add_trace(
            go.Bar(name=comp, x=sub["Batch Size"], y=sub["GB"], marker_color=colors[comp])
        )
    fig_vram.add_hline(y=80, line_dash="dash", line_color="#059669", annotation_text="1x H100/A100 (80 GB)")
    fig_vram.update_layout(
        barmode="stack",
        title=f"VRAM Scaling for {params_b}B ({precision}, {ctx_k}k Context) Across Batch Sizes",
        yaxis_title="GPU Memory (GB)",
        height=420,
    )
    st.plotly_chart(fig_vram, use_container_width=True)
