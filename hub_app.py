from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(
    page_title="AI/ML Frontier Portfolio — Master Hub",
    page_icon="🛰️",
    layout="wide",
)

REPO_ROOT = Path(__file__).resolve().parent
GITHUB_BASE = "https://github.com/spmohania-collab/ai-ml-frontier-portfolio/tree/main"

# ─── Projects Catalog ──────────────────────────────────────────────
PROJECTS = [
    {"port": "8501", "folder": "biz_sql_analytics_studio", "pillar": "Core AI/ML", "title": "Business Data Analyst & SQL Studio", "stack": "sqlite3, pandas, plotly"},
    {"port": "8502", "folder": "ab_testing_studio", "pillar": "Core AI/ML", "title": "A/B Testing & Experimentation Studio", "stack": "scipy, pandas, plotly"},
    {"port": "8503", "folder": "product_funnel_rfm_studio", "pillar": "Core AI/ML", "title": "Product Funnel & Customer RFM Studio", "stack": "sqlite3, pandas, plotly"},
    {"port": "8504", "folder": "enterprise_analytics_capstone", "pillar": "Enterprise Scale", "title": "Enterprise Warehouse, Churn & Forecast", "stack": "sqlite3, sklearn, statsmodels"},
    {"port": "8505", "folder": "ai_lead_extractor", "pillar": "Core AI/ML", "title": "AI Lead Extractor & CRM Enricher", "stack": "google-genai, pydantic"},
    {"port": "8506", "folder": "documind_rag_sprint", "pillar": "Core AI/ML", "title": "DocuMind Vector RAG Sprint", "stack": "google-genai, numpy"},
    {"port": "8507", "folder": "ai_agent_sprint", "pillar": "Core AI/ML", "title": "Autonomous Tool-Calling Agent", "stack": "google-genai, pydantic"},
    {"port": "8508", "folder": "boss_level_etl_pipeline", "pillar": "Enterprise Scale", "title": "Idempotent ETL & Q4 Root-Cause Diagnostic", "stack": "sqlite3, pandas, plotly"},
    {"port": "8509", "folder": "ai_executive_boardroom", "pillar": "Enterprise Scale", "title": "AI Executive Boardroom Debate", "stack": "google-genai, plotly"},
    {"port": "8510", "folder": "ai_ops_command_center", "pillar": "Enterprise Scale", "title": "AIOps Incident Triage & SLA Monitor", "stack": "sqlite3, pandas, plotly"},
    {"port": "8511", "folder": "async_semantic_cache_lab", "pillar": "Frontier Macro-Pillars", "title": "Async AI Workers & Semantic Cache", "stack": "fastapi, asyncio, sklearn"},
    {"port": "8512", "folder": "evaluated_rag_lab", "pillar": "Core AI/ML", "title": "Evaluated Hybrid RAG Explorer", "stack": "fastapi, sklearn, numpy"},
    {"port": "8513", "folder": "master_ai_router", "pillar": "Core AI/ML", "title": "Cost/Latency Multi-Model Router", "stack": "google-genai, pydantic"},
    {"port": "8514", "folder": "mlops_cicd_lab", "pillar": "Enterprise Scale", "title": "MLOps Observability & CI/CD Gate", "stack": "fastapi, pytest, sklearn"},
    {"port": "8515", "folder": "pytorch_neural_lab", "pillar": "Deep Learning & RL", "title": "PyTorch Neural Network Visualizer", "stack": "torch, sklearn, plotly"},
    {"port": "8516", "folder": "rl_trading_gym", "pillar": "Deep Learning & RL", "title": "Gymnasium RL Trading Gym (Actor-Critic)", "stack": "gymnasium, torch, yfinance"},
    {"port": "8517", "folder": "lora_finetune_lab", "pillar": "Deep Learning & RL", "title": "Transformer & LoRA Fine-Tuning Lab", "stack": "torch, transformers, peft"},
    {"port": "8518", "folder": "mini_gpt_lab", "pillar": "Deep Learning & RL", "title": "Mini-GPT From Scratch (Self-Attention)", "stack": "torch, numpy, plotly"},
    {"port": "8519", "folder": "vision_ai_lab", "pillar": "Deep Learning & RL", "title": "Computer Vision & Neural Saliency Lab", "stack": "torch, torchvision, pillow"},
    {"port": "8520", "folder": "enterprise_fpa_governance_studio", "pillar": "Enterprise Scale", "title": "Enterprise FP&A & RLS Governance Studio", "stack": "sqlite3, pandas, plotly"},
    {"port": "8521", "folder": "freelance_client_audit_studio", "pillar": "Enterprise Scale", "title": "Automated Client Data Health Audit", "stack": "sqlite3, pandas, plotly"},
    {"port": "8522", "folder": "multimodal_vlm_lab", "pillar": "Deep Learning & RL", "title": "Multimodal Vision-Language Lab", "stack": "google-genai, pillow"},
    {"port": "8523", "folder": "ai_eval_guardrails", "pillar": "Enterprise Scale", "title": "PII Redaction & Prompt-Injection Guardrails", "stack": "pydantic, regex, plotly"},
    {"port": "8524", "folder": "dpo_alignment_lab", "pillar": "Deep Learning & RL", "title": "DPO & GRPO Alignment Lab", "stack": "torch, transformers, plotly"},
    {"port": "8525", "folder": "frontier_ai_capstone", "pillar": "Frontier Macro-Pillars", "title": "Autonomous Research Swarm + GraphRAG", "stack": "google-genai, networkx, sqlite3"},
    {"port": "8526", "folder": "inference_opt_lab", "pillar": "Frontier Macro-Pillars", "title": "INT8 Quantization & Speculative Decoding", "stack": "torch, plotly"},
    {"port": "8527", "folder": "computer_use_som_lab", "pillar": "Frontier Macro-Pillars", "title": "Set-of-Mark (SoM) Visual Grounding", "stack": "opencv, google-genai"},
    {"port": "8528", "folder": "mcp_background_agent", "pillar": "Enterprise Scale", "title": "Official MCP SDK + 24/7 Trigger Daemon", "stack": "mcp, google-genai, sqlite3"},
    {"port": "8529", "folder": "mlops_production_hub", "pillar": "Enterprise Scale", "title": "Hybrid Ollama + Gemini Production Hub", "stack": "fastapi, uvicorn, docker"},
    {"port": "8530", "folder": "supply_chain_inventory_studio", "pillar": "Enterprise Scale", "title": "ABC-XYZ Supply Chain & Safety Stock", "stack": "sqlite3, scipy, plotly"},
    {"port": "8531", "folder": "enterprise_agent_ops", "pillar": "Frontier Macro-Pillars", "title": "Enterprise Agent Ops (LangGraph + Qdrant)", "stack": "langgraph, qdrant, sqlite3"},
    {"port": "8532", "folder": "world_model_lab", "pillar": "Frontier Macro-Pillars", "title": "Embodied Neural World Model + MPC", "stack": "torch, gymnasium, plotly"},
    {"port": "8533", "folder": "vla_robotics_lab", "pillar": "Frontier Macro-Pillars", "title": "VLA Robotics Pick-and-Place (DAgger)", "stack": "torch, pillow, plotly"},
    {"port": "8534", "folder": "recursive_self_improve_lab", "pillar": "Frontier Macro-Pillars", "title": "Recursive Self-Improving Agent Lab", "stack": "ast, numpy, plotly"},
    {"port": "8535", "folder": "high_throughput_serving_lab", "pillar": "Frontier Macro-Pillars", "title": "High-Throughput PagedAttention & vLLM Lab", "stack": "fastapi, uvicorn, plotly"},
    {"port": "8537", "folder": "enterprise_webhook_deploy_lab", "pillar": "Enterprise Scale", "title": "Enterprise Webhook DAG & VPS Deploy Studio", "stack": "fastapi, sqlite3, nginx, docker"},
]

PILLARS = ["All", "Core AI/ML", "Deep Learning & RL", "Frontier Macro-Pillars", "Enterprise Scale"]

# ─── Sidebars ─────────────────────────────────────────────────────
with st.sidebar:
    st.title("🛰️ Master Portfolio Hub")
    st.caption("Cloud-Deployable Multi‑Module Launcher")

    # ── Navigation: Overview or Demo ──────────────────────────────
    demo_mode = st.checkbox("Run Live Interactive Demos", value=True)
    if demo_mode:
        page = st.radio(
            "Navigate Studio",
            options=[
                "Overview & 30+ Project Explorer",
                "🧬 Enterprise LangGraph + Filtered Vector Search Simulator",
                "🌍 Neural World Model & MPC Physics Rollout Simulator",
                "🦾 VLA 2D Robot Arm Command Simulator",
                "🔁 Recursive Strategy Evolution Simulator",
                "⚡ PagedAttention vs. Naive KV-Cache Visualizer",
                "🔧 Webhook JSON Pipeline & Nginx/Docker Config Generator",
            ],
            index=0,
        )
    else:
        page = "Overview & 30+ Project Explorer"

    st.divider()
    st.markdown(
        f"[📁 GitHub Repository]({GITHUB_BASE.replace('/tree/main', '')})"
    )

# ─── Common helper: filter projects ────────────────────────────────
def filter_projects(pillar_choice: str, search_q: str) -> pd.DataFrame:
    df = pd.DataFrame(PROJECTS)
    if pillar_choice != "All":
        df = df[df["pillar"] == pillar_choice]
    if search_q.strip():
        mask = (
            df["title"].str.contains(search_q, case=False, na=False)
            | df["folder"].str.contains(search_q, case=False, na=False)
            | df["stack"].str.contains(search_q, case=False, na=False)
        )
        df = df[mask]
    return df

# ─── Page 1: Overview & Architecture Explorer ──────────────────────
if page == "Overview & 30+ Project Explorer":
    st.title("🛰️ AI/ML Frontier Portfolio — Master Hub")
    st.caption("36 End-to-End Systems across Core AI/ML, Deep Learning & RL, Frontier Macro-Pillars, and Enterprise Scale")

    df_proj = pd.DataFrame(PROJECTS)

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total Projects", str(len(PROJECTS)))
    k2.metric("Cloud-Safe Live Demos", "8")
    k3.metric(
        "Frontier Macro-Pillars",
        str(sum(1 for p in PROJECTS if p["pillar"] == "Frontier Macro-Pillars")),
    )
    k4.metric(
        "Enterprise Scale Labs",
        str(sum(1 for p in PROJECTS if p["pillar"] == "Enterprise Scale")),
    )

    c_filter, c_search = st.columns([1, 1.5])
    pillar_choice = c_filter.selectbox(
        "Filter by Pillar",
        options=PILLARS,
    )
    search_q = c_search.text_input(
        "Search by title, folder, or stack",
        placeholder="e.g. torch, sqlite3, PagedAttention",
    )

    view_df = filter_projects(pillar_choice, search_q)
    view_df = view_df.copy()
    view_df["github_url"] = view_df["folder"].apply(
        lambda f: f"{GITHUB_BASE}/{f}"
    )

    # Distribution chart
    counts = df_proj["pillar"].value_counts().reset_index()
    counts.columns = ["Pillar", "Projects"]
    fig = px.bar(
        counts,
        x="Pillar",
        y="Projects",
        color="Pillar",
        title="Portfolio Distribution by Engineering Pillar",
    )
    fig.update_layout(template="plotly_dark", height=320, showlegend=False)
    st.plotly_chart(fig, use_container_width=True)

    st.subheader(f"Project Catalog ({len(view_df)} shown)")
    st.dataframe(
        view_df[["port", "folder", "pillar", "title", "stack", "github_url"]],
        column_config={"github_url": st.column_config.LinkColumn("GitHub Source")},
        use_container_width=True,
        hide_index=True,
    )

# ─── Live Demo: Enterprise LangGraph + Filtered Vector Search ──────
elif page == "🧬 Enterprise LangGraph + Filtered Vector Search Simulator":
    st.title("🧬 Enterprise LangGraph + Filtered Vector Search Simulator")
    st.caption(
        "Stateful checkpointed agent graph with span-level latency telemetry "
        "and Qdrant-style filtered vector retrieval simulation."
    )

    query = st.text_input("Agent Task", value="Investigate Q4 EMEA margin drop and draft mitigation plan")

    if st.button("Run Checkpointed Agent Graph", type="primary"):
        # Simulated spans
        spans = [
            {"Node": "1. Planner", "Duration (ms)": 42.1, "Status": "COMPLETED"},
            {"Node": "2. Vector Retrieve (Qdrant)", "Duration (ms)": 18.4, "Status": "COMPLETED"},
            {"Node": "3. SQL Tool Call", "Duration (ms)": 24.7, "Status": "COMPLETED"},
            {"Node": "4. Executive Synthesizer", "Duration (ms)": 65.2, "Status": "COMPLETED"},
        ]
        df_s = pd.DataFrame(spans)
        fig = px.bar(
            df_s,
            x="Duration (ms)",
            y="Node",
            orientation="h",
            color="Node",
            title="Agent Execution Span Gantt",
        )
        fig.update_layout(template="plotly_dark", height=300, showlegend=False, yaxis=dict(autorange="reversed"))
        st.plotly_chart(fig, use_container_width=True)
        st.success(
            f"Completed '{query}' across 4 checkpointed nodes "
            f"(Total: {df_s['Duration (ms)'].sum():.1f} ms)."
        )

    # ── Filtered vector search simulation ──────────────────────────
    st.markdown("#### 🔍 Filtered Vector Search Simulation")
    n_results = st.slider("Number of results", 1, 20, 5)
    dimension = st.slider("Vector dimension", 64, 768, 384)
    query_vec = np.random.default_rng(hash(query) % (2**32)).standard_normal(dimension)
    # Mock database vectors
    db_vectors = np.stack(
        [np.random.default_rng(i + 42).standard_normal(dimension) for i in range(100)]
    )
    # Simple cosine similarity
    sims = (db_vectors @ query_vec) / (np.linalg.norm(db_vectors, axis=1) * np.linalg.norm(query_vec))
    top_idx = np.argsort(-sims)[:n_results]
    top_scores = sims[top_idx]

    df_search = pd.DataFrame(
        {"Score": top_scores, "ID": [f"doc-{i}" for i in top_idx]}
    )
    fig = px.bar(
        df_search.sort_values("Score"),
        x="Score",
        y=["ID"],
        orientation="h",
        title="Top-K Similarity Scores (Filtered Vector Search)",
        color="Score",
        color_continuous_scale="viridis",
    )
    fig.update_layout(template="plotly_dark", height=300)
    st.plotly_chart(fig, use_container_width=True)

# ─── Live Demo: Neural World Model & MPC Physics Rollout ───────────
elif page == "🌍 Neural World Model & MPC Physics Rollout Simulator":
    st.title("🌍 Neural World Model & MPC Physics Rollout Simulator")
    st.caption(
        "Latent dynamics rollout vs. true trajectory with MPC planning horizon control."
    )

    horizon = st.slider("MPC Planning Horizon (steps)", 5, 50, 15)
    t = np.linspace(0, 3.0, horizon)
    # True latent dynamics: damped cosine
    theta_actual = 0.3 * np.exp(-0.5 * t) * np.cos(4.0 * t)
    # World model prediction with small drift
    theta_pred = theta_actual + np.random.default_rng(99).normal(0, 0.02, size=horizon)

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=t,
            y=theta_actual,
            mode="lines+markers",
            name="True Pole Angle (rad)",
            line=dict(color="#00d4aa", width=3),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=t,
            y=theta_pred,
            mode="lines",
            name="World Model Rollout",
            line=dict(dash="dot", color="#ff7849"),
        )
    )
    fig.update_layout(
        template="plotly_dark",
        height=400,
        title="Latent Dynamics Rollout vs. True Trajectory",
        xaxis_title="Time (s)",
        yaxis_title="Angle (rad)",
        legend=dict(yanchor="top", y=0.99, xanchor="left", x=0.01),
    )
    st.plotly_chart(fig, use_container_width=True)

    # MPC cost summary
    final_error = abs(theta_actual[-1] - theta_pred[-1])
    st.metric("MPC Final Trajectory Error", f"{final_error:.4f} rad")
    st.caption("Lower error indicates better world model fidelity for MPC planning.")

# ─── Live Demo: VLA 2D Robot Arm Command Simulator ────────────────
elif page == "🦾 VLA 2D Robot Arm Command Simulator":
    st.title("🦾 VLA 2D Robot Arm Command Simulator")
    st.caption(
        "Inverse kinematics for a 2-link planar arm; VLA predicts joint commands "
        "to reach a target endpoint."
    )

    tx = st.slider("Target X", -1.5, 1.5, 0.8, 0.1)
    ty = st.slider("Target Y", 0.1, 2.0, 0.9, 0.1)
    l1, l2 = 1.0, 1.0

    # Clamped reachable workspace
    r = min(1.95, np.hypot(tx, ty))
    cos_q2 = np.clip((r**2 - l1**2 - l2**2) / (2 * l1 * l2), -1.0, 1.0)
    q2 = np.acos(cos_q2)
    q1 = np.arctan2(ty, tx) - np.arctan2(l2 * np.sin(q2), l1 + l2 * np.cos(q2))

    x1, y1 = l1 * np.cos(q1), l1 * np.sin(q1)
    x2, y2 = x1 + l2 * np.cos(q1 + q2), y1 + l2 * np.sin(q1 + q2)

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=[0, x1, x2],
            y=[0, y1, y2],
            mode="lines+markers",
            name="2-Link Arm",
            line=dict(width=6, color="#00d4aa"),
            marker=dict(size=12, color="#6366f1"),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[tx],
            y=[ty],
            mode="markers",
            name="Target Object",
            marker=dict(size=16, color="#10b981", symbol="star"),
        )
    )
    fig.update_layout(
        template="plotly_dark",
        height=420,
        xaxis=dict(range=[-2.2, 2.2], title="X"),
        yaxis=dict(range=[-0.3, 2.5], title="Y"),
        title="Inverse Kinematics & VLA End-Effector Reach",
    )
    st.plotly_chart(fig, use_container_width=True)

    # Joint command display
    st.markdown("#### 🎯 Predicted Joint Commands")
    c1, c2 = st.columns(2)
    c1.metric("Joint q1 (shoulder)", f"{np.degrees(q1):.1f}°")
    c2.metric("Joint q2 (elbow)", f"{np.degrees(q2):.1f}°")

# ─── Live Demo: Recursive Strategy Evolution Simulator ─────────────
elif page == "🔁 Recursive Strategy Evolution Simulator":
    st.title("🔁 Recursive Strategy Evolution Simulator")
    st.caption(
        "AST-sandboxed evolutionary improvement of candidate functions across generations."
    )

    gens = list(range(0, 20))
    # Simulated accuracy curve with diminishing returns
    acc = np.clip(20 + 12 * np.log1p(gens) + np.random.default_rng(123).normal(0, 1, size=len(gens)), 0, 100)
    acc = np.round(acc * 10) / 10  # one-decimal stability

    fig = go.Figure(
        go.Scatter(
            x=gens,
            y=acc,
            mode="lines+markers",
            line=dict(color="#10b981", width=3),
            marker=dict(size=8, color="#6366f1"),
        )
    )
    fig.update_layout(
        template="plotly_dark",
        height=360,
        title="AST-Sandboxed Evolutionary Accuracy Across Generations",
        xaxis_title="Generation",
        yaxis_title="Accuracy (%)",
    )
    st.plotly_chart(fig, use_container_width=True)

    # AST safety sandbox
    st.markdown("#### 🛡️ AST Safety Sandbox")
    test_code = st.text_area(
        "Enter candidate function (no imports allowed)",
        value="def improve(x): return x * 2",
    )
    if st.button("Run AST Safety Check"):
        try:
            tree = ast.parse(test_code)
            blocked = any(
                isinstance(n, (ast.Import, ast.ImportFrom)) for n in ast.walk(tree)
            )
            if blocked:
                st.error("BLOCKED by AST Sandbox: import statements are forbidden.")
            else:
                st.success("AST_SAFE: Candidate approved for isolated execution.")
        except SyntaxError as exc:
            st.error(f"SyntaxError: {exc}")

    # Show the parsed tree safely
    if st.checkbox("Show AST structure"):
        try:
            tree = ast.parse(test_code)
            textual = ast.dump(tree, indent=2, annotate_fields=False)
            st.code(textual, language="python")
        except SyntaxError as exc:
            st.error(f"SyntaxError: {exc}")

# ─── Live Demo: PagedAttention vs. Naive KV-Cache Visualizer ────────
elif page == "⚡ PagedAttention vs. Naive KV-Cache Visualizer":
    st.title("⚡ PagedAttention vs. Naive KV-Cache Visualizer")
    st.caption(
        "Fragmentation comparison: naive contiguous allocation vs. paged block allocation."
    )

    n_streams = st.slider("Concurrent Streams", 4, 64, 16)
    max_ctx = st.selectbox("Max Context Length", [512, 1024, 2048, 4096], index=1)
    rng = np.random.default_rng(42)

    # Naive: each stream gets full context, waste = max_ctx - used
    used = rng.integers(64, int(max_ctx * 0.7), size=n_streams)
    naive_waste = max_ctx - used

    # Paged: allocate in 16‑token blocks, round up
    paged_alloc = np.ceil(used / 16) * 16
    total_naive = n_streams * max_ctx
    total_paged = int(paged_alloc.sum())
    boost = total_naive / total_paged if total_paged > 0 else float("inf")

    # Bar chart
    df_kv = pd.DataFrame(
        {
            "Stream": [f"R{i+1}" for i in range(n_streams)],
            "Used Tokens": used,
            "Naive Waste": naive_waste,
            "Paged Alloc": paged_alloc,
        }
    )
    fig = px.bar(
        df_kv,
        x="Stream",
        y=["Used Tokens", "Naive Waste"],
        barmode="group",
        title="Naive Contiguous KV-Cache Fragmentation vs. PagedAllocation",
        color_discrete_map={"Used Tokens": "#00d4aa", "Naive Waste": "#ff7849"},
    )
    # Add paged alloc line as secondary info
    fig.add_trace(
        go.Bar(
            name="Paged Alloc",
            x=df_kv["Stream"],
            y=df_kv["Paged Alloc"],
            marker_color="#10b981",
            showlegend=True,
        )
    )
    fig.update_layout(
        template="plotly_dark",
        height=400,
        barmode="group",
        yaxis_title="Token Count",
    )
    st.plotly_chart(fig, use_container_width=True)

    # Metrics
    c1, c2, c3 = st.columns(3)
    c1.metric("Concurrent Batch Capacity", f"{boost:.2f}x")
    c2.metric("Total Naive Tokens Allocated", f"{total_naive:,}")
    c3.metric("Total Paged Tokens Allocated", f"{total_paged:,}")

    st.caption(
        f"Paged attention reduces KV-cache waste by allocating in granular blocks, "
        f"enabling higher concurrent batch throughput on limited GPU memory."
    )

# ─── Live Demo: Webhook JSON Pipeline & Nginx/Docker Config Generator ─
elif page == "🔧 Webhook JSON Pipeline & Nginx/Docker Config Generator":
    st.title("🔧 Webhook JSON Pipeline & Nginx/Docker Config Generator")
    st.caption(
        "Generate a webhook payload and preview Nginx reverse‑proxy + Docker compose configs."
    )

    # ── Webhook payload generator ──────────────────────────────────
    st.markdown("#### 📨 Webhook JSON Payload Generator")
    webhook_event = st.selectbox(
        "Event Type",
        ["deployment", "model_training_complete", "data_validated", "custom"],
    )
    domain = st.text_input("Production Domain", value="ai.enterprise-lab.io")
    port = st.number_input("App Port", value=8537, min_value=1, max_value=65535)
    secret = st.text_input("Webhook Secret (optional)", value="")

    payload = {
        "event": webhook_event,
        "domain": domain,
        "port": int(port),
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    if secret:
        payload["secret"] = secret

    st.code(json.dumps(payload, indent=2), language="json")

    # ── Nginx reverse‑proxy config ─────────────────────────────────
    st.markdown("#### 🌐 Nginx Reverse‑Proxy Config")
    nginx_config = f"""server {{
    listen 443 ssl http2;
    server_name {domain};

    ssl_certificate /etc/nginx/ssl/cert.pem;
    ssl_certificate_key /etc/nginx/ssl/key.pem;

    location /webhook/ {{
        proxy_pass http://127.0.0.1:{int(port)}/;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto $scheme;
        proxy_set_header Upgrade $http_upgrade;
        proxy_set_header Connection "upgrade";
    }}

    location / {{
        proxy_pass http://127.0.0.1:{int(port)}/;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto $scheme;
    }}
}}
"""
    st.code(nginx_config, language="nginx")

    # ── Docker compose snippet ─────────────────────────────────────
    st.markdown("#### 🐳 Docker Compose Snapshot")
    docker_compose = f"""version: "3.8"

services {{
    app {{
        image: your-registry/ai-app:latest
        restart: unless-stopped
        ports: ["{int(port)}:{int(port)}"]
        environment:
          - DOMAIN={domain}
          - PORT={int(port)}
        volumes:
          - ./nginx/conf.d:/etc/nginx/conf.d:ro
}}
    nginx {{
        image: nginx:alpine
        restart: unless-stopped
        ports: ["443:443"]
        volumes:
          - ./nginx/conf.d:/etc/nginx/conf.d:ro
          - ./ssl:/etc/nginx/ssl:ro
}}
}}
"""
    st.code(docker_compose, language="yaml")

# ─── Fallback ──────────────────────────────────────────────────────
else:
    st.title("🛰️ AI/ML Frontier Portfolio — Master Hub")
    st.info("Select a page from the sidebar to get started.")