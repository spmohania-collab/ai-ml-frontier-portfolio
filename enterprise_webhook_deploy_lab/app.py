from __future__ import annotations

import importlib
import json
import sqlite3
import subprocess
import threading
import time
import uuid
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st

st.set_page_config(
    page_title="Enterprise Webhook Automation & VPS Deploy Studio",
    page_icon="🔗",
    layout="wide",
)

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "webhook_engine.db"
DEPLOY_DIR = BASE_DIR / "deploy_configs"
DEPLOY_DIR.mkdir(parents=True, exist_ok=True)

SCRATCH_DIR = BASE_DIR.parent
PORTFOLIO_DIR = SCRATCH_DIR / "ai-ml-frontier-portfolio"
TARGET_LABS = [
    "enterprise_agent_ops",
    "world_model_lab",
    "vla_robotics_lab",
    "recursive_self_improve_lab",
    "high_throughput_serving_lab",
    "enterprise_webhook_deploy_lab",
]

WEBHOOK_PORT = 8538
WEBHOOK_URL = f"http://127.0.0.1:{WEBHOOK_PORT}"


# ---------------------------------------------------------------------------
# SQLite Persistence & n8n-Style 4-Node DAG Pipeline
# ---------------------------------------------------------------------------
def init_db() -> None:
    with closing(sqlite3.connect(DB_PATH)) as conn:
        with conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS crm_leads (
                    email TEXT PRIMARY KEY,
                    company TEXT NOT NULL,
                    intent TEXT NOT NULL,
                    priority TEXT NOT NULL,
                    lead_score INTEGER NOT NULL,
                    route_target TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS execution_traces (
                    trace_id TEXT PRIMARY KEY,
                    received_at TEXT NOT NULL,
                    email TEXT NOT NULL,
                    intent TEXT NOT NULL,
                    priority TEXT NOT NULL,
                    route_target TEXT NOT NULL,
                    duration_ms REAL NOT NULL,
                    node_states_json TEXT NOT NULL
                );
                """
            )


def execute_dag_pipeline(payload: dict[str, Any]) -> dict[str, Any]:
    """Execute the 4-node n8n-style DAG and persist trace + CRM upsert in SQLite."""
    init_db()
    t_start = time.perf_counter()
    trace_id = uuid.uuid4().hex[:10]
    now_iso = datetime.now(timezone.utc).isoformat()

    # Node 1: Incoming Webhook Trigger
    email = str(payload.get("email", "unknown@company.com")).strip().lower()
    company = str(payload.get("company", "Unknown Corp")).strip()
    message = str(payload.get("message", "")).strip()
    deal_value = float(payload.get("deal_value", 0) or 0)
    node1_state = {
        "node": "1. Incoming Webhook Trigger",
        "status": "SUCCESS",
        "payload": {"email": email, "company": company, "deal_value": deal_value, "message": message},
    }

    # Node 2: AI Lead/Ticket Classifier
    msg_l = message.lower()
    if any(k in msg_l for k in ("outage", "down", "500", "urgent", "security")) or deal_value >= 25000:
        intent = "Enterprise Deal" if deal_value >= 25000 else "Urgent Incident"
        priority = "HIGH"
        lead_score = 92 if deal_value >= 25000 else 88
    elif any(k in msg_l for k in ("invoice", "refund", "billing", "pricing")):
        intent = "Billing / Pricing"
        priority = "MEDIUM"
        lead_score = 65
    else:
        intent = "General Inquiry"
        priority = "NORMAL"
        lead_score = 40

    node2_state = {
        "node": "2. AI Lead/Ticket Classifier",
        "status": "SUCCESS",
        "classification": {"intent": intent, "priority": priority, "lead_score": lead_score},
    }

    # Node 4 routing decision (computed before CRM upsert so CRM stores route_target)
    if priority == "HIGH":
        route_target = "Slack #enterprise-alerts + Pager Email"
    elif priority == "MEDIUM":
        route_target = "Slack #billing-ops"
    else:
        route_target = "Daily CRM Digest Email"

    # Node 3: SQLite CRM Upsert
    with closing(sqlite3.connect(DB_PATH)) as conn:
        with conn:
            conn.execute(
                """
                INSERT INTO crm_leads (email, company, intent, priority, lead_score, route_target, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(email) DO UPDATE SET
                    company = excluded.company,
                    intent = excluded.intent,
                    priority = excluded.priority,
                    lead_score = excluded.lead_score,
                    route_target = excluded.route_target,
                    updated_at = excluded.updated_at;
                """,
                (email, company, intent, priority, lead_score, route_target, now_iso),
            )
    node3_state = {
        "node": "3. SQLite CRM Upsert",
        "status": "SUCCESS",
        "upserted_email": email,
        "table": "crm_leads",
    }

    # Node 4: Conditional Slack/Email Alert Router
    node4_state = {
        "node": "4. Conditional Alert Router",
        "status": "SUCCESS",
        "condition": f"priority == '{priority}'",
        "dispatched_to": route_target,
    }

    duration_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
    node_states = [node1_state, node2_state, node3_state, node4_state]

    with closing(sqlite3.connect(DB_PATH)) as conn:
        with conn:
            conn.execute(
                """
                INSERT INTO execution_traces (trace_id, received_at, email, intent, priority, route_target, duration_ms, node_states_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (trace_id, now_iso, email, intent, priority, route_target, duration_ms, json.dumps(node_states)),
            )

    return {
        "trace_id": trace_id,
        "duration_ms": duration_ms,
        "intent": intent,
        "priority": priority,
        "route_target": route_target,
        "nodes": node_states,
    }


def ensure_webhook_server() -> None:
    """Lazily start the embedded FastAPI webhook receiver on port 8538."""
    try:
        if requests.get(f"{WEBHOOK_URL}/health", timeout=0.4).status_code == 200:
            return
    except Exception:
        pass

    from pydantic import BaseModel
    import uvicorn

    FastAPI = getattr(importlib.import_module("fastapi"), "FastAPI")
    api = FastAPI(title="Enterprise Webhook Receiver", version="1.0.0")

    class WebhookPayload(BaseModel):
        email: str
        company: str
        deal_value: float = 0.0
        message: str

    @api.get("/health")
    def health() -> dict:
        return {"status": "ok"}

    @api.post("/webhook/ingest")
    def ingest(payload: WebhookPayload) -> dict:
        return execute_dag_pipeline(payload.model_dump())

    def _serve() -> None:
        uvicorn.run(api, host="127.0.0.1", port=WEBHOOK_PORT, log_level="warning")

    threading.Thread(target=_serve, daemon=True).start()
    for _ in range(25):
        try:
            if requests.get(f"{WEBHOOK_URL}/health", timeout=0.4).status_code == 200:
                break
        except Exception:
            time.sleep(0.15)


# ---------------------------------------------------------------------------
# Tab 2: Cloud VPS & Nginx + Docker Deployment Config Generator
# ---------------------------------------------------------------------------
def generate_deploy_configs(domain: str, port: int, workers: int) -> dict[str, str]:
    nginx_conf = f"""limit_req_zone $binary_remote_addr zone=api_limit:10m rate=20r/s;

server {{
    listen 80;
    server_name {domain};
    return 301 https://$host$request_uri;
}}

server {{
    listen 443 ssl http2;
    server_name {domain};

    ssl_certificate /etc/letsencrypt/live/{domain}/fullchain.pem;
    ssl_certificate_key /etc/letsencrypt/live/{domain}/privkey.pem;

    location / {{
        limit_req zone=api_limit burst=40 nodelay;
        proxy_pass http://127.0.0.1:{port};
        proxy_http_version 1.1;
        proxy_set_header Upgrade $http_upgrade;
        proxy_set_header Connection "upgrade";
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
        proxy_set_header X-Forwarded-Proto $scheme;
    }}
}}
"""

    dockerfile = f"""FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \\
    PYTHONUNBUFFERED=1

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .
EXPOSE {port}

CMD ["streamlit", "run", "app.py", "--server.port", "{port}", "--server.address", "0.0.0.0", "--server.headless", "true"]
"""

    compose_yml = f"""services:
  enterprise_app:
    build: .
    container_name: enterprise_ai_app
    restart: always
    ports:
      - "127.0.0.1:{port}:{port}"
    environment:
      - WORKERS={workers}
      - DOMAIN={domain}
    volumes:
      - ./data:/app/data
"""

    systemd_service = f"""[Unit]
Description=Enterprise AI Studio ({domain})
After=network.target

[Service]
Type=simple
User=www-data
WorkingDirectory=/opt/enterprise_ai_app
ExecStart=/opt/enterprise_ai_app/.venv/bin/streamlit run app.py --server.port {port} --server.headless true
Restart=always
RestartSec=5
Environment=WORKERS={workers}

[Install]
WantedBy=multi-user.target
"""

    files = {
        "nginx.conf": nginx_conf,
        "Dockerfile": dockerfile,
        "docker-compose.yml": compose_yml,
        "enterprise_app.service": systemd_service,
    }
    for fname, content in files.items():
        (DEPLOY_DIR / fname).write_text(content, encoding="utf-8")
    return files


def validate_deploy_configs(files: dict[str, str], domain: str, port: int) -> pd.DataFrame:
    checks = [
        ("nginx.conf", "SSL 443 + Proxy + Rate Limit", "listen 443 ssl" in files["nginx.conf"] and f"127.0.0.1:{port}" in files["nginx.conf"] and "limit_req" in files["nginx.conf"]),
        ("Dockerfile", f"Valid Base & EXPOSE {port}", "FROM python:3.12-slim" in files["Dockerfile"] and f"EXPOSE {port}" in files["Dockerfile"]),
        ("docker-compose.yml", "Port Binding & Restart Policy", f"{port}:{port}" in files["docker-compose.yml"] and "restart: always" in files["docker-compose.yml"]),
        ("enterprise_app.service", "Systemd Unit Directives", "[Unit]" in files["enterprise_app.service"] and "[Service]" in files["enterprise_app.service"] and domain in files["enterprise_app.service"]),
    ]
    return pd.DataFrame(
        [{"File": f, "Validation Rule": rule, "Status": "PASS" if ok else "FAIL"} for f, rule, ok in checks]
    )


def build_dag_figure(last_trace: dict | None) -> go.Figure:
    nodes = [
        ("1. Webhook\nTrigger", 0),
        ("2. AI\nClassifier", 1),
        ("3. SQLite\nCRM Upsert", 2),
        ("4. Alert\nRouter", 3),
    ]
    colors = ["#10b981"] * 4 if last_trace else ["#6366f1"] * 4
    fig = go.Figure()
    for i in range(3):
        fig.add_trace(
            go.Scatter(
                x=[i, i + 1],
                y=[0, 0],
                mode="lines",
                line=dict(color="#64748b", width=3),
                hoverinfo="none",
                showlegend=False,
            )
        )
    fig.add_trace(
        go.Scatter(
            x=[x for _, x in nodes],
            y=[0, 0, 0, 0],
            mode="markers+text",
            text=[lbl for lbl, _ in nodes],
            textposition="top center",
            marker=dict(size=36, color=colors, line=dict(color="white", width=2)),
            showlegend=False,
        )
    )
    fig.update_layout(
        template="plotly_dark",
        height=210,
        xaxis=dict(visible=False, range=[-0.5, 3.5]),
        yaxis=dict(visible=False, range=[-0.4, 0.8]),
        margin=dict(l=20, r=20, t=20, b=10),
    )
    return fig


# ---------------------------------------------------------------------------
# Streamlit UI
# ---------------------------------------------------------------------------
init_db()

st.title("🔗 Enterprise Webhook Automation & Cloud VPS Deploy Studio")
st.caption("n8n-Style Event-Driven DAG Engine · Production Nginx/Docker/Systemd Generator · Master Portfolio Sync")

tab1, tab2, tab3 = st.tabs(
    [
        "⚡ 1. Webhook DAG Engine",
        "🐳 2. Cloud VPS & Nginx Generator",
        "🚀 3. Master Portfolio Sync",
    ]
)

with tab1:
    preset = st.radio(
        "Sample Webhook Payload",
        ["Enterprise Deal ($50k)", "Urgent Production Outage", "Standard Pricing Inquiry"],
        horizontal=True,
    )
    if preset == "Enterprise Deal ($50k)":
        default_payload = {"email": "cto@acme-corp.com", "company": "Acme Corp", "deal_value": 50000, "message": "Need enterprise deployment for 500 seats"}
    elif preset == "Urgent Production Outage":
        default_payload = {"email": "sre@finscale.io", "company": "FinScale", "deal_value": 12000, "message": "Urgent 500 outage on inference gateway"}
    else:
        default_payload = {"email": "ops@startup.dev", "company": "StartupDev", "deal_value": 1500, "message": "Requesting annual pricing sheet"}

    payload_str = st.text_area("Webhook JSON Payload", value=json.dumps(default_payload, indent=2), height=130)
    fire_clicked = st.button("🚀 Fire Live Webhook (/webhook/ingest)", type="primary")

    if fire_clicked:
        try:
            parsed = json.loads(payload_str)
            ensure_webhook_server()
            resp = requests.post(f"{WEBHOOK_URL}/webhook/ingest", json=parsed, timeout=5)
            st.session_state.last_trace = resp.json()
            st.success(
                f"Trace `{st.session_state.last_trace['trace_id']}` completed in `{st.session_state.last_trace['duration_ms']} ms` "
                f"→ Routed to **{st.session_state.last_trace['route_target']}**"
            )
        except Exception as exc:
            st.error(f"Webhook execution failed: {exc}")

    last_trace = st.session_state.get("last_trace")
    st.plotly_chart(build_dag_figure(last_trace), use_container_width=True, key="dag_chart")

    if last_trace:
        st.subheader("Node-by-Node JSON State Transformations")
        cols = st.columns(4)
        for col, node_data in zip(cols, last_trace["nodes"]):
            with col:
                st.markdown(f"**{node_data['node']}**")
                st.json(node_data)

    c_crm, c_tr = st.columns(2)
    with closing(sqlite3.connect(DB_PATH)) as conn:
        crm_df = pd.read_sql_query("SELECT * FROM crm_leads ORDER BY updated_at DESC", conn)
        traces_df = pd.read_sql_query(
            "SELECT trace_id, received_at, email, intent, priority, route_target, duration_ms FROM execution_traces ORDER BY received_at DESC LIMIT 20",
            conn,
        )
    with c_crm:
        st.subheader("📇 SQLite CRM Leads (`crm_leads`)")
        st.dataframe(crm_df, use_container_width=True, hide_index=True)
    with c_tr:
        st.subheader("📜 Execution Traces (`execution_traces`)")
        st.dataframe(traces_df, use_container_width=True, hide_index=True)

with tab2:
    st.subheader("Generate Production Nginx, Docker & Systemd Configs")
    d1, d2, d3 = st.columns(3)
    domain_in = d1.text_input("Domain Name", value="ai.enterprise-lab.io")
    port_in = d2.number_input("App Port", min_value=1024, max_value=65535, value=8537, step=1)
    workers_in = d3.slider("Worker Count", min_value=1, max_value=16, value=4)

    if st.button("🛠️ Generate & Validate Deployment Configs", type="primary"):
        gen_files = generate_deploy_configs(domain_in.strip(), int(port_in), int(workers_in))
        val_df = validate_deploy_configs(gen_files, domain_in.strip(), int(port_in))
        st.session_state.deploy_files = gen_files
        st.session_state.deploy_val = val_df
        st.success(f"Generated 4 production config files in `{DEPLOY_DIR}`")

    if "deploy_files" in st.session_state:
        st.dataframe(st.session_state.deploy_val, use_container_width=True, hide_index=True)
        for fname, content in st.session_state.deploy_files.items():
            with st.expander(f"📄 {fname}"):
                st.code(content, language="nginx" if fname.endswith(".conf") else "yaml")

with tab3:
    st.subheader("Master Portfolio Repository (`ai-ml-frontier-portfolio`)")
    st.caption(f"Target Repo: `{PORTFOLIO_DIR}`")
    lab_status = [
        {"Lab Folder": name, "Exists in Scratch": (SCRATCH_DIR / name).exists(), "Synced in Portfolio": (PORTFOLIO_DIR / name).exists()}
        for name in TARGET_LABS
    ]
    st.dataframe(pd.DataFrame(lab_status), use_container_width=True, hide_index=True)
