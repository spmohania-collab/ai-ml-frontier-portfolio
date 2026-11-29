"""Enterprise Webhook Automation (n8n-Style DAG Engine) & Cloud VPS Deployment Studio."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import re
import shutil
import socket
import sqlite3
import subprocess
import threading
import time
from typing import Any
import uuid

from fastapi import FastAPI, HTTPException
import pandas as pd
import plotly.graph_objects as go
from pydantic import BaseModel, Field
import requests
import streamlit as st
import uvicorn

# ---------------------------------------------------------------------------
# Paths & Constants
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "webhook_automation.db"
DEPLOY_DIR = BASE_DIR / "deploy_configs"
SCRATCH_ROOT = BASE_DIR.parent
PORTFOLIO_DIR = SCRATCH_ROOT / "ai-ml-frontier-portfolio"
WEBHOOK_API_PORT = 8538
WEBHOOK_API_URL = f"http://127.0.0.1:{WEBHOOK_API_PORT}"

FRONTIER_LABS = [
    "enterprise_agent_ops",
    "world_model_lab",
    "vla_robotics_lab",
    "recursive_self_improve_lab",
    "high_throughput_serving_lab",
    "enterprise_webhook_deploy_lab",
]

PRESET_PAYLOADS: dict[str, dict[str, Any]] = {
    "Enterprise Sales Lead": {
        "event_id": "evt_lead_9041",
        "source": "web_pricing_form",
        "contact_name": "Ananya Sharma",
        "email": "ananya.sharma@acme-fintech.io",
        "company": "Acme Fintech",
        "arr_estimate_usd": 85000,
        "message": "Need dedicated VPC deployment, SSO, and 50M tokens/day SLA.",
    },
    "Urgent Production Outage Ticket": {
        "event_id": "evt_tkt_4412",
        "source": "pagerduty_webhook",
        "contact_name": "Marcus Vance",
        "email": "mvance@cloudscale.dev",
        "company": "CloudScale Systems",
        "arr_estimate_usd": 120000,
        "message": "CRITICAL: Production API returning 502 Bad Gateway on /v1/infer.",
    },
    "Standard Billing Question": {
        "event_id": "evt_bill_2098",
        "source": "customer_portal",
        "contact_name": "Priya Nair",
        "email": "priya@novalabs.ai",
        "company": "NovaLabs AI",
        "arr_estimate_usd": 12000,
        "message": "Can we download our Q3 GST invoice PDF from the billing tab?",
    },
    "Low-Priority Newsletter / Promo": {
        "event_id": "evt_misc_1004",
        "source": "inbound_contact",
        "contact_name": "Alex Bot",
        "email": "promo@generic-seo.biz",
        "company": "Generic SEO",
        "arr_estimate_usd": 0,
        "message": "Special offer: rank #1 on search engines today!",
    },
}

PORTFOLIO_INDEX_30: list[dict[str, str]] = [
    {"port": "8501", "folder": "biz_sql_analytics_studio", "category": "Analytics & BI", "desc": "SQL Workbench, KPI Dashboard, A/B Test & Churn Lab", "stack": "`sqlite3`, `pandas`, `scipy`, `scikit-learn`"},
    {"port": "8502", "folder": "ab_testing_studio", "category": "Analytics & BI", "desc": "Frequentist/Bayesian A/B Testing, Power & Simpson's Paradox", "stack": "`scipy.stats`, `pandas`, `plotly`, `streamlit`"},
    {"port": "8503", "folder": "product_funnel_rfm_studio", "category": "Analytics & BI", "desc": "5-Stage Product Funnel Drop-off & RFM Segmentation", "stack": "`sqlite3`, `pandas`, `plotly`, `streamlit`"},
    {"port": "8504", "folder": "enterprise_analytics_capstone", "category": "Analytics & BI", "desc": "Star Schema Warehouse, Churn ROC-AUC & Holt-Winters Forecast", "stack": "`sqlite3`, `scikit-learn`, `statsmodels`"},
    {"port": "8505", "folder": "ai_lead_extractor", "category": "Applied AI", "desc": "Structured Lead Extraction & CRM Enrichment Pipeline", "stack": "`google-genai`, `pydantic`, `streamlit`"},
    {"port": "8506", "folder": "documind_rag_sprint", "category": "Applied AI", "desc": "Document Chunking, Vector Retrieval & Grounded Q&A", "stack": "`google-genai`, `numpy`, `streamlit`"},
    {"port": "8507", "folder": "ai_agent_sprint", "category": "Applied AI", "desc": "Tool-Calling Autonomous Agent Loop & Memory", "stack": "`google-genai`, `pydantic`, `streamlit`"},
    {"port": "8508", "folder": "boss_level_etl_pipeline", "category": "Data Engineering", "desc": "Idempotent ETL, ROW_NUMBER() Dedup & dbt-style DQ Tests", "stack": "`sqlite3`, `pandas`, `plotly`, `openpyxl`"},
    {"port": "8509", "folder": "ai_executive_boardroom", "category": "Multi-Agent", "desc": "4-Role C-Suite Debate + CEO 30-60-90 Day Roadmap", "stack": "`google-genai`, `pydantic`, `plotly`"},
    {"port": "8510", "folder": "ai_ops_command_center", "category": "Enterprise Ops", "desc": "AIOps Incident Triage, SLA Monitor & Runbook Automation", "stack": "`sqlite3`, `pandas`, `plotly`, `streamlit`"},
    {"port": "8511", "folder": "async_semantic_cache_lab", "category": "LLM Systems", "desc": "Async Semantic Embedding Cache & Hit-Rate Telemetry", "stack": "`asyncio`, `numpy`, `plotly`, `streamlit`"},
    {"port": "8512", "folder": "evaluated_rag_lab", "category": "LLM Systems", "desc": "RAG Faithfulness, Context Recall & Citation Evaluator", "stack": "`google-genai`, `pandas`, `plotly`"},
    {"port": "8513", "folder": "master_ai_router", "category": "LLM Systems", "desc": "Cost/Latency-Aware Multi-Model Prompt Router", "stack": "`google-genai`, `pydantic`, `plotly`"},
    {"port": "8514", "folder": "mlops_cicd_lab", "category": "MLOps", "desc": "Model Registry, Drift Gate & CI/CD Promotion Pipeline", "stack": "`scikit-learn`, `sqlite3`, `plotly`"},
    {"port": "8515", "folder": "pytorch_neural_lab", "category": "Deep Learning", "desc": "PyTorch Autograd, MLP/CNN Training & Loss Landscape", "stack": "`torch`, `numpy`, `plotly`, `streamlit`"},
    {"port": "8516", "folder": "rl_trading_gym", "category": "Reinforcement Learning", "desc": "Custom Gymnasium TradingEnv + PyTorch Actor-Critic (NSE)", "stack": "`gymnasium`, `torch`, `yfinance`, `plotly`"},
    {"port": "8517", "folder": "lora_finetune_lab", "category": "Post-Training", "desc": "LoRA Low-Rank Adapter Fine-Tuning & Memory Profiler", "stack": "`torch`, `transformers`, `peft`, `plotly`"},
    {"port": "8518", "folder": "mini_gpt_lab", "category": "Deep Learning", "desc": "Decoder-Only Transformer from Scratch (Attention & BPE)", "stack": "`torch`, `numpy`, `plotly`, `streamlit`"},
    {"port": "8519", "folder": "vision_ai_lab", "category": "Computer Vision", "desc": "CNN Feature Maps, Grad-CAM & Image Classification", "stack": "`torch`, `torchvision`, `pillow`, `plotly`"},
    {"port": "8520", "folder": "enterprise_fpa_governance_studio", "category": "Enterprise BI", "desc": "PVM Variance Bridge, RLS Governance & Text-to-SQL", "stack": "`sqlite3`, `pandas`, `plotly`, `streamlit`"},
    {"port": "8521", "folder": "freelance_client_audit_studio", "category": "Consulting BI", "desc": "Automated Data Health Audit, Outlier & Pareto Analyzer", "stack": "`sqlite3`, `pandas`, `plotly`, `streamlit`"},
    {"port": "8522", "folder": "multimodal_vlm_lab", "category": "Multimodal AI", "desc": "Vision-Language Document & Chart Understanding", "stack": "`google-genai`, `pillow`, `pydantic`"},
    {"port": "8523", "folder": "ai_eval_guardrails", "category": "Alignment & Safety", "desc": "PII Redaction, Prompt-Injection Guardrails & Eval Suite", "stack": "`pydantic`, `regex`, `plotly`, `streamlit`"},
    {"port": "8524", "folder": "dpo_alignment_lab", "category": "Post-Training", "desc": "Direct Preference Optimization (DPO) Loss & Reward Margin", "stack": "`torch`, `transformers`, `plotly`"},
    {"port": "8525", "folder": "frontier_ai_capstone", "category": "Capstone", "desc": "Autonomous Multi-Engine Research Swarm + Hybrid/Graph RAG", "stack": "`google-genai`, `networkx`, `sqlite3`, `plotly`"},
    {"port": "8526", "folder": "inference_opt_lab", "category": "LLM Systems", "desc": "Dynamic INT8 Quantization, Speculative Decoding & KV-Cache", "stack": "`torch`, `transformers`, `plotly`"},
    {"port": "8527", "folder": "computer_use_som_lab", "category": "Agents", "desc": "OpenCV Set-of-Mark (SoM) Visual Grounding & Action Planner", "stack": "`opencv-python-headless`, `google-genai`, `pydantic`"},
    {"port": "8528", "folder": "mcp_background_agent", "category": "Agents & MCP", "desc": "Official MCP SDK (stdio) + 24/7 Trigger Daemon & Gate", "stack": "`mcp`, `google-genai`, `sqlite3`, `pydantic`"},
    {"port": "8529", "folder": "mlops_production_hub", "category": "MLOps", "desc": "Hybrid Ollama + Gemini Router, P50/P95 Telemetry & FastAPI", "stack": "`fastapi`, `uvicorn`, `sqlite3`, `docker`"},
    {"port": "8530", "folder": "supply_chain_inventory_studio", "category": "Operations BI", "desc": "ABC-XYZ Inventory, Safety Stock & Stockout Optimization", "stack": "`sqlite3`, `scipy`, `plotly`, `streamlit`"},
    {"port": "8531", "folder": "enterprise_agent_ops", "category": "Frontier Macro-Pillar", "desc": "LangGraph Checkpoint Orchestrator, Vector DB & Span Gantt", "stack": "`langgraph`, `qdrant-client`, `sqlite3`, `plotly`"},
    {"port": "8532", "folder": "world_model_lab", "category": "Frontier Macro-Pillar", "desc": "Learned Neural Dynamics Model + MPC Trajectory Rollouts", "stack": "`torch`, `gymnasium`, `plotly`, `streamlit`"},
    {"port": "8533", "folder": "vla_robotics_lab", "category": "Frontier Macro-Pillar", "desc": "2-Link Pick-and-Place Vision-Language-Action Policy (DAgger)", "stack": "`torch`, `pillow`, `plotly`, `streamlit`"},
    {"port": "8534", "folder": "recursive_self_improve_lab", "category": "Frontier Macro-Pillar", "desc": "Autonomous Code-Patching Benchmark & Self-Improvement Loop", "stack": "`ast`, `concurrent.futures`, `plotly`"},
    {"port": "8535 / 8536", "folder": "high_throughput_serving_lab", "category": "Frontier Macro-Pillar", "desc": "Async Continuous Batching Mock vLLM + Load-Test Studio", "stack": "`fastapi`, `uvicorn`, `asyncio`, `plotly`"},
    {"port": "8537 / 8538", "folder": "enterprise_webhook_deploy_lab", "category": "Enterprise Production", "desc": "n8n-Style Webhook DAG Engine + Nginx/Docker VPS Generator", "stack": "`fastapi`, `uvicorn`, `sqlite3`, `plotly`, `streamlit`"},
]


# ---------------------------------------------------------------------------
# SQLite Persistence Layer
# ---------------------------------------------------------------------------
def init_db() -> None:
    """Initialize SQLite tables for CRM records and DAG execution traces."""
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS crm_records (
                email TEXT PRIMARY KEY,
                contact_name TEXT NOT NULL,
                company TEXT NOT NULL,
                category TEXT NOT NULL,
                priority TEXT NOT NULL,
                arr_estimate_usd REAL NOT NULL,
                lead_score INTEGER NOT NULL,
                route_target TEXT NOT NULL,
                last_event_id TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS execution_traces (
                trace_id TEXT PRIMARY KEY,
                event_id TEXT NOT NULL,
                category TEXT NOT NULL,
                priority TEXT NOT NULL,
                route_target TEXT NOT NULL,
                total_latency_ms REAL NOT NULL,
                status TEXT NOT NULL,
                node_steps_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        conn.commit()


def fetch_df(query: str) -> pd.DataFrame:
    """Run a read-only SQLite query and return a DataFrame."""
    init_db()
    with sqlite3.connect(DB_PATH) as conn:
        return pd.read_sql_query(query, conn)


# ---------------------------------------------------------------------------
# 4-Node n8n-Style DAG Execution Engine
# ---------------------------------------------------------------------------
def _node_webhook_trigger(payload: dict[str, Any]) -> dict[str, Any]:
    """Node 1: Validate and normalize incoming webhook JSON payload."""
    event_id = str(payload.get("event_id") or f"evt_{uuid.uuid4().hex[:8]}")
    return {
        "event_id": event_id,
        "source": str(payload.get("source") or "custom_webhook"),
        "contact_name": str(payload.get("contact_name") or "Unknown Contact").strip(),
        "email": str(payload.get("email") or "unknown@example.com").strip().lower(),
        "company": str(payload.get("company") or "Unknown Org").strip(),
        "arr_estimate_usd": float(payload.get("arr_estimate_usd") or 0.0),
        "message": str(payload.get("message") or "").strip(),
        "received_at": datetime.now(timezone.utc).isoformat(),
    }


def _node_ai_classifier(state: dict[str, Any]) -> dict[str, Any]:
    """Node 2: Deterministic AI-style lead/ticket classifier & scorer."""
    msg = state["message"].lower()
    arr = state["arr_estimate_usd"]

    urgent_kw = ("critical", "outage", "502", "500", "down", "broken", "security", "breach")
    sales_kw = ("vpc", "sso", "sla", "enterprise", "pricing", "demo", "contract", "tokens")
    billing_kw = ("invoice", "gst", "billing", "receipt", "refund", "payment")
    spam_kw = ("seo", "special offer", "rank #1", "crypto", "free backlinks")

    if any(k in msg for k in urgent_kw):
        category, priority, base_score = "INCIDENT_TICKET", "P1_CRITICAL", 95
    elif any(k in msg for k in sales_kw) or arr >= 25000:
        category, priority, base_score = "ENTERPRISE_LEAD", "P1_HIGH", 88
    elif any(k in msg for k in billing_kw):
        category, priority, base_score = "BILLING_SUPPORT", "P2_NORMAL", 60
    elif any(k in msg for k in spam_kw) or arr <= 0 and len(msg) < 60:
        category, priority, base_score = "LOW_PRIORITY_NOISE", "P4_ARCHIVE", 15
    else:
        category, priority, base_score = "GENERAL_INQUIRY", "P3_LOW", 45

    arr_bonus = min(10, int(arr / 15000))
    lead_score = min(100, base_score + arr_bonus)
    return {
        **state,
        "category": category,
        "priority": priority,
        "lead_score": lead_score,
        "classifier_confidence": 0.94 if lead_score >= 80 else 0.86,
    }


def _node_sqlite_crm_upsert(state: dict[str, Any]) -> dict[str, Any]:
    """Node 3: Upsert enriched contact & classification into SQLite CRM."""
    init_db()
    now_iso = datetime.now(timezone.utc).isoformat()
    route_preview = (
        "#slack-war-room + PagerDuty"
        if state["category"] == "INCIDENT_TICKET"
        else "#slack-enterprise-deals + AE Email"
        if state["category"] == "ENTERPRISE_LEAD"
        else "Support Queue Email"
        if state["category"] == "BILLING_SUPPORT"
        else "Silent Archive (No Alert)"
    )

    with sqlite3.connect(DB_PATH) as conn:
        existing = conn.execute(
            "SELECT email FROM crm_records WHERE email = ?", (state["email"],)
        ).fetchone()
        operation = "UPDATE" if existing else "INSERT"
        conn.execute(
            """
            INSERT INTO crm_records (
                email, contact_name, company, category, priority,
                arr_estimate_usd, lead_score, route_target, last_event_id, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(email) DO UPDATE SET
                contact_name=excluded.contact_name,
                company=excluded.company,
                category=excluded.category,
                priority=excluded.priority,
                arr_estimate_usd=excluded.arr_estimate_usd,
                lead_score=excluded.lead_score,
                route_target=excluded.route_target,
                last_event_id=excluded.last_event_id,
                updated_at=excluded.updated_at
            """,
            (
                state["email"],
                state["contact_name"],
                state["company"],
                state["category"],
                state["priority"],
                state["arr_estimate_usd"],
                state["lead_score"],
                route_preview,
                state["event_id"],
                now_iso,
            ),
        )
        conn.commit()

    return {**state, "crm_operation": operation, "route_target": route_preview}


def _node_alert_router(state: dict[str, Any]) -> dict[str, Any]:
    """Node 4: Conditional Slack/Email alert router based on priority & category."""
    cat = state["category"]
    if cat == "INCIDENT_TICKET":
        channel = "Slack (#slack-war-room) + PagerDuty"
        dispatched = True
        alert_text = f"[P1 INCIDENT] {state['company']} ({state['email']}): {state['message'][:90]}"
    elif cat == "ENTERPRISE_LEAD":
        channel = "Slack (#slack-enterprise-deals) + AE Email"
        dispatched = True
        alert_text = (
            f"[HOT LEAD | Score {state['lead_score']}] {state['contact_name']} @ {state['company']} "
            f"(Est. ARR ${state['arr_estimate_usd']:,.0f})"
        )
    elif cat == "BILLING_SUPPORT":
        channel = "Email (billing-desk@company.io)"
        dispatched = True
        alert_text = f"[Billing Ticket] {state['company']}: {state['message'][:90]}"
    else:
        channel = "Silent Archive (No Alert)"
        dispatched = False
        alert_text = "Suppressed low-priority payload."

    return {
        **state,
        "alert_channel": channel,
        "alert_dispatched": dispatched,
        "alert_preview": alert_text,
    }


def run_dag_pipeline(raw_payload: dict[str, Any]) -> dict[str, Any]:
    """Execute the 4-node DAG pipeline, measuring per-node latency and logging to SQLite."""
    init_db()
    trace_id = f"tr_{uuid.uuid4().hex[:10]}"
    nodes = [
        ("1. Webhook Trigger", _node_webhook_trigger),
        ("2. AI Classifier", _node_ai_classifier),
        ("3. SQLite CRM Upsert", _node_sqlite_crm_upsert),
        ("4. Alert Router", _node_alert_router),
    ]

    state: dict[str, Any] = dict(raw_payload)
    steps: list[dict[str, Any]] = []
    total_ms = 0.0

    for node_name, fn in nodes:
        t0 = time.perf_counter()
        input_snapshot = dict(state)
        state = fn(state)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        total_ms += elapsed_ms
        steps.append(
            {
                "node": node_name,
                "status": "SUCCESS",
                "latency_ms": elapsed_ms,
                "input": input_snapshot,
                "output": dict(state),
            }
        )

    total_ms = round(total_ms, 3)
    now_iso = datetime.now(timezone.utc).isoformat()
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """
            INSERT INTO execution_traces (
                trace_id, event_id, category, priority, route_target,
                total_latency_ms, status, node_steps_json, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                trace_id,
                state["event_id"],
                state["category"],
                state["priority"],
                state["alert_channel"],
                total_ms,
                "SUCCESS",
                json.dumps(steps),
                now_iso,
            ),
        )
        conn.commit()

    return {
        "trace_id": trace_id,
        "status": "SUCCESS",
        "total_latency_ms": total_ms,
        "final_state": state,
        "steps": steps,
    }


# ---------------------------------------------------------------------------
# Embedded FastAPI Webhook Receiver
# ---------------------------------------------------------------------------
class WebhookPayload(BaseModel):
    event_id: str | None = None
    source: str = "api_webhook"
    contact_name: str = "API User"
    email: str = "user@example.com"
    company: str = "Example Corp"
    arr_estimate_usd: float = Field(default=0.0, ge=0.0)
    message: str = ""


def create_webhook_api() -> FastAPI:
    """Create the embedded FastAPI webhook receiver inside a factory to avoid ASGI auto-mount."""
    fastapi_app = FastAPI(title="Enterprise Webhook DAG Receiver", version="1.0.0")

    @fastapi_app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "service": "enterprise_webhook_dag"}

    @fastapi_app.post("/webhook/ingest")
    def ingest_webhook(payload: WebhookPayload) -> dict[str, Any]:
        try:
            return run_dag_pipeline(payload.model_dump())
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    return fastapi_app


def _port_open(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.3)
        return sock.connect_ex(("127.0.0.1", port)) == 0


@st.cache_resource
def ensure_webhook_server() -> bool:
    """Start embedded FastAPI webhook server in a background daemon thread."""
    init_db()
    if _port_open(WEBHOOK_API_PORT):
        return True

    def _serve() -> None:
        uvicorn.run(create_webhook_api(), host="127.0.0.1", port=WEBHOOK_API_PORT, log_level="warning")

    thread = threading.Thread(target=_serve, daemon=True)
    thread.start()
    for _ in range(25):
        if _port_open(WEBHOOK_API_PORT):
            return True
        time.sleep(0.1)
    return _port_open(WEBHOOK_API_PORT)


# ---------------------------------------------------------------------------
# Deployment Config Generator & Validator (Tab 2)
# ---------------------------------------------------------------------------
def generate_deploy_configs(
    domain: str,
    app_port: int,
    workers: int,
    rate_limit: str = "20r/s",
    burst: int = 40,
) -> dict[str, str]:
    """Generate nginx.conf, Dockerfile, docker-compose.yml, and systemd unit."""
    clean_domain = domain.strip() or "ai-ops.example.com"
    nginx_conf = f"""limit_req_zone $binary_remote_addr zone=app_rate_limit:10m rate={rate_limit};

upstream streamlit_backend {{
    least_conn;
    server 127.0.0.1:{app_port};
}}

server {{
    listen 80;
    server_name {clean_domain};
    return 301 https://$host$request_uri;
}}

server {{
    listen 443 ssl http2;
    server_name {clean_domain};

    ssl_certificate /etc/letsencrypt/live/{clean_domain}/fullchain.pem;
    ssl_certificate_key /etc/letsencrypt/live/{clean_domain}/privkey.pem;
    ssl_protocols TLSv1.2 TLSv1.3;
    ssl_ciphers HIGH:!aNULL:!MD5;

    add_header Strict-Transport-Security "max-age=31536000; includeSubDomains" always;
    add_header X-Frame-Options SAMEORIGIN always;
    add_header X-Content-Type-Options nosniff always;

    location / {{
        limit_req zone=app_rate_limit burst={burst} nodelay;
        proxy_pass http://streamlit_backend;
        proxy_http_version 1.1;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto $scheme;
        proxy_set_header Upgrade $http_upgrade;
        proxy_set_header Connection "upgrade";
        proxy_read_timeout 86400;
    }}
}}
"""

    dockerfile = f"""FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \\
    PYTHONUNBUFFERED=1 \\
    APP_PORT={app_port} \\
    WEB_CONCURRENCY={workers}

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \\
    curl \\
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE {app_port} 8538

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \\
    CMD curl -f http://localhost:{app_port}/_stcore/health || exit 1

CMD ["streamlit", "run", "app.py", "--server.port={app_port}", "--server.address=0.0.0.0", "--server.headless=true"]
"""

    docker_compose = f"""services:
  enterprise_webhook_app:
    build:
      context: ..
      dockerfile: deploy_configs/Dockerfile
    container_name: enterprise_webhook_deploy_lab
    restart: unless-stopped
    ports:
      - "{app_port}:{app_port}"
      - "8538:8538"
    environment:
      - UVICORN_WORKERS={workers}
      - APP_DOMAIN={clean_domain}
    volumes:
      - ../webhook_automation.db:/app/webhook_automation.db
    healthcheck:
      test: ["CMD", "curl", "-f", "http://localhost:{app_port}/_stcore/health"]
      interval: 30s
      timeout: 5s
      retries: 3

  nginx_proxy:
    image: nginx:1.27-alpine
    container_name: enterprise_nginx_proxy
    restart: unless-stopped
    depends_on:
      - enterprise_webhook_app
    ports:
      - "80:80"
      - "443:443"
    volumes:
      - ./nginx.conf:/etc/nginx/conf.d/default.conf:ro
      - /etc/letsencrypt:/etc/letsencrypt:ro
"""

    systemd_service = f"""[Unit]
Description=Enterprise Webhook Automation & Deployment Studio ({clean_domain})
After=network.target

[Service]
Type=simple
User=www-data
Group=www-data
WorkingDirectory=/opt/enterprise_webhook_deploy_lab
Environment="UVICORN_WORKERS={workers}"
ExecStart=/opt/enterprise_webhook_deploy_lab/.venv/bin/streamlit run app.py --server.port {app_port} --server.address 127.0.0.1 --server.headless true
Restart=always
RestartSec=5
LimitNOFILE=65536

[Install]
WantedBy=multi-user.target
"""

    return {
        "nginx.conf": nginx_conf,
        "Dockerfile": dockerfile,
        "docker-compose.yml": docker_compose,
        "enterprise_webhook_lab.service": systemd_service,
    }


def validate_deploy_configs(configs: dict[str, str], domain: str, app_port: int, workers: int) -> list[dict[str, str]]:
    """Run structural and security checks on generated deployment artifacts."""
    nginx = configs["nginx.conf"]
    dockerfile = configs["Dockerfile"]
    compose = configs["docker-compose.yml"]
    systemd = configs["enterprise_webhook_lab.service"]

    checks = [
        ("nginx.conf balanced braces", nginx.count("{") == nginx.count("}") and nginx.count("{") > 0),
        ("nginx.conf SSL TLSv1.2/1.3 & HSTS", "listen 443 ssl" in nginx and "Strict-Transport-Security" in nginx),
        ("nginx.conf rate limiting zone", "limit_req_zone" in nginx and "limit_req zone=app_rate_limit" in nginx),
        ("nginx.conf WebSocket upgrade headers", 'proxy_set_header Upgrade $http_upgrade;' in nginx),
        (f"Dockerfile exposes port {app_port}", f"EXPOSE {app_port}" in dockerfile and "HEALTHCHECK" in dockerfile),
        (f"docker-compose.yml maps {app_port}:{app_port}", f'"{app_port}:{app_port}"' in compose and "nginx_proxy:" in compose),
        (f"systemd unit sets workers={workers} & port={app_port}", f"UVICORN_WORKERS={workers}" in systemd and f"--server.port {app_port}" in systemd),
        (f"Domain '{domain}' wired consistently", domain in nginx and domain in systemd),
    ]
    return [
        {"Check": name, "Status": "PASS" if passed else "FAIL"}
        for name, passed in checks
    ]


def write_deploy_configs(configs: dict[str, str]) -> list[Path]:
    """Persist generated deployment files into deploy_configs/."""
    DEPLOY_DIR.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for filename, content in configs.items():
        target = DEPLOY_DIR / filename
        target.write_text(content, encoding="utf-8")
        written.append(target)
    return written


# ---------------------------------------------------------------------------
# Portfolio Sync Helpers (Tab 3)
# ---------------------------------------------------------------------------
def build_portfolio_readme() -> str:
    """Build the complete 30+ Project README.md for ai-ml-frontier-portfolio."""
    rows = "\n".join(
        f"| `{item['port']}` | `{item['folder']}` | {item['category']} | {item['desc']} | {item['stack']} |"
        for item in PORTFOLIO_INDEX_30
    )
    return f"""# AI/ML Frontier Portfolio — Complete Production Index (Ports 8501–8537)

An end-to-end engineering portfolio spanning **Data Analytics & BI**, **Automated ETL & Governance**, **Multi-Agent Orchestration**, **Reinforcement Learning & World Models**, **VLA Robotics**, **Recursive Self-Improvement**, **High-Throughput LLM Serving**, and **Enterprise Webhook Automation & VPS Deployment**.

## System Architecture

```mermaid
flowchart LR
    A["Raw Feeds & Webhooks"] --> B["boss_level_etl_pipeline (:8508)"]
    A --> W["enterprise_webhook_deploy_lab (:8537 / :8538)"]
    W --> N["Nginx SSL + Docker + Systemd"]
    C["LangGraph + Qdrant"] --> D["enterprise_agent_ops (:8531)"]
    E["CartPole Dynamics"] --> F["world_model_lab (:8532)"]
    G["2-Link Pick & Place"] --> H["vla_robotics_lab (:8533)"]
    I["AST Benchmark Harness"] --> J["recursive_self_improve_lab (:8534)"]
    K["Mock vLLM Continuous Batching"] --> L["high_throughput_serving_lab (:8535 / :8536)"]
```

## Complete Project & Port Index (Ports 8501–8537)

| Port | Project Folder | Pillar / Domain | Description | Core Stack |
| :--- | :--- | :--- | :--- | :--- |
{rows}

## Quickstart (Enterprise Webhook & Deployment Studio)

```bash
cd enterprise_webhook_deploy_lab
pip install -r requirements.txt
streamlit run app.py --server.port 8537 --server.headless true
```
"""


def sync_labs_to_portfolio() -> list[dict[str, str]]:
    """Copy the 6 Frontier & Enterprise labs into ai-ml-frontier-portfolio and update README.md."""
    PORTFOLIO_DIR.mkdir(parents=True, exist_ok=True)
    ignore = shutil.ignore_patterns("__pycache__", "*.pyc", ".venv", "venv", "*.db", "*.sqlite", ".git")
    report: list[dict[str, str]] = []

    for lab in FRONTIER_LABS:
        src = SCRATCH_ROOT / lab
        dst = PORTFOLIO_DIR / lab
        if not src.exists():
            report.append({"Lab": lab, "Action": "SKIPPED (Source missing)"})
            continue
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(src, dst, ignore=ignore)
        report.append({"Lab": lab, "Action": f"COPIED -> {dst.name}"})

    readme_path = PORTFOLIO_DIR / "README.md"
    readme_path.write_text(build_portfolio_readme(), encoding="utf-8")
    report.append({"Lab": "README.md", "Action": "UPDATED (Ports 8501–8537)"})
    return report


def run_git_command(args: list[str]) -> tuple[int, str]:
    """Execute a git command inside ai-ml-frontier-portfolio."""
    proc = subprocess.run(
        ["git", "-C", str(PORTFOLIO_DIR), *args],
        capture_output=True,
        text=True,
        check=False,
    )
    output = (proc.stdout or "") + (proc.stderr or "")
    return proc.returncode, output.strip()


# ---------------------------------------------------------------------------
# Visualization Helpers
# ---------------------------------------------------------------------------
def render_dag_figure(steps: list[dict[str, Any]] | None) -> go.Figure:
    """Render an n8n-style 4-node DAG execution graph in Plotly."""
    node_labels = [
        "1. Incoming Webhook<br>Trigger",
        "2. AI Lead/Ticket<br>Classifier",
        "3. SQLite CRM<br>Upsert",
        "4. Conditional<br>Alert Router",
    ]
    xs = [0, 1, 2, 3]
    ys = [0, 0, 0, 0]

    colors = ["#475569"] * 4
    hover_texts = ["Waiting for webhook payload..."] * 4
    annotations = []

    if steps:
        for idx, step in enumerate(steps[:4]):
            is_ok = step["status"] == "SUCCESS"
            colors[idx] = "#10b981" if is_ok else "#ef4444"
            out = step["output"]
            if idx == 0:
                summary = f"event_id: {out.get('event_id')}<br>source: {out.get('source')}"
            elif idx == 1:
                summary = f"category: {out.get('category')}<br>score: {out.get('lead_score')}"
            elif idx == 2:
                summary = f"op: {out.get('crm_operation')}<br>email: {out.get('email')}"
            else:
                summary = f"channel: {out.get('alert_channel')}<br>sent: {out.get('alert_dispatched')}"
            hover_texts[idx] = f"{step['node']}<br>Latency: {step['latency_ms']} ms<br>{summary}"
            annotations.append(
                dict(
                    x=xs[idx],
                    y=-0.38,
                    text=f"<b>{step['latency_ms']} ms</b>",
                    showarrow=False,
                    font=dict(size=12, color="#93c5fd"),
                )
            )

    fig = go.Figure()
    for i in range(3):
        fig.add_trace(
            go.Scatter(
                x=[xs[i], xs[i + 1]],
                y=[0, 0],
                mode="lines",
                line=dict(color="#64748b", width=4),
                hoverinfo="skip",
                showlegend=False,
            )
        )

    fig.add_trace(
        go.Scatter(
            x=xs,
            y=ys,
            mode="markers+text",
            marker=dict(size=54, color=colors, line=dict(color="#e2e8f0", width=2)),
            text=node_labels,
            textposition="top center",
            textfont=dict(size=12, color="#f8fafc"),
            hovertext=hover_texts,
            hoverinfo="text",
            showlegend=False,
        )
    )

    fig.update_layout(
        height=240,
        margin=dict(l=20, r=20, t=45, b=35),
        paper_bgcolor="rgba(15, 23, 42, 0.95)",
        plot_bgcolor="rgba(15, 23, 42, 0.95)",
        xaxis=dict(visible=False, range=[-0.5, 3.5]),
        yaxis=dict(visible=False, range=[-0.65, 0.75]),
        annotations=annotations,
    )
    return fig


# ---------------------------------------------------------------------------
# Streamlit Application
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Enterprise Webhook DAG & Cloud VPS Deployment Studio",
    page_icon="🔗",
    layout="wide",
)

api_ready = ensure_webhook_server()

st.title("🔗 Enterprise Webhook Automation & Cloud VPS Deployment Studio")
st.caption(
    f"n8n-Style DAG Engine (FastAPI Receiver `:{WEBHOOK_API_PORT}` | "
    f"Status: {'Online' if api_ready else 'Offline'}) • Nginx + Docker + Systemd Generator • Master Portfolio Sync"
)

tab1, tab2, tab3 = st.tabs(
    [
        "1. Webhook & Automation DAG",
        "2. Cloud VPS & Nginx + Docker Generator",
        "3. Master Portfolio Sync",
    ]
)

# ===========================================================================
# TAB 1: Visual Event-Driven Webhook & Automation Pipeline
# ===========================================================================
with tab1:
    st.subheader("Event-Driven n8n-Style Automation Pipeline")
    col_left, col_right = st.columns([1.05, 1.35], gap="large")

    with col_left:
        preset_name = st.selectbox("Select Preset Webhook Payload", list(PRESET_PAYLOADS.keys()))
        default_json = json.dumps(PRESET_PAYLOADS[preset_name], indent=2)
        payload_text = st.text_area("Webhook JSON Payload", value=default_json, height=250)

        fire_via_http = st.checkbox(
            f"Fire real HTTP POST to FastAPI ({WEBHOOK_API_URL}/webhook/ingest)",
            value=True,
        )
        if st.button("🚀 Fire Webhook Payload", type="primary", use_container_width=True):
            try:
                parsed = json.loads(payload_text)
                if fire_via_http and api_ready:
                    resp = requests.post(
                        f"{WEBHOOK_API_URL}/webhook/ingest", json=parsed, timeout=5
                    )
                    resp.raise_for_status()
                    result = resp.json()
                else:
                    result = run_dag_pipeline(parsed)
                st.session_state["last_dag_result"] = result
                st.success(
                    f"Trace `{result['trace_id']}` completed in `{result['total_latency_ms']} ms` "
                    f"→ Routed to `{result['final_state']['alert_channel']}`"
                )
            except Exception as exc:
                st.error(f"Webhook execution failed: {exc}")

    with col_right:
        last_result = st.session_state.get("last_dag_result")
        st.plotly_chart(
            render_dag_figure(last_result["steps"] if last_result else None),
            use_container_width=True,
        )

        if last_result:
            st.markdown("#### Node-by-Node JSON State Transformation")
            for step in last_result["steps"]:
                with st.expander(f"{step['node']} — {step['status']} ({step['latency_ms']} ms)"):
                    c_in, c_out = st.columns(2)
                    c_in.markdown("**Input State**")
                    c_in.json(step["input"])
                    c_out.markdown("**Output State**")
                    c_out.json(step["output"])

    st.divider()
    c_crm, c_traces = st.columns(2, gap="large")
    with c_crm:
        st.markdown("#### SQLite CRM Records (`crm_records`)")
        crm_df = fetch_df("SELECT * FROM crm_records ORDER BY updated_at DESC")
        st.dataframe(crm_df, use_container_width=True, height=240)
    with c_traces:
        st.markdown("#### Execution Trace Logs (`execution_traces`)")
        traces_df = fetch_df(
            "SELECT trace_id, event_id, category, priority, route_target, total_latency_ms, status, created_at "
            "FROM execution_traces ORDER BY created_at DESC LIMIT 50"
        )
        st.dataframe(traces_df, use_container_width=True, height=240)

# ===========================================================================
# TAB 2: Production Cloud VPS & Nginx + Docker Deployment Generator
# ===========================================================================
with tab2:
    st.subheader("Production Cloud VPS, Nginx SSL, Docker & Systemd Generator")

    c1, c2, c3, c4 = st.columns([2, 1, 1, 1])
    domain_input = c1.text_input("Domain Name", value="ai-ops.example.com")
    port_input = c2.number_input("App Port", min_value=1024, max_value=65535, value=8537, step=1)
    workers_input = c3.number_input("Worker Count", min_value=1, max_value=64, value=4, step=1)
    rate_input = c4.text_input("Nginx Rate Limit", value="20r/s")

    configs = generate_deploy_configs(
        domain=domain_input,
        app_port=int(port_input),
        workers=int(workers_input),
        rate_limit=rate_input,
    )
    validation_rows = validate_deploy_configs(
        configs, domain=domain_input, app_port=int(port_input), workers=int(workers_input)
    )

    if st.button("🛠️ Generate & Save Configs to deploy_configs/", type="primary"):
        saved_paths = write_deploy_configs(configs)
        st.success(f"Saved {len(saved_paths)} production files to `{DEPLOY_DIR}`.")

    st.markdown("#### Automated Validation Report")
    st.dataframe(pd.DataFrame(validation_rows), use_container_width=True, hide_index=True)

    f_tabs = st.tabs(list(configs.keys()))
    for f_tab, (fname, content) in zip(f_tabs, configs.items()):
        with f_tab:
            lang = "nginx" if fname.endswith(".conf") else "yaml" if fname.endswith(".yml") else "ini" if fname.endswith(".service") else "dockerfile"
            st.code(content, language=lang)

# ===========================================================================
# TAB 3: Final Master Portfolio Sync (ai-ml-frontier-portfolio)
# ===========================================================================
with tab3:
    st.subheader("Master Portfolio Sync (`ai-ml-frontier-portfolio`)")
    st.write(f"Target Repository: `{PORTFOLIO_DIR}`")

    status_rows = []
    for lab in FRONTIER_LABS:
        src_exists = (SCRATCH_ROOT / lab).exists()
        dst_exists = (PORTFOLIO_DIR / lab).exists()
        status_rows.append(
            {
                "Lab Folder": lab,
                "Source Exists": "Yes" if src_exists else "No",
                "In Portfolio Repo": "Synced" if dst_exists else "Pending",
            }
        )
    st.dataframe(pd.DataFrame(status_rows), use_container_width=True, hide_index=True)

    c_sync, c_git = st.columns(2)
    with c_sync:
        if st.button("📦 Sync 6 Labs & Update 30-Project README.md", type="primary", use_container_width=True):
            sync_report = sync_labs_to_portfolio()
            st.dataframe(pd.DataFrame(sync_report), use_container_width=True, hide_index=True)
            st.success("Portfolio files and README.md updated.")

    with c_git:
        if st.button("🚀 Git Add, Commit & Push to Origin", use_container_width=True):
            rc1, out1 = run_git_command(["add", "."])
            rc2, out2 = run_git_command(["commit", "-m", "Add Frontier Macro-Pillars & Enterprise Production Labs"])
            rc3, out3 = run_git_command(["push"])
            st.code(f"[git add .] (rc={rc1})\n{out1}\n\n[git commit] (rc={rc2})\n{out2}\n\n[git push] (rc={rc3})\n{out3}")

    with st.expander("Preview Complete 30+ Project Index (Ports 8501–8537)"):
        st.dataframe(pd.DataFrame(PORTFOLIO_INDEX_30), use_container_width=True, hide_index=True)
