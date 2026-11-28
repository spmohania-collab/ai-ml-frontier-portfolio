from __future__ import annotations

from datetime import datetime
import json
import os
import sqlite3
import time
from typing import Any, Literal

from google import genai
from google.genai import types
import pandas as pd
from pydantic import BaseModel, Field
import streamlit as st

from mcp_client import discover_mcp_tools, invoke_mcp_tool
from mcp_server import DB_PATH, init_db


st.set_page_config(
    page_title="MCP Server & 24/7 Background Agent Cockpit",
    page_icon="🛰️",
    layout="wide",
)

init_db()


class BackgroundDecision(BaseModel):
    risk_level: Literal["LOW", "HIGH"] = Field(description="LOW for read-only/routine checks, HIGH for ticket/financial mutations")
    auto_tool_name: str = Field(description="Read-only MCP tool to auto-execute immediately (e.g., fetch_system_status or query_metrics_db)")
    auto_tool_args_json: str = Field(description="JSON string of arguments for auto_tool_name")
    proposed_high_risk_tool: str | None = Field(default=None, description="High-risk MCP tool to queue for human approval, if any")
    proposed_high_risk_args_json: str | None = Field(default=None, description="JSON string of arguments for proposed_high_risk_tool")
    reasoning: str = Field(description="Concise explanation of the triage decision")


def plan_event_with_gemini(api_key: str, event_text: str, tools_meta: list[dict[str, Any]]) -> BackgroundDecision:
    client = genai.Client(api_key=api_key)
    tools_desc = json.dumps(tools_meta, indent=2)
    prompt = (
        f"INCOMING BACKGROUND EVENT: {event_text}\n\n"
        f"REGISTERED MCP TOOLS:\n{tools_desc}\n\n"
        "Decide which read-only MCP tool to auto-execute immediately and whether a high-risk action "
        "(such as log_incident_ticket) must be queued for human approval."
    )
    for model_name in ("gemini-2.5-flash", "gemini-2.5-pro", "gemini-2.0-flash"):
        try:
            resp = client.models.generate_content(
                model=model_name,
                contents=prompt,
                config=types.GenerateContentConfig(
                    system_instruction="You are a 24/7 SRE & Ops Background Agent connected to an MCP server.",
                    response_mime_type="application/json",
                    response_schema=BackgroundDecision,
                    temperature=0.1,
                ),
            )
            return BackgroundDecision.model_validate_json(resp.text)
        except Exception as exc:
            if any(c in str(exc) for c in ("429", "503", "RESOURCE_EXHAUSTED", "UNAVAILABLE")):
                time.sleep(1.0)
                continue
            raise
    raise RuntimeError("All Gemini fallback models failed.")


def plan_event_deterministic(event_text: str) -> BackgroundDecision:
    ev = event_text.lower()
    if "latency" in ev or "spike" in ev or "error" in ev:
        return BackgroundDecision(
            risk_level="HIGH",
            auto_tool_name="fetch_system_status",
            auto_tool_args_json="{}",
            proposed_high_risk_tool="log_incident_ticket",
            proposed_high_risk_args_json=json.dumps(
                {
                    "service_name": "checkout-service",
                    "severity": "HIGH",
                    "summary": f"Auto-detected from background trigger: {event_text}",
                }
            ),
            reasoning="Latency spike >400ms detected. Auto-ran fetch_system_status; queued HIGH-severity incident ticket for human approval.",
        )
    if "invoice" in ev:
        return BackgroundDecision(
            risk_level="HIGH",
            auto_tool_name="query_metrics_db",
            auto_tool_args_json=json.dumps({"sql": "SELECT * FROM invoices WHERE approval_status = 'PENDING_APPROVAL'"}),
            proposed_high_risk_tool="log_incident_ticket",
            proposed_high_risk_args_json=json.dumps(
                {
                    "service_name": "finance-ops",
                    "severity": "MEDIUM",
                    "summary": f"High-value invoice review required: {event_text}",
                }
            ),
            reasoning="Auto-queried pending invoices via MCP; queued high-value finance sign-off into Approval Inbox.",
        )
    return BackgroundDecision(
        risk_level="LOW",
        auto_tool_name="fetch_system_status",
        auto_tool_args_json="{}",
        proposed_high_risk_tool=None,
        proposed_high_risk_args_json=None,
        reasoning="Routine health check classified as LOW risk. Auto-executed fetch_system_status with no approval needed.",
    )


# ---------------------------------------------------------------------------
# Session State Initialization
# ---------------------------------------------------------------------------
if "mcp_discovery" not in st.session_state:
    st.session_state.mcp_discovery = discover_mcp_tools()
if "rpc_logs" not in st.session_state:
    st.session_state.rpc_logs = [
        {
            "timestamp": datetime.now().strftime("%H:%M:%S"),
            "event": "MCP Server Handshake (tools/list)",
            "request": st.session_state.mcp_discovery["rpc_request"],
            "response": st.session_state.mcp_discovery["rpc_response"],
        }
    ]
if "approval_inbox" not in st.session_state:
    st.session_state.approval_inbox = []
if "daemon_history" not in st.session_state:
    st.session_state.daemon_history = []

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
st.sidebar.title("🛰️ MCP Agent Cockpit")
api_key = st.sidebar.text_input(
    "Gemini API Key (Optional)",
    value=os.environ.get("GEMINI_API_KEY", ""),
    type="password",
)
if st.sidebar.button("🔄 Refresh MCP Tool Discovery", use_container_width=True):
    st.session_state.mcp_discovery = discover_mcp_tools()
    st.sidebar.success("Discovered tools from mcp_server.py via stdio!")

st.title("🛰️ Model Context Protocol (MCP) Server & 24/7 Background Agent")
st.caption("Official `mcp` Python SDK (`MCPServer` stdio) • Live JSON-RPC Inspector • Asynchronous Event Watcher + Approval Gate")

tab_daemon, tab_inspector, tab_db = st.tabs(
    [
        "⏱️ 24/7 Background Trigger Daemon & Approval Inbox",
        "🔌 MCP Client & Live JSON-RPC Inspector",
        "🗄️ Live Ops Telemetry DB (`ops_telemetry.db`)",
    ]
)

# ---------------------------------------------------------------------------
# Tab 1: 24/7 Background Trigger Daemon Simulator + Approval Gate
# ---------------------------------------------------------------------------
with tab_daemon:
    st.subheader("Simulate Incoming Asynchronous Background Events")
    preset_events = [
        "Server latency spike > 400ms on checkout-service",
        "New invoice received ($14,800 from CloudInfra GPU Cluster)",
        "Routine daily health check",
    ]
    c1, c2 = st.columns([2.2, 1])
    with c1:
        selected_event = st.selectbox("Select Background Trigger Event", preset_events)
        custom_event = st.text_input("Or Custom Trigger Payload", value=selected_event)
    with c2:
        st.write("")
        trigger_btn = st.button("⚡ Wake Up Background Agent", type="primary", use_container_width=True)

    if trigger_btn:
        tools_meta = st.session_state.mcp_discovery["tools"]
        if api_key.strip():
            try:
                decision = plan_event_with_gemini(api_key.strip(), custom_event, tools_meta)
            except Exception:
                decision = plan_event_deterministic(custom_event)
        else:
            decision = plan_event_deterministic(custom_event)

        # Auto-execute low-risk MCP read tool immediately
        auto_args = json.loads(decision.auto_tool_args_json or "{}")
        auto_res = invoke_mcp_tool(decision.auto_tool_name, auto_args)
        now_ts = datetime.now().strftime("%H:%M:%S")
        st.session_state.rpc_logs.insert(
            0,
            {
                "timestamp": now_ts,
                "event": f"Auto-Executed: {decision.auto_tool_name}",
                "request": auto_res["rpc_request"],
                "response": auto_res["rpc_response"],
            },
        )
        st.session_state.daemon_history.insert(
            0,
            {
                "Time": now_ts,
                "Trigger Event": custom_event,
                "Risk": decision.risk_level,
                "Auto-Executed MCP Tool": decision.auto_tool_name,
                "Action Status": "Queued for Human Approval" if decision.proposed_high_risk_tool else "Auto-Completed",
                "Reasoning": decision.reasoning,
            },
        )

        if decision.proposed_high_risk_tool:
            st.session_state.approval_inbox.insert(
                0,
                {
                    "id": f"APR-{len(st.session_state.approval_inbox)+101}",
                    "time": now_ts,
                    "event": custom_event,
                    "tool_name": decision.proposed_high_risk_tool,
                    "tool_args": json.loads(decision.proposed_high_risk_args_json or "{}"),
                    "reasoning": decision.reasoning,
                    "status": "PENDING",
                },
            )

    col_left, col_right = st.columns([1.15, 1])

    with col_left:
        st.subheader("🛡️ Human-in-the-Loop Approval Inbox")
        pending_items = [x for x in st.session_state.approval_inbox if x["status"] == "PENDING"]
        if not pending_items:
            st.info("No pending high-risk actions. Trigger a latency spike or high-value invoice event above.")
        else:
            for item in pending_items:
                with st.container(border=True):
                    st.markdown(f"**{item['id']}** • `{item['tool_name']}` • *{item['time']}*")
                    st.caption(f"Trigger: {item['event']}")
                    st.code(json.dumps(item["tool_args"], indent=2), language="json")
                    b1, b2 = st.columns(2)
                    if b1.button(f"✅ Approve & Execute ({item['id']})", key=f"app_{item['id']}", type="primary", use_container_width=True):
                        exec_res = invoke_mcp_tool(item["tool_name"], item["tool_args"])
                        item["status"] = "APPROVED_EXECUTED"
                        st.session_state.rpc_logs.insert(
                            0,
                            {
                                "timestamp": datetime.now().strftime("%H:%M:%S"),
                                "event": f"Approved Execution: {item['tool_name']}",
                                "request": exec_res["rpc_request"],
                                "response": exec_res["rpc_response"],
                            },
                        )
                        st.rerun()
                    if b2.button(f"❌ Reject ({item['id']})", key=f"rej_{item['id']}", use_container_width=True):
                        item["status"] = "REJECTED"
                        st.rerun()

    with col_right:
        st.subheader("📜 Background Daemon Wake-Up Log")
        if st.session_state.daemon_history:
            st.dataframe(pd.DataFrame(st.session_state.daemon_history), use_container_width=True, hide_index=True)
        else:
            st.caption("Click **Wake Up Background Agent** to simulate an incoming asynchronous event.")

# ---------------------------------------------------------------------------
# Tab 2: MCP Client & Live Protocol Inspector
# ---------------------------------------------------------------------------
with tab_inspector:
    st.subheader("Registered MCP Tool Schemas (Discovered Dynamically from `mcp_server.py`)")
    tools = st.session_state.mcp_discovery["tools"]
    schema_rows = [
        {
            "Tool Name": t["name"],
            "Description": t["description"],
            "inputSchema": json.dumps(t["inputSchema"]),
        }
        for t in tools
    ]
    st.dataframe(pd.DataFrame(schema_rows), use_container_width=True, hide_index=True)

    st.divider()
    st.subheader("🧪 Manual MCP Tool Invocation")
    tool_names = [t["name"] for t in tools]
    chosen_tool = st.selectbox("Select MCP Tool", tool_names)
    default_args = "{}"
    if chosen_tool == "query_metrics_db":
        default_args = json.dumps({"sql": "SELECT * FROM service_metrics ORDER BY p95_latency_ms DESC"}, indent=2)
    elif chosen_tool == "log_incident_ticket":
        default_args = json.dumps(
            {"service_name": "api-gateway", "severity": "MEDIUM", "summary": "Manual test ticket from MCP Inspector"},
            indent=2,
        )
    args_str = st.text_area("Arguments (JSON)", value=default_args, height=110)
    if st.button("▶ Call MCP Tool via stdio"):
        try:
            res = invoke_mcp_tool(chosen_tool, json.loads(args_str))
            st.session_state.rpc_logs.insert(
                0,
                {
                    "timestamp": datetime.now().strftime("%H:%M:%S"),
                    "event": f"Manual Call: {chosen_tool}",
                    "request": res["rpc_request"],
                    "response": res["rpc_response"],
                },
            )
            st.success(f"Executed `{chosen_tool}` via MCP stdio transport.")
        except Exception as exc:
            st.error(f"MCP call failed: {exc}")

    st.subheader("📡 Live JSON-RPC 2.0 Discovery & Execution Payloads")
    for log in st.session_state.rpc_logs[:5]:
        with st.expander(f"[{log['timestamp']}] {log['event']}", expanded=(log == st.session_state.rpc_logs[0])):
            jc1, jc2 = st.columns(2)
            with jc1:
                st.markdown("**JSON-RPC Request**")
                st.json(log["request"])
            with jc2:
                st.markdown("**JSON-RPC Response**")
                st.json(log["response"])

# ---------------------------------------------------------------------------
# Tab 3: Live SQLite Ops Telemetry Viewer
# ---------------------------------------------------------------------------
with tab_db:
    st.subheader("Live `ops_telemetry.db` Tables")
    with sqlite3.connect(DB_PATH) as conn:
        st.markdown("**`service_metrics`**")
        st.dataframe(pd.read_sql_query("SELECT * FROM service_metrics", conn), use_container_width=True, hide_index=True)
        st.markdown("**`incident_tickets`**")
        st.dataframe(pd.read_sql_query("SELECT * FROM incident_tickets ORDER BY ticket_id DESC", conn), use_container_width=True, hide_index=True)
        st.markdown("**`invoices`**")
        st.dataframe(pd.read_sql_query("SELECT * FROM invoices", conn), use_container_width=True, hide_index=True)
