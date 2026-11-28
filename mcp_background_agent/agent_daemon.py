"""24/7 Background Trigger Daemon Simulator with MCP tool execution & Approval Gate."""

from __future__ import annotations

import json
import os
import random
import threading
import time
from datetime import datetime, timezone
from typing import Any, Literal

from google import genai
from google.genai import types
from pydantic import BaseModel, Field

from db import get_connection
from mcp_client import execute_tool


class ProposedToolCall(BaseModel):
    tool_name: Literal["query_metrics_db", "log_incident_ticket", "fetch_system_status"]
    arguments: dict[str, Any] = Field(default_factory=dict)


class EventTriagePlan(BaseModel):
    risk_level: Literal["low", "high"]
    requires_human_approval: bool
    reasoning: str
    diagnostic_calls: list[ProposedToolCall] = Field(default_factory=list)
    gated_action: ProposedToolCall | None = None
    recommended_operator_note: str = ""


EVENT_PRESETS: dict[str, dict[str, Any]] = {
    "Server latency spike > 400ms": {
        "event_type": "Server latency spike > 400ms",
        "source": "prometheus-alertmanager",
        "payload": {
            "service_name": "api-gateway",
            "observed_latency_ms": 487.6,
            "cpu_pct": 91.2,
            "memory_pct": 81.4,
            "error_rate": 0.048,
            "threshold_ms": 400.0,
        },
    },
    "New invoice received": {
        "event_type": "New invoice received",
        "source": "stripe-webhook",
        "payload": {
            "invoice_id": "INV-2026-8841",
            "vendor": "CloudScale GPU Clusters",
            "amount_usd": 12450.00,
            "service_name": "billing-worker",
            "auto_pay_limit_usd": 5000.00,
        },
    },
    "Routine daily health check": {
        "event_type": "Routine daily health check",
        "source": "cron-scheduler",
        "payload": {
            "check_scope": "all-services",
            "scheduled_utc": "00:00Z",
        },
    },
}


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _seed_event_side_effects(event_type: str, payload: dict[str, Any]) -> None:
    """Reflect incoming telemetry events in SQLite so MCP queries see live data."""
    if event_type == "Server latency spike > 400ms":
        service = str(payload.get("service_name", "api-gateway"))
        latency = float(payload.get("observed_latency_ms", 455.0))
        cpu = float(payload.get("cpu_pct", 89.0))
        mem = float(payload.get("memory_pct", 79.0))
        err = float(payload.get("error_rate", 0.04))
        with get_connection() as conn:
            conn.execute(
                """
                INSERT INTO system_metrics
                (service_name, latency_ms, cpu_pct, memory_pct, error_rate, status, recorded_at)
                VALUES (?, ?, ?, ?, ?, 'critical', ?)
                """,
                (service, latency, cpu, mem, err, _utc_now_iso()),
            )
            conn.execute(
                """
                UPDATE service_health
                SET health_state = 'degraded', last_heartbeat = ?
                WHERE service_name = ?
                """,
                (_utc_now_iso(), service),
            )


def _deterministic_triage(event_type: str, payload: dict[str, Any]) -> EventTriagePlan:
    """Fallback policy engine when GEMINI_API_KEY is not configured."""
    if event_type == "Server latency spike > 400ms":
        service = str(payload.get("service_name", "api-gateway"))
        latency = payload.get("observed_latency_ms", 450.0)
        return EventTriagePlan(
            risk_level="high",
            requires_human_approval=True,
            reasoning=(
                f"Detected latency spike ({latency}ms > 400ms) on {service}. "
                "Auto-running read-only MCP diagnostics (query_metrics_db & fetch_system_status) "
                "and queuing high-severity incident ticket creation for human approval."
            ),
            diagnostic_calls=[
                ProposedToolCall(
                    tool_name="query_metrics_db",
                    arguments={"service_name": service, "min_latency_ms": 200.0, "limit": 10},
                ),
                ProposedToolCall(
                    tool_name="fetch_system_status",
                    arguments={"service_name": service, "include_open_incidents": True},
                ),
            ],
            gated_action=ProposedToolCall(
                tool_name="log_incident_ticket",
                arguments={
                    "title": f"Critical latency spike ({latency}ms) on {service}",
                    "severity": "critical",
                    "service_name": service,
                    "description": (
                        f"24/7 Watcher detected latency={latency}ms, CPU={payload.get('cpu_pct')}%, "
                        f"error_rate={payload.get('error_rate')}. Awaiting operator approval to escalate."
                    ),
                    "created_by": "daemon-triage-agent",
                },
            ),
            recommended_operator_note="Approve to log critical incident ticket and page on-call SRE.",
        )

    if event_type == "New invoice received":
        amount = float(payload.get("amount_usd", 0.0))
        limit = float(payload.get("auto_pay_limit_usd", 5000.0))
        service = str(payload.get("service_name", "billing-worker"))
        vendor = payload.get("vendor", "Unknown Vendor")
        invoice_id = payload.get("invoice_id", "INV-UNKNOWN")

        if amount > limit:
            return EventTriagePlan(
                risk_level="high",
                requires_human_approval=True,
                reasoning=(
                    f"Invoice {invoice_id} from {vendor} for ${amount:,.2f} exceeds auto-approval "
                    f"threshold (${limit:,.2f}). Auto-checking billing-worker health via MCP and "
                    "holding financial/ticket escalation in Approval Inbox."
                ),
                diagnostic_calls=[
                    ProposedToolCall(
                        tool_name="fetch_system_status",
                        arguments={"service_name": service, "include_open_incidents": True},
                    )
                ],
                gated_action=ProposedToolCall(
                    tool_name="log_incident_ticket",
                    arguments={
                        "title": f"High-value invoice approval: {invoice_id} (${amount:,.2f})",
                        "severity": "high",
                        "service_name": service,
                        "description": (
                            f"Vendor {vendor} submitted {invoice_id} for ${amount:,.2f}, exceeding "
                            f"automated limit of ${limit:,.2f}. Requires human sign-off."
                        ),
                        "created_by": "daemon-finance-guard",
                    },
                ),
                recommended_operator_note="Verify vendor PO and approve to record audit ticket & release payout.",
            )

        return EventTriagePlan(
            risk_level="low",
            requires_human_approval=False,
            reasoning=(
                f"Invoice {invoice_id} (${amount:,.2f}) is within automated limit (${limit:,.2f}). "
                "Auto-verified billing-worker status via MCP."
            ),
            diagnostic_calls=[
                ProposedToolCall(
                    tool_name="fetch_system_status",
                    arguments={"service_name": service, "include_open_incidents": False},
                )
            ],
            gated_action=None,
            recommended_operator_note="Auto-executed under low-risk policy.",
        )

    # Default / Routine daily health check
    return EventTriagePlan(
        risk_level="low",
        requires_human_approval=False,
        reasoning=(
            f"Routine event '{event_type}' classified as low-risk. "
            "Auto-executing read-only MCP system status & metrics sweep."
        ),
        diagnostic_calls=[
            ProposedToolCall(
                tool_name="fetch_system_status",
                arguments={"include_open_incidents": True},
            ),
            ProposedToolCall(
                tool_name="query_metrics_db",
                arguments={"min_latency_ms": 0.0, "limit": 10},
            ),
        ],
        gated_action=None,
        recommended_operator_note="Routine telemetry sweep completed automatically.",
    )


def _triage_with_gemini(
    event_type: str,
    source: str,
    payload: dict[str, Any],
    api_key: str,
    model_name: str = "gemini-2.5-flash",
) -> tuple[EventTriagePlan, str]:
    """Use google-genai with structured Pydantic output to triage an incoming event."""
    client = genai.Client(api_key=api_key)
    prompt = (
        "You are an autonomous 24/7 SRE & Ops Background Agent connected to an MCP server.\n"
        "Available MCP tools:\n"
        "1. query_metrics_db(service_name, min_latency_ms, limit) - read-only telemetry query\n"
        "2. fetch_system_status(service_name, include_open_incidents) - read-only health check\n"
        "3. log_incident_ticket(title, severity, service_name, description, created_by) - mutating ticket creation\n\n"
        "Policy:\n"
        "- Always run appropriate read-only diagnostic_calls first.\n"
        "- Low-risk routine checks: risk_level='low', requires_human_approval=False, gated_action=None.\n"
        "- High-risk events (latency > 400ms, error_rate > 0.02, invoice > $5000, or critical failures): "
        "risk_level='high', requires_human_approval=True, and put the mutating log_incident_ticket call in gated_action.\n\n"
        f"Incoming Event Type: {event_type}\n"
        f"Source: {source}\n"
        f"Payload JSON: {json.dumps(payload)}\n"
    )
    response = client.models.generate_content(
        model=model_name,
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=EventTriagePlan,
            temperature=0.1,
        ),
    )
    parsed = EventTriagePlan.model_validate_json(response.text)
    return parsed, f"google-genai ({model_name})"


def process_event(
    event_type: str,
    source: str,
    payload: dict[str, Any],
    api_key: str | None = None,
    model_name: str = "gemini-2.5-flash",
) -> dict[str, Any]:
    """Wake up the agent for an event, run MCP diagnostics, and gate high-risk actions."""
    _seed_event_side_effects(event_type, payload)

    resolved_key = (api_key or os.environ.get("GEMINI_API_KEY") or "").strip()
    engine_used = "deterministic-policy-engine"
    if resolved_key:
        try:
            plan, engine_used = _triage_with_gemini(
                event_type, source, payload, resolved_key, model_name=model_name
            )
        except Exception as exc:
            plan = _deterministic_triage(event_type, payload)
            engine_used = f"deterministic-fallback ({type(exc).__name__})"
    else:
        plan = _deterministic_triage(event_type, payload)

    executed_calls: list[dict[str, Any]] = []
    for call in plan.diagnostic_calls:
        res = execute_tool(call.tool_name, call.arguments)
        executed_calls.append(
            {
                "tool_name": call.tool_name,
                "arguments": call.arguments,
                "latency_ms": res["latency_ms"],
                "is_error": res["is_error"],
                "result": res["parsed_result"],
            }
        )

    status = "pending_approval" if plan.requires_human_approval and plan.gated_action else "auto_executed"
    resolved_at = None if status == "pending_approval" else _utc_now_iso()
    proposed_action = plan.gated_action.model_dump() if plan.gated_action else {}
    reasoning_full = f"[{engine_used}] {plan.reasoning}"

    with get_connection() as conn:
        cur = conn.execute(
            """
            INSERT INTO background_events
            (event_type, source, payload_json, risk_level, status, agent_reasoning,
             proposed_action_json, mcp_tool_calls_json, created_at, resolved_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                event_type,
                source,
                json.dumps(payload, indent=2),
                plan.risk_level,
                status,
                reasoning_full,
                json.dumps(proposed_action, indent=2),
                json.dumps(executed_calls, indent=2),
                _utc_now_iso(),
                resolved_at,
            ),
        )
        event_id = cur.lastrowid

    return {
        "event_id": event_id,
        "status": status,
        "risk_level": plan.risk_level,
        "engine": engine_used,
        "executed_calls": executed_calls,
        "proposed_action": proposed_action,
    }


def approve_event(event_id: int) -> dict[str, Any]:
    """Approve a pending high-risk event and execute its gated MCP tool call."""
    with get_connection() as conn:
        row = conn.execute(
            "SELECT * FROM background_events WHERE id = ?", (event_id,)
        ).fetchone()
    if not row:
        raise ValueError(f"Event {event_id} not found")
    if row["status"] != "pending_approval":
        return {"status": row["status"], "message": "Event is not pending approval."}

    proposed = json.loads(row["proposed_action_json"] or "{}")
    existing_calls = json.loads(row["mcp_tool_calls_json"] or "[]")

    if proposed.get("tool_name"):
        res = execute_tool(proposed["tool_name"], proposed.get("arguments", {}))
        existing_calls.append(
            {
                "tool_name": proposed["tool_name"],
                "arguments": proposed.get("arguments", {}),
                "latency_ms": res["latency_ms"],
                "is_error": res["is_error"],
                "result": res["parsed_result"],
                "approved_by_human": True,
            }
        )

    with get_connection() as conn:
        conn.execute(
            """
            UPDATE background_events
            SET status = 'approved', mcp_tool_calls_json = ?, resolved_at = ?
            WHERE id = ?
            """,
            (json.dumps(existing_calls, indent=2), _utc_now_iso(), event_id),
        )

    return {"event_id": event_id, "status": "approved", "executed_calls": existing_calls}


def reject_event(event_id: int, reason: str = "Rejected by human operator") -> dict[str, Any]:
    """Reject a pending high-risk event without executing the gated MCP mutation."""
    with get_connection() as conn:
        conn.execute(
            """
            UPDATE background_events
            SET status = 'rejected',
                agent_reasoning = agent_reasoning || '\n[Operator Decision] ' || ?,
                resolved_at = ?
            WHERE id = ? AND status = 'pending_approval'
            """,
            (reason, _utc_now_iso(), event_id),
        )
    return {"event_id": event_id, "status": "rejected"}


class BackgroundWatcher:
    """24/7 Background Trigger Daemon thread that simulates incoming async events."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self.interval_seconds: int = 15
        self.api_key: str = ""
        self.model_name: str = "gemini-2.5-flash"
        self.ticks: int = 0
        self.last_tick_at: str | None = None

    @property
    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self, interval_seconds: int = 15, api_key: str = "", model_name: str = "gemini-2.5-flash") -> None:
        with self._lock:
            self.interval_seconds = max(5, interval_seconds)
            self.api_key = api_key
            self.model_name = model_name
            if self.is_running:
                return
            self._stop_event.clear()
            self._thread = threading.Thread(target=self._run_loop, daemon=True, name="MCPBackgroundWatcher")
            self._thread.start()

    def stop(self) -> None:
        with self._lock:
            self._stop_event.set()
            self._thread = None

    def _run_loop(self) -> None:
        preset_keys = list(EVENT_PRESETS.keys())
        while not self._stop_event.is_set():
            chosen_key = random.choice(preset_keys)
            preset = EVENT_PRESETS[chosen_key]
            payload = dict(preset["payload"])
            if chosen_key == "Server latency spike > 400ms":
                payload["observed_latency_ms"] = round(random.uniform(415.0, 590.0), 1)
            elif chosen_key == "New invoice received":
                payload["invoice_id"] = f"INV-2026-{random.randint(1000, 9999)}"
                payload["amount_usd"] = round(random.choice([1250.0, 6840.0, 14200.0]), 2)

            try:
                process_event(
                    event_type=preset["event_type"],
                    source=preset["source"],
                    payload=payload,
                    api_key=self.api_key,
                    model_name=self.model_name,
                )
            except Exception:
                pass

            self.ticks += 1
            self.last_tick_at = _utc_now_iso()
            self._stop_event.wait(self.interval_seconds)


WATCHER = BackgroundWatcher()
