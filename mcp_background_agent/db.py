"""SQLite persistence layer for the MCP Server & 24/7 Background Agent Cockpit."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

DB_PATH = Path(__file__).resolve().parent / "cockpit.db"


def get_connection(db_path: Path = DB_PATH) -> sqlite3.Connection:
    """Return a SQLite connection with row_factory set to sqlite3.Row."""
    conn = sqlite3.connect(str(db_path), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    return conn


def _utc_now_iso(offset_minutes: int = 0) -> str:
    dt = datetime.now(timezone.utc) + timedelta(minutes=offset_minutes)
    return dt.isoformat(timespec="seconds")


def init_db(db_path: Path = DB_PATH) -> None:
    """Create tables if needed and seed initial telemetry data if empty."""
    with get_connection(db_path) as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS system_metrics (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                service_name TEXT NOT NULL,
                latency_ms REAL NOT NULL,
                cpu_pct REAL NOT NULL,
                memory_pct REAL NOT NULL,
                error_rate REAL NOT NULL,
                status TEXT NOT NULL,
                recorded_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS incident_tickets (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ticket_key TEXT UNIQUE NOT NULL,
                title TEXT NOT NULL,
                severity TEXT NOT NULL,
                service_name TEXT NOT NULL,
                description TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'open',
                created_by TEXT NOT NULL DEFAULT 'mcp-agent',
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS service_health (
                service_name TEXT PRIMARY KEY,
                region TEXT NOT NULL,
                uptime_pct REAL NOT NULL,
                active_instances INTEGER NOT NULL,
                last_heartbeat TEXT NOT NULL,
                health_state TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS background_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                event_type TEXT NOT NULL,
                source TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                risk_level TEXT NOT NULL,
                status TEXT NOT NULL,
                agent_reasoning TEXT NOT NULL,
                proposed_action_json TEXT NOT NULL,
                mcp_tool_calls_json TEXT NOT NULL,
                created_at TEXT NOT NULL,
                resolved_at TEXT
            );

            CREATE TABLE IF NOT EXISTS protocol_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                direction TEXT NOT NULL,
                method TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                latency_ms REAL NOT NULL,
                created_at TEXT NOT NULL
            );
            """
        )

        # Seed service_health if empty
        count = conn.execute("SELECT COUNT(*) FROM service_health").fetchone()[0]
        if count == 0:
            services = [
                ("api-gateway", "us-east-1", 99.98, 6, _utc_now_iso(-1), "healthy"),
                ("auth-service", "us-east-1", 99.95, 4, _utc_now_iso(-1), "healthy"),
                ("billing-worker", "us-west-2", 99.82, 3, _utc_now_iso(-2), "degraded"),
                ("vector-index", "eu-west-1", 99.99, 5, _utc_now_iso(0), "healthy"),
                ("telemetry-ingestor", "us-east-1", 99.91, 4, _utc_now_iso(-1), "healthy"),
            ]
            conn.executemany(
                """
                INSERT INTO service_health
                (service_name, region, uptime_pct, active_instances, last_heartbeat, health_state)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                services,
            )

        # Seed system_metrics if empty
        metrics_count = conn.execute("SELECT COUNT(*) FROM system_metrics").fetchone()[0]
        if metrics_count == 0:
            seed_metrics = [
                ("api-gateway", 118.4, 42.1, 58.3, 0.002, "ok", _utc_now_iso(-30)),
                ("api-gateway", 142.7, 48.9, 60.1, 0.004, "ok", _utc_now_iso(-20)),
                ("api-gateway", 438.2, 84.5, 76.2, 0.031, "warning", _utc_now_iso(-10)),
                ("auth-service", 64.2, 29.4, 44.0, 0.001, "ok", _utc_now_iso(-25)),
                ("auth-service", 71.8, 31.0, 45.2, 0.001, "ok", _utc_now_iso(-15)),
                ("billing-worker", 285.0, 67.3, 71.5, 0.015, "warning", _utc_now_iso(-12)),
                ("billing-worker", 462.9, 88.1, 82.4, 0.042, "critical", _utc_now_iso(-4)),
                ("vector-index", 48.5, 36.7, 63.8, 0.000, "ok", _utc_now_iso(-8)),
                ("telemetry-ingestor", 95.3, 51.2, 54.6, 0.003, "ok", _utc_now_iso(-5)),
            ]
            conn.executemany(
                """
                INSERT INTO system_metrics
                (service_name, latency_ms, cpu_pct, memory_pct, error_rate, status, recorded_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                seed_metrics,
            )

        # Seed incident_tickets if empty
        tickets_count = conn.execute("SELECT COUNT(*) FROM incident_tickets").fetchone()[0]
        if tickets_count == 0:
            seed_tickets = [
                (
                    "INC-1001",
                    "Elevated tail latency on billing-worker",
                    "medium",
                    "billing-worker",
                    "P95 latency exceeded 280ms during batch invoice reconciliation.",
                    "open",
                    "system-monitor",
                    _utc_now_iso(-45),
                ),
                (
                    "INC-1002",
                    "Scheduled TLS cert rotation check",
                    "low",
                    "api-gateway",
                    "Automated pre-expiry verification completed with 24 days remaining.",
                    "resolved",
                    "routine-cron",
                    _utc_now_iso(-180),
                ),
            ]
            conn.executemany(
                """
                INSERT INTO incident_tickets
                (ticket_key, title, severity, service_name, description, status, created_by, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                seed_tickets,
            )


def log_protocol_message(
    direction: str,
    method: str,
    payload: dict[str, Any],
    latency_ms: float,
    db_path: Path = DB_PATH,
) -> None:
    """Persist a JSON-RPC protocol message for inspection in the cockpit."""
    with get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT INTO protocol_logs (direction, method, payload_json, latency_ms, created_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (direction, method, json.dumps(payload, indent=2), round(latency_ms, 2), _utc_now_iso()),
        )


def next_ticket_key(conn: sqlite3.Connection) -> str:
    """Generate the next sequential INC-XXXX key."""
    row = conn.execute("SELECT MAX(id) AS max_id FROM incident_tickets").fetchone()
    next_num = 1001 + (row["max_id"] or 0)
    return f"INC-{next_num}"
