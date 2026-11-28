from __future__ import annotations

import json
import sqlite3
from datetime import datetime
from pathlib import Path

from mcp.server.mcpserver import MCPServer


BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "ops_telemetry.db"

mcp = MCPServer("OpsTelemetryMCP")


def init_db(db_path: Path = DB_PATH) -> None:
    """Create and seed ops_telemetry.db if empty."""
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS service_metrics (
                service_name TEXT PRIMARY KEY,
                p95_latency_ms REAL NOT NULL,
                error_rate_pct REAL NOT NULL,
                cpu_pct REAL NOT NULL,
                status TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS incident_tickets (
                ticket_id INTEGER PRIMARY KEY AUTOINCREMENT,
                service_name TEXT NOT NULL,
                severity TEXT NOT NULL,
                summary TEXT NOT NULL,
                status TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS invoices (
                invoice_id TEXT PRIMARY KEY,
                vendor TEXT NOT NULL,
                amount_usd REAL NOT NULL,
                risk_level TEXT NOT NULL,
                approval_status TEXT NOT NULL,
                received_at TEXT NOT NULL
            )
            """
        )

        count = conn.execute("SELECT COUNT(*) FROM service_metrics").fetchone()[0]
        if count == 0:
            now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            conn.executemany(
                "INSERT INTO service_metrics VALUES (?, ?, ?, ?, ?, ?)",
                [
                    ("api-gateway", 142.5, 0.18, 48.0, "HEALTHY", now),
                    ("checkout-service", 438.2, 1.85, 84.5, "DEGRADED", now),
                    ("auth-service", 88.4, 0.05, 31.2, "HEALTHY", now),
                    ("etl-worker", 215.0, 0.40, 62.0, "HEALTHY", now),
                ],
            )
            conn.executemany(
                "INSERT INTO incident_tickets (service_name, severity, summary, status, created_at) VALUES (?, ?, ?, ?, ?)",
                [
                    ("checkout-service", "HIGH", "Elevated p95 latency (>400ms) on payment webhook", "OPEN", now),
                    ("etl-worker", "LOW", "Scheduled nightly vacuum completed with 2s lag", "RESOLVED", now),
                ],
            )
            conn.executemany(
                "INSERT INTO invoices VALUES (?, ?, ?, ?, ?, ?)",
                [
                    ("INV-9041", "CloudInfra GPU Cluster", 14800.00, "HIGH", "PENDING_APPROVAL", now),
                    ("INV-9042", "SendGrid Transactional", 240.00, "LOW", "AUTO_APPROVED", now),
                ],
            )


init_db()


@mcp.tool()
def query_metrics_db(sql: str) -> str:
    """Execute a read-only SELECT SQL query against ops_telemetry.db and return JSON rows."""
    cleaned = sql.strip().lstrip("(")
    if not cleaned.upper().startswith("SELECT"):
        return json.dumps({"error": "Only read-only SELECT queries are permitted."})
    try:
        with sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True) as conn:
            conn.row_factory = sqlite3.Row
            rows = [dict(r) for r in conn.execute(sql).fetchall()]
        return json.dumps({"row_count": len(rows), "rows": rows[:50]}, indent=2)
    except Exception as exc:
        return json.dumps({"error": str(exc)})


@mcp.tool()
def log_incident_ticket(service_name: str, severity: str, summary: str) -> str:
    """Create a new incident ticket in ops_telemetry.db and return the created ticket record."""
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    sev = severity.upper() if severity.upper() in {"LOW", "MEDIUM", "HIGH", "CRITICAL"} else "MEDIUM"
    with sqlite3.connect(DB_PATH) as conn:
        cur = conn.execute(
            "INSERT INTO incident_tickets (service_name, severity, summary, status, created_at) VALUES (?, ?, ?, 'OPEN', ?)",
            (service_name, sev, summary, now),
        )
        ticket_id = cur.lastrowid
    return json.dumps(
        {
            "ticket_id": ticket_id,
            "service_name": service_name,
            "severity": sev,
            "summary": summary,
            "status": "OPEN",
            "created_at": now,
        },
        indent=2,
    )


@mcp.tool()
def fetch_system_status() -> str:
    """Fetch live service health metrics, open incident count, and pending invoices from ops_telemetry.db."""
    with sqlite3.connect(DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        services = [dict(r) for r in conn.execute("SELECT * FROM service_metrics ORDER BY p95_latency_ms DESC").fetchall()]
        open_tickets = conn.execute("SELECT COUNT(*) FROM incident_tickets WHERE status = 'OPEN'").fetchone()[0]
        pending_invoices = conn.execute("SELECT COUNT(*) FROM invoices WHERE approval_status = 'PENDING_APPROVAL'").fetchone()[0]
    return json.dumps(
        {
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "open_incidents": open_tickets,
            "pending_invoices": pending_invoices,
            "services": services,
        },
        indent=2,
    )


if __name__ == "__main__":
    mcp.run(transport="stdio")
