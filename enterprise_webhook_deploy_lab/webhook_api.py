"""Embedded FastAPI Webhook Receiver for Enterprise Webhook DAG Engine."""

from __future__ import annotations

import socket
import threading
import time
from typing import Any, Callable

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import uvicorn


class WebhookPayload(BaseModel):
    event_id: str | None = None
    source: str = "api_webhook"
    contact_name: str = "API User"
    email: str = "user@example.com"
    company: str = "Example Corp"
    arr_estimate_usd: float = Field(default=0.0, ge=0.0)
    message: str = ""


def port_open(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.3)
        return sock.connect_ex(("127.0.0.1", port)) == 0


def start_webhook_server(port: int, pipeline_fn: Callable[[dict[str, Any]], dict[str, Any]]) -> bool:
    """Start FastAPI webhook receiver in a background daemon thread."""
    if port_open(port):
        return True

    api = FastAPI(title="Enterprise Webhook DAG Receiver", version="1.0.0")

    @api.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "service": "enterprise_webhook_dag"}

    @api.post("/webhook/ingest")
    def ingest_webhook(payload: WebhookPayload) -> dict[str, Any]:
        try:
            return pipeline_fn(payload.model_dump())
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    def _serve() -> None:
        uvicorn.run(api, host="127.0.0.1", port=port, log_level="warning")

    thread = threading.Thread(target=_serve, daemon=True)
    thread.start()
    for _ in range(25):
        if port_open(port):
            return True
        time.sleep(0.1)
    return port_open(port)
