from __future__ import annotations

from datetime import datetime, timedelta
import os
from pathlib import Path
import sqlite3
import time
from typing import Any

import numpy as np
import pandas as pd
import requests


BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "mlops_telemetry.db"
OLLAMA_BASE = "http://localhost:11434"


def init_telemetry_db(db_path: Path = DB_PATH) -> None:
    """Create and seed mlops_telemetry.db with baseline observability rows if empty."""
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS inference_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                route TEXT NOT NULL,
                model_name TEXT NOT NULL,
                prompt_preview TEXT NOT NULL,
                latency_ms REAL NOT NULL,
                token_count INTEGER NOT NULL,
                est_cloud_cost_usd REAL NOT NULL,
                actual_cost_usd REAL NOT NULL,
                status_code INTEGER NOT NULL
            )
            """
        )
        count = conn.execute("SELECT COUNT(*) FROM inference_logs").fetchone()[0]
        if count == 0:
            rng = np.random.default_rng(42)
            base_t = datetime.now() - timedelta(hours=6)
            seed_rows = []
            for i in range(40):
                ts = (base_t + timedelta(minutes=i * 8)).strftime("%Y-%m-%d %H:%M:%S")
                is_local = (i % 3 != 0)
                if is_local:
                    route = "LOCAL_OLLAMA"
                    model = str(rng.choice(["qwen2.5:7b", "llama3.2:3b"]))
                    lat = round(float(rng.uniform(110, 340)), 2)
                    toks = int(rng.integers(120, 480))
                    est_cloud = round((toks / 1_000_000) * 0.60, 6)
                    actual = 0.0
                    status = 200
                else:
                    route = "CLOUD_GEMINI"
                    model = "gemini-2.5-flash"
                    status = int(rng.choice([200, 200, 200, 200, 429, 503]))
                    lat = round(float(rng.uniform(380, 920) if status == 200 else rng.uniform(1100, 1850)), 2)
                    toks = int(rng.integers(150, 520))
                    est_cloud = round((toks / 1_000_000) * 0.60, 6)
                    actual = est_cloud if status == 200 else 0.0
                seed_rows.append(
                    (ts, route, model, f"Telemetry sample request #{i+1}", lat, toks, est_cloud, actual, status)
                )
            conn.executemany(
                """
                INSERT INTO inference_logs
                (timestamp, route, model_name, prompt_preview, latency_ms, token_count, est_cloud_cost_usd, actual_cost_usd, status_code)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                seed_rows,
            )


def check_ollama_status() -> dict[str, Any]:
    """Probe http://localhost:11434/api/tags for local open-weight models."""
    try:
        resp = requests.get(f"{OLLAMA_BASE}/api/tags", timeout=1.5)
        if resp.status_code == 200:
            models = [m.get("name", "") for m in resp.json().get("models", []) if m.get("name")]
            return {"running": True, "models": models, "error": None}
        return {"running": False, "models": [], "error": f"HTTP {resp.status_code}"}
    except Exception as exc:
        return {"running": False, "models": [], "error": str(exc)}


def log_inference_event(
    route: str,
    model_name: str,
    prompt: str,
    latency_ms: float,
    token_count: int,
    status_code: int,
    db_path: Path = DB_PATH,
) -> None:
    """Persist an inference telemetry event into mlops_telemetry.db."""
    est_cloud = round((token_count / 1_000_000) * 0.60, 6)
    actual_cost = 0.0 if route.startswith("LOCAL") or status_code != 200 else est_cloud
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            INSERT INTO inference_logs
            (timestamp, route, model_name, prompt_preview, latency_ms, token_count, est_cloud_cost_usd, actual_cost_usd, status_code)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (ts, route, model_name, prompt[:80], round(latency_ms, 2), int(token_count), est_cloud, actual_cost, int(status_code)),
        )


def route_inference(
    prompt: str,
    prefer_local: bool = True,
    local_model: str = "qwen2.5:7b",
    gemini_api_key: str = "",
) -> dict[str, Any]:
    """
    Hybrid Auto-Router:
    1. If prefer_local and Ollama is running -> call local Ollama ($0.00).
    2. Else if gemini_api_key is valid -> call Gemini 2.5 Flash.
    3. Else -> clean Simulated Hybrid Router response so app & API work seamlessly offline.
    """
    init_telemetry_db()
    t0 = time.perf_counter()
    ollama_info = check_ollama_status()

    if prefer_local and ollama_info["running"] and ollama_info["models"]:
        chosen = local_model if local_model in ollama_info["models"] else ollama_info["models"][0]
        try:
            r = requests.post(
                f"{OLLAMA_BASE}/api/generate",
                json={"model": chosen, "prompt": prompt, "stream": False},
                timeout=30,
            )
            lat_ms = (time.perf_counter() - t0) * 1000.0
            if r.status_code == 200:
                data = r.json()
                text = data.get("response", "")
                toks = int(data.get("eval_count", max(1, len(text.split()) * 1.3)))
                log_inference_event("LOCAL_OLLAMA", chosen, prompt, lat_ms, toks, 200)
                return {
                    "route": "LOCAL_OLLAMA",
                    "model": chosen,
                    "status_code": 200,
                    "latency_ms": round(lat_ms, 2),
                    "token_count": toks,
                    "actual_cost_usd": 0.0,
                    "response": text,
                }
        except Exception:
            pass

    if gemini_api_key.strip():
        try:
            from google import genai

            client = genai.Client(api_key=gemini_api_key.strip())
            resp = client.models.generate_content(model="gemini-2.5-flash", contents=prompt)
            lat_ms = (time.perf_counter() - t0) * 1000.0
            text = resp.text or ""
            toks = max(1, int(len(text.split()) * 1.3))
            log_inference_event("CLOUD_GEMINI", "gemini-2.5-flash", prompt, lat_ms, toks, 200)
            return {
                "route": "CLOUD_GEMINI",
                "model": "gemini-2.5-flash",
                "status_code": 200,
                "latency_ms": round(lat_ms, 2),
                "token_count": toks,
                "actual_cost_usd": round((toks / 1_000_000) * 0.60, 6),
                "response": text,
            }
        except Exception as exc:
            lat_ms = (time.perf_counter() - t0) * 1000.0
            code = 429 if "429" in str(exc) else (503 if "503" in str(exc) else 500)
            log_inference_event("CLOUD_GEMINI", "gemini-2.5-flash", prompt, lat_ms, 0, code)

    # Clean fallback response (zero crash when Ollama isn't installed or no API key)
    time.sleep(0.05)
    lat_ms = (time.perf_counter() - t0) * 1000.0
    fallback_text = (
        f"[Hybrid Router Fallback] Processed prompt '{prompt[:60]}...' via local policy simulator. "
        "Install Ollama (`winget install Ollama.Ollama`) + `ollama pull qwen2.5:7b` for live $0.00 local weights."
    )
    toks = int(len(fallback_text.split()) * 1.3)
    log_inference_event("LOCAL_FALLBACK", "qwen2.5:7b-sim", prompt, lat_ms, toks, 200)
    return {
        "route": "LOCAL_FALLBACK",
        "model": "qwen2.5:7b-sim",
        "status_code": 200,
        "latency_ms": round(lat_ms, 2),
        "token_count": toks,
        "actual_cost_usd": 0.0,
        "response": fallback_text,
    }


def load_telemetry_df(db_path: Path = DB_PATH) -> pd.DataFrame:
    init_telemetry_db(db_path)
    with sqlite3.connect(db_path) as conn:
        return pd.read_sql_query("SELECT * FROM inference_logs ORDER BY id DESC", conn)
