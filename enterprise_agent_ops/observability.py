"""OpenTelemetry-style Span Observability & Ragas-Style RAG Evaluation backed by SQLite."""

from __future__ import annotations

import json
import math
import os
import re
import sqlite3
import time
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any, Dict, Iterator, List, Optional

import pandas as pd
import plotly.graph_objects as go
from pydantic import BaseModel, Field

DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "agent_ops.db")

# Approximate Gemini Flash pricing per 1M tokens (USD)
COST_PER_1M_INPUT = 0.15
COST_PER_1M_OUTPUT = 0.60


def get_connection(db_path: str = DB_PATH) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_observability_db(db_path: str = DB_PATH) -> None:
    """Create spans and rag_evals tables if they do not exist."""
    conn = get_connection(db_path)
    try:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS spans (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                trace_id TEXT NOT NULL,
                span_id TEXT NOT NULL,
                parent_span_id TEXT,
                span_name TEXT NOT NULL,
                service TEXT NOT NULL,
                start_time_ms REAL NOT NULL,
                end_time_ms REAL NOT NULL,
                latency_ms REAL NOT NULL,
                tokens_in INTEGER NOT NULL DEFAULT 0,
                tokens_out INTEGER NOT NULL DEFAULT 0,
                cost_usd REAL NOT NULL DEFAULT 0.0,
                status TEXT NOT NULL DEFAULT 'OK',
                attributes_json TEXT NOT NULL DEFAULT '{}',
                created_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS rag_evals (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                trace_id TEXT NOT NULL,
                query TEXT NOT NULL,
                contexts_json TEXT NOT NULL,
                answer TEXT NOT NULL,
                context_precision REAL NOT NULL,
                faithfulness REAL NOT NULL,
                answer_relevancy REAL NOT NULL,
                overall_score REAL NOT NULL,
                eval_mode TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        conn.commit()
    finally:
        conn.close()


def estimate_cost_usd(tokens_in: int, tokens_out: int) -> float:
    return round(
        (tokens_in / 1_000_000.0) * COST_PER_1M_INPUT
        + (tokens_out / 1_000_000.0) * COST_PER_1M_OUTPUT,
        6,
    )


def log_span(
    trace_id: str,
    span_name: str,
    service: str,
    start_time_ms: float,
    end_time_ms: float,
    tokens_in: int = 0,
    tokens_out: int = 0,
    cost_usd: Optional[float] = None,
    status: str = "OK",
    parent_span_id: Optional[str] = None,
    attributes: Optional[Dict[str, Any]] = None,
    db_path: str = DB_PATH,
) -> str:
    """Persist a single OpenTelemetry-style span to SQLite."""
    init_observability_db(db_path)
    span_id = uuid.uuid4().hex[:16]
    latency_ms = max(0.01, round(end_time_ms - start_time_ms, 2))
    computed_cost = cost_usd if cost_usd is not None else estimate_cost_usd(tokens_in, tokens_out)
    created_at = datetime.now(timezone.utc).isoformat()

    conn = get_connection(db_path)
    try:
        conn.execute(
            """
            INSERT INTO spans (
                trace_id, span_id, parent_span_id, span_name, service,
                start_time_ms, end_time_ms, latency_ms, tokens_in, tokens_out,
                cost_usd, status, attributes_json, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                trace_id,
                span_id,
                parent_span_id,
                span_name,
                service,
                start_time_ms,
                end_time_ms,
                latency_ms,
                int(tokens_in),
                int(tokens_out),
                float(computed_cost),
                status,
                json.dumps(attributes or {}, default=str),
                created_at,
            ),
        )
        conn.commit()
    finally:
        conn.close()
    return span_id


@contextmanager
def trace_span(
    trace_id: str,
    span_name: str,
    service: str = "langgraph",
    parent_span_id: Optional[str] = None,
    db_path: str = DB_PATH,
) -> Iterator[Dict[str, Any]]:
    """Context manager that times a block and logs an OTel-style span."""
    meta: Dict[str, Any] = {
        "tokens_in": 0,
        "tokens_out": 0,
        "cost_usd": None,
        "status": "OK",
        "attributes": {},
    }
    start_ms = time.time() * 1000.0
    try:
        yield meta
    except Exception as exc:
        meta["status"] = f"ERROR: {type(exc).__name__}"
        meta["attributes"]["error"] = str(exc)
        raise
    finally:
        end_ms = time.time() * 1000.0
        log_span(
            trace_id=trace_id,
            span_name=span_name,
            service=service,
            start_time_ms=start_ms,
            end_time_ms=end_ms,
            tokens_in=meta.get("tokens_in", 0),
            tokens_out=meta.get("tokens_out", 0),
            cost_usd=meta.get("cost_usd"),
            status=meta.get("status", "OK"),
            parent_span_id=parent_span_id,
            attributes=meta.get("attributes", {}),
            db_path=db_path,
        )


def fetch_traces_summary(db_path: str = DB_PATH) -> pd.DataFrame:
    init_observability_db(db_path)
    conn = get_connection(db_path)
    try:
        df = pd.read_sql_query(
            """
            SELECT
                trace_id,
                COUNT(*) AS span_count,
                ROUND(MAX(end_time_ms) - MIN(start_time_ms), 2) AS wall_time_ms,
                ROUND(SUM(latency_ms), 2) AS sum_latency_ms,
                SUM(tokens_in) AS total_tokens_in,
                SUM(tokens_out) AS total_tokens_out,
                ROUND(SUM(cost_usd), 6) AS total_cost_usd,
                MAX(created_at) AS last_updated
            FROM spans
            GROUP BY trace_id
            ORDER BY last_updated DESC
            """,
            conn,
        )
    finally:
        conn.close()
    return df


def fetch_spans_for_trace(trace_id: str, db_path: str = DB_PATH) -> pd.DataFrame:
    init_observability_db(db_path)
    conn = get_connection(db_path)
    try:
        df = pd.read_sql_query(
            """
            SELECT
                id, trace_id, span_id, parent_span_id, span_name, service,
                start_time_ms, end_time_ms, latency_ms, tokens_in, tokens_out,
                cost_usd, status, attributes_json, created_at
            FROM spans
            WHERE trace_id = ?
            ORDER BY start_time_ms ASC, id ASC
            """,
            conn,
            params=(trace_id,),
        )
    finally:
        conn.close()
    return df


def build_gantt_waterfall(spans_df: pd.DataFrame) -> go.Figure:
    """Build a Plotly Gantt waterfall chart of span latencies relative to trace start."""
    fig = go.Figure()
    if spans_df.empty:
        fig.update_layout(title="No spans recorded for this trace yet.")
        return fig

    df = spans_df.copy().reset_index(drop=True)
    t0 = float(df["start_time_ms"].min())
    df["rel_start_ms"] = (df["start_time_ms"] - t0).round(2)
    df["label"] = [f"{i + 1}. {row['span_name']}" for i, row in df.iterrows()]

    service_colors = {
        "orchestrator": "#6366F1",
        "qdrant": "#10B981",
        "gemini": "#F59E0B",
        "auditor": "#EC4899",
        "eval": "#06B6D4",
    }

    # Plot in reverse order so the first span appears at the top of the waterfall
    for idx in range(len(df) - 1, -1, -1):
        row = df.iloc[idx]
        color = service_colors.get(str(row["service"]), "#3B82F6")
        hover_text = (
            f"<b>{row['span_name']}</b><br>"
            f"Service: {row['service']}<br>"
            f"Start offset: {row['rel_start_ms']:.1f} ms<br>"
            f"Duration: {row['latency_ms']:.1f} ms<br>"
            f"Tokens: {row['tokens_in']} in / {row['tokens_out']} out<br>"
            f"Cost: ${row['cost_usd']:.6f}<br>"
            f"Status: {row['status']}"
        )
        fig.add_trace(
            go.Bar(
                y=[row["label"]],
                x=[max(float(row["latency_ms"]), 1.0)],
                base=[float(row["rel_start_ms"])],
                orientation="h",
                marker=dict(color=color, line=dict(color="#1E293B", width=1)),
                name=str(row["service"]),
                text=f"{row['latency_ms']:.1f} ms",
                textposition="outside",
                hovertemplate=hover_text + "<extra></extra>",
                showlegend=False,
            )
        )

    fig.update_layout(
        title="OpenTelemetry-Style Span Latency Waterfall (ms)",
        xaxis_title="Elapsed Time from Trace Start (ms)",
        yaxis_title="Execution Span",
        barmode="overlay",
        height=max(320, 48 * len(df) + 120),
        margin=dict(l=20, r=40, t=50, b=40),
        template="plotly_dark",
    )
    return fig


class RagasScores(BaseModel):
    context_precision: float = Field(ge=0.0, le=1.0)
    faithfulness: float = Field(ge=0.0, le=1.0)
    answer_relevancy: float = Field(ge=0.0, le=1.0)
    overall_score: float = Field(ge=0.0, le=1.0)
    eval_mode: str


def _tokenize(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-zA-Z0-9]{3,}", text.lower())}


def _cosine_sim(v1: List[float], v2: List[float]) -> float:
    dot = sum(a * b for a, b in zip(v1, v2))
    n1 = math.sqrt(sum(a * a for a in v1))
    n2 = math.sqrt(sum(b * b for b in v2))
    if n1 == 0.0 or n2 == 0.0:
        return 0.0
    return max(0.0, min(1.0, dot / (n1 * n2)))


def compute_ragas_scores(
    query: str,
    contexts: List[str],
    answer: str,
    embedder: Any = None,
    gemini_client: Any = None,
    trace_id: Optional[str] = None,
    db_path: str = DB_PATH,
) -> RagasScores:
    """Compute Ragas-style Context Precision, Faithfulness, and Answer Relevancy."""
    init_observability_db(db_path)
    eval_mode = "semantic+lexical"

    # 1. Try LLM-as-judge via Gemini if available for Faithfulness & Precision, else semantic+lexical
    if gemini_client is not None and contexts and answer.strip():
        try:
            prompt = (
                "You are a strict RAG evaluation judge. Given a Query, Retrieved Contexts, and an Answer, "
                "score three metrics between 0.0 and 1.0:\n"
                "1) context_precision: fraction and ranking quality of retrieved contexts relevant to the query.\n"
                "2) faithfulness: fraction of factual claims in the answer directly supported by the contexts.\n"
                "3) answer_relevancy: how completely and directly the answer addresses the query.\n\n"
                f"Query: {query}\n\n"
                f"Contexts:\n" + "\n---\n".join(contexts[:5]) + "\n\n"
                f"Answer:\n{answer}\n\n"
                "Return JSON with keys context_precision, faithfulness, answer_relevancy."
            )

            class _JudgeOut(BaseModel):
                context_precision: float
                faithfulness: float
                answer_relevancy: float

            t_start = time.time() * 1000.0
            resp = gemini_client.models.generate_content(
                model="gemini-2.5-flash",
                contents=prompt,
                config={
                    "response_mime_type": "application/json",
                    "response_schema": _JudgeOut,
                    "temperature": 0.0,
                },
            )
            t_end = time.time() * 1000.0
            parsed = json.loads(resp.text)
            cp = max(0.0, min(1.0, float(parsed["context_precision"])))
            faith = max(0.0, min(1.0, float(parsed["faithfulness"])))
            rel = max(0.0, min(1.0, float(parsed["answer_relevancy"])))
            overall = round((cp + faith + rel) / 3.0, 4)
            eval_mode = "gemini-judge"

            if trace_id:
                usage = getattr(resp, "usage_metadata", None)
                t_in = int(getattr(usage, "prompt_token_count", 0) or 0)
                t_out = int(getattr(usage, "candidates_token_count", 0) or 0)
                log_span(
                    trace_id=trace_id,
                    span_name="Ragas_Evaluator (Gemini)",
                    service="eval",
                    start_time_ms=t_start,
                    end_time_ms=t_end,
                    tokens_in=t_in,
                    tokens_out=t_out,
                    attributes={"eval_mode": eval_mode},
                    db_path=db_path,
                )

            scores = RagasScores(
                context_precision=round(cp, 4),
                faithfulness=round(faith, 4),
                answer_relevancy=round(rel, 4),
                overall_score=overall,
                eval_mode=eval_mode,
            )
            _save_eval(trace_id or uuid.uuid4().hex[:12], query, contexts, answer, scores, db_path)
            return scores
        except Exception:
            eval_mode = "semantic+lexical-fallback"

    # Deterministic semantic + lexical Ragas-style scoring
    q_tokens = _tokenize(query)
    a_tokens = _tokenize(answer)
    ctx_union_tokens: set[str] = set()
    for c in contexts:
        ctx_union_tokens |= _tokenize(c)

    # Context Precision@k (weighted by rank)
    if not contexts:
        cp = 0.0
    else:
        weighted_hits = 0.0
        weight_sum = 0.0
        for rank, ctx in enumerate(contexts, start=1):
            c_tokens = _tokenize(ctx)
            overlap = len(q_tokens & c_tokens) / max(1, len(q_tokens))
            if embedder is not None:
                vecs = embedder.encode([query, ctx])
                sem = _cosine_sim(vecs[0].tolist(), vecs[1].tolist())
                rel_i = 0.65 * sem + 0.35 * min(1.0, overlap * 1.5)
            else:
                rel_i = min(1.0, overlap * 1.8)
            weight = 1.0 / rank
            weighted_hits += weight * rel_i
            weight_sum += weight
        cp = max(0.0, min(1.0, weighted_hits / max(1e-9, weight_sum)))

    # Faithfulness (sentence-level grounding against combined context)
    sentences = [s.strip() for s in re.split(r"[.!?]+", answer) if len(s.strip()) > 12]
    if not sentences or not contexts:
        faith = 0.0 if not contexts else 0.5
    else:
        supported = 0.0
        combined_ctx = " ".join(contexts)
        for sent in sentences:
            s_tokens = _tokenize(sent)
            if not s_tokens:
                continue
            lex_ratio = len(s_tokens & ctx_union_tokens) / len(s_tokens)
            if embedder is not None:
                vecs = embedder.encode([sent, combined_ctx])
                sem = _cosine_sim(vecs[0].tolist(), vecs[1].tolist())
                score = 0.55 * sem + 0.45 * lex_ratio
            else:
                score = lex_ratio
            supported += min(1.0, score * 1.15)
        faith = max(0.0, min(1.0, supported / max(1, len(sentences))))

    # Answer Relevancy
    if not answer.strip():
        rel = 0.0
    else:
        lex_rel = len(q_tokens & a_tokens) / max(1, len(q_tokens))
        if embedder is not None:
            vecs = embedder.encode([query, answer])
            sem = _cosine_sim(vecs[0].tolist(), vecs[1].tolist())
            rel = max(0.0, min(1.0, 0.7 * sem + 0.3 * min(1.0, lex_rel * 1.5)))
        else:
            rel = max(0.0, min(1.0, lex_rel * 1.5))

    overall = round((cp + faith + rel) / 3.0, 4)
    scores = RagasScores(
        context_precision=round(cp, 4),
        faithfulness=round(faith, 4),
        answer_relevancy=round(rel, 4),
        overall_score=overall,
        eval_mode=eval_mode,
    )
    _save_eval(trace_id or uuid.uuid4().hex[:12], query, contexts, answer, scores, db_path)
    return scores


def _save_eval(
    trace_id: str,
    query: str,
    contexts: List[str],
    answer: str,
    scores: RagasScores,
    db_path: str = DB_PATH,
) -> None:
    conn = get_connection(db_path)
    try:
        conn.execute(
            """
            INSERT INTO rag_evals (
                trace_id, query, contexts_json, answer,
                context_precision, faithfulness, answer_relevancy,
                overall_score, eval_mode, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                trace_id,
                query,
                json.dumps(contexts),
                answer,
                scores.context_precision,
                scores.faithfulness,
                scores.answer_relevancy,
                scores.overall_score,
                scores.eval_mode,
                datetime.now(timezone.utc).isoformat(),
            ),
        )
        conn.commit()
    finally:
        conn.close()


def fetch_rag_evals(db_path: str = DB_PATH) -> pd.DataFrame:
    init_observability_db(db_path)
    conn = get_connection(db_path)
    try:
        df = pd.read_sql_query(
            """
            SELECT
                id, trace_id, query, context_precision, faithfulness,
                answer_relevancy, overall_score, eval_mode, created_at
            FROM rag_evals
            ORDER BY id DESC
            """,
            conn,
        )
    finally:
        conn.close()
    return df
