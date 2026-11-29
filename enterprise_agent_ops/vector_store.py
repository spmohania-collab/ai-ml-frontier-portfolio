"""Persistent Local Qdrant Vector Database with Metadata Filtering."""

from __future__ import annotations

import os
import uuid
from typing import Any, Dict, List, Optional

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchAny,
    PointStruct,
    Range,
    VectorParams,
)
from sentence_transformers import SentenceTransformer

QDRANT_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "qdrant_storage")
COLLECTION_NAME = "enterprise_technical_corpus"
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"

DEPARTMENTS = ["Engineering", "Security", "Finance", "Legal", "Platform_Ops"]
CLEARANCES = ["PUBLIC", "INTERNAL", "CONFIDENTIAL", "RESTRICTED"]
YEARS = [2023, 2024, 2025, 2026]

SEED_CORPUS: List[Dict[str, Any]] = [
    {
        "id": 1001,
        "title": "Zero-Trust Service Mesh & mTLS Architecture",
        "department": "Security",
        "year": 2025,
        "clearance": "CONFIDENTIAL",
        "text": (
            "All east-west microservice traffic in production Kubernetes clusters must enforce strict mTLS "
            "using SPIFFE/SPIRE identities with 1-hour X.509 certificate rotation. Unencrypted HTTP fallback "
            "is prohibited across namespace boundaries, and Envoy sidecars must reject TLS < 1.3."
        ),
    },
    {
        "id": 1002,
        "title": "LangGraph Cyclic Orchestration & Checkpointing Standard",
        "department": "Engineering",
        "year": 2026,
        "clearance": "INTERNAL",
        "text": (
            "Enterprise multi-agent workflows use LangGraph StateGraph with deterministic SQLite or Postgres "
            "checkpointing. Quality_Auditor nodes must enforce a minimum confidence threshold of 0.85 before "
            "routing to Finalizer; otherwise conditional edges route back to Researcher with structured critique."
        ),
    },
    {
        "id": 1003,
        "title": "Qdrant Vector Indexing & HNSW Tuning Guide",
        "department": "Engineering",
        "year": 2025,
        "clearance": "INTERNAL",
        "text": (
            "Local persistent Qdrant collections store 384-dimensional all-MiniLM-L6-v2 embeddings with Cosine "
            "similarity. For metadata-filtered RAG, payload indexes on department, year, and clearance prevent "
            "full-scan degradation and guarantee sub-20ms p99 retrieval latency."
        ),
    },
    {
        "id": 1004,
        "title": "AI Inference FinOps & Token Budget Policy",
        "department": "Finance",
        "year": 2026,
        "clearance": "INTERNAL",
        "text": (
            "Every LLM call must emit OpenTelemetry-style spans capturing tokens_in, tokens_out, latency_ms, "
            "and cost_usd to the central telemetry SQLite/warehouse sink. Production pipelines default to "
            "Gemini 2.5 Flash for high-throughput synthesis and cap cyclic agent retries at 3 iterations."
        ),
    },
    {
        "id": 1005,
        "title": "SOC2 Type II Audit Logging & Data Retention",
        "department": "Legal",
        "year": 2024,
        "clearance": "CONFIDENTIAL",
        "text": (
            "Compliance mandates immutable audit trails of agent state transitions and retrieval contexts for "
            "365 days. Restricted PII must be redacted prior to external LLM transmission, and checkpoint "
            "snapshots must preserve thread_id lineage for regulatory replay."
        ),
    },
    {
        "id": 1006,
        "title": "Kubernetes Multi-Region Failover Runbook",
        "department": "Platform_Ops",
        "year": 2025,
        "clearance": "INTERNAL",
        "text": (
            "Active-active regional clusters replicate stateful workloads asynchronously with an RPO of 15 seconds "
            "and RTO under 2 minutes. Automated health probes trigger BGP/DNS traffic draining when p95 API "
            "latency exceeds 800ms for three consecutive 30-second windows."
        ),
    },
    {
        "id": 1007,
        "title": "KMS Envelope Encryption & Key Rotation Protocol",
        "department": "Security",
        "year": 2026,
        "clearance": "RESTRICTED",
        "text": (
            "Customer-managed data encryption keys (DEKs) are wrapped by hardware-backed KEKs in Cloud HSM. "
            "Automated key rotation runs every 90 days; emergency revocation invalidates active JWT signing "
            "keys within 60 seconds across all edge gateways."
        ),
    },
    {
        "id": 1008,
        "title": "RAG Evaluation Framework (Ragas Metrics Spec)",
        "department": "Engineering",
        "year": 2026,
        "clearance": "PUBLIC",
        "text": (
            "Enterprise RAG pipelines are evaluated continuously on three core Ragas dimensions: Context Precision "
            "(signal-to-noise ratio of top-k chunks), Faithfulness (claim grounding without hallucination), and "
            "Answer Relevancy (alignment with user intent). Minimum release gate is 0.80 overall."
        ),
    },
    {
        "id": 1009,
        "title": "EU AI Act & Generative Model Governance",
        "department": "Legal",
        "year": 2025,
        "clearance": "CONFIDENTIAL",
        "text": (
            "High-impact automated decision systems require human-in-the-loop checkpoints, transparent confidence "
            "scoring, and documented model cards. Vendor APIs must contractually guarantee zero training on "
            "enterprise prompt and context payloads."
        ),
    },
    {
        "id": 1010,
        "title": "Cloud Egress & Vector Storage Cost Optimization",
        "department": "Finance",
        "year": 2024,
        "clearance": "INTERNAL",
        "text": (
            "Co-locating Qdrant vector storage with inference workers eliminates cross-AZ egress fees, saving "
            "approximately 28% on monthly infrastructure spend. Scalar quantization (int8) reduces RAM footprint "
            "by 4x with less than 1% recall@10 loss."
        ),
    },
    {
        "id": 1011,
        "title": "OpenTelemetry Distributed Tracing Conventions",
        "department": "Platform_Ops",
        "year": 2026,
        "clearance": "PUBLIC",
        "text": (
            "All agentic microservices propagate W3C traceparent headers. Root spans cover the end-to-end graph "
            "invocation while child spans instrument vector retrieval, LLM generation, and quality auditing "
            "for Gantt waterfall bottleneck analysis."
        ),
    },
    {
        "id": 1012,
        "title": "Prompt Injection & Indirect Context Sanitization",
        "department": "Security",
        "year": 2026,
        "clearance": "RESTRICTED",
        "text": (
            "Retrieved vector documents are treated as untrusted data and wrapped in XML delimiters before "
            "passing to Analyst or Synthesizer prompts. Canary token detectors monitor output streams for "
            "system-prompt exfiltration attempts."
        ),
    },
]


def load_embedder() -> SentenceTransformer:
    return SentenceTransformer(EMBEDDING_MODEL_NAME)


def get_qdrant_client(path: str = QDRANT_PATH) -> QdrantClient:
    os.makedirs(path, exist_ok=True)
    return QdrantClient(path=path)


def ensure_corpus_indexed(
    client: QdrantClient,
    embedder: SentenceTransformer,
    collection_name: str = COLLECTION_NAME,
    force_reindex: bool = False,
) -> int:
    """Create the persistent Qdrant collection and index the seed corpus if empty."""
    exists = client.collection_exists(collection_name)
    if exists and force_reindex:
        client.delete_collection(collection_name)
        exists = False

    if not exists:
        dim = embedder.get_sentence_embedding_dimension() or 384
        client.create_collection(
            collection_name=collection_name,
            vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
        )

    count_res = client.count(collection_name=collection_name)
    if count_res.count == 0:
        texts = [f"{doc['title']}. {doc['text']}" for doc in SEED_CORPUS]
        vectors = embedder.encode(texts, normalize_embeddings=True)
        points = [
            PointStruct(
                id=doc["id"],
                vector=vec.tolist(),
                payload={
                    "title": doc["title"],
                    "department": doc["department"],
                    "year": doc["year"],
                    "clearance": doc["clearance"],
                    "text": doc["text"],
                },
            )
            for doc, vec in zip(SEED_CORPUS, vectors)
        ]
        client.upsert(collection_name=collection_name, points=points)
        return len(points)
    return count_res.count


def upsert_document(
    client: QdrantClient,
    embedder: SentenceTransformer,
    title: str,
    department: str,
    year: int,
    clearance: str,
    text: str,
    collection_name: str = COLLECTION_NAME,
) -> int:
    """Index a new custom document into the persistent Qdrant collection."""
    doc_id = int(uuid.uuid4().int % 1_000_000_000)
    vec = embedder.encode([f"{title}. {text}"], normalize_embeddings=True)[0]
    client.upsert(
        collection_name=collection_name,
        points=[
            PointStruct(
                id=doc_id,
                vector=vec.tolist(),
                payload={
                    "title": title,
                    "department": department,
                    "year": int(year),
                    "clearance": clearance,
                    "text": text,
                },
            )
        ],
    )
    return doc_id


def build_metadata_filter(
    departments: Optional[List[str]] = None,
    clearances: Optional[List[str]] = None,
    year_min: Optional[int] = None,
    year_max: Optional[int] = None,
) -> Optional[Filter]:
    """Build a Qdrant Filter from department, clearance, and year range."""
    must_conditions: List[FieldCondition] = []
    if departments:
        must_conditions.append(
            FieldCondition(key="department", match=MatchAny(any=departments))
        )
    if clearances:
        must_conditions.append(
            FieldCondition(key="clearance", match=MatchAny(any=clearances))
        )
    if year_min is not None or year_max is not None:
        must_conditions.append(
            FieldCondition(
                key="year",
                range=Range(
                    gte=float(year_min) if year_min is not None else None,
                    lte=float(year_max) if year_max is not None else None,
                ),
            )
        )
    if not must_conditions:
        return None
    return Filter(must=must_conditions)


def search_corpus(
    client: QdrantClient,
    embedder: SentenceTransformer,
    query: str,
    departments: Optional[List[str]] = None,
    clearances: Optional[List[str]] = None,
    year_min: Optional[int] = None,
    year_max: Optional[int] = None,
    top_k: int = 5,
    collection_name: str = COLLECTION_NAME,
) -> List[Dict[str, Any]]:
    """Run metadata-filtered semantic vector search on Qdrant."""
    ensure_corpus_indexed(client, embedder, collection_name=collection_name)
    query_vec = embedder.encode([query], normalize_embeddings=True)[0].tolist()
    q_filter = build_metadata_filter(
        departments=departments,
        clearances=clearances,
        year_min=year_min,
        year_max=year_max,
    )
    response = client.query_points(
        collection_name=collection_name,
        query=query_vec,
        query_filter=q_filter,
        limit=top_k,
        with_payload=True,
    )
    results: List[Dict[str, Any]] = []
    for pt in response.points:
        payload = pt.payload or {}
        results.append(
            {
                "id": pt.id,
                "score": round(float(pt.score), 4),
                "title": payload.get("title", "Untitled"),
                "department": payload.get("department", "Unknown"),
                "year": payload.get("year", 0),
                "clearance": payload.get("clearance", "INTERNAL"),
                "text": payload.get("text", ""),
            }
        )
    return results


def list_all_documents(
    client: QdrantClient,
    collection_name: str = COLLECTION_NAME,
    limit: int = 100,
) -> List[Dict[str, Any]]:
    """Scroll all documents in the persistent Qdrant collection."""
    if not client.collection_exists(collection_name):
        return []
    records, _ = client.scroll(
        collection_name=collection_name,
        limit=limit,
        with_payload=True,
    )
    docs: List[Dict[str, Any]] = []
    for rec in records:
        p = rec.payload or {}
        docs.append(
            {
                "id": rec.id,
                "title": p.get("title", ""),
                "department": p.get("department", ""),
                "year": p.get("year", 0),
                "clearance": p.get("clearance", ""),
                "text": p.get("text", ""),
            }
        )
    return sorted(docs, key=lambda d: str(d["id"]))
