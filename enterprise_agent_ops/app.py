"""Enterprise Agentic Orchestration, Vector DB & Observability Lab."""

from __future__ import annotations

import os
import time
import uuid
from typing import Any, Optional

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from google import genai

from observability import (
    DB_PATH,
    build_gantt_waterfall,
    compute_ragas_scores,
    fetch_rag_evals,
    fetch_spans_for_trace,
    fetch_traces_summary,
    init_observability_db,
    log_span,
)
from orchestrator import (
    CHECKPOINT_DB_PATH,
    CONFIDENCE_THRESHOLD,
    build_agent_graph,
    get_checkpoint_saver,
    inspect_thread_checkpoints,
    run_orchestration,
)
from vector_store import (
    CLEARANCES,
    COLLECTION_NAME,
    DEPARTMENTS,
    QDRANT_PATH,
    ensure_corpus_indexed,
    get_qdrant_client,
    list_all_documents,
    load_embedder,
    search_corpus,
    upsert_document,
)

st.set_page_config(
    page_title="Enterprise Agentic Ops Lab",
    page_icon="🛰️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Cached singletons (prevents Qdrant local file-lock collisions across reruns)
# ---------------------------------------------------------------------------

@st.cache_resource(show_spinner="Loading SentenceTransformer (all-MiniLM-L6-v2)...")
def cached_embedder():
    return load_embedder()


@st.cache_resource(show_spinner="Connecting to persistent Qdrant storage...")
def cached_qdrant():
    return get_qdrant_client(QDRANT_PATH)


@st.cache_resource
def cached_checkpointer():
    return get_checkpoint_saver(CHECKPOINT_DB_PATH)


def get_gemini_client(api_key: Optional[str]) -> Optional[Any]:
    key = (api_key or os.environ.get("GEMINI_API_KEY", "")).strip()
    if not key:
        return None
    try:
        return genai.Client(api_key=key)
    except Exception:
        return None


# Initialize databases & vector index
init_observability_db(DB_PATH)
embedder = cached_embedder()
qdrant_client = cached_qdrant()
checkpointer = cached_checkpointer()
indexed_count = ensure_corpus_indexed(qdrant_client, embedder, COLLECTION_NAME)

# ---------------------------------------------------------------------------
# Sidebar Configuration
# ---------------------------------------------------------------------------

with st.sidebar:
    st.title("🛰️ Agentic Ops Control")
    st.caption("LangGraph • Qdrant • OTel • Ragas")

    env_key_present = bool(os.environ.get("GEMINI_API_KEY"))
    custom_key = st.text_input(
        "Gemini API Key (optional override)",
        type="password",
        placeholder="Using GEMINI_API_KEY from env" if env_key_present else "Enter Gemini API key",
    )
    gemini_client = get_gemini_client(custom_key)
    if gemini_client is not None:
        st.success("Gemini 2.5 Flash: Connected", icon="✅")
    else:
        st.warning("Gemini API: Offline (Deterministic Fallback Active)", icon="⚠️")

    st.divider()
    st.subheader("Storage & Telemetry Backends")
    st.markdown(f"- **Qdrant Path:** `./qdrant_storage` (`{indexed_count}` vectors)")
    st.markdown(f"- **Checkpoints:** `langgraph_checkpoints.db`")
    st.markdown(f"- **OTel & Evals:** `agent_ops.db`")
    st.markdown(f"- **Confidence Gate:** `{CONFIDENCE_THRESHOLD:.2f}`")

    if "active_thread_id" not in st.session_state:
        st.session_state["active_thread_id"] = f"ent-thread-{uuid.uuid4().hex[:6]}"
    if "last_trace_id" not in st.session_state:
        st.session_state["last_trace_id"] = None

# ---------------------------------------------------------------------------
# Main Header & 3-Tab Layout
# ---------------------------------------------------------------------------

st.title("Enterprise Agentic Orchestration, Vector DB & Observability Lab")
tab1, tab2, tab3 = st.tabs(
    [
        "1️⃣ LangGraph Cyclic State Machine",
        "2️⃣ Persistent Qdrant Vector DB",
        "3️⃣ Span Observability & Ragas Eval",
    ]
)

# ===========================================================================
# TAB 1: LangGraph Cyclic Multi-Agent State Machine with Checkpointing
# ===========================================================================
with tab1:
    st.subheader("Cyclic Multi-Agent StateGraph with SQLite Checkpointing")
    st.markdown(
        "Topology: `START` → **Researcher** → **Analyst** → **Quality_Auditor** "
        "→ *(if `confidence < 0.85`: loop to **Researcher** | else: **Finalizer** → `END`)*"
    )

    col_left, col_right = st.columns([1.2, 1])

    with col_left:
        query_input = st.text_area(
            "Enterprise Task / Query",
            value=(
                "What are our security, compliance, and FinOps requirements for "
                "deploying LangGraph multi-agent RAG in production?"
            ),
            height=90,
        )
        c1, c2, c3 = st.columns(3)
        with c1:
            thread_id_input = st.text_input(
                "Thread ID (SQLite Checkpoint)",
                value=st.session_state["active_thread_id"],
            )
        with c2:
            max_iters = st.number_input("Max Cyclic Iterations", min_value=1, max_value=5, value=3)
        with c3:
            force_cycle = st.checkbox(
                "Force Cycle Demo (Iter 1 < 0.85)",
                value=True,
                help="Simulates Quality_Auditor confidence=0.72 on Iteration 1 to demonstrate the cyclic edge back to Researcher.",
            )

        f_col1, f_col2 = st.columns(2)
        with f_col1:
            graph_depts = st.multiselect("Filter Departments (optional)", DEPARTMENTS, default=[])
        with f_col2:
            graph_clearances = st.multiselect("Filter Clearances (optional)", CLEARANCES, default=[])

        run_btn = st.button("🚀 Execute StateGraph", type="primary", use_container_width=True)

    with col_right:
        # Topology visualization
        topo_fig = go.Figure()
        nodes = {
            "Researcher": (0, 1),
            "Analyst": (1, 1),
            "Quality_Auditor": (2, 1),
            "Finalizer": (3, 1),
        }
        edges = [
            ("Researcher", "Analyst", "forward"),
            ("Analyst", "Quality_Auditor", "forward"),
            ("Quality_Auditor", "Finalizer", "conf ≥ 0.85"),
        ]
        for src, dst, lbl in edges:
            x0, y0 = nodes[src]
            x1, y1 = nodes[dst]
            topo_fig.add_annotation(
                x=x1 - 0.12,
                y=y1,
                ax=x0 + 0.12,
                ay=y0,
                xref="x",
                yref="y",
                axref="x",
                ayref="y",
                showarrow=True,
                arrowhead=3,
                arrowsize=1.3,
                arrowcolor="#38BDF8",
            )
            topo_fig.add_annotation(
                x=(x0 + x1) / 2,
                y=1.18,
                text=lbl,
                showarrow=False,
                font=dict(size=11, color="#94A3B8"),
            )

        # Cyclic feedback arc
        topo_fig.add_shape(
            type="path",
            path="M 2,0.82 Q 1,0.25 0,0.82",
            line=dict(color="#F43F5E", width=2.5, dash="dot"),
        )
        topo_fig.add_annotation(
            x=1.0,
            y=0.45,
            text="conf < 0.85 (Cyclic Retry)",
            showarrow=False,
            font=dict(size=11, color="#FB7185"),
        )

        topo_fig.add_trace(
            go.Scatter(
                x=[p[0] for p in nodes.values()],
                y=[p[1] for p in nodes.values()],
                mode="markers+text",
                marker=dict(size=42, color=["#10B981", "#6366F1", "#EC4899", "#F59E0B"]),
                text=list(nodes.keys()),
                textposition="bottom center",
                textfont=dict(size=12, color="#F8FAFC"),
                hoverinfo="text",
                showlegend=False,
            )
        )
        topo_fig.update_layout(
            title="LangGraph State Machine Topology",
            xaxis=dict(visible=False, range=[-0.5, 3.5]),
            yaxis=dict(visible=False, range=[0.2, 1.45]),
            height=260,
            margin=dict(l=10, r=10, t=40, b=10),
            template="plotly_dark",
        )
        st.plotly_chart(topo_fig, use_container_width=True)

    if run_btn:
        st.session_state["active_thread_id"] = thread_id_input.strip() or f"ent-thread-{uuid.uuid4().hex[:6]}"
        graph = build_agent_graph(
            qdrant_client=qdrant_client,
            embedder=embedder,
            gemini_client=gemini_client,
            checkpointer=checkpointer,
        )
        with st.spinner("Executing cyclic LangGraph StateGraph & persisting SQLite checkpoints..."):
            t0 = time.time()
            result = run_orchestration(
                graph=graph,
                query=query_input,
                thread_id=st.session_state["active_thread_id"],
                max_iterations=int(max_iters),
                force_cycle_demo=force_cycle,
                department_filter=graph_depts,
                clearance_filter=graph_clearances,
            )
            elapsed = round((time.time() - t0) * 1000.0, 1)
            st.session_state["last_trace_id"] = result["trace_id"]
            st.session_state["last_graph_result"] = result
            st.success(
                f"Completed in {elapsed} ms | Trace ID: `{result['trace_id']}` | "
                f"Iterations: `{result['iteration']}` | Final Confidence: `{result['confidence']:.2f}`"
            )

    last_res = st.session_state.get("last_graph_result")
    if last_res:
        res_col1, res_col2 = st.columns([1.3, 1])
        with res_col1:
            st.markdown(last_res.get("final_answer", ""))
        with res_col2:
            st.markdown("### Transition Execution Log")
            for idx, entry in enumerate(last_res.get("transition_log", []), start=1):
                st.markdown(f"`{idx}.` {entry}")

    st.divider()
    st.subheader("🔍 SQLite Checkpoint State Inspector")
    inspect_tid = st.text_input(
        "Inspect Thread ID",
        value=st.session_state["active_thread_id"],
        key="inspect_thread_input",
    )
    graph_for_inspect = build_agent_graph(
        qdrant_client=qdrant_client,
        embedder=embedder,
        gemini_client=gemini_client,
        checkpointer=checkpointer,
    )
    checkpoints = inspect_thread_checkpoints(graph_for_inspect, inspect_tid)

    if not checkpoints:
        st.info("No SQLite checkpoints recorded for this Thread ID yet. Run the StateGraph above to inspect state transitions.")
    else:
        summary_rows = [
            {
                "Step": cp["step"],
                "Checkpoint ID": cp["checkpoint_id"][:14] + "...",
                "Next Nodes": ", ".join(cp["next_nodes"]),
                "Iteration": cp["state_dict"].get("iteration", 0),
                "Confidence": cp["state_dict"].get("confidence", 0.0),
                "Retrieved Docs": len(cp["state_dict"].get("retrieved_docs", [])),
            }
            for cp in checkpoints
        ]
        st.dataframe(pd.DataFrame(summary_rows), use_container_width=True, hide_index=True)

        selected_idx = st.selectbox(
            "Select Transition Step to Inspect Exact State Dictionary",
            options=list(range(len(checkpoints))),
            format_func=lambda i: (
                f"Step {checkpoints[i]['step']} | Next: {', '.join(checkpoints[i]['next_nodes'])} "
                f"| Iter={checkpoints[i]['state_dict'].get('iteration', 0)} "
                f"| Conf={checkpoints[i]['state_dict'].get('confidence', 0.0):.2f}"
            ),
        )
        st.markdown(f"**Exact State Dictionary at Step {checkpoints[selected_idx]['step']}**")
        st.json(checkpoints[selected_idx]["state_dict"])


# ===========================================================================
# TAB 2: Persistent Qdrant Vector Database with Metadata Filtering
# ===========================================================================
with tab2:
    st.subheader("Persistent Local Qdrant Vector Database (`./qdrant_storage`)")
    all_docs = list_all_documents(qdrant_client, COLLECTION_NAME)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Collection", COLLECTION_NAME)
    m2.metric("Indexed Vectors", len(all_docs))
    m3.metric("Embedding Model", "all-MiniLM-L6-v2 (384d)")
    m4.metric("Distance Metric", "Cosine")

    st.markdown("### 🔎 Live Metadata-Filtered Vector Search")
    q_query = st.text_input(
        "Semantic Search Query",
        value="mTLS zero trust certificate rotation and KMS encryption",
    )
    fc1, fc2, fc3, fc4 = st.columns([1.2, 1.2, 1.2, 0.8])
    with fc1:
        dept_sel = st.multiselect("Department", DEPARTMENTS, default=[])
    with fc2:
        clear_sel = st.multiselect("Clearance", CLEARANCES, default=[])
    with fc3:
        year_range = st.slider("Year Range", min_value=2023, max_value=2026, value=(2023, 2026))
    with fc4:
        top_k_val = st.number_input("Top-K", min_value=1, max_value=15, value=5)

    t_s = time.time() * 1000.0
    hits = search_corpus(
        client=qdrant_client,
        embedder=embedder,
        query=q_query,
        departments=dept_sel or None,
        clearances=clear_sel or None,
        year_min=year_range[0],
        year_max=year_range[1],
        top_k=int(top_k_val),
    )
    search_ms = round((time.time() * 1000.0) - t_s, 2)

    st.caption(f"Returned **{len(hits)}** matching documents in `{search_ms} ms`")
    if not hits:
        st.warning("No documents matched your vector query + metadata filters.")
    else:
        for h in hits:
            with st.container(border=True):
                hcol1, hcol2 = st.columns([4, 1])
                with hcol1:
                    st.markdown(f"**{h['title']}** (`id={h['id']}`)")
                    st.caption(
                        f"Department: `{h['department']}` • Year: `{h['year']}` • Clearance: `{h['clearance']}`"
                    )
                    st.write(h["text"])
                with hcol2:
                    st.metric("Cosine Score", f"{h['score']:.4f}")
                    st.progress(max(0.0, min(1.0, float(h["score"]))))

    st.divider()
    with st.expander("➕ Ingest New Document into Persistent Qdrant Collection"):
        with st.form("ingest_doc_form"):
            new_title = st.text_input("Document Title")
            ic1, ic2, ic3 = st.columns(3)
            with ic1:
                new_dept = st.selectbox("Department", DEPARTMENTS)
            with ic2:
                new_year = st.number_input("Year", min_value=2020, max_value=2030, value=2026)
            with ic3:
                new_clear = st.selectbox("Clearance", CLEARANCES)
            new_text = st.text_area("Technical Content")
            submitted = st.form_submit_button("Upsert into Qdrant")
            if submitted:
                if new_title.strip() and new_text.strip():
                    new_id = upsert_document(
                        client=qdrant_client,
                        embedder=embedder,
                        title=new_title.strip(),
                        department=new_dept,
                        year=int(new_year),
                        clearance=new_clear,
                        text=new_text.strip(),
                    )
                    st.success(f"Indexed document `id={new_id}` into `./qdrant_storage`.")
                    st.rerun()
                else:
                    st.error("Title and Technical Content are required.")

    with st.expander("📚 Browse Full Indexed Corpus"):
        st.dataframe(pd.DataFrame(all_docs), use_container_width=True, hide_index=True)


# ===========================================================================
# TAB 3: Span Observability & Ragas-Style RAG Evaluation
# ===========================================================================
with tab3:
    st.subheader("OpenTelemetry-Style Span Observability & Ragas-Style Evaluation")

    if st.button("⚡ Log Sample Trace & Ragas Eval"):
        sample_tid = f"trace-{uuid.uuid4().hex[:10]}"
        base = time.time() * 1000.0
        log_span(sample_tid, "Researcher [iter 1]", "qdrant", base, base + 42.5, 0, 0)
        log_span(sample_tid, "Gemini_Analyst [iter 1]", "gemini", base + 44.0, base + 412.0, 520, 185)
        log_span(sample_tid, "Quality_Auditor [iter 1]", "auditor", base + 415.0, base + 560.0, 410, 65)
        log_span(sample_tid, "Finalizer", "orchestrator", base + 562.0, base + 585.0, 0, 0)
        compute_ragas_scores(
            query="How does LangGraph checkpointing work with Qdrant?",
            contexts=[
                "Enterprise multi-agent workflows use LangGraph StateGraph with deterministic SQLite checkpointing.",
                "Local persistent Qdrant collections store 384-dimensional all-MiniLM-L6-v2 embeddings.",
            ],
            answer="LangGraph StateGraph persists checkpoints in SQLite while Qdrant stores 384d embeddings locally.",
            embedder=embedder,
            gemini_client=gemini_client,
            trace_id=sample_tid,
        )
        st.session_state["last_trace_id"] = sample_tid
        st.rerun()

    traces_df = fetch_traces_summary(DB_PATH)
    if traces_df.empty:
        st.info("No traces logged yet. Execute the StateGraph in Tab 1 or click 'Log Sample Trace & Ragas Eval' above.")
    else:
        trace_ids = traces_df["trace_id"].tolist()
        default_idx = 0
        if st.session_state.get("last_trace_id") in trace_ids:
            default_idx = trace_ids.index(st.session_state["last_trace_id"])

        selected_trace = st.selectbox("Select Trace ID", options=trace_ids, index=default_idx)
        row_summary = traces_df[traces_df["trace_id"] == selected_trace].iloc[0]

        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric("Wall Time", f"{row_summary['wall_time_ms']:.1f} ms")
        k2.metric("Span Count", int(row_summary["span_count"]))
        k3.metric("Tokens In", int(row_summary["total_tokens_in"]))
        k4.metric("Tokens Out", int(row_summary["total_tokens_out"]))
        k5.metric("Total Cost", f"${row_summary['total_cost_usd']:.6f}")

        spans_df = fetch_spans_for_trace(selected_trace, DB_PATH)
        st.plotly_chart(build_gantt_waterfall(spans_df), use_container_width=True)

        with st.expander("📋 Raw OpenTelemetry-Style Spans (SQLite)", expanded=False):
            st.dataframe(
                spans_df[
                    [
                        "trace_id",
                        "span_id",
                        "span_name",
                        "service",
                        "latency_ms",
                        "tokens_in",
                        "tokens_out",
                        "cost_usd",
                        "status",
                        "created_at",
                    ]
                ],
                use_container_width=True,
                hide_index=True,
            )

    st.divider()
    st.subheader("📊 Ragas-Style RAG Evaluation (Context Precision, Faithfulness, Answer Relevancy)")

    evals_df = fetch_rag_evals(DB_PATH)
    if not evals_df.empty:
        latest_eval = evals_df.iloc[0]
        e1, e2, e3, e4 = st.columns(4)
        e1.metric("Context Precision", f"{latest_eval['context_precision']:.3f}")
        e2.metric("Faithfulness", f"{latest_eval['faithfulness']:.3f}")
        e3.metric("Answer Relevancy", f"{latest_eval['answer_relevancy']:.3f}")
        e4.metric("Overall Ragas Score", f"{latest_eval['overall_score']:.3f}", help=f"Mode: {latest_eval['eval_mode']}")

        ragas_bar = go.Figure(
            go.Bar(
                x=["Context Precision", "Faithfulness", "Answer Relevancy", "Overall"],
                y=[
                    latest_eval["context_precision"],
                    latest_eval["faithfulness"],
                    latest_eval["answer_relevancy"],
                    latest_eval["overall_score"],
                ],
                marker_color=["#10B981", "#6366F1", "#38BDF8", "#F59E0B"],
                text=[
                    f"{latest_eval['context_precision']:.2f}",
                    f"{latest_eval['faithfulness']:.2f}",
                    f"{latest_eval['answer_relevancy']:.2f}",
                    f"{latest_eval['overall_score']:.2f}",
                ],
                textposition="outside",
            )
        )
        ragas_bar.update_layout(
            title=f"Latest Ragas Evaluation Breakdown (Trace: {latest_eval['trace_id']})",
            yaxis=dict(range=[0, 1.15], title="Score (0.0 - 1.0)"),
            height=300,
            template="plotly_dark",
        )
        st.plotly_chart(ragas_bar, use_container_width=True)

        st.markdown("### Evaluation History")
        st.dataframe(evals_df, use_container_width=True, hide_index=True)

    with st.expander("🧪 Run Custom Ragas-Style Evaluation"):
        with st.form("custom_ragas_form"):
            eval_q = st.text_input(
                "Query",
                value="What is the minimum confidence threshold in LangGraph Quality_Auditor?",
            )
            eval_ctx = st.text_area(
                "Retrieved Contexts (one per line)",
                value=(
                    "Quality_Auditor nodes must enforce a minimum confidence threshold of 0.85 before routing to Finalizer.\n"
                    "Otherwise conditional edges route back to Researcher with structured critique."
                ),
            )
            eval_ans = st.text_area(
                "Generated Answer",
                value="The Quality_Auditor enforces a 0.85 confidence threshold; scores below 0.85 loop back to Researcher.",
            )
            if st.form_submit_button("Compute Ragas Scores"):
                ctx_list = [line.strip() for line in eval_ctx.splitlines() if line.strip()]
                scores = compute_ragas_scores(
                    query=eval_q,
                    contexts=ctx_list,
                    answer=eval_ans,
                    embedder=embedder,
                    gemini_client=gemini_client,
                    trace_id=f"eval-{uuid.uuid4().hex[:8]}",
                )
                st.success(
                    f"Context Precision: `{scores.context_precision:.3f}` | "
                    f"Faithfulness: `{scores.faithfulness:.3f}` | "
                    f"Answer Relevancy: `{scores.answer_relevancy:.3f}` | "
                    f"Overall: `{scores.overall_score:.3f}` ({scores.eval_mode})"
                )
                st.rerun()
