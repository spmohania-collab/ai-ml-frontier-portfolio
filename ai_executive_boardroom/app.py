from __future__ import annotations

import os
from pathlib import Path
import sqlite3
import time
from typing import Any

from google import genai
from google.genai import types
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from pydantic import BaseModel, Field
import streamlit as st


st.set_page_config(
    page_title="AI Executive Boardroom Simulator",
    page_icon="🏛️",
    layout="wide",
)

# ---------------------------------------------------------------------------
# Pydantic Schemas for Structured Multi-Agent Outputs
# ---------------------------------------------------------------------------
class ExecutiveArgument(BaseModel):
    role: str = Field(description="Executive role title")
    stance_headline: str = Field(description="One-sentence executive thesis")
    key_metrics_cited: list[str] = Field(description="2-3 specific numbers derived from company context")
    core_argument: str = Field(description="Concise 3-4 sentence strategic argument")
    recommended_actions: list[str] = Field(description="3 concrete tactical actions")
    primary_risk: str = Field(description="Main risk if this advice is ignored or misexecuted")


class StrategicOptionScore(BaseModel):
    option_name: str = Field(description="e.g., Option A: Margin-First Optimization")
    summary: str = Field(description="1-2 sentence description of this strategic path")
    margin_impact_score: int = Field(ge=1, le=100, description="Score 1-100")
    revenue_growth_score: int = Field(ge=1, le=100, description="Score 1-100")
    cash_safety_score: int = Field(ge=1, le=100, description="Score 1-100")
    execution_speed_score: int = Field(ge=1, le=100, description="Score 1-100")
    retention_protection_score: int = Field(ge=1, le=100, description="Score 1-100")


class RoadmapPhase(BaseModel):
    phase: str = Field(description="Days 1-30, Days 31-60, or Days 61-90")
    owner: str = Field(description="Primary executive owner (CFO, CMO, COO, etc.)")
    milestones: list[str] = Field(description="2-3 concrete deliverables")
    expected_kpi_lift: str = Field(description="Quantified target outcome")


class CEOSynthesis(BaseModel):
    decision_memo: str = Field(description="Executive Decision Memo weighing all 4 board perspectives")
    winning_option: str = Field(description="Recommended strategic option (A, B, or C) and why")
    trade_offs_accepted: list[str] = Field(description="2-3 explicit trade-offs leadership accepts")
    roadmap_30_60_90: list[RoadmapPhase] = Field(description="30-60-90 day action roadmap")
    strategic_options: list[StrategicOptionScore] = Field(
        description="Exactly 3 options (Option A, Option B, Option C) scored 1-100 across 5 KPI dimensions"
    )


# ---------------------------------------------------------------------------
# Presets & Model Fallback Helpers
# ---------------------------------------------------------------------------
PRESET_CHALLENGES = [
    "How do we double profit margin in 90 days without hurting retention?",
    "Should we expand into a new market or cut acquisition spend?",
    "Our CAC rose 35% while Enterprise churn ticked up — should we raise prices or invest in customer success?",
]

MODEL_OPTIONS = [
    "gemini-2.5-flash",
    "gemini-2.5-pro",
    "gemini-2.0-flash",
]


def call_gemini_structured(
    api_key: str,
    preferred_model: str,
    system_instruction: str,
    user_prompt: str,
    schema: type[BaseModel],
) -> tuple[BaseModel, str]:
    """Call Gemini with structured Pydantic output and automatic 503/429 model fallback."""
    client = genai.Client(api_key=api_key)
    fallback_chain = [preferred_model] + [m for m in MODEL_OPTIONS if m != preferred_model]
    last_error: Exception | None = None

    for model_name in fallback_chain:
        for attempt in range(2):
            try:
                response = client.models.generate_content(
                    model=model_name,
                    contents=user_prompt,
                    config=types.GenerateContentConfig(
                        system_instruction=system_instruction,
                        response_mime_type="application/json",
                        response_schema=schema,
                        temperature=0.4,
                    ),
                )
                parsed = schema.model_validate_json(response.text)
                return parsed, model_name
            except Exception as exc:
                last_error = exc
                err_str = str(exc)
                if any(code in err_str for code in ("429", "503", "RESOURCE_EXHAUSTED", "UNAVAILABLE")):
                    time.sleep(1.2 * (attempt + 1))
                    continue
                raise
    raise RuntimeError(f"All models in fallback chain failed. Last error: {last_error}")


def build_company_context_block(profile: dict[str, Any], challenge: str) -> str:
    monthly_rev = profile["monthly_revenue"]
    net_margin_pct = profile["net_margin_pct"]
    monthly_profit = monthly_rev * (net_margin_pct / 100.0)
    monthly_cost = monthly_rev - monthly_profit
    return (
        f"COMPANY PROFILE:\n"
        f"- Industry: {profile['industry']}\n"
        f"- Monthly Revenue: ${monthly_rev:,.0f}\n"
        f"- Net Margin: {net_margin_pct:.1f}% (${monthly_profit:,.0f}/mo profit, ${monthly_cost:,.0f}/mo cost)\n"
        f"- Cash Runway: {profile['cash_runway_months']} months\n"
        f"- Team Size: {profile['team_size']} employees\n\n"
        f"STRATEGIC CHALLENGE:\n{challenge}"
    )


def run_simulated_boardroom(profile: dict[str, Any], challenge: str) -> tuple[list[ExecutiveArgument], CEOSynthesis, list[str]]:
    """Deterministic realistic simulation when running without a live Gemini API key."""
    rev = profile["monthly_revenue"]
    margin = profile["net_margin_pct"]
    profit = rev * (margin / 100.0)
    target_profit = profit * 2.0
    runway = profile["cash_runway_months"]
    team = profile["team_size"]

    cfo = ExecutiveArgument(
        role="CFO (Chief Financial Officer)",
        stance_headline=f"Protect the {runway}-month cash runway first and lift net profit from ${profit:,.0f} to ${target_profit:,.0f}/mo via margin discipline.",
        key_metrics_cited=[
            f"Current Net Profit: ${profit:,.0f}/mo ({margin:.1f}%)",
            f"Target Profit (2x): ${target_profit:,.0f}/mo",
            f"Cash Runway: {runway} months",
        ],
        core_argument=(
            f"At ${rev:,.0f}/mo revenue and {margin:.1f}% net margin, chasing top-line growth will burn our {runway}-month runway. "
            "We must immediately eliminate unprofitable discounting (>10%), audit SaaS/vendor overhead, and shift spend toward high-LTV channels "
            "so every incremental dollar drops straight to contribution margin."
        ),
        recommended_actions=[
            "Cap blanket promo discounts at 8% and require minimum cart thresholds.",
            "Cut bottom-20% ROI paid acquisition campaigns within 14 days.",
            "Renegotiate top-5 vendor/COGS contracts for a 4% unit-cost reduction.",
        ],
        primary_risk="Over-cutting brand/retention programs could shrink top-of-funnel volume if not paired with referral incentives.",
    )

    cmo = ExecutiveArgument(
        role="CMO (Chief Marketing Officer)",
        stance_headline="Double down on pricing power, bundling, and referral loops instead of starving growth.",
        key_metrics_cited=[
            f"Monthly Revenue Base: ${rev:,.0f}",
            f"Industry: {profile['industry']}",
            "Target: Zero retention loss while lifting ARPU",
        ],
        core_argument=(
            "Cutting acquisition blindly will stall momentum and hurt word-of-mouth. Instead, we should introduce tiered pricing/bundles "
            "for high-margin SKUs and move 20% of paid ad budget into customer referral incentives, which convert at higher LTV and lower CAC."
        ),
        recommended_actions=[
            "Launch high-margin product/service bundles to lift Average Order Value by 12%.",
            "Reallocate 20% of Paid Ads budget into a structured Referral & VIP loyalty program.",
            "Run a 14-day price-elasticity A/B test on our top-tier segment.",
        ],
        primary_risk="Price increases without clear value packaging could trigger short-term churn in price-sensitive cohorts.",
    )

    coo = ExecutiveArgument(
        role="COO (Chief Operating Officer)",
        stance_headline=f"Freeze non-critical hiring across our {team}-person team and automate repetitive ops & support workflows.",
        key_metrics_cited=[
            f"Team Size: {team} FTEs",
            f"Current Cost Base: ${rev - profit:,.0f}/mo",
            "Automation target: 25% faster fulfillment/support SLA",
        ],
        core_argument=(
            f"With {team} employees, labor and fulfillment bottlenecks silently erode margin. Before adding headcount, we should deploy "
            "AI-assisted support triage and automated BI/reconciliation pipelines to eliminate manual reporting hours and reduce refund/return friction."
        ),
        recommended_actions=[
            "Deploy automated ticket triage & self-serve returns portal to cut support hours by 30%.",
            "Enforce SKU-level return/defect tracking to stop margin leakage at the source.",
            "Pause new full-time hiring for 60 days; automate weekly reporting pipelines.",
        ],
        primary_risk="Rushing automation without QA can degrade customer experience and hurt CSAT.",
    )

    cro = ExecutiveArgument(
        role="Devil's Advocate (Chief Risk Officer)",
        stance_headline="All three plans assume customers won't push back—here is how each strategy can backfire in 30 days.",
        key_metrics_cited=[
            f"Runway Cushion: {runway} months",
            f"Margin Sensitivity: {margin:.1f}% baseline",
            "Hidden Risk: Simultaneous price hike + support automation",
        ],
        core_argument=(
            "The CFO's ad cuts could starve pipeline by Month 2; the CMO's price/bundle push risks alienating core buyers if launched alongside "
            "the COO's automated support rollout. Never ship pricing changes and support friction in the same sprint—pilot everything on 15% of traffic first."
        ),
        recommended_actions=[
            "Gate every pricing and discount change behind a 14-day 15% holdout A/B test.",
            "Monitor 7-day rolling net margin and CSAT daily with automated anomaly alerts.",
            "Keep a 10% emergency retention budget reserved for VIP/Enterprise accounts.",
        ],
        primary_risk="Unmonitored simultaneous experiments can cause an irreversible 5–8% spike in churn.",
    )

    synthesis = CEOSynthesis(
        decision_memo=(
            f"**Boardroom Decision:** Given ${rev:,.0f}/mo revenue, {margin:.1f}% net margin, and {runway} months of runway, "
            "we adopt **Option B (Balanced Margin & Retention Engine)**. We will not slash growth blindly, nor will we hire ahead of margin. "
            "We will immediately cap margin-burning discounts (CFO), launch high-margin bundles + referral loops (CMO), automate support/ops "
            "bottlenecks (COO), and gate all pricing changes behind 15% holdout tests with daily anomaly alerts (CRO)."
        ),
        winning_option="Option B: Balanced Margin & Retention Engine",
        trade_offs_accepted=[
            "Accept 5–8% slower top-line customer acquisition for 45 days while pruning low-ROI ad spend.",
            "Defer non-critical hiring for 60 days in favor of AI workflow automation.",
            "Run controlled 15% A/B holdouts before rolling out any price/discount changes company-wide.",
        ],
        roadmap_30_60_90=[
            RoadmapPhase(
                phase="Days 1–30 (Stabilize Margin)",
                owner="CFO + CRO",
                milestones=[
                    "Cap promo discounts at 8% and pause bottom-20% ROI ad campaigns.",
                    "Deploy daily margin anomaly alert (>20% drop vs 7-day rolling avg).",
                    "Launch 15% holdout A/B test for high-margin bundles.",
                ],
                expected_kpi_lift="+4.0 to +5.5 percentage points in Net Margin",
            ),
            RoadmapPhase(
                phase="Days 31–60 (Automate & Reallocate)",
                owner="COO + CMO",
                milestones=[
                    "Roll out AI support triage & self-serve returns workflow.",
                    "Shift 20% of ad budget into Referral & VIP loyalty program.",
                    "Complete top-5 vendor/COGS contract renegotiations.",
                ],
                expected_kpi_lift="-18% support cost/order & +10% AOV",
            ),
            RoadmapPhase(
                phase="Days 61–90 (Scale Profitably)",
                owner="CEO + Full C-Suite",
                milestones=[
                    "Scale winning A/B bundle & pricing tier to 100% of traffic.",
                    "Reinvest 30% of incremental profit into highest-LTV acquisition channel.",
                    "Conduct QBR audit on retention, CSAT, and net cash generation.",
                ],
                expected_kpi_lift=f"Target ${target_profit:,.0f}/mo net profit with >=98% retention",
            ),
        ],
        strategic_options=[
            StrategicOptionScore(
                option_name="Option A: Aggressive Cost & Ad Cut",
                summary="Slash ad spend by 40% and freeze all new initiatives to maximize immediate cash.",
                margin_impact_score=86,
                revenue_growth_score=32,
                cash_safety_score=92,
                execution_speed_score=88,
                retention_protection_score=58,
            ),
            StrategicOptionScore(
                option_name="Option B: Balanced Margin & Retention Engine",
                summary="Cap bad discounts, bundle high-margin offers, automate ops, and A/B test pricing.",
                margin_impact_score=90,
                revenue_growth_score=74,
                cash_safety_score=84,
                execution_speed_score=78,
                retention_protection_score=91,
            ),
            StrategicOptionScore(
                option_name="Option C: Aggressive Market Expansion",
                summary="Increase ad spend and hire sales/ops headcount to chase rapid top-line growth.",
                margin_impact_score=40,
                revenue_growth_score=92,
                cash_safety_score=38,
                execution_speed_score=52,
                retention_protection_score=65,
            ),
        ],
    )
    return [cfo, cmo, coo, cro], synthesis, ["Simulated Demo Mode (No API Key)"] * 5


WAREHOUSE_DB_PATH = Path(__file__).resolve().parent.parent / "boss_level_etl_pipeline" / "retail_warehouse.db"


@st.cache_data(ttl=60)
def load_live_warehouse_snapshot() -> dict[str, Any] | None:
    """Load real reconciled KPIs from boss_level_etl_pipeline/retail_warehouse.db if available."""
    if not WAREHOUSE_DB_PATH.exists():
        return None
    with sqlite3.connect(WAREHOUSE_DB_PATH) as conn:
        fact = pd.read_sql_query("SELECT * FROM fact_net_orders", conn)
        audit = pd.read_sql_query("SELECT * FROM etl_audit_log", conn).iloc[0].to_dict()
    net_rev = float(fact["net_revenue"].sum())
    net_margin = float(fact["net_margin"].sum())
    margin_pct = round((net_margin / net_rev) * 100.0, 2) if net_rev > 0 else 0.0
    return {
        "net_revenue": round(net_rev, 2),
        "net_margin_pct": margin_pct,
        "clean_orders": int(audit.get("clean_unique_orders", len(fact))),
        "duplicates_caught": int(audit.get("duplicate_webhooks_caught", 0)),
        "cross_channel_stitched": int(audit.get("cross_channel_customers_stitched", 0)),
        "late_refunds": int(audit.get("late_refunds_reconciled", 0)),
    }


# ---------------------------------------------------------------------------
# Sidebar: Company Context Cockpit
# ---------------------------------------------------------------------------
st.sidebar.title("🏛️ Company Context Cockpit")
warehouse_snap = load_live_warehouse_snapshot()
sync_warehouse = False
if warehouse_snap is not None:
    sync_warehouse = st.sidebar.toggle("🔗 Sync Live Warehouse (retail_warehouse.db)", value=True)
    if sync_warehouse:
        st.sidebar.success(
            f"Synced: ${warehouse_snap['net_revenue']:,.0f} Net Rev • {warehouse_snap['net_margin_pct']:.2f}% Margin"
        )
api_key_input = st.sidebar.text_input(
    "Gemini API Key",
    value=os.environ.get("GEMINI_API_KEY", ""),
    type="password",
    help="Enter your Google Gemini API key, or leave blank to use Simulated Boardroom Mode.",
)
selected_model = st.sidebar.selectbox(
    "Gemini Model (with 503/429 Auto-Fallback)",
    options=MODEL_OPTIONS,
    index=0,
)

st.sidebar.divider()
st.sidebar.subheader("Company Profile")
industry = st.sidebar.selectbox(
    "Industry",
    ["E-Commerce / D2C Retail", "B2B SaaS", "FinTech", "Consumer Subscription", "Manufacturing & Logistics"],
)
default_rev = int(warehouse_snap["net_revenue"]) if (sync_warehouse and warehouse_snap) else 250_000
default_margin = float(warehouse_snap["net_margin_pct"]) if (sync_warehouse and warehouse_snap) else 14.0
monthly_revenue = st.sidebar.number_input("Monthly Revenue ($)", min_value=10_000, max_value=50_000_000, value=default_rev, step=25_000)
net_margin_pct = st.sidebar.slider("Current Net Margin (%)", min_value=-20.0, max_value=60.0, value=default_margin, step=0.5)
cash_runway_months = st.sidebar.slider("Cash Runway (Months)", min_value=1, max_value=48, value=14)
team_size = st.sidebar.number_input("Team Size (FTEs)", min_value=2, max_value=5000, value=32, step=2)

profile = {
    "industry": industry,
    "monthly_revenue": float(monthly_revenue),
    "net_margin_pct": float(net_margin_pct),
    "cash_runway_months": int(cash_runway_months),
    "team_size": int(team_size),
}

# ---------------------------------------------------------------------------
# Main Header & Strategic Challenge Input
# ---------------------------------------------------------------------------
st.title("🏛️ AI Executive Boardroom Simulator")
st.caption("Multi-Agent Corporate Strategy Engine: CFO • CMO • COO • Devil's Advocate (CRO) → CEO Synthesis")
if sync_warehouse and warehouse_snap:
    st.success(
        f"📡 **Live Warehouse Connected (`retail_warehouse.db`):** "
        f"${warehouse_snap['net_revenue']:,.2f} Reconciled Net Revenue • "
        f"{warehouse_snap['net_margin_pct']:.2f}% Net Margin • "
        f"{warehouse_snap['clean_orders']:,} Clean Orders • "
        f"{warehouse_snap['duplicates_caught']:,} Duplicate Webhooks Blocked • "
        f"{warehouse_snap['cross_channel_stitched']:,} Cross-Channel Customers Stitched"
    )

preset_choice = st.selectbox("Choose a Preset Boardroom Challenge (or edit below)", options=PRESET_CHALLENGES)
challenge = st.text_area("Strategic Challenge / Boardroom Question", value=preset_choice, height=80)

c_btn1, c_btn2 = st.columns([1.2, 1.2])
with c_btn1:
    run_live = st.button("🚀 Convene Live Gemini Boardroom", type="primary", use_container_width=True)
with c_btn2:
    run_demo = st.button("🧪 Run Simulated Boardroom (Instant Preview)", use_container_width=True)

# Auto-populate simulated session on first visit so the dashboard is immediately rich & inspectable
if "boardroom_result" not in st.session_state:
    args, synth, models_used = run_simulated_boardroom(profile, challenge)
    st.session_state.boardroom_result = {
        "arguments": args,
        "synthesis": synth,
        "models_used": models_used,
        "mode": "Simulated Preview",
    }

if run_demo:
    args, synth, models_used = run_simulated_boardroom(profile, challenge)
    st.session_state.boardroom_result = {
        "arguments": args,
        "synthesis": synth,
        "models_used": models_used,
        "mode": "Simulated Preview",
    }
    st.success("Simulated 4-role boardroom debate completed.")

if run_live:
    if not api_key_input.strip():
        st.warning("No Gemini API key entered — running Simulated Boardroom instead. Add your key in the sidebar for live Gemini calls.")
        args, synth, models_used = run_simulated_boardroom(profile, challenge)
        st.session_state.boardroom_result = {
            "arguments": args,
            "synthesis": synth,
            "models_used": models_used,
            "mode": "Simulated Fallback",
        }
    else:
        context_block = build_company_context_block(profile, challenge)
        personas = [
            ("CFO (Chief Financial Officer)", "You are a sharp, numbers-driven CFO. Evaluate cash impact, ROI, unit economics, and margin risk."),
            ("CMO (Chief Marketing Officer)", "You are a growth-minded CMO. Evaluate customer acquisition, pricing power, retention, and brand upside."),
            ("COO (Chief Operating Officer)", "You are an execution-focused COO. Evaluate operational bottlenecks, hiring vs. AI automation, and delivery speed."),
        ]
        collected_args: list[ExecutiveArgument] = []
        models_used: list[str] = []

        try:
            with st.status("Convening 4-Role Executive Debate...", expanded=True) as status:
                for role_title, sys_prompt in personas:
                    st.write(f"Consulting **{role_title}**...")
                    arg, used_model = call_gemini_structured(
                        api_key=api_key_input.strip(),
                        preferred_model=selected_model,
                        system_instruction=sys_prompt,
                        user_prompt=f"{context_block}\n\nProvide your structured executive argument as {role_title}.",
                        schema=ExecutiveArgument,
                    )
                    collected_args.append(arg)
                    models_used.append(used_model)

                st.write("Consulting **Devil's Advocate (Chief Risk Officer)**...")
                prior_summary = "\n\n".join(
                    f"{a.role}: {a.stance_headline} | Actions: {', '.join(a.recommended_actions)}"
                    for a in collected_args
                )
                cro_arg, cro_model = call_gemini_structured(
                    api_key=api_key_input.strip(),
                    preferred_model=selected_model,
                    system_instruction="You are the Chief Risk Officer acting as Devil's Advocate. Attack the blind spots, hidden costs, and failure modes of the CFO, CMO, and COO.",
                    user_prompt=f"{context_block}\n\nOTHER EXECUTIVES' ARGUMENTS:\n{prior_summary}\n\nChallenge their assumptions.",
                    schema=ExecutiveArgument,
                )
                collected_args.append(cro_arg)
                models_used.append(cro_model)

                st.write("Synthesizing **CEO Decision Memo & 30-60-90 Day Roadmap**...")
                full_debate = "\n\n".join(
                    f"{a.role}\nStance: {a.stance_headline}\nArgument: {a.core_argument}\nRisk: {a.primary_risk}"
                    for a in collected_args
                )
                ceo_synth, ceo_model = call_gemini_structured(
                    api_key=api_key_input.strip(),
                    preferred_model=selected_model,
                    system_instruction="You are the CEO / Chief Strategy Officer. Weigh all 4 executive arguments, choose the best trade-off, produce a 30-60-90 day roadmap, and score Strategic Options A, B, and C (1-100) across the 5 KPI dimensions.",
                    user_prompt=f"{context_block}\n\nBOARDROOM DEBATE:\n{full_debate}",
                    schema=CEOSynthesis,
                )
                models_used.append(ceo_model)
                status.update(label="Boardroom Debate & CEO Synthesis Complete!", state="complete", expanded=False)

            st.session_state.boardroom_result = {
                "arguments": collected_args,
                "synthesis": ceo_synth,
                "models_used": models_used,
                "mode": f"Live Gemini ({', '.join(sorted(set(models_used)))})",
            }
        except Exception as exc:
            st.error(f"Live Gemini execution failed: {exc}")

# ---------------------------------------------------------------------------
# Render Output: 4-Role Debate + CEO Synthesis + KPI Impact Charts
# ---------------------------------------------------------------------------
res = st.session_state.boardroom_result
arguments: list[ExecutiveArgument] = res["arguments"]
synthesis: CEOSynthesis = res["synthesis"]

st.info(f"**Active Session Mode:** {res['mode']}  |  **Company Snapshot:** ${monthly_revenue:,.0f}/mo Revenue • {net_margin_pct:.1f}% Net Margin • {cash_runway_months} mo Runway • {team_size} FTEs")

st.subheader("🗣️ 1. 4-Role Executive Debate")
cols = st.columns(2)
role_icons = ["💰", "📣", "⚙️", "🛡️"]
for idx, arg in enumerate(arguments):
    with cols[idx % 2]:
        with st.container(border=True):
            st.markdown(f"### {role_icons[idx]} {arg.role}")
            st.markdown(f"**Thesis:** {arg.stance_headline}")
            st.markdown("**Key Metrics Cited:** " + " • ".join(f"`{m}`" for m in arg.key_metrics_cited))
            st.write(arg.core_argument)
            st.markdown("**Recommended Actions:**")
            for act in arg.recommended_actions:
                st.markdown(f"- {act}")
            st.warning(f"**Primary Risk:** {arg.primary_risk}")

st.divider()

# ---------------------------------------------------------------------------
# CEO / Chief Strategy Synthesis
# ---------------------------------------------------------------------------
st.subheader("👔 2. CEO / Chief Strategy Synthesis")
memo_col, trade_col = st.columns([1.7, 1])
with memo_col:
    st.success(f"**Winning Path:** {synthesis.winning_option}")
    st.markdown(synthesis.decision_memo)
with trade_col:
    st.markdown("**Explicit Trade-Offs Accepted:**")
    for t in synthesis.trade_offs_accepted:
        st.markdown(f"- {t}")

st.subheader("🗓️ 3. Prioritized 30-60-90 Day Action Roadmap")
road_cols = st.columns(3)
for idx, phase in enumerate(synthesis.roadmap_30_60_90[:3]):
    with road_cols[idx]:
        with st.container(border=True):
            st.markdown(f"**{phase.phase}**")
            st.caption(f"Owner: {phase.owner}")
            for m in phase.milestones:
                st.markdown(f"- {m}")
            st.info(f"**Expected Lift:** {phase.expected_kpi_lift}")

st.divider()

# ---------------------------------------------------------------------------
# KPI Impact Radar & Grouped Bar Chart comparing Strategic Options A, B, C
# ---------------------------------------------------------------------------
st.subheader("📊 4. Strategic Options KPI Impact Comparison (Options A vs B vs C)")
opt_rows = []
for opt in synthesis.strategic_options:
    opt_rows.append(
        {
            "Option": opt.option_name,
            "Summary": opt.summary,
            "Margin Impact": opt.margin_impact_score,
            "Revenue Growth": opt.revenue_growth_score,
            "Cash Safety": opt.cash_safety_score,
            "Execution Speed": opt.execution_speed_score,
            "Retention Protection": opt.retention_protection_score,
        }
    )
opt_df = pd.DataFrame(opt_rows)

chart_col1, chart_col2 = st.columns(2)
metrics_cols = ["Margin Impact", "Revenue Growth", "Cash Safety", "Execution Speed", "Retention Protection"]

with chart_col1:
    fig_radar = go.Figure()
    for _, row in opt_df.iterrows():
        vals = [row[m] for m in metrics_cols]
        fig_radar.add_trace(
            go.Scatterpolar(
                r=vals + [vals[0]],
                theta=metrics_cols + [metrics_cols[0]],
                fill="toself",
                name=row["Option"],
            )
        )
    fig_radar.update_layout(
        polar=dict(radialaxis=dict(visible=True, range=[0, 100])),
        title="KPI Impact Radar (1–100 Score)",
        height=460,
        margin=dict(t=55, b=80, l=70, r=70),
        legend=dict(orientation="h", y=-0.22),
    )
    st.plotly_chart(fig_radar, use_container_width=True)

with chart_col2:
    melted = opt_df.melt(id_vars=["Option", "Summary"], value_vars=metrics_cols, var_name="KPI Dimension", value_name="Score")
    fig_bar = px.bar(
        melted,
        x="KPI Dimension",
        y="Score",
        color="Option",
        barmode="group",
        title="Strategic Options A, B & C — Dimension Breakdown",
        range_y=[0, 105],
        height=460,
    )
    fig_bar.update_layout(margin=dict(t=55, b=95, l=30, r=20), legend=dict(orientation="h", y=-0.32))
    st.plotly_chart(fig_bar, use_container_width=True)

st.dataframe(opt_df[["Option", "Summary"] + metrics_cols], use_container_width=True, hide_index=True)
