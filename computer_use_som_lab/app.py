from __future__ import annotations

import os
import pandas as pd
from PIL import Image
import streamlit as st

from som_engine import (
    MODEL_FALLBACK_CHAIN,
    detect_som_regions,
    draw_target_crosshair,
    generate_synthetic_ui,
    plan_actions_with_gemini,
    simulate_grounded_plan,
)

st.set_page_config(
    page_title="Computer Use Set-of-Mark (SoM) Visual Grounding Lab",
    page_icon="🎯",
    layout="wide",
)

# ---------------------------------------------------------------------------
# Sidebar Controls
# ---------------------------------------------------------------------------
st.sidebar.title("🎯 Computer Use SoM Lab")
api_key = st.sidebar.text_input(
    "Gemini API Key (Optional)",
    value=os.environ.get("GEMINI_API_KEY", ""),
    type="password",
    help="Enter your Gemini API key for live multimodal grounding, or leave blank for Simulated Grounding.",
)
model_choice = st.sidebar.selectbox("Gemini Model (503/429 Auto-Fallback)", MODEL_FALLBACK_CHAIN, index=0)

st.sidebar.divider()
source_mode = st.sidebar.radio("Screen Source", ["Synthetic Desktop/SaaS UI", "Upload Custom Screenshot (PNG/JPG)"])
screen_preset = "SaaS Analytics Console"
uploaded_file = None
if source_mode == "Synthetic Desktop/SaaS UI":
    screen_preset = st.sidebar.selectbox(
        "Mock UI Screen Preset",
        ["SaaS Analytics Console", "Cloud Billing & Settings", "Confirm Deploy Modal"],
    )
else:
    uploaded_file = st.sidebar.file_uploader("Upload Screenshot", type=["png", "jpg", "jpeg"])

min_area = st.sidebar.slider("Contour Min Area (px²)", min_value=400, max_value=4000, value=1200, step=200)

# ---------------------------------------------------------------------------
# Load Image & Run Set-of-Mark Detector
# ---------------------------------------------------------------------------
gt_elements = None
if source_mode == "Upload Custom Screenshot (PNG/JPG)" and uploaded_file is not None:
    raw_img = Image.open(uploaded_file).convert("RGB")
else:
    raw_img, gt_elements = generate_synthetic_ui(screen_preset)

annotated_img, lookup_df = detect_som_regions(raw_img, min_area=min_area)

# ---------------------------------------------------------------------------
# Header & Task Input
# ---------------------------------------------------------------------------
st.title("🎯 OS / GUI 'Computer Use' Visual Grounding Lab")
st.caption("OpenCV Set-of-Mark (SoM) Contour Detection + Gemini 2.5 Flash Multimodal Action Planner")

preset_tasks = [
    "Click the Export CSV button and toggle Dark Mode",
    "Click Run Pipeline and Save Settings",
    "Click the Search Input and type revenue_report",
]
task_preset = st.selectbox("Preset Computer-Use Task", preset_tasks)
task_input = st.text_input("Natural-Language UI Task", value=task_preset)

run_btn = st.button("🤖 Ground & Plan UI Actions", type="primary")

if run_btn or "som_plan" not in st.session_state:
    if api_key.strip():
        try:
            with st.spinner(f"Sending SoM annotated image to {model_choice}..."):
                plan, used_model = plan_actions_with_gemini(
                    api_key=api_key.strip(),
                    annotated_img=annotated_img,
                    lookup_df=lookup_df,
                    task=task_input,
                    preferred_model=model_choice,
                )
            st.session_state.som_plan = plan
            st.session_state.som_mode = f"Live Multimodal ({used_model})"
        except Exception as exc:
            st.error(f"Gemini grounding failed: {exc}")
            st.session_state.som_plan = simulate_grounded_plan(task_input, lookup_df, gt_elements)
            st.session_state.som_mode = "Simulated Grounding Fallback"
    else:
        st.session_state.som_plan = simulate_grounded_plan(task_input, lookup_df, gt_elements)
        st.session_state.som_mode = "Simulated Grounding (No API Key)"

plan = st.session_state.som_plan
crosshair_img = draw_target_crosshair(annotated_img, plan.steps)

st.info(
    f"**Mode:** {st.session_state.som_mode}  |  **Detected SoM Regions:** {len(lookup_df)}  |  "
    f"**Planned Steps:** {len(plan.steps)}"
)

# ---------------------------------------------------------------------------
# Visual Grounding Display + Coordinate Lookup Table
# ---------------------------------------------------------------------------
col_img, col_tbl = st.columns([1.6, 1])

with col_img:
    st.subheader("🖼️ Set-of-Mark Annotated Screen + Red Target Crosshair")
    st.image(crosshair_img, use_container_width=True)

with col_tbl:
    st.subheader("📍 Grounded Action Plan")
    st.success(plan.task_summary)
    if plan.steps:
        plan_rows = [
            {
                "Step": i + 1,
                "Action": s.action_type,
                "Box ID": f"[{s.target_box_id}]",
                "Target (X, Y)": f"({s.x}, {s.y})",
                "Text": s.text_to_type or "—",
                "Reasoning": s.reasoning,
            }
            for i, s in enumerate(plan.steps)
        ]
        st.dataframe(pd.DataFrame(plan_rows), use_container_width=True, hide_index=True)

    st.subheader("🔢 SoM Coordinate Lookup Table")
    st.dataframe(lookup_df, use_container_width=True, hide_index=True, height=320)
