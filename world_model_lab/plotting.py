"""Shared Plotly figure builders for the World Model Lab."""

from __future__ import annotations

from typing import List, Optional

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots


DARK = "plotly_dark"
COLORS = [
    "#38BDF8", "#F59E0B", "#10B981", "#EC4899",
    "#6366F1", "#F87171", "#A78BFA", "#34D399",
]


# ---------------------------------------------------------------------------
# Stage 2: Training loss curves
# ---------------------------------------------------------------------------

def fig_training_loss(train_losses: List[float], val_losses: List[float]) -> go.Figure:
    epochs = list(range(1, len(train_losses) + 1))
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=epochs, y=train_losses, mode="lines", name="Train Loss",
                             line=dict(color=COLORS[0], width=2)))
    fig.add_trace(go.Scatter(x=epochs, y=val_losses,   mode="lines", name="Val Loss",
                             line=dict(color=COLORS[1], width=2, dash="dot")))
    fig.update_layout(
        title="Neural World Model — Training & Validation Loss",
        xaxis_title="Epoch",
        yaxis_title="MSE Loss (normalised)",
        template=DARK,
        height=350,
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
    )
    return fig


# ---------------------------------------------------------------------------
# Stage 2: True Physics vs Imagined Trajectory Drift
# ---------------------------------------------------------------------------

def fig_imagination_drift(drift_df: pd.DataFrame) -> go.Figure:
    """Plot mean ± std of MSE across seed rollouts per lookahead step."""
    if drift_df.empty:
        fig = go.Figure()
        fig.update_layout(title="No drift data", template=DARK)
        return fig

    agg = drift_df.groupby("step")["mse"].agg(["mean", "std"]).reset_index()
    steps = agg["step"].tolist()
    mean  = agg["mean"].tolist()
    std   = agg["std"].fillna(0).tolist()
    upper = [m + s for m, s in zip(mean, std)]
    lower = [max(0.0, m - s) for m, s in zip(mean, std)]

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=steps + steps[::-1],
        y=upper + lower[::-1],
        fill="toself",
        fillcolor="rgba(99,102,241,0.18)",
        line=dict(color="rgba(0,0,0,0)"),
        name="±1 Std",
        hoverinfo="skip",
    ))
    fig.add_trace(go.Scatter(
        x=steps, y=mean, mode="lines+markers",
        line=dict(color=COLORS[2], width=2.5),
        marker=dict(size=6),
        name="Mean MSE",
    ))
    fig.update_layout(
        title="True Physics vs Imagined Trajectory — MSE Drift over Lookahead Steps",
        xaxis_title="Lookahead Step",
        yaxis_title="State MSE (raw space)",
        template=DARK,
        height=380,
    )
    return fig


# ---------------------------------------------------------------------------
# Stage 3: MPC Fan Chart
# ---------------------------------------------------------------------------

def fig_mpc_fan_chart(
    all_rollout_states: np.ndarray,   # (N, H+1, obs_dim)
    best_states: np.ndarray,          # (H+1, obs_dim)
    all_rewards: np.ndarray,          # (N,)
    dim_idx: int = 0,
    dim_name: str = "s0",
    method: str = "Random Shooting",
) -> go.Figure:
    """
    Fan chart: each candidate rollout plotted as a faint trace;
    the best plan shown in vivid colour.
    """
    N, Hp1, _ = all_rollout_states.shape
    H = Hp1 - 1
    steps = list(range(H + 1))

    # Normalise rewards to [0,1] for opacity
    rw_min, rw_max = float(all_rewards.min()), float(all_rewards.max())
    rw_range = max(rw_max - rw_min, 1e-6)
    norm_rw = (all_rewards - rw_min) / rw_range

    fig = go.Figure()

    # Fan: all candidates (sorted by reward so better ones drawn on top)
    order = np.argsort(all_rewards)
    for i in order:
        alpha = 0.08 + 0.3 * float(norm_rw[i])
        fig.add_trace(go.Scatter(
            x=steps,
            y=all_rollout_states[i, :, dim_idx].tolist(),
            mode="lines",
            line=dict(color=f"rgba(99,102,241,{alpha:.2f})", width=1),
            showlegend=False,
            hoverinfo="skip",
        ))

    # Best plan
    fig.add_trace(go.Scatter(
        x=steps,
        y=best_states[:, dim_idx].tolist(),
        mode="lines+markers",
        name=f"Best Plan (R={all_rewards[np.argmax(all_rewards)]:.2f})",
        line=dict(color="#F59E0B", width=3),
        marker=dict(size=7, color="#F59E0B"),
    ))

    fig.update_layout(
        title=f"MPC Imagined Rollout Fan Chart ({method}) — Dimension: {dim_name}",
        xaxis_title="Horizon Step",
        yaxis_title=f"State Dimension {dim_name}",
        template=DARK,
        height=440,
    )
    return fig


# ---------------------------------------------------------------------------
# Stage 3: Reward distribution across candidates
# ---------------------------------------------------------------------------

def fig_reward_histogram(all_rewards: np.ndarray, method: str) -> go.Figure:
    best_idx = int(np.argmax(all_rewards))
    fig = go.Figure()
    fig.add_trace(go.Histogram(
        x=all_rewards,
        nbinsx=25,
        marker_color="#6366F1",
        name="All Candidates",
        opacity=0.75,
    ))
    fig.add_vline(
        x=float(all_rewards[best_idx]),
        line=dict(color="#F59E0B", width=2.5, dash="dash"),
        annotation_text=f"Best: {all_rewards[best_idx]:.2f}",
        annotation_position="top right",
    )
    fig.update_layout(
        title=f"{method} — Imagined Total Reward Distribution (N={len(all_rewards)} candidates)",
        xaxis_title="Discounted Total Reward",
        yaxis_title="Count",
        template=DARK,
        height=320,
    )
    return fig


# ---------------------------------------------------------------------------
# Experience buffer overview
# ---------------------------------------------------------------------------

def fig_state_hist(df: pd.DataFrame, obs_dim: int) -> go.Figure:
    s_cols = [f"s{i}" for i in range(obs_dim)]
    n_cols = len(s_cols)
    fig = make_subplots(rows=1, cols=n_cols, subplot_titles=s_cols)
    for j, col in enumerate(s_cols):
        fig.add_trace(
            go.Histogram(x=df[col], nbinsx=40, marker_color=COLORS[j % len(COLORS)],
                         name=col, showlegend=False),
            row=1, col=j + 1,
        )
    fig.update_layout(template=DARK, height=260,
                      title="Experience Buffer — State Dimension Distributions")
    return fig


def fig_reward_time(df: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=list(range(len(df))),
        y=df["reward"].rolling(50, min_periods=1).mean().tolist(),
        mode="lines",
        line=dict(color=COLORS[0], width=1.5),
        name="Reward (rolling 50)",
    ))
    fig.update_layout(
        template=DARK, height=240,
        title="Experience Buffer — Reward over Time (rolling mean)",
        xaxis_title="Step", yaxis_title="Reward",
    )
    return fig
