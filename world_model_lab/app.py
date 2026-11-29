"""
World Model Lab
===============

A compact Streamlit app that:

1. Collects 500 CartPole-v1 transitions ``(state, action, reward, next_state)``.
2. Trains a small PyTorch MLP dynamics model ``f(state, action) -> (next_state, reward)``.
3. Plots (Plotly) the training-loss curve **and** a True vs 20-step Imagined trajectory.
4. Runs Model-Predictive Control (MPC): 30 candidate action plans are simulated
   inside the learned neural model, and the best trajectory is plotted.

Libraries used: torch, gymnasium, numpy, pandas, plotly, streamlit.
"""

from __future__ import annotations

import random
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

import gymnasium as gym

import plotly.graph_objects as go
from plotly.subplots import make_subplots

import streamlit as st

# ----------------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------------
ENV_NAME = "CartPole-v1"

NUM_TRANSITIONS = 500          # (1) collect 500 transitions
STATE_DIM = 4                  # CartPole state: x, x_dot, theta, theta_dot
N_ACTIONS = 2                  # CartPole actions: 0 (push left), 1 (push right)

HIDDEN_DIM = 64                # compact MLP hidden width
NUM_EPOCHS = 200               # training epochs
BATCH_SIZE = 32
LEARNING_RATE = 1e-3
SEED = 0

IMAGINE_STEPS = 20             # 20-step imagined trajectory

MPC_NUM_CANDIDATES = 30        # (3) simulate 30 candidate action plans
MPC_HORIZON = 15               # length of each candidate action plan
MPC_EPISODE_STEPS = 100        # real-env steps for the full MPC loop (bonus)
MPC_REWARD_WEIGHT = 1.0        # weight on model-predicted reward
MPC_SHAPING_WEIGHT = 1.0       # weight on "keep pole upright / cart centered" shaping

STATE_LABELS = [
    "cart position x",
    "cart velocity x_dot",
    "pole angle theta",
    "pole angular velocity theta_dot",
]


# ----------------------------------------------------------------------------
# Reproducibility
# ----------------------------------------------------------------------------
def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# ----------------------------------------------------------------------------
# (1) Data collection: 500 CartPole-v1 transitions
# ----------------------------------------------------------------------------
def collect_transitions(
    env_name: str = ENV_NAME,
    num_transitions: int = NUM_TRANSITIONS,
    seed: int = SEED,
) -> pd.DataFrame:
    """Collect ``num_transitions`` (state, action, reward, next_state) tuples.

    Actions are sampled at random from the environment's action space.  When an
    episode terminates or truncates, the environment is reset and sampling
    continues until enough transitions have been gathered.  Returns a pandas
    DataFrame (plus flattened ``state_i`` / ``next_state_i`` columns).
    """
    env = gym.make(env_name)
    rng = np.random.default_rng(seed)

    records: List[Dict] = []
    obs, _ = env.reset(seed=seed)
    obs = np.asarray(obs, dtype=np.float32)

    while len(records) < num_transitions:
        action = int(rng.integers(0, env.action_space.n))
        next_obs, reward, terminated, truncated, _ = env.step(action)
        next_obs = np.asarray(next_obs, dtype=np.float32)

        records.append(
            {
                "state": obs.copy(),
                "action": action,
                "reward": float(reward),
                "next_state": next_obs.copy(),
            }
        )

        if terminated or truncated:
            obs, _ = env.reset()
            obs = np.asarray(obs, dtype=np.float32)
        else:
            obs = next_obs

    env.close()

    df = pd.DataFrame(records)
    # Convenience flattened columns (pandas-friendly).
    for i in range(STATE_DIM):
        df[f"state_{i}"] = df["state"].apply(lambda s, i=i: float(s[i]))
        df[f"next_state_{i}"] = df["next_state"].apply(lambda s, i=i: float(s[i]))
    return df


def dataframe_to_tensors(
    df: pd.DataFrame,
    n_actions: int = N_ACTIONS,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Convert the transition DataFrame into model-ready torch tensors."""
    states = torch.tensor(np.stack(df["state"].to_numpy()), dtype=torch.float32)
    next_states = torch.tensor(np.stack(df["next_state"].to_numpy()), dtype=torch.float32)
    actions = torch.tensor(df["action"].to_numpy(), dtype=torch.long)
    rewards = torch.tensor(df["reward"].to_numpy(), dtype=torch.float32)
    action_onehot = F.one_hot(actions, num_classes=n_actions).float()
    return states, action_onehot, rewards, next_states


# ----------------------------------------------------------------------------
# (2) Compact PyTorch MLP dynamics model  f(state, action) -> (next_state, reward)
# ----------------------------------------------------------------------------
class DynamicsModel(nn.Module):
    """Small MLP that predicts the next state and the reward.

    Input  : concatenation of ``state`` (state_dim) and one-hot ``action`` (n_actions).
    Output : ``[next_state (state_dim), reward (1)]``.
    """

    def __init__(self, state_dim: int = STATE_DIM, n_actions: int = N_ACTIONS, hidden_dim: int = HIDDEN_DIM):
        super().__init__()
        self.state_dim = state_dim
        self.n_actions = n_actions
        self.net = nn.Sequential(
            nn.Linear(state_dim + n_actions, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, state_dim + 1),
        )

    def forward(self, state: torch.Tensor, action_onehot: torch.Tensor):
        x = torch.cat([state, action_onehot], dim=-1)
        out = self.net(x)
        next_state = out[..., : self.state_dim]
        reward = out[..., self.state_dim]
        return next_state, reward


def train_dynamics(
    model: nn.Module,
    states: torch.Tensor,
    action_onehot: torch.Tensor,
    rewards: torch.Tensor,
    next_states: torch.Tensor,
    epochs: int = NUM_EPOCHS,
    batch_size: int = BATCH_SIZE,
    lr: float = LEARNING_RATE,
    seed: int = SEED,
) -> List[float]:
    """Train with Adam + MSE on (next_state, reward); return per-epoch loss."""
    torch.manual_seed(seed)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()

    n = states.shape[0]
    loss_history: List[float] = []

    model.train()
    for _epoch in range(epochs):
        perm = torch.randperm(n)
        epoch_loss = 0.0
        for i in range(0, n, batch_size):
            idx = perm[i : i + batch_size]
            pred_next, pred_reward = model(states[idx], action_onehot[idx])
            loss_next = loss_fn(pred_next, next_states[idx])
            loss_reward = loss_fn(pred_reward, rewards[idx])
            loss = loss_next + loss_reward

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item() * idx.shape[0]
        loss_history.append(epoch_loss / n)

    model.eval()
    return loss_history


# ----------------------------------------------------------------------------
# Rolling out inside the learned model
# ----------------------------------------------------------------------------
def rollout_in_model(
    model: nn.Module,
    state0: Sequence[float],
    actions: Sequence[int],
    n_actions: int = N_ACTIONS,
) -> Tuple[np.ndarray, float]:
    """Simulate ``actions`` inside the learned model from ``state0``.

    Returns the imagined trajectory (length len(actions)+1, including start)
    and the summed model-predicted reward.
    """
    model.eval()
    state = torch.as_tensor(np.asarray(state0, dtype=np.float32).copy()).clone()

    traj = [state.detach().cpu().numpy().copy()]
    total_reward = 0.0

    with torch.no_grad():
        for a in actions:
            onehot = torch.zeros(n_actions, dtype=torch.float32)
            onehot[int(a)] = 1.0
            pred_next, pred_reward = model(state.unsqueeze(0), onehot.unsqueeze(0))
            state = pred_next.squeeze(0)
            total_reward += float(pred_reward.item())
            traj.append(state.detach().cpu().numpy().copy())

    return np.asarray(traj, dtype=np.float32), total_reward


# ----------------------------------------------------------------------------
# True vs 20-step Imagined trajectory
# ----------------------------------------------------------------------------
def stabilizing_policy(state: Sequence[float]) -> int:
    """Simple CartPole heuristic used to generate a sensible action sequence.

    Keeps the pole upright and the cart near the centre, which lets us collect
    a clean 20-step *true* trajectory to compare against the model's imagination.
    """
    x, x_dot, theta, theta_dot = (float(v) for v in state)
    return 1 if (theta + 0.1 * theta_dot + 0.01 * x + 0.001 * x_dot) > 0 else 0


def true_and_imagined_trajectory(
    model: nn.Module,
    env_name: str = ENV_NAME,
    seed: int = SEED,
    steps: int = IMAGINE_STEPS,
    n_actions: int = N_ACTIONS,
) -> Tuple[np.ndarray, np.ndarray, List[int]]:
    """Compare a true env rollout vs the learned model's imagined rollout.

    Both start from the same initial state and are driven by the *same* action
    sequence.  Returns (true_traj, imagined_traj, actions).
    """
    env = gym.make(env_name)
    obs, _ = env.reset(seed=seed)
    obs0 = np.asarray(obs, dtype=np.float32).copy()

    true_traj = [obs0.copy()]
    actions: List[int] = []
    state = obs0.copy()

    for _ in range(steps):
        action = stabilizing_policy(state)
        actions.append(action)
        next_obs, _reward, terminated, truncated, _ = env.step(action)
        next_obs = np.asarray(next_obs, dtype=np.float32).copy()
        true_traj.append(next_obs.copy())
        state = next_obs
        if terminated or truncated:
            break

    env.close()

    true_arr = np.asarray(true_traj, dtype=np.float32)
    imagined_arr, _ = rollout_in_model(model, obs0, actions, n_actions=n_actions)
    return true_arr, imagined_arr, actions


# ----------------------------------------------------------------------------
# (3) Model-Predictive Control: 30 candidate plans inside the learned model
# ----------------------------------------------------------------------------
def state_score(state: Sequence[float]) -> float:
    """Shaping reward: prefer pole upright & cart centred (used inside the model)."""
    x, x_dot, theta, theta_dot = (float(v) for v in state)
    return -(1.0 * theta**2 + 0.1 * theta_dot**2 + 0.1 * x**2 + 0.01 * x_dot**2)


def score_candidate(
    model: nn.Module,
    state0: Sequence[float],
    plan: Sequence[int],
    n_actions: int = N_ACTIONS,
    reward_weight: float = MPC_REWARD_WEIGHT,
    shaping_weight: float = MPC_SHAPING_WEIGHT,
) -> Tuple[float, np.ndarray]:
    """Simulate one candidate plan inside the model; return (score, trajectory).

    Score = sum of model-predicted rewards + shaping on model-predicted states.
    """
    traj, pred_reward_sum = rollout_in_model(model, state0, plan, n_actions=n_actions)
    shaping = float(sum(state_score(s) for s in traj[1:]))
    total = reward_weight * pred_reward_sum + shaping_weight * shaping
    return total, traj


def mpc_plan(
    model: nn.Module,
    state0: Sequence[float],
    num_candidates: int = MPC_NUM_CANDIDATES,
    horizon: int = MPC_HORIZON,
    n_actions: int = N_ACTIONS,
    rng: np.random.Generator | None = None,
    reward_weight: float = MPC_REWARD_WEIGHT,
    shaping_weight: float = MPC_SHAPING_WEIGHT,
    seed: int = SEED,
) -> Dict:
    """MPC random-shooting: simulate ``num_candidates`` plans inside the model.

    Returns a dict with the candidate plans, their scores, and the best plan /
    best trajectory.  ``num_candidates`` defaults to 30.
    """
    if rng is None:
        rng = np.random.default_rng(seed)

    # Sample `num_candidates` random action plans, each of length `horizon`.
    candidate_plans = rng.integers(0, n_actions, size=(num_candidates, horizon))

    best_total = -np.inf
    best_plan = candidate_plans[0].copy()
    best_traj: np.ndarray | None = None
    candidate_totals = np.zeros(num_candidates, dtype=np.float64)

    for k in range(num_candidates):
        plan = candidate_plans[k]
        total, traj = score_candidate(
            model,
            state0,
            plan,
            n_actions=n_actions,
            reward_weight=reward_weight,
            shaping_weight=shaping_weight,
        )
        candidate_totals[k] = total
        if total > best_total:
            best_total = total
            best_plan = plan.copy()
            best_traj = traj

    return {
        "num_candidates": num_candidates,
        "horizon": horizon,
        "candidate_plans": candidate_plans,
        "candidate_totals": candidate_totals,
        "best_plan": best_plan,
        "best_total": float(best_total),
        "best_trajectory": best_traj if best_traj is not None else np.asarray([state0], dtype=np.float32),
    }


def run_mpc_episode(
    model: nn.Module,
    env_name: str = ENV_NAME,
    seed: int = SEED,
    episode_steps: int = MPC_EPISODE_STEPS,
    num_candidates: int = MPC_NUM_CANDIDATES,
    horizon: int = MPC_HORIZON,
    n_actions: int = N_ACTIONS,
    reward_weight: float = MPC_REWARD_WEIGHT,
    shaping_weight: float = MPC_SHAPING_WEIGHT,
) -> Dict:
    """Full MPC loop in the real env: replan with `num_candidates` each step.

    At every step, simulate `num_candidates` candidate plans inside the learned
    model, execute the first action of the best plan, then replan.  Returns the
    real trajectory, actions taken, total reward, and the first planning result.
    """
    env = gym.make(env_name)
    obs, _ = env.reset(seed=seed)
    state = np.asarray(obs, dtype=np.float32).copy()

    real_traj = [state.copy()]
    actions_taken: List[int] = []
    total_reward = 0.0
    rng = np.random.default_rng(seed + 12345)
    first_plan: Dict | None = None

    for _ in range(episode_steps):
        plan_result = mpc_plan(
            model,
            state,
            num_candidates=num_candidates,
            horizon=horizon,
            n_actions=n_actions,
            rng=rng,
            reward_weight=reward_weight,
            shaping_weight=shaping_weight,
        )
        if first_plan is None:
            first_plan = plan_result

        action = int(plan_result["best_plan"][0])  # execute first action, then replan
        next_obs, reward, terminated, truncated, _ = env.step(action)
        next_obs = np.asarray(next_obs, dtype=np.float32).copy()

        total_reward += float(reward)
        actions_taken.append(action)
        real_traj.append(next_obs.copy())
        state = next_obs

        if terminated or truncated:
            break

    env.close()
    return {
        "real_trajectory": np.asarray(real_traj, dtype=np.float32),
        "actions_taken": actions_taken,
        "total_reward": total_reward,
        "first_plan": first_plan,
    }


# ----------------------------------------------------------------------------
# Plotly figures
# ----------------------------------------------------------------------------
def make_loss_figure(loss_history: Sequence[float]) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=list(range(1, len(loss_history) + 1)),
            y=list(loss_history),
            mode="lines",
            name="training loss",
        )
    )
    fig.update_layout(
        title="Training Loss Curve (MSE on next_state + reward)",
        xaxis_title="epoch",
        yaxis_title="loss",
        template="plotly_white",
    )
    return fig


def _traj_subplots_2x2() -> go.Figure:
    return make_subplots(rows=2, cols=2, subplot_titles=STATE_LABELS)


def make_true_vs_imagined_figure(
    true_traj: np.ndarray,
    imagined_traj: np.ndarray,
    title: str = "True vs 20-step Imagined Trajectory",
) -> go.Figure:
    fig = _traj_subplots_2x2()
    t_true = np.arange(len(true_traj))
    t_img = np.arange(len(imagined_traj))
    for d in range(STATE_DIM):
        row, col = d // 2 + 1, d % 2 + 1
        fig.add_trace(
            go.Scatter(x=t_true, y=true_traj[:, d], mode="lines", name="true",
                       legendgroup="true", showlegend=(d == 0), line=dict(color="blue")),
            row=row, col=col,
        )
        fig.add_trace(
            go.Scatter(x=t_img, y=imagined_traj[:, d], mode="lines", name="imagined",
                       legendgroup="imagined", showlegend=(d == 0), line=dict(color="red", dash="dash")),
            row=row, col=col,
        )
    fig.update_layout(title=title, template="plotly_white", height=650)
    return fig


def make_single_trajectory_figure(
    traj: np.ndarray,
    title: str,
    color: str = "green",
    name: str = "trajectory",
) -> go.Figure:
    fig = _traj_subplots_2x2()
    t = np.arange(len(traj))
    for d in range(STATE_DIM):
        row, col = d // 2 + 1, d % 2 + 1
        fig.add_trace(
            go.Scatter(x=t, y=traj[:, d], mode="lines", name=name, showlegend=False, line=dict(color=color)),
            row=row, col=col,
        )
    fig.update_layout(title=title, template="plotly_white", height=650)
    return fig


def make_mpc_best_figure(best_traj: np.ndarray, title: str = "MPC Best Trajectory (inside learned model)") -> go.Figure:
    return make_single_trajectory_figure(best_traj, title=title, color="green", name="best")


# ----------------------------------------------------------------------------
# Streamlit pipeline (cached)
# ----------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def get_transitions(seed: int = SEED) -> pd.DataFrame:
    return collect_transitions(seed=seed)


@st.cache_resource(show_spinner=False)
def get_trained_model(seed: int = SEED):
    df = get_transitions(seed=seed)
    states, action_onehot, rewards, next_states = dataframe_to_tensors(df)
    torch.manual_seed(seed)
    model = DynamicsModel()
    loss_history = train_dynamics(model, states, action_onehot, rewards, next_states, seed=seed)
    return model, loss_history


# ----------------------------------------------------------------------------
# Streamlit app
# ----------------------------------------------------------------------------
def main() -> None:
    st.set_page_config(page_title="World Model Lab", layout="wide")
    st.title("World Model Lab")
    st.caption(f"CartPole-v1 world model + Model-Predictive Control  |  seed={SEED}")

    set_seed(SEED)

    # ---- (1) Collect 500 transitions ----
    with st.spinner("Collecting 500 CartPole-v1 transitions..."):
        df = get_transitions(seed=SEED)

    st.subheader("1. Collected transitions")
    st.write(f"**{len(df)}** transitions collected from `{ENV_NAME}` (random policy): `(state, action, reward, next_state)`.")
    show_cols = ["state_0", "state_1", "state_2", "state_3", "action", "reward",
                 "next_state_0", "next_state_1", "next_state_2", "next_state_3"]
    st.dataframe(df[show_cols].head(10))
    st.write(
        f"Mean reward = {df['reward'].mean():.4f}; "
        f"action balance = {df['action'].mean():.3f} (fraction action=1)"
    )

    # ---- (2) Train compact MLP dynamics model ----
    with st.spinner("Training PyTorch MLP dynamics model f(state, action) -> (next_state, reward)..."):
        model, loss_history = get_trained_model(seed=SEED)

    st.subheader("2. World model + Training Loss")
    st.write(
        "Compact MLP `f(state, action) -> (next_state, reward)` "
        f"(hidden={HIDDEN_DIM}, epochs={NUM_EPOCHS}, batch={BATCH_SIZE}, lr={LEARNING_RATE}). "
        f"Final training loss = **{loss_history[-1]:.6f}** (started at {loss_history[0]:.6f})."
    )

    col_loss, col_traj = st.columns(2)
    with col_loss:
        st.plotly_chart(make_loss_figure(loss_history), width="stretch")
    with col_traj:
        true_traj, imagined_traj, actions = true_and_imagined_trajectory(model, seed=SEED, steps=IMAGINE_STEPS)
        n_true = len(true_traj) - 1
        st.plotly_chart(
            make_true_vs_imagined_figure(true_traj, imagined_traj, title=f"True vs 20-step Imagined Trajectory"),
            width="stretch",
        )
        st.caption(f"Same start state + same action sequence; true env lasted {n_true} steps, model imagines {len(imagined_traj) - 1}.")

    st.markdown("**Training loss curve** and **true vs imagined** figures are rendered with Plotly above.")

    # ---- (3) Model-Predictive Control ----
    st.subheader("3. Model-Predictive Control (MPC)")

    # Required: simulate 30 candidate action plans inside the learned model; plot best.
    env = gym.make(ENV_NAME)
    obs0, _ = env.reset(seed=SEED)
    env.close()
    state0 = np.asarray(obs0, dtype=np.float32).copy()

    plan = mpc_plan(model, state0, num_candidates=MPC_NUM_CANDIDATES, horizon=MPC_HORIZON, seed=SEED)
    st.write(
        f"MPC random-shooting: **{plan['num_candidates']} candidate action plans** "
        f"(horizon={plan['horizon']}) simulated inside the learned neural model. "
        f"Best predicted score = **{plan['best_total']:.4f}**; best plan = `{plan['best_plan'].tolist()}`."
    )

    st.plotly_chart(make_mpc_best_figure(plan["best_trajectory"]), width="stretch")

    # Candidate score distribution (Plotly), small extra view.
    score_fig = go.Figure(go.Bar(x=list(range(len(plan["candidate_totals"]))), y=plan["candidate_totals"].tolist(), name="score"))
    score_fig.update_layout(title="Score of each of the 30 candidate plans", xaxis_title="candidate", yaxis_title="score", template="plotly_white", height=300)
    st.plotly_chart(score_fig, width="stretch")

    # Bonus: full MPC episode in the real env (replan with 30 candidates each step).
    with st.spinner("Running full MPC episode in the real environment..."):
        mpc_run = run_mpc_episode(model, seed=SEED, num_candidates=MPC_NUM_CANDIDATES, horizon=MPC_HORIZON)
    st.write(
        f"Full MPC loop in real env: {len(mpc_run['actions_taken'])} steps, "
        f"total real reward = **{mpc_run['total_reward']:.1f}**."
    )
    st.plotly_chart(
        make_single_trajectory_figure(mpc_run["real_trajectory"], title="Real CartPole trajectory under MPC", color="purple", name="real"),
        width="stretch",
    )

    st.success("Done. World model trained and MPC trajectories plotted.")


if __name__ == "__main__":
    main()
