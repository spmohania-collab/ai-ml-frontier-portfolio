"""Stage 2: Learned PyTorch Neural World Model.

f_θ(s_t, a_t) → (Δs_t, r̂_t)

The network predicts the STATE DELTA (next_state - state) plus the reward
for a given (state, action) pair.  During rollout the deltas are accumulated
to obtain multi-step imagined trajectories.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


# ---------------------------------------------------------------------------
# Model Architecture
# ---------------------------------------------------------------------------

class DynamicsRewardNet(nn.Module):
    """Multi-layer MLP that jointly predicts (Δs, r) from (s, a)."""

    def __init__(self, obs_dim: int, act_dim: int, hidden: int = 256, n_layers: int = 3):
        super().__init__()
        in_dim = obs_dim + act_dim
        layers: List[nn.Module] = []
        for _ in range(n_layers):
            layers += [nn.Linear(in_dim, hidden), nn.SiLU()]
            in_dim = hidden
        # Two heads: state delta + reward scalar
        self.trunk = nn.Sequential(*layers)
        self.delta_head  = nn.Linear(hidden, obs_dim)
        self.reward_head = nn.Linear(hidden, 1)
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=0.5)
                nn.init.zeros_(m.bias)

    def forward(self, s: torch.Tensor, a: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x = torch.cat([s, a], dim=-1)
        h = self.trunk(x)
        delta = self.delta_head(h)
        reward = self.reward_head(h).squeeze(-1)
        return delta, reward


# ---------------------------------------------------------------------------
# Training result container
# ---------------------------------------------------------------------------

@dataclass
class TrainResult:
    model: DynamicsRewardNet
    obs_mean: np.ndarray
    obs_std: np.ndarray
    act_mean: np.ndarray
    act_std: np.ndarray
    rew_mean: float
    rew_std: float
    train_losses: List[float]
    val_losses: List[float]
    obs_dim: int
    act_dim: int
    elapsed_s: float
    epochs_run: int
    device: str


# ---------------------------------------------------------------------------
# Data helpers
# ---------------------------------------------------------------------------

def _build_tensors(df: pd.DataFrame, obs_dim: int, act_dim: int):
    s_cols  = [f"s{i}"  for i in range(obs_dim)]
    a_cols  = [f"a{i}"  for i in range(act_dim)]
    ns_cols = [f"ns{i}" for i in range(obs_dim)]

    S   = df[s_cols].values.astype(np.float32)
    A   = df[a_cols].values.astype(np.float32)
    R   = df["reward"].values.astype(np.float32)
    NS  = df[ns_cols].values.astype(np.float32)
    dS  = NS - S   # target: state delta

    return S, A, R, dS


def _normalise(arr: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    mu  = arr.mean(axis=0)
    std = arr.std(axis=0).clip(1e-6)
    return (arr - mu) / std, mu, std


# ---------------------------------------------------------------------------
# Training entry-point
# ---------------------------------------------------------------------------

def train_world_model(
    df: pd.DataFrame,
    obs_dim: int,
    act_dim: int,
    hidden: int = 256,
    n_layers: int = 3,
    epochs: int = 60,
    batch_size: int = 256,
    lr: float = 3e-4,
    val_frac: float = 0.1,
    seed: int = 0,
    progress_callback=None,
) -> TrainResult:
    """Train DynamicsRewardNet on the experience buffer."""
    torch.manual_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    S, A, R, dS = _build_tensors(df, obs_dim, act_dim)

    # Normalise inputs & targets
    S_n,  obs_mean, obs_std  = _normalise(S)
    A_n,  act_mean, act_std  = _normalise(A)
    dS_n = (dS - dS.mean(axis=0)) / dS.std(axis=0).clip(1e-6)   # delta normalised separately
    rew_mean, rew_std = float(R.mean()), float(R.std()) + 1e-6
    R_n = (R - rew_mean) / rew_std

    # Store delta normalisation inside the model for easy rollout
    delta_mean = dS.mean(axis=0).astype(np.float32)
    delta_std  = dS.std(axis=0).clip(1e-6).astype(np.float32)

    n = len(S)
    split = max(1, int(n * (1 - val_frac)))
    idx = np.random.permutation(n)
    tr_idx, val_idx = idx[:split], idx[split:]

    def make_loader(ind, shuffle=True):
        ds = TensorDataset(
            torch.from_numpy(S_n[ind]),
            torch.from_numpy(A_n[ind]),
            torch.from_numpy(dS_n[ind]),
            torch.from_numpy(R_n[ind]),
        )
        return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, drop_last=False)

    tr_loader  = make_loader(tr_idx, shuffle=True)
    val_loader = make_loader(val_idx, shuffle=False)

    model = DynamicsRewardNet(obs_dim, act_dim, hidden=hidden, n_layers=n_layers).to(device)
    optimiser = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, T_max=epochs, eta_min=lr * 0.05)

    train_losses, val_losses = [], []
    t0 = time.time()

    for epoch in range(epochs):
        model.train()
        ep_loss = 0.0
        for s_b, a_b, ds_b, r_b in tr_loader:
            s_b, a_b, ds_b, r_b = s_b.to(device), a_b.to(device), ds_b.to(device), r_b.to(device)
            pred_delta, pred_r = model(s_b, a_b)
            loss = nn.functional.mse_loss(pred_delta, ds_b) + 0.5 * nn.functional.mse_loss(pred_r, r_b)
            optimiser.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimiser.step()
            ep_loss += loss.item() * len(s_b)
        scheduler.step()
        train_losses.append(ep_loss / len(tr_idx))

        model.eval()
        v_loss = 0.0
        with torch.no_grad():
            for s_b, a_b, ds_b, r_b in val_loader:
                s_b, a_b, ds_b, r_b = s_b.to(device), a_b.to(device), ds_b.to(device), r_b.to(device)
                pred_delta, pred_r = model(s_b, a_b)
                v = nn.functional.mse_loss(pred_delta, ds_b) + 0.5 * nn.functional.mse_loss(pred_r, r_b)
                v_loss += v.item() * len(s_b)
        val_losses.append(v_loss / max(1, len(val_idx)))

        if progress_callback:
            progress_callback(epoch + 1, epochs, train_losses[-1], val_losses[-1])

    model.eval()
    # Attach normalisation arrays as buffers for rollout
    model.register_buffer("delta_mean_buf", torch.from_numpy(delta_mean))
    model.register_buffer("delta_std_buf",  torch.from_numpy(delta_std))

    return TrainResult(
        model=model,
        obs_mean=obs_mean, obs_std=obs_std,
        act_mean=act_mean, act_std=act_std,
        rew_mean=rew_mean, rew_std=rew_std,
        train_losses=train_losses, val_losses=val_losses,
        obs_dim=obs_dim, act_dim=act_dim,
        elapsed_s=round(time.time() - t0, 2),
        epochs_run=epochs,
        device=device,
    )


# ---------------------------------------------------------------------------
# Imagination rollout helper
# ---------------------------------------------------------------------------

def imagine_rollout(
    result: TrainResult,
    init_state: np.ndarray,
    actions: np.ndarray,            # shape (H, act_dim)
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Roll the learned world model forward for H steps.

    Returns:
        states  – (H+1, obs_dim)  raw (unnormalized) state trajectory
        rewards – (H,)            predicted rewards at each step
    """
    model = result.model
    device = result.device
    model.eval()

    s = init_state.copy().astype(np.float32)
    H = len(actions)
    states  = np.zeros((H + 1, result.obs_dim), dtype=np.float32)
    rewards = np.zeros(H, dtype=np.float32)
    states[0] = s

    with torch.no_grad():
        for t in range(H):
            # Normalise inputs
            s_n = (s - result.obs_mean) / result.obs_std
            a   = actions[t].astype(np.float32)
            a_n = (a - result.act_mean) / result.act_std

            s_t = torch.from_numpy(s_n).unsqueeze(0).to(device)
            a_t = torch.from_numpy(a_n).unsqueeze(0).to(device)
            pred_delta_n, pred_r_n = model(s_t, a_t)

            # Unnormalize delta
            delta_n = pred_delta_n.squeeze(0).cpu().numpy()
            delta   = delta_n * model.delta_std_buf.numpy() + model.delta_mean_buf.numpy()

            # Unnormalize reward
            r = float(pred_r_n.item()) * result.rew_std + result.rew_mean

            s = s + delta
            states[t + 1]  = s
            rewards[t]     = r

    return states, rewards


# ---------------------------------------------------------------------------
# True vs Imagined drift comparison
# ---------------------------------------------------------------------------

def compute_drift(
    result: TrainResult,
    df: pd.DataFrame,
    horizon: int = 20,
    n_seeds: int = 8,
    rng: Optional[np.random.Generator] = None,
) -> pd.DataFrame:
    """
    For `n_seeds` random starting transitions pick `horizon` consecutive steps
    from the buffer and compare true next-states vs imagined next-states.

    Returns DataFrame with columns: seed, step, true_mse, dimension
    """
    if rng is None:
        rng = np.random.default_rng(0)

    obs_dim = result.obs_dim
    act_dim = result.act_dim
    s_cols  = [f"s{i}"  for i in range(obs_dim)]
    a_cols  = [f"a{i}"  for i in range(act_dim)]
    ns_cols = [f"ns{i}" for i in range(obs_dim)]

    # Only use non-terminal transitions so we have clean consecutive windows
    clean = df[~df["done"]].reset_index(drop=True)
    max_start = len(clean) - horizon - 1
    if max_start <= 0:
        return pd.DataFrame(columns=["seed", "step", "mse"])

    rows = []
    for seed_i in range(n_seeds):
        start = int(rng.integers(0, max_start))
        window = clean.iloc[start : start + horizon]
        init_s = window.iloc[0][s_cols].values.astype(np.float32)
        actions = window[a_cols].values.astype(np.float32)
        true_states = np.vstack(
            [window.iloc[0][s_cols].values]
            + [window.iloc[k][ns_cols].values for k in range(horizon)]
        ).astype(np.float32)

        imag_states, _ = imagine_rollout(result, init_s, actions)

        for step in range(1, horizon + 1):
            mse = float(np.mean((imag_states[step] - true_states[step]) ** 2))
            rows.append({"seed": seed_i, "step": step, "mse": mse})

    return pd.DataFrame(rows)


from typing import Optional  # noqa: E402  (placed after first use to satisfy the linter at module level)
