"""Stage 3: Model-Predictive Control (MPC) Imagination Planner.

Two planning algorithms:
  * Random Shooting – sample N random action sequences, pick the best.
  * CEM (Cross-Entropy Method) – iteratively refine a Gaussian action distribution.

Planning happens entirely inside the learned neural world model—zero real-env
calls during the planning phase.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np

from world_model import TrainResult, imagine_rollout


# ---------------------------------------------------------------------------
# Data containers
# ---------------------------------------------------------------------------

@dataclass
class MPCResult:
    best_actions: np.ndarray           # (H, act_dim)
    best_states: np.ndarray            # (H+1, obs_dim)
    best_rewards: np.ndarray           # (H,)
    best_total_reward: float
    all_total_rewards: np.ndarray      # (N,) or (N,) after final CEM iter
    all_rollout_states: np.ndarray     # (N, H+1, obs_dim) for fan chart
    method: str
    n_candidates: int
    horizon: int


# ---------------------------------------------------------------------------
# Action space helpers
# ---------------------------------------------------------------------------

def _sample_actions(
    n: int,
    horizon: int,
    act_dim: int,
    is_discrete: bool,
    act_n: Optional[int],
    rng: np.random.Generator,
    low: float = -2.0,
    high: float = 2.0,
) -> np.ndarray:
    """Return (n, horizon, act_dim) action sequences."""
    if is_discrete:
        seqs = rng.integers(0, act_n, size=(n, horizon, act_dim)).astype(np.float32)
    else:
        seqs = rng.uniform(low, high, size=(n, horizon, act_dim)).astype(np.float32)
    return seqs


# ---------------------------------------------------------------------------
# Random Shooting
# ---------------------------------------------------------------------------

def random_shooting(
    result: TrainResult,
    init_state: np.ndarray,
    horizon: int,
    n_candidates: int,
    is_discrete: bool,
    act_n: Optional[int],
    act_low: float = -2.0,
    act_high: float = 2.0,
    rng: Optional[np.random.Generator] = None,
    gamma: float = 0.98,
) -> MPCResult:
    if rng is None:
        rng = np.random.default_rng(0)

    seqs = _sample_actions(n_candidates, horizon, result.act_dim, is_discrete, act_n, rng, act_low, act_high)

    all_states  = np.zeros((n_candidates, horizon + 1, result.obs_dim), dtype=np.float32)
    all_rewards = np.zeros((n_candidates,), dtype=np.float32)

    for i, actions in enumerate(seqs):
        states, rewards = imagine_rollout(result, init_state, actions)
        disc = np.array([gamma ** t for t in range(horizon)], dtype=np.float32)
        total_r = float((rewards * disc).sum())
        all_states[i]  = states
        all_rewards[i] = total_r

    best_idx = int(np.argmax(all_rewards))
    best_states, best_rwds = imagine_rollout(result, init_state, seqs[best_idx])

    return MPCResult(
        best_actions=seqs[best_idx],
        best_states=best_states,
        best_rewards=best_rwds,
        best_total_reward=float(all_rewards[best_idx]),
        all_total_rewards=all_rewards,
        all_rollout_states=all_states,
        method="Random Shooting",
        n_candidates=n_candidates,
        horizon=horizon,
    )


# ---------------------------------------------------------------------------
# Cross-Entropy Method (CEM)
# ---------------------------------------------------------------------------

def cem_planning(
    result: TrainResult,
    init_state: np.ndarray,
    horizon: int,
    n_candidates: int,
    is_discrete: bool,
    act_n: Optional[int],
    act_low: float = -2.0,
    act_high: float = 2.0,
    n_elite: Optional[int] = None,
    n_iter: int = 5,
    rng: Optional[np.random.Generator] = None,
    gamma: float = 0.98,
    noise_floor: float = 0.1,
) -> MPCResult:
    if rng is None:
        rng = np.random.default_rng(0)
    if n_elite is None:
        n_elite = max(2, n_candidates // 5)

    H, D = horizon, result.act_dim

    if is_discrete:
        # For discrete envs fall back to random shooting (CEM on integers is non-trivial)
        return random_shooting(result, init_state, horizon, n_candidates, is_discrete, act_n, act_low, act_high, rng, gamma)

    mu  = np.zeros((H, D), dtype=np.float32)
    std = np.ones((H, D), dtype=np.float32) * ((act_high - act_low) / 4.0)

    all_states  = np.zeros((n_candidates, H + 1, result.obs_dim), dtype=np.float32)
    all_rewards = np.zeros(n_candidates, dtype=np.float32)

    for it in range(n_iter):
        seqs = (rng.standard_normal((n_candidates, H, D)).astype(np.float32) * std + mu).clip(act_low, act_high)
        disc = np.array([gamma ** t for t in range(H)], dtype=np.float32)

        for i, actions in enumerate(seqs):
            states, rewards = imagine_rollout(result, init_state, actions)
            all_states[i]  = states
            all_rewards[i] = float((rewards * disc).sum())

        elite_idx = np.argsort(all_rewards)[-n_elite:]
        elite_seqs = seqs[elite_idx]           # (n_elite, H, D)
        mu  = elite_seqs.mean(axis=0)
        std = (elite_seqs.std(axis=0) + noise_floor).clip(noise_floor, 10.0)

    best_idx = int(np.argmax(all_rewards))
    best_states, best_rwds = imagine_rollout(result, init_state, seqs[best_idx])

    return MPCResult(
        best_actions=seqs[best_idx],
        best_states=best_states,
        best_rewards=best_rwds,
        best_total_reward=float(all_rewards[best_idx]),
        all_total_rewards=all_rewards,
        all_rollout_states=all_states,
        method=f"CEM ({n_iter} iters, {n_elite} elites)",
        n_candidates=n_candidates,
        horizon=horizon,
    )
