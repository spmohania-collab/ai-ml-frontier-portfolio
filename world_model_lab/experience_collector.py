"""Stage 1: Physics Environment Experience Collector.

Collects real (s_t, a_t, r_t, s_{t+1}) transitions from CartPole-v1 or
Pendulum-v1 using a random policy, returning a structured DataFrame.
"""

from __future__ import annotations

from typing import Tuple

import gymnasium as gym
import numpy as np
import pandas as pd

# Maps env name -> (obs_dim, is_discrete, action_dim)
ENV_SPECS = {
    "CartPole-v1": {"obs_dim": 4, "is_discrete": True, "action_dim": 1, "action_space_n": 2},
    "Pendulum-v1": {"obs_dim": 3, "is_discrete": False, "action_dim": 1, "action_space_n": None},
}


def collect_transitions(
    env_name: str = "CartPole-v1",
    n_steps: int = 1000,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Roll out a random policy in `env_name` for `n_steps` steps.

    Returns a DataFrame with columns:
        s0 … s{obs_dim-1}  : state components at time t
        a0 … a{act_dim-1}  : action(s) taken
        reward              : scalar reward r_t
        ns0 … ns{obs_dim-1}: next state components at time t+1
        done                : episode termination flag
        episode             : episode index
    """
    specs = ENV_SPECS.get(env_name, ENV_SPECS["CartPole-v1"])
    obs_dim = specs["obs_dim"]
    is_discrete = specs["is_discrete"]

    env = gym.make(env_name)
    env.action_space.seed(seed)
    env.reset(seed=seed)

    rows = []
    obs, _ = env.reset()
    episode = 0
    collected = 0

    while collected < n_steps:
        if is_discrete:
            action = env.action_space.sample()
            action_vec = [float(action)]
        else:
            action = env.action_space.sample()          # shape (1,)
            action_vec = action.tolist()

        next_obs, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated

        row = list(obs) + action_vec + [float(reward)] + list(next_obs) + [done, episode]
        rows.append(row)
        collected += 1

        if done:
            obs, _ = env.reset()
            episode += 1
        else:
            obs = next_obs

    env.close()

    s_cols  = [f"s{i}" for i in range(obs_dim)]
    a_cols  = [f"a{i}" for i in range(len(action_vec))]
    ns_cols = [f"ns{i}" for i in range(obs_dim)]
    cols = s_cols + a_cols + ["reward"] + ns_cols + ["done", "episode"]
    return pd.DataFrame(rows, columns=cols)


def get_obs_action_dims(env_name: str) -> Tuple[int, int, bool]:
    """Return (obs_dim, action_dim, is_discrete) for the chosen environment."""
    specs = ENV_SPECS.get(env_name, ENV_SPECS["CartPole-v1"])
    return specs["obs_dim"], specs["action_dim"], specs["is_discrete"]


def summarise_buffer(df: pd.DataFrame) -> dict:
    """Quick statistics about the experience buffer."""
    return {
        "total_steps": len(df),
        "episodes": int(df["episode"].max()) + 1,
        "mean_reward": round(float(df["reward"].mean()), 4),
        "total_reward": round(float(df["reward"].sum()), 2),
        "done_rate": round(float(df["done"].mean()), 4),
    }
