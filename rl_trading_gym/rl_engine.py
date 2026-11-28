from __future__ import annotations

from typing import Any

import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
import yfinance as yf


ACTION_TO_POS = {0: 0.0, 1: 1.0, 2: -1.0}
ACTION_LABELS = {0: "Flat/Cash", 1: "Long", 2: "Short"}


def fetch_nse_data(ticker: str = "RELIANCE.NS", period: str = "2y") -> tuple[pd.DataFrame, str]:
    """Load historical daily OHLCV via yfinance with clean fallback if network/API fails."""
    source = f"yfinance ({ticker}, {period})"
    try:
        df = yf.download(ticker, period=period, interval="1d", progress=False, auto_adjust=True)
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = [c[0] for c in df.columns]
        df = df.dropna(subset=["Close", "High", "Low"]).copy()
        if len(df) >= 120:
            df.index = pd.to_datetime(df.index)
            return df, source
    except Exception:
        pass

    # Deterministic synthetic fallback if offline
    source = f"Synthetic Fallback ({ticker})"
    rng = np.random.default_rng(42)
    dates = pd.bdate_range(end="2026-11-28", periods=500)
    rets = rng.normal(0.0005, 0.014, size=len(dates))
    close = 2800.0 * np.cumprod(1.0 + rets)
    high = close * (1.0 + rng.uniform(0.002, 0.018, size=len(dates)))
    low = close * (1.0 - rng.uniform(0.002, 0.018, size=len(dates)))
    df = pd.DataFrame({"Close": close, "High": high, "Low": low}, index=dates)
    return df, source


def engineer_features(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Compute [5d_return, 20d_return, RSI_norm, ATR_norm] and 1d forward/step returns."""
    df = raw_df.copy()
    close = df["Close"].astype(float)
    high = df["High"].astype(float)
    low = df["Low"].astype(float)

    df["ret_1d"] = close.pct_change()
    df["ret_5d"] = close.pct_change(5)
    df["ret_20d"] = close.pct_change(20)

    # 14-day RSI normalized to [-1, 1]
    delta = close.diff()
    gain = delta.clip(lower=0.0).rolling(14).mean()
    loss = (-delta.clip(upper=0.0)).rolling(14).mean()
    rs = gain / loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    df["rsi_norm"] = ((rsi.fillna(50.0) - 50.0) / 50.0).clip(-1.0, 1.0)

    # 14-day ATR normalized by Close
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(14).mean()
    df["atr_norm"] = (atr / close).fillna(0.01)

    df = df.dropna(subset=["ret_1d", "ret_5d", "ret_20d", "rsi_norm", "atr_norm"]).copy()
    return df


class TradingEnv(gym.Env):
    """Custom Gymnasium Environment for 3-action NSE equity trading with 0.05% transaction cost."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        df: pd.DataFrame,
        tx_cost: float = 0.0005,
        drawdown_penalty: float = 0.25,
    ) -> None:
        super().__init__()
        self.df = df.reset_index()
        self.tx_cost = tx_cost
        self.drawdown_penalty = drawdown_penalty

        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(5,),
            dtype=np.float32,
        )
        # 0: Flat/Cash, 1: Long, 2: Short
        self.action_space = spaces.Discrete(3)

        self.features = self.df[["ret_5d", "ret_20d", "rsi_norm", "atr_norm"]].to_numpy(dtype=np.float32)
        self.ret_1d = self.df["ret_1d"].to_numpy(dtype=np.float64)
        self.prices = self.df["Close"].to_numpy(dtype=np.float64)

        self.current_step = 0
        self.position = 0.0
        self.equity = 1.0
        self.peak_equity = 1.0

    def _get_obs(self) -> np.ndarray:
        f = self.features[self.current_step]
        return np.array([f[0], f[1], f[2], f[3], self.position], dtype=np.float32)

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        self.current_step = 0
        self.position = 0.0
        self.equity = 1.0
        self.peak_equity = 1.0
        return self._get_obs(), {"equity": self.equity}

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        new_pos = ACTION_TO_POS[int(action)]
        turnover = abs(new_pos - self.position)
        trade_cost = turnover * self.tx_cost

        # Step return realized on next bar
        next_idx = self.current_step + 1
        terminated = next_idx >= len(self.df) - 1

        market_ret = self.ret_1d[next_idx] if next_idx < len(self.df) else 0.0
        net_step_ret = (new_pos * market_ret) - trade_cost

        self.equity *= max(1e-6, 1.0 + net_step_ret)
        self.peak_equity = max(self.peak_equity, self.equity)
        drawdown = (self.peak_equity - self.equity) / self.peak_equity

        reward = float((net_step_ret * 100.0) - (self.drawdown_penalty * drawdown * 100.0))
        self.position = new_pos
        self.current_step = next_idx

        info = {
            "equity": self.equity,
            "drawdown": drawdown,
            "position": self.position,
            "trade_executed": turnover > 0,
        }
        return self._get_obs(), reward, terminated, False, info


class ActorCritic(nn.Module):
    """PyTorch Actor-Critic network mapping 5D observation -> 3 action logits + state value."""

    def __init__(self, obs_dim: int = 5, action_dim: int = 3, hidden_dim: int = 64) -> None:
        super().__init__()
        self.shared = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
        )
        self.actor = nn.Linear(hidden_dim, action_dim)
        self.critic = nn.Linear(hidden_dim, 1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.shared(x)
        return self.actor(h), self.critic(h).squeeze(-1)


def train_and_evaluate_rl(
    df: pd.DataFrame,
    episodes: int = 100,
    lr: float = 0.0025,
    gamma: float = 0.99,
    tx_cost: float = 0.0005,
    drawdown_penalty: float = 0.25,
    seed: int = 42,
) -> dict[str, Any]:
    """Train Actor-Critic on first 80% of dates and evaluate out-of-sample on unseen 20%."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    split_idx = int(len(df) * 0.80)
    train_df = df.iloc[:split_idx].copy()
    test_df = df.iloc[split_idx:].copy()

    train_env = TradingEnv(train_df, tx_cost=tx_cost, drawdown_penalty=drawdown_penalty)
    test_env = TradingEnv(test_df, tx_cost=tx_cost, drawdown_penalty=drawdown_penalty)

    model = ActorCritic(obs_dim=5, action_dim=3, hidden_dim=64)
    optimizer = optim.Adam(model.parameters(), lr=lr)

    episode_rewards: list[float] = []
    episode_equities: list[float] = []

    for ep in range(episodes):
        obs, _ = train_env.reset()
        log_probs: list[torch.Tensor] = []
        values: list[torch.Tensor] = []
        rewards: list[float] = []
        entropies: list[torch.Tensor] = []

        done = False
        while not done:
            obs_t = torch.tensor(obs, dtype=torch.float32).unsqueeze(0)
            logits, value = model(obs_t)
            dist = torch.distributions.Categorical(logits=logits)
            action = dist.sample()

            next_obs, reward, terminated, truncated, info = train_env.step(int(action.item()))
            log_probs.append(dist.log_prob(action))
            values.append(value)
            rewards.append(reward)
            entropies.append(dist.entropy())

            obs = next_obs
            done = terminated or truncated

        # Discounted returns
        returns: list[float] = []
        G = 0.0
        for r in reversed(rewards):
            G = r + gamma * G
            returns.insert(0, G)

        returns_t = torch.tensor(returns, dtype=torch.float32)
        values_t = torch.cat(values)
        log_probs_t = torch.cat(log_probs)
        entropies_t = torch.cat(entropies)

        advantages = returns_t - values_t.detach()
        if len(advantages) > 1:
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        entropy_coef = max(0.002, 0.02 * (1.0 - ep / max(1, episodes)))
        actor_loss = -(log_probs_t * advantages).mean()
        critic_loss = 0.5 * (returns_t - values_t).pow(2).mean()
        loss = actor_loss + critic_loss - entropy_coef * entropies_t.mean()

        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 0.5)
        optimizer.step()

        episode_rewards.append(float(sum(rewards)))
        episode_equities.append(float(info["equity"]))

    # Out-of-sample deterministic evaluation on unseen 20% dates
    obs, _ = test_env.reset()
    test_dates = test_df.index.to_list()
    test_prices = test_df["Close"].to_numpy(dtype=float)

    rl_equity = [1.0]
    actions_taken: list[int] = []
    positions: list[float] = [0.0]
    trade_count = 0

    done = False
    while not done:
        with torch.no_grad():
            obs_t = torch.tensor(obs, dtype=torch.float32).unsqueeze(0)
            logits, _ = model(obs_t)
            action = int(torch.argmax(logits, dim=-1).item())

        next_obs, _, terminated, truncated, info = test_env.step(action)
        rl_equity.append(float(info["equity"]))
        actions_taken.append(action)
        positions.append(float(info["position"]))
        if info["trade_executed"]:
            trade_count += 1
        obs = next_obs
        done = terminated or truncated

    # Align lengths for plotting
    n_pts = len(rl_equity)
    eval_dates = test_dates[:n_pts]
    eval_prices = test_prices[:n_pts]
    bh_equity = eval_prices / eval_prices[0]

    eval_df = pd.DataFrame(
        {
            "Date": eval_dates,
            "Close": eval_prices,
            "RL_Equity": rl_equity,
            "BuyHold_Equity": bh_equity,
            "Position": positions[:n_pts],
        }
    )

    # Identify BUY (entering Long or covering Short) and SELL (entering Short or exiting Long) markers
    eval_df["Prev_Pos"] = eval_df["Position"].shift(1).fillna(0.0)
    eval_df["Signal"] = np.where(
        eval_df["Position"] > eval_df["Prev_Pos"],
        "BUY",
        np.where(eval_df["Position"] < eval_df["Prev_Pos"], "SELL", "HOLD"),
    )

    return {
        "train_size": len(train_df),
        "test_size": len(test_df),
        "episode_rewards": episode_rewards,
        "episode_equities": episode_equities,
        "eval_df": eval_df,
        "rl_total_return_pct": (rl_equity[-1] - 1.0) * 100.0,
        "bh_total_return_pct": (bh_equity[-1] - 1.0) * 100.0,
        "trade_count": trade_count,
    }
