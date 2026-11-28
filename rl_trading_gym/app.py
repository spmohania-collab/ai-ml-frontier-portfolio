from __future__ import annotations

import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
import torch
import torch.nn as nn
import yfinance as yf

st.set_page_config(
    page_title="RL Trading Gym — Gymnasium & Actor-Critic",
    page_icon="📈",
    layout="wide",
)


# ---------------------------------------------------------------------------
# Data Loading & Technical Feature Engineering (5d_return, 20d_return, RSI, ATR)
# ---------------------------------------------------------------------------
@st.cache_data(ttl=600)
def fetch_market_data(ticker: str, period: str) -> pd.DataFrame:
    df = yf.download(ticker, period=period, progress=False, auto_adjust=True)
    if df.empty:
        return df
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df[["High", "Low", "Close"]].dropna().copy()

    close = df["Close"].astype(float)
    high = df["High"].astype(float)
    low = df["Low"].astype(float)

    df["ret_1d"] = close.pct_change().fillna(0.0)
    df["ret_5d"] = close.pct_change(5).fillna(0.0)
    df["ret_20d"] = close.pct_change(20).fillna(0.0)

    # 14-day RSI
    delta = close.diff()
    gain = delta.clip(lower=0.0).rolling(14).mean()
    loss = (-delta.clip(upper=0.0)).rolling(14).mean()
    rs = gain / loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    df["rsi_14"] = rsi.fillna(50.0)

    # 14-day ATR normalized by Close
    prev_close = close.shift(1).fillna(close)
    tr = pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()],
        axis=1,
    ).max(axis=1)
    atr_14 = tr.rolling(14).mean().bfill()
    df["atr_pct"] = (atr_14 / close).fillna(0.0)

    return df.iloc[20:].copy()


def normalize_features(train_df: pd.DataFrame, test_df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Fit standardization on train_df only (leakage-free) and transform both splits."""
    cols = ["ret_5d", "ret_20d", "atr_pct"]
    means = train_df[cols].mean().values
    stds = train_df[cols].std().replace(0.0, 1.0).values

    def _build(frame: pd.DataFrame) -> np.ndarray:
        scaled = (frame[cols].values - means) / stds
        rsi_norm = ((frame["rsi_14"].values - 50.0) / 50.0).reshape(-1, 1)
        # Order: [5d_return, 20d_return, RSI_norm, ATR_norm]
        return np.column_stack([scaled[:, 0], scaled[:, 1], rsi_norm[:, 0], scaled[:, 2]]).astype(np.float32)

    return _build(train_df), _build(test_df)


# ---------------------------------------------------------------------------
# Custom Gymnasium Environment (TradingEnv)
# ---------------------------------------------------------------------------
class TradingEnv(gym.Env):
    """
    Gymnasium Trading Environment.
    Observation: [5d_return, 20d_return, RSI_norm, ATR_norm, current_position]
    Actions: 0 = Flat/Cash (0), 1 = Long (+1), 2 = Short (-1)
    Reward: net equity change minus drawdown penalty.
    """

    metadata = {"render_modes": []}
    ACTION_TO_POS = {0: 0, 1: 1, 2: -1}

    def __init__(
        self,
        features: np.ndarray,
        daily_returns: np.ndarray,
        fee_pct: float = 0.05,
        drawdown_penalty: float = 0.15,
    ) -> None:
        super().__init__()
        self.features = features
        self.daily_returns = daily_returns
        self.fee_rate = fee_pct / 100.0
        self.drawdown_penalty = drawdown_penalty
        self.n_steps = len(features) - 1

        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(5,), dtype=np.float32
        )
        self.action_space = spaces.Discrete(3)

        self.idx = 0
        self.position = 0
        self.equity = 1.0
        self.peak_equity = 1.0

    def _get_obs(self) -> np.ndarray:
        return np.append(self.features[self.idx], float(self.position)).astype(np.float32)

    def reset(self, *, seed: int | None = None, options: dict | None = None) -> tuple[np.ndarray, dict]:
        super().reset(seed=seed)
        self.idx = 0
        self.position = 0
        self.equity = 1.0
        self.peak_equity = 1.0
        return self._get_obs(), {}

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict]:
        new_pos = self.ACTION_TO_POS[int(action)]
        traded = abs(new_pos - self.position)
        fee = self.fee_rate * traded

        next_ret = float(self.daily_returns[self.idx + 1])
        net_ret = (new_pos * next_ret) - fee

        prev_equity = self.equity
        self.equity = max(1e-6, self.equity * (1.0 + net_ret))
        self.peak_equity = max(self.peak_equity, self.equity)

        net_equity_change = (self.equity - prev_equity) / prev_equity
        drawdown = (self.peak_equity - self.equity) / self.peak_equity
        reward = float(net_equity_change - self.drawdown_penalty * drawdown)

        self.position = new_pos
        self.idx += 1
        terminated = self.idx >= self.n_steps
        truncated = False
        obs = self._get_obs() if not terminated else np.zeros(5, dtype=np.float32)
        info = {"position": new_pos, "net_ret": net_ret, "equity": self.equity}
        return obs, reward, terminated, truncated, info


# ---------------------------------------------------------------------------
# PyTorch Actor-Critic Agent (nn.Module)
# ---------------------------------------------------------------------------
class ActorCriticNet(nn.Module):
    def __init__(self, state_dim: int = 5, hidden_dim: int = 64, action_dim: int = 3) -> None:
        super().__init__()
        self.shared = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.actor = nn.Linear(hidden_dim, action_dim)
        self.critic = nn.Linear(hidden_dim, 1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.shared(x)
        return self.actor(h), self.critic(h)


def train_actor_critic(
    env: TradingEnv,
    episodes: int,
    lr: float,
    progress_cb=None,
) -> tuple[ActorCriticNet, list[float]]:
    torch.manual_seed(42)
    np.random.seed(42)

    model = ActorCriticNet()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    gamma = 0.98
    episode_rewards: list[float] = []

    for ep in range(1, episodes + 1):
        obs, _ = env.reset(seed=42 + ep)
        log_probs: list[torch.Tensor] = []
        values: list[torch.Tensor] = []
        rewards: list[float] = []
        entropies: list[torch.Tensor] = []

        done = False
        while not done:
            s_t = torch.from_numpy(obs).unsqueeze(0)
            logits, value = model(s_t)
            dist = torch.distributions.Categorical(logits=logits)
            action = dist.sample()

            log_probs.append(dist.log_prob(action))
            values.append(value.squeeze())
            entropies.append(dist.entropy())

            next_obs, reward, terminated, truncated, _ = env.step(int(action.item()))
            rewards.append(reward)
            obs = next_obs
            done = terminated or truncated

        returns = []
        g = 0.0
        for r in reversed(rewards):
            g = r + gamma * g
            returns.insert(0, g)
        returns_t = torch.tensor(returns, dtype=torch.float32)
        values_t = torch.stack(values)
        advantages = returns_t - values_t.detach()
        if advantages.std() > 1e-8:
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        actor_loss = -(torch.stack(log_probs) * advantages).mean()
        critic_loss = nn.functional.mse_loss(values_t, returns_t)
        entropy_bonus = torch.stack(entropies).mean()
        loss = actor_loss + 0.5 * critic_loss - 0.01 * entropy_bonus

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        ep_score = float(np.sum(rewards) * 100.0)
        episode_rewards.append(ep_score)
        if progress_cb is not None and (ep % max(1, episodes // 15) == 0 or ep == episodes):
            progress_cb(ep, episode_rewards)

    return model, episode_rewards


def evaluate_agent(model: ActorCriticNet, env: TradingEnv, test_df: pd.DataFrame) -> pd.DataFrame:
    model.eval()
    obs, _ = env.reset(seed=99)
    positions = [0]
    rl_returns = [0.0]

    done = False
    while not done:
        with torch.no_grad():
            logits, _ = model(torch.from_numpy(obs).unsqueeze(0))
            action = int(logits.argmax(dim=1).item())
        next_obs, _, terminated, truncated, info = env.step(action)
        positions.append(info["position"])
        rl_returns.append(info["net_ret"])
        obs = next_obs
        done = terminated or truncated

    eval_df = test_df.copy().iloc[: len(positions)].copy()
    eval_df["position"] = positions
    eval_df["rl_ret"] = rl_returns
    eval_df["rl_equity"] = (1.0 + eval_df["rl_ret"]).cumprod() * 100.0
    eval_df["bh_equity"] = (eval_df["Close"] / eval_df["Close"].iloc[0]) * 100.0
    eval_df["pos_diff"] = eval_df["position"].diff().fillna(eval_df["position"])
    return eval_df


# ---------------------------------------------------------------------------
# Plotly Telemetry Charts
# ---------------------------------------------------------------------------
def build_reward_chart(episode_rewards: list[float]) -> go.Figure:
    eps = list(range(1, len(episode_rewards) + 1))
    ma = pd.Series(episode_rewards).rolling(window=min(12, max(1, len(episode_rewards))), min_periods=1).mean()
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(x=eps, y=episode_rewards, mode="lines", name="Episode Reward", line=dict(color="#6366f1", width=1.5))
    )
    fig.add_trace(
        go.Scatter(x=eps, y=ma, mode="lines", name="Moving Avg", line=dict(color="#10b981", width=2.8))
    )
    fig.update_layout(
        title="Episode Reward Curve (Training Progress)",
        xaxis_title="Episode",
        yaxis_title="Cumulative Episode Score (%)",
        template="plotly_dark",
        height=420,
        margin=dict(l=40, r=20, t=55, b=40),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


def build_oos_chart(eval_df: pd.DataFrame, ticker: str) -> go.Figure:
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.10,
        row_heights=[0.52, 0.48],
        subplot_titles=(
            "Out-of-Sample Equity Curve (Unseen 20% Dates): RL Agent vs. Buy & Hold",
            f"{ticker} Price & Autonomous BUY / SELL Decisions",
        ),
    )
    fig.add_trace(
        go.Scatter(x=eval_df.index, y=eval_df["rl_equity"], mode="lines", name="RL Agent", line=dict(color="#10b981", width=2.5)),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(x=eval_df.index, y=eval_df["bh_equity"], mode="lines", name="Buy & Hold", line=dict(color="#94a3b8", width=2, dash="dot")),
        row=1,
        col=1,
    )

    fig.add_trace(
        go.Scatter(x=eval_df.index, y=eval_df["Close"], mode="lines", name="Close Price", line=dict(color="#38bdf8", width=1.8)),
        row=2,
        col=1,
    )
    buys = eval_df[eval_df["pos_diff"] > 0]
    sells = eval_df[eval_df["pos_diff"] < 0]
    if not buys.empty:
        fig.add_trace(
            go.Scatter(
                x=buys.index,
                y=buys["Close"],
                mode="markers",
                name="BUY",
                marker=dict(symbol="triangle-up", size=11, color="#22c55e"),
            ),
            row=2,
            col=1,
        )
    if not sells.empty:
        fig.add_trace(
            go.Scatter(
                x=sells.index,
                y=sells["Close"],
                mode="markers",
                name="SELL",
                marker=dict(symbol="triangle-down", size=11, color="#ef4444"),
            ),
            row=2,
            col=1,
        )

    fig.update_layout(
        template="plotly_dark",
        height=640,
        margin=dict(l=40, r=20, t=55, b=40),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


# ---------------------------------------------------------------------------
# Streamlit UI
# ---------------------------------------------------------------------------
st.title("📈 Deep Reinforcement Learning Trading Gym")
st.caption("Gymnasium `TradingEnv` + PyTorch Actor-Critic Agent (Actions: Flat / Long / Short · 0.05% Fee)")

with st.sidebar:
    st.header("⚙️ Environment & Actor-Critic Controls")
    ticker = st.text_input("NSE Ticker", value="RELIANCE.NS")
    period = st.selectbox("History Period", options=["1y", "2y", "5y"], index=1)
    episodes = st.slider("Training Episodes", min_value=50, max_value=300, value=100, step=10)
    learning_rate = st.selectbox("Learning Rate", options=[0.0005, 0.001, 0.005], index=1)
    fee_pct = st.number_input(
        "Transaction Fee %",
        min_value=0.0,
        max_value=1.0,
        value=0.05,
        step=0.01,
        format="%.2f",
    )
    train_clicked = st.button("Train RL Agent", type="primary", use_container_width=True)

market_df = fetch_market_data(ticker.strip(), period)
if market_df.empty or len(market_df) < 60:
    st.error(f"Could not fetch sufficient market data for '{ticker}'.")
    st.stop()

split_idx = int(len(market_df) * 0.80)
train_df = market_df.iloc[:split_idx]
test_df = market_df.iloc[split_idx:]

st.info(
    f"Loaded **{len(market_df)}** daily bars for `{ticker.strip()}` · "
    f"Train (80%): **{len(train_df)}** days · Unseen Test (20%): **{len(test_df)}** days"
)

kpi_slot = st.empty()
col_a, col_b = st.columns([1, 1.35])
reward_chart_slot = col_a.empty()
oos_chart_slot = col_b.empty()

if train_clicked:
    x_train, x_test = normalize_features(train_df, test_df)
    train_env = TradingEnv(x_train, train_df["ret_1d"].values, fee_pct=fee_pct)
    test_env = TradingEnv(x_test, test_df["ret_1d"].values, fee_pct=fee_pct)

    def on_progress(ep: int, rewards_hist: list[float]) -> None:
        reward_chart_slot.plotly_chart(
            build_reward_chart(rewards_hist),
            use_container_width=True,
            key=f"reward_chart_{ep}",
        )

    with st.spinner(f"Training Actor-Critic agent for {episodes} episodes..."):
        model, ep_rewards = train_actor_critic(
            train_env,
            episodes=episodes,
            lr=learning_rate,
            progress_cb=on_progress,
        )

    eval_df = evaluate_agent(model, test_env, test_df)
    rl_total_ret = float(eval_df["rl_equity"].iloc[-1] - 100.0)
    bh_total_ret = float(eval_df["bh_equity"].iloc[-1] - 100.0)
    rl_std = float(eval_df["rl_ret"].std())
    sharpe = (float(eval_df["rl_ret"].mean()) / rl_std * np.sqrt(252)) if rl_std > 1e-8 else 0.0
    total_trades = int((eval_df["pos_diff"] != 0).sum())

    with kpi_slot.container():
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("RL Out-of-Sample Return", f"{rl_total_ret:+.2f}%")
        k2.metric("Buy & Hold Return", f"{bh_total_ret:+.2f}%")
        k3.metric("RL Annualized Sharpe", f"{sharpe:.2f}")
        k4.metric("Total Position Changes", f"{total_trades}")

    reward_chart_slot.plotly_chart(build_reward_chart(ep_rewards), use_container_width=True, key="reward_chart_final")
    oos_chart_slot.plotly_chart(build_oos_chart(eval_df, ticker.strip()), use_container_width=True, key="oos_chart_final")
else:
    with kpi_slot.container():
        st.caption("Configure the sidebar parameters and click **Train RL Agent** to start training.")
