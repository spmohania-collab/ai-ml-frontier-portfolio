"""
VLA Robotics Lab
================
A self-contained Vision-Language-Action (VLA) robotics playground:

  * 2D top-down pick-and-place physics environment with a 2-link arm
  * 64x64 RGB camera observations rendered at every step
  * PyTorch multimodal policy (Conv2d vision encoder + language embedding)
  * Behaviour-cloning + DAgger training with live loss / success dashboards
  * Streamlit UI with a step-by-step trajectory animation

Run with:
    streamlit run app.py --server.port 8533
"""

from __future__ import annotations

import math
import time
from collections import deque
from dataclasses import dataclass

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw

# ---------------------------------------------------------------------------
# World / rendering constants
# ---------------------------------------------------------------------------
WORLD = 200.0                       # world is 200 x 200 units
IMG_SIZE = 64                       # camera observation resolution
SUPERSAMPLE = 4                     # render at 256 then downsample to 64
BASE = np.array([100.0, 100.0])     # shoulder position
L1, L2 = 52.0, 42.0                 # upper-arm / forearm lengths
MAX_DELTA = 0.18                    # max joint delta per step (radians)
GRASP_RADIUS = 12.5
ZONE_RADIUS = 16.0
MAX_STEPS = 60

BODY_COLORS = {
    "red": (239, 68, 68),
    "blue": (56, 132, 255),
    "green": (52, 211, 153),
}

ZONES = {
    "A": ((62.0, 138.0), (245, 176, 65)),
    "B": ((100.0, 42.0), (167, 139, 250)),
    "C": ((42.0, 100.0), (45, 212, 191)),
}

OBJECTS = (
    {"name": "Red Cube", "color": "red", "shape": "cube", "xy": (64.0, 64.0)},
    {"name": "Blue Cylinder", "color": "blue", "shape": "cylinder", "xy": (136.0, 64.0)},
    {"name": "Green Sphere", "color": "green", "shape": "sphere", "xy": (136.0, 136.0)},
)

ALL_COMMANDS = [
    f"Pick {o['name']} and place in Zone {z}" for o in OBJECTS for z in ("A", "B", "C")
]

VOCAB = [
    "<pad>", "pick", "place", "the", "red", "blue", "green",
    "cube", "cylinder", "sphere", "and", "it", "in", "zone", "a", "b", "c",
]
TOKEN2IDX = {w: i for i, w in enumerate(VOCAB)}
MAX_TOKENS = 10


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def wrap_angle(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def lighten(color, amount: float = 0.35):
    return tuple(int(c + (255 - c) * amount) for c in color)


def parse_command(cmd: str):
    words = cmd.lower().replace(".", " ").split()
    color = next((w for w in words if w in ("red", "blue", "green")), "red")
    zone = "B"
    if "zone" in words:
        idx = words.index("zone")
        if idx + 1 < len(words):
            zone = words[idx + 1].upper()
    return color, zone


def encode_command(cmd: str) -> list[int]:
    words = cmd.lower().replace(".", "").split()
    ids = [TOKEN2IDX.get(w, 0) for w in words][:MAX_TOKENS]
    return ids + [0] * (MAX_TOKENS - len(ids))


def random_command(rng) -> str:
    return ALL_COMMANDS[int(rng.integers(len(ALL_COMMANDS)))]


def ik_solutions(target):
    """Analytic 2-link IK -> list of (theta1, theta2) candidates."""
    dx, dy = target[0] - BASE[0], target[1] - BASE[1]
    d = min(max(math.hypot(dx, dy), 1e-3), L1 + L2 - 1e-3)
    c2 = (d * d - L1 * L1 - L2 * L2) / (2.0 * L1 * L2)
    c2 = max(-1.0, min(1.0, c2))
    elbow = math.acos(c2)
    sols = []
    for sign in (1.0, -1.0):
        t2 = sign * elbow
        t1 = math.atan2(dy, dx) - math.atan2(L2 * math.sin(t2), L1 + L2 * math.cos(t2))
        sols.append((t1, t2))
    return sols


# ---------------------------------------------------------------------------
# Environment
# ---------------------------------------------------------------------------
@dataclass
class Body:
    name: str
    color: str
    shape: str
    pos: np.ndarray


class PickPlaceEnv:
    """Tiny top-down 2-link arm + pick-and-place physics environment."""

    def __init__(self, command: str, seed: int = 0, jitter: float = 5.0, max_steps: int = MAX_STEPS):
        self.rng = np.random.default_rng(seed)
        self.command = command
        self.target_color, self.zone = parse_command(command)
        self.objects = []
        for spec in OBJECTS:
            pos = np.array(spec["xy"], dtype=float) + self.rng.uniform(-jitter, jitter, 2)
            self.objects.append(Body(spec["name"], spec["color"], spec["shape"], pos))
        self.theta1 = float(self.rng.uniform(-2.9, 0.4))
        self.theta2 = float(self.rng.uniform(-1.9, 1.9))
        self.gripper = 0.0
        self.held: Body | None = None
        self.steps = 0
        self.max_steps = max_steps
        self.done = False
        self.success = False

    # -- geometry ----------------------------------------------------------
    def elbow(self) -> np.ndarray:
        return BASE + np.array(
            [L1 * math.cos(self.theta1), L1 * math.sin(self.theta1)]
        )

    def ee(self) -> np.ndarray:
        t1, t2 = self.theta1, self.theta1 + self.theta2
        return BASE + np.array(
            [L1 * math.cos(t1) + L2 * math.cos(t2),
             L1 * math.sin(t1) + L2 * math.sin(t2)]
        )

    def zone_pos(self) -> np.ndarray:
        return np.array(ZONES[self.zone][0], dtype=float)

    def target_object(self) -> Body:
        return next(o for o in self.objects if o.color == self.target_color)

    def state_vector(self) -> np.ndarray:
        return np.array(
            [self.theta1 / math.pi, self.theta2 / math.pi, self.gripper], dtype=np.float32
        )

    # -- physics -----------------------------------------------------------
    def step(self, action) -> None:
        a = np.clip(np.asarray(action, dtype=float), [-1.0, -1.0, 0.0], [1.0, 1.0, 1.0])
        self.theta1 = wrap_angle(self.theta1 + float(a[0]) * MAX_DELTA)
        self.theta2 = float(np.clip(self.theta2 + float(a[1]) * MAX_DELTA, -2.6, 2.6))
        grip = 1.0 if float(a[2]) > 0.5 else 0.0
        ee = self.ee()

        if grip > 0.5 and self.held is None:
            nearest = min(self.objects, key=lambda o: float(np.linalg.norm(o.pos - ee)))
            if float(np.linalg.norm(nearest.pos - ee)) < GRASP_RADIUS:
                self.held = nearest
                nearest.pos = ee.copy()
        elif grip < 0.5 and self.held is not None:
            obj = self.held
            obj.pos = ee.copy()
            self.held = None
            if obj.color == self.target_color and float(
                np.linalg.norm(obj.pos - self.zone_pos())
            ) < ZONE_RADIUS:
                self.success = True
                self.done = True

        self.gripper = grip
        if self.held is not None:
            self.held.pos = self.ee()

        self.steps += 1
        if self.steps >= self.max_steps:
            self.done = True

    # -- rendering ---------------------------------------------------------
    def render(self, size: int = IMG_SIZE, supersample: int = SUPERSAMPLE) -> np.ndarray:
        S = size * supersample
        img = Image.new("RGB", (S, S), (12, 16, 26))
        draw = ImageDraw.Draw(img, "RGBA")
        sc = S / WORLD
        ss = supersample

        def P(p):
            return (float(p[0]) * sc, float(p[1]) * sc)

        # grid
        for g in range(0, int(WORLD) + 1, 20):
            c = (30, 36, 50, 255)
            draw.line([(g * sc, 0), (g * sc, S)], fill=c, width=1)
            draw.line([(0, g * sc), (S, g * sc)], fill=c, width=1)

        # reach envelope
        cx, cy = P(BASE)
        r = (L1 + L2) * sc
        draw.ellipse([cx - r, cy - r, cx + r, cy + r],
                     outline=(70, 84, 112, 190), width=max(1, ss // 2))

        # drop zones
        for letter, (pos, col) in ZONES.items():
            x, y = P(pos)
            zr = ZONE_RADIUS * sc
            goal = letter == self.zone
            draw.ellipse([x - zr, y - zr, x + zr, y + zr],
                         fill=col + ((64 if goal else 26),),
                         outline=col + (255 if goal else 170,),
                         width=max(2, ss if goal else ss // 2))

        # loose objects
        for obj in self.objects:
            if obj is self.held:
                continue
            self._draw_body(draw, obj.pos, obj.shape, obj.color, P, sc, ss)

        # held object
        if self.held is not None:
            self._draw_body(draw, self.held.pos, self.held.shape, self.held.color, P, sc, ss)

        # arm links
        bp, ep, tp = P(BASE), P(self.elbow()), P(self.ee())
        draw.line([bp, ep], fill=(203, 213, 225, 255), width=max(3, int(2.6 * ss)))
        draw.line([ep, tp], fill=(165, 180, 205, 255), width=max(2, int(2.2 * ss)))

        # joints
        jr = 6.0 * sc
        draw.ellipse([bp[0] - jr, bp[1] - jr, bp[0] + jr, bp[1] + jr],
                     fill=(31, 41, 55, 255), outline=(148, 163, 184, 255), width=max(2, ss))
        jr = 4.5 * sc
        draw.ellipse([ep[0] - jr, ep[1] - jr, ep[0] + jr, ep[1] + jr],
                     fill=(226, 232, 240, 255))

        # gripper fingers
        ang = math.atan2(tp[1] - ep[1], tp[0] - ep[0])
        perp = ang + math.pi / 2.0
        gap = 7.0 if self.gripper < 0.5 else 2.5
        flen = 9.0 * sc
        for sign in (-1.0, 1.0):
            ox = tp[0] + math.cos(perp) * sign * gap * sc
            oy = tp[1] + math.sin(perp) * sign * gap * sc
            draw.line([(ox, oy), (ox + math.cos(ang) * flen, oy + math.sin(ang) * flen)],
                      fill=(232, 238, 247, 255), width=max(2, ss))

        # end-effector dot
        er = 2.2 * sc
        draw.ellipse([tp[0] - er, tp[1] - er, tp[0] + er, tp[1] + er],
                     fill=(56, 189, 248, 255))

        return np.asarray(img.resize((size, size), Image.Resampling.LANCZOS), dtype=np.uint8)

    @staticmethod
    def _draw_body(draw, pos, shape, color, P, sc, ss):
        x, y = P(pos)
        col = BODY_COLORS[color]
        edge = max(1, ss // 2)
        if shape == "cube":
            s = 9.0 * sc
            draw.rectangle([x - s, y - s, x + s, y + s], fill=col + (255,),
                           outline=(255, 255, 255, 210), width=edge)
            s2 = 4.5 * sc
            draw.rectangle([x - s2, y - s2, x + s2, y + s2], fill=lighten(col) + (255,))
        elif shape == "cylinder":
            r = 10.0 * sc
            draw.ellipse([x - r, y - r, x + r, y + r], fill=col + (255,),
                         outline=(255, 255, 255, 210), width=edge)
            draw.ellipse([x - 0.45 * r, y - 0.45 * r, x + 0.45 * r, y + 0.45 * r],
                         fill=lighten(col) + (255,))
        else:  # sphere
            r = 10.5 * sc
            draw.ellipse([x - r, y - r, x + r, y + r], fill=col + (255,),
                         outline=(255, 255, 255, 210), width=edge)
            draw.ellipse([x - 0.62 * r, y - 0.68 * r, x - 0.04 * r, y - 0.12 * r],
                         fill=(255, 255, 255, 120))


# ---------------------------------------------------------------------------
# Expert (scripted oracle) used to generate demonstrations
# ---------------------------------------------------------------------------
def expert_action(env: PickPlaceEnv) -> np.ndarray:
    ee = env.ee()
    if env.held is not None:
        target = env.zone_pos()
        grip = 0.0 if float(np.linalg.norm(ee - target)) < ZONE_RADIUS * 0.9 else 1.0
    else:
        target = env.target_object().pos
        grip = 1.0 if float(np.linalg.norm(ee - target)) < GRASP_RADIUS * 0.85 else 0.0

    sols = ik_solutions(target)
    best = min(
        sols,
        key=lambda s: abs(wrap_angle(s[0] - env.theta1)) + abs(wrap_angle(s[1] - env.theta2)),
    )
    d1 = float(np.clip(wrap_angle(best[0] - env.theta1) / MAX_DELTA, -1.0, 1.0))
    d2 = float(np.clip(wrap_angle(best[1] - env.theta2) / MAX_DELTA, -1.0, 1.0))
    return np.array([d1, d2, grip], dtype=np.float32)


# ---------------------------------------------------------------------------
# Multimodal VLA policy
# ---------------------------------------------------------------------------
class VisionEncoder(nn.Module):
    """Lightweight Conv2d encoder for 3 x 64 x 64 workspace patches."""

    def __init__(self, out_dim: int = 96):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=5, stride=2, padding=2), nn.ReLU(),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d((3, 3)),
        )
        self.fc = nn.Linear(64 * 9, out_dim)

    def forward(self, x):
        return self.fc(self.conv(x).flatten(1))


class LanguageEncoder(nn.Module):
    """Bag-of-words command embedding (masked mean pooling)."""

    def __init__(self, out_dim: int = 48):
        super().__init__()
        self.embed = nn.Embedding(len(VOCAB), 32, padding_idx=0)
        self.fc = nn.Sequential(nn.Linear(32, out_dim), nn.ReLU())

    def forward(self, tokens):
        emb = self.embed(tokens)
        mask = (tokens != 0).float().unsqueeze(-1)
        pooled = (emb * mask).sum(1) / mask.sum(1).clamp(min=1.0)
        return self.fc(pooled)


class VLAPolicy(nn.Module):
    """
    Vision + Language + proprioception -> continuous action tokens.

    Action head outputs:
        [tanh(d_theta1), tanh(d_theta2), gripper_logit]
    where joint deltas are normalised to [-1, 1] and scaled by MAX_DELTA.
    """

    def __init__(self):
        super().__init__()
        self.vision = VisionEncoder(96)
        self.language = LanguageEncoder(48)
        self.proprio = nn.Sequential(
            nn.Linear(3, 32), nn.ReLU(), nn.Linear(32, 16), nn.ReLU()
        )
        self.trunk = nn.Sequential(
            nn.Linear(96 + 48 + 16, 192), nn.ReLU(),
            nn.Linear(192, 96), nn.ReLU(),
        )
        self.head = nn.Linear(96, 3)

    def forward(self, image, tokens, state):
        z = torch.cat(
            [self.vision(image), self.language(tokens), self.proprio(state)], dim=1
        )
        out = self.head(self.trunk(z))
        delta = torch.tanh(out[:, :2])
        grip_logit = out[:, 2:3]
        return torch.cat([delta, grip_logit], dim=1)

    @torch.no_grad()
    def predict(self, image: np.ndarray, command: str, state: np.ndarray) -> np.ndarray:
        self.eval()
        img = torch.from_numpy(image.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0)
        tok = torch.tensor([encode_command(command)], dtype=torch.long)
        stv = torch.tensor([state], dtype=torch.float32)
        out = self(img, tok, stv)[0].numpy()
        return np.array(
            [out[0], out[1], 1.0 / (1.0 + math.exp(-float(out[2])))], dtype=np.float32
        )


# ---------------------------------------------------------------------------
# Data collection / training
# ---------------------------------------------------------------------------
def collect_expert(episodes: int, seed: int, noise: float = 0.04):
    rng = np.random.default_rng(seed)
    data = []
    for _ in range(episodes):
        cmd = random_command(rng)
        env = PickPlaceEnv(cmd, seed=int(rng.integers(1_000_000_000)))
        for _ in range(MAX_STEPS):
            obs = env.render()
            action = expert_action(env)
            data.append((obs, cmd, env.state_vector(), action.copy()))
            noisy = np.clip(action + rng.normal(0.0, noise, 3), -1.0, 1.0)
            env.step(noisy)
            if env.done:
                break
    return data


def collect_dagger(model: VLAPolicy, episodes: int, seed: int):
    rng = np.random.default_rng(seed)
    data = []
    for _ in range(episodes):
        cmd = random_command(rng)
        env = PickPlaceEnv(cmd, seed=int(rng.integers(1_000_000_000)))
        for _ in range(MAX_STEPS):
            obs = env.render()
            expert = expert_action(env)
            data.append((obs, cmd, env.state_vector(), expert.copy()))
            policy_action = model.predict(obs, cmd, env.state_vector())
            env.step(policy_action)
            if env.done:
                break
    return data


def to_tensors(data):
    images = torch.from_numpy(
        np.stack([d[0] for d in data]).astype(np.float32) / 255.0
    ).permute(0, 3, 1, 2).contiguous()
    tokens = torch.tensor([encode_command(d[1]) for d in data], dtype=torch.long)
    states = torch.from_numpy(np.stack([d[2] for d in data]).astype(np.float32))
    actions = torch.from_numpy(np.stack([d[3] for d in data]).astype(np.float32))
    return images, tokens, states, actions


def train_one_epoch(model, optimizer, images, tokens, states, actions, rng):
    model.train()
    n = images.shape[0]
    perm = rng.permutation(n)
    batch = 64
    total, count = 0.0, 0
    for start in range(0, n, batch):
        idx = torch.from_numpy(perm[start:start + batch])
        pred = model(images[idx], tokens[idx], states[idx])
        loss = 10.0 * F.mse_loss(pred[:, :2], actions[idx, :2]) + F.binary_cross_entropy_with_logits(
            pred[:, 2], actions[idx, 2]
        )
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total += float(loss.item()) * len(idx)
        count += len(idx)
    return total / max(count, 1)


def evaluate_policy(model: VLAPolicy, n: int = 4, seed: int = 1234):
    rng = np.random.default_rng(seed)
    results = []
    for _ in range(n):
        cmd = random_command(rng)
        env = PickPlaceEnv(cmd, seed=int(rng.integers(1_000_000_000)))
        while not env.done:
            env.step(model.predict(env.render(), cmd, env.state_vector()))
        results.append(bool(env.success))
    return float(np.mean(results)), results


def train_policy(episodes: int, epochs: int, lr: float, seed: int, progress=None):
    """BC on expert demos, then DAgger fine-tuning. Returns a result bundle."""

    def report(frac: float, msg: str):
        if progress is not None:
            progress(min(max(float(frac), 0.0), 1.0), text=msg)

    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)
    t_start = time.time()

    report(0.02, "Rolling out analytic expert to collect demonstrations…")
    expert_data = collect_expert(episodes, seed)
    images, tokens, states, actions = to_tensors(expert_data)

    model = VLAPolicy()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    n_params = sum(p.numel() for p in model.parameters())

    loss_rows, success_rows = [], []
    phase1 = max(1, int(round(epochs * 0.65)))
    eval_every = max(1, epochs // 5)

    for epoch in range(1, phase1 + 1):
        loss = train_one_epoch(model, optimizer, images, tokens, states, actions, rng)
        loss_rows.append({"epoch": epoch, "loss": loss})
        report(
            0.05 + 0.55 * (epoch / phase1),
            f"Behaviour cloning · epoch {epoch}/{phase1} · action loss {loss:.4f}",
        )
        if epoch % eval_every == 0 or epoch == phase1:
            rate, _ = evaluate_policy(model, n=4, seed=seed + 11)
            success_rows.append({"epoch": epoch, "success": rate * 100.0})

    dagger_epoch = phase1
    phase2 = epochs - phase1
    if phase2 > 0:
        dagger_eps = max(2, episodes // 3)
        report(0.62, f"DAgger · rolling out learned policy for {dagger_eps} episodes…")
        dagger_data = collect_dagger(model, dagger_eps, seed + 1)
        images, tokens, states, actions = to_tensors(expert_data + dagger_data)
        for i in range(1, phase2 + 1):
            epoch = phase1 + i
            loss = train_one_epoch(model, optimizer, images, tokens, states, actions, rng)
            loss_rows.append({"epoch": epoch, "loss": loss})
            report(
                0.65 + 0.30 * (i / phase2),
                f"DAgger fine-tune · epoch {epoch}/{epochs} · action loss {loss:.4f}",
            )
            if epoch % eval_every == 0 or i == phase2:
                rate, _ = evaluate_policy(model, n=4, seed=seed + 11)
                success_rows.append({"epoch": epoch, "success": rate * 100.0})

    report(0.97, "Final evaluation rollouts…")
    final_rate, details = evaluate_policy(model, n=8, seed=seed + 23)
    report(1.0, "Training complete.")

    return {
        "model": model,
        "loss_df": pd.DataFrame(loss_rows),
        "success_df": pd.DataFrame(success_rows),
        "episodes": episodes,
        "epochs": epochs,
        "samples": len(expert_data) + (len(dagger_data) if phase2 > 0 else 0),
        "n_params": n_params,
        "final_success": final_rate,
        "eval_details": details,
        "dagger_epoch": dagger_epoch,
        "final_loss": loss_rows[-1]["loss"] if loss_rows else float("nan"),
        "train_seconds": time.time() - t_start,
        "seed": seed,
    }


# ---------------------------------------------------------------------------
# Plotly visuals
# ---------------------------------------------------------------------------
def workspace_figure(env: PickPlaceEnv, trail=None, height: int = 470):
    shapes, annotations = [], []

    # reach envelope
    shapes.append(dict(
        type="circle", x0=BASE[0] - (L1 + L2), y0=BASE[1] - (L1 + L2),
        x1=BASE[0] + (L1 + L2), y1=BASE[1] + (L1 + L2),
        line=dict(color="rgba(125,145,185,0.30)", width=1, dash="dot"),
        fillcolor="rgba(0,0,0,0)",
    ))

    # drop zones
    for letter, (pos, col) in ZONES.items():
        goal = letter == env.zone
        r = ZONE_RADIUS
        alpha = 0.22 if goal else 0.09
        shapes.append(dict(
            type="circle", x0=pos[0] - r, y0=pos[1] - r, x1=pos[0] + r, y1=pos[1] + r,
            fillcolor=f"rgba({col[0]},{col[1]},{col[2]},{alpha})",
            line=dict(
                color=f"rgba({col[0]},{col[1]},{col[2]},{1.0 if goal else 0.5})",
                width=3 if goal else 1.5,
            ),
        ))
        annotations.append(dict(
            x=pos[0], y=pos[1] + (r + 9), text=f"ZONE {letter}", showarrow=False,
            font=dict(size=10, color=f"rgb({col[0]},{col[1]},{col[2]})", family="monospace"),
        ))

    # objects
    for obj in env.objects:
        if obj is env.held:
            continue
        col = BODY_COLORS[obj.color]
        r = 10.5
        if obj.shape == "cube":
            shapes.append(dict(
                type="rect", x0=obj.pos[0] - 9, y0=obj.pos[1] - 9,
                x1=obj.pos[0] + 9, y1=obj.pos[1] + 9,
                fillcolor=f"rgb({col[0]},{col[1]},{col[2]})",
                line=dict(color="rgba(255,255,255,0.85)", width=1.5),
            ))
        else:
            shapes.append(dict(
                type="circle", x0=obj.pos[0] - r, y0=obj.pos[1] - r,
                x1=obj.pos[0] + r, y1=obj.pos[1] + r,
                fillcolor=f"rgb({col[0]},{col[1]},{col[2]})",
                line=dict(color="rgba(255,255,255,0.85)", width=1.5),
            ))
        annotations.append(dict(
            x=obj.pos[0], y=obj.pos[1] - 16, text=obj.name.upper(), showarrow=False,
            font=dict(size=9, color="rgba(226,232,240,0.65)", family="monospace"),
        ))

    # arm
    elbow, ee = env.elbow(), env.ee()
    shapes.append(dict(type="line", x0=BASE[0], y0=BASE[1], x1=elbow[0], y1=elbow[1],
                       line=dict(color="#cbd5e1", width=10)))
    shapes.append(dict(type="line", x0=elbow[0], y0=elbow[1], x1=ee[0], y1=ee[1],
                       line=dict(color="#94a3b8", width=8)))

    # gripper fingers
    ang = math.atan2(ee[1] - elbow[1], ee[0] - elbow[0])
    perp = ang + math.pi / 2.0
    gap = 7.0 if env.gripper < 0.5 else 2.5
    for sign in (-1.0, 1.0):
        ox = ee[0] + math.cos(perp) * sign * gap
        oy = ee[1] + math.sin(perp) * sign * gap
        shapes.append(dict(
            type="line", x0=ox, y0=oy,
            x1=ox + math.cos(ang) * 9, y1=oy + math.sin(ang) * 9,
            line=dict(color="#e2e8f0", width=4),
        ))

    # held object
    if env.held is not None:
        obj = env.held
        col = BODY_COLORS[obj.color]
        shapes.append(dict(
            type="circle", x0=ee[0] - 8, y0=ee[1] - 8, x1=ee[0] + 8, y1=ee[1] + 8,
            fillcolor=f"rgb({col[0]},{col[1]},{col[2]})",
            line=dict(color="white", width=2),
        ))

    # joints
    shapes.append(dict(type="circle", x0=BASE[0] - 7, y0=BASE[1] - 7, x1=BASE[0] + 7, y1=BASE[1] + 7,
                       fillcolor="#1f2937", line=dict(color="#94a3b8", width=2)))
    shapes.append(dict(type="circle", x0=elbow[0] - 5, y0=elbow[1] - 5, x1=elbow[0] + 5, y1=elbow[1] + 5,
                       fillcolor="#e2e8f0", line=dict(color="#0f172a", width=1)))
    shapes.append(dict(type="circle", x0=ee[0] - 4, y0=ee[1] - 4, x1=ee[0] + 4, y1=ee[1] + 4,
                       fillcolor="#38bdf8", line=dict(color="#0f172a", width=1)))

    fig = go.Figure()
    if trail and len(trail) > 1:
        tx, ty = zip(*trail)
        fig.add_trace(go.Scatter(
            x=tx, y=ty, mode="lines",
            line=dict(color="rgba(56,189,248,0.45)", width=2, dash="dot"),
            hoverinfo="skip", showlegend=False,
        ))

    fig.update_layout(
        height=height,
        margin=dict(l=0, r=0, t=0, b=0),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(10,14,24,1)",
        shapes=shapes,
        annotations=annotations,
        showlegend=False,
        xaxis=dict(range=[0, WORLD], visible=False, fixedrange=True),
        yaxis=dict(range=[WORLD, 0], visible=False, fixedrange=True,
                   scaleanchor="x", scaleratio=1),
    )
    return fig


def loss_figure(loss_df: pd.DataFrame, dagger_epoch: int):
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=loss_df["epoch"], y=loss_df["loss"], mode="lines+markers",
        line=dict(color="#38bdf8", width=2.5, shape="spline"),
        marker=dict(size=5, color="#7dd3fc"),
        fill="tozeroy", fillcolor="rgba(56,189,248,0.08)",
        hovertemplate="Epoch %{x}<br>Action loss %{y:.4f}<extra></extra>",
        name="Action loss",
    ))
    if dagger_epoch:
        fig.add_vline(x=dagger_epoch + 0.5, line_dash="dash",
                      line_color="rgba(251,191,36,0.65)")
        fig.add_annotation(
            x=dagger_epoch + 0.5, y=1.0, yref="paper", text="DAgger",
            showarrow=False, font=dict(color="#fbbf24", size=10, family="monospace"),
        )
    fig.update_layout(
        height=300, margin=dict(l=10, r=10, t=16, b=10),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(255,255,255,0.02)",
        showlegend=False,
    )
    fig.update_xaxes(title="Epoch", gridcolor="rgba(255,255,255,0.06)", zeroline=False)
    fig.update_yaxes(title="Loss", gridcolor="rgba(255,255,255,0.06)", zeroline=False)
    return fig


def success_figure(success_df: pd.DataFrame):
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=success_df["epoch"], y=success_df["success"], mode="lines+markers",
        line=dict(color="#34d399", width=2.5, shape="spline"),
        marker=dict(size=7, color="#6ee7b7"),
        fill="tozeroy", fillcolor="rgba(52,211,153,0.10)",
        hovertemplate="Epoch %{x}<br>Success %{y:.0f}%<extra></extra>",
        name="Success rate",
    ))
    fig.update_layout(
        height=300, margin=dict(l=10, r=10, t=16, b=10),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(255,255,255,0.02)",
        showlegend=False,
    )
    fig.update_xaxes(title="Epoch", gridcolor="rgba(255,255,255,0.06)", zeroline=False)
    fig.update_yaxes(title="Success %", range=[0, 105],
                     gridcolor="rgba(255,255,255,0.06)", zeroline=False)
    return fig


# ---------------------------------------------------------------------------
# Streamlit UI helpers
# ---------------------------------------------------------------------------
def upscale(patch: np.ndarray, size: int = 256) -> np.ndarray:
    return np.asarray(Image.fromarray(patch).resize((size, size), Image.Resampling.NEAREST))


def filmstrip(patches, tile: int = 88) -> np.ndarray:
    tiles = [
        np.asarray(Image.fromarray(p).resize((tile, tile), Image.Resampling.NEAREST))
        for p in patches
    ]
    gap = np.full((tile, 4, 3), 18, dtype=np.uint8)
    out = []
    for i, t in enumerate(tiles):
        if i:
            out.append(gap)
        out.append(t)
    return np.concatenate(out, axis=1)


def action_html(action: np.ndarray, step: int, max_steps: int):
    d1 = float(action[0]) * MAX_DELTA
    d2 = float(action[1]) * MAX_DELTA
    p = float(action[2])
    state = "CLOSED" if p > 0.5 else "OPEN"
    cls = "pill-closed" if p > 0.5 else "pill-open"
    return f"""
    <div class="token-row">
      <div class="token"><span>Δθ₁ shoulder</span><b>{d1:+.3f} rad</b></div>
      <div class="token"><span>Δθ₂ elbow</span><b>{d2:+.3f} rad</b></div>
      <div class="token"><span>gripper_cmd</span><b>{p:.2f} <span class="pill {cls}">{state}</span></b></div>
    </div>
    <div style="margin-top:6px;color:#64748b;font-size:12px;font-family:monospace">
      step {step:02d}/{max_steps} · observation 64×64×3 → policy → 3 action tokens
    </div>
    """


CSS = """
<style>
.stApp { background: radial-gradient(1100px 620px at 12% -12%, #1a2540 0%, #0b0f19 55%, #070910 100%); }
.hero h1 { font-size: 2.15rem; font-weight: 800; letter-spacing: -0.025em; margin-bottom: 0;
  background: linear-gradient(90deg,#7dd3fc,#a78bfa 55%,#34d399);
  -webkit-background-clip: text; background-clip: text; color: transparent; }
.hero p { color: #94a3b8; margin-top: 2px; font-size: 0.95rem; }
div[data-testid="stMetric"] { background: rgba(148,163,184,0.06);
  border: 1px solid rgba(148,163,184,0.14); border-radius: 14px; padding: 12px 16px; }
.token-row { display: flex; gap: 8px; margin-top: 4px; }
.token { flex: 1; background: rgba(148,163,184,0.07);
  border: 1px solid rgba(148,163,184,0.15); border-radius: 10px; padding: 8px 10px; }
.token span:first-child { display: block; font-size: 9.5px; letter-spacing: 0.08em;
  text-transform: uppercase; color: #94a3b8; margin-bottom: 3px; }
.token b { font-size: 14px; color: #e2e8f0; font-family: ui-monospace, monospace; }
.pill { display: inline-block; padding: 1px 8px; border-radius: 999px; font-size: 10px;
  font-weight: 700; vertical-align: middle; }
.pill-open { background: rgba(52,211,153,0.15); color:#34d399; border:1px solid rgba(52,211,153,0.35); }
.pill-closed { background: rgba(248,113,113,0.15); color:#f87171; border:1px solid rgba(248,113,113,0.35); }
section[data-testid="stSidebar"] { border-right: 1px solid rgba(148,163,184,0.12); }
</style>
"""


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------
def main():
    st.set_page_config(
        page_title="VLA Robotics Lab",
        page_icon="🤖",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(CSS, unsafe_allow_html=True)

    st.markdown(
        """
        <div class="hero">
          <h1>VLA Robotics Lab</h1>
          <p>Vision-Language-Action policy · 2-link pick-and-place · 64×64 camera patches · PyTorch</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ---------------- sidebar ----------------
    with st.sidebar:
        st.header("🧠 Policy training")
        episodes = st.slider("Training episodes", 4, 48, 16, 2,
                             help="Number of expert demonstrations collected per run.")
        epochs = st.slider("Training epochs", 8, 60, 26, 2)
        lr = st.select_slider("Learning rate", options=[3e-4, 1e-3, 2e-3], value=1e-3)
        seed = st.number_input("Random seed", min_value=0, max_value=9999, value=7, step=1)
        train_clicked = st.button("🚀 Train / Retrain VLA", type="primary", width="stretch")

        st.divider()
        st.header("🎬 Rollout")
        default_cmd = "Pick Red Cube and place in Zone B"
        command = st.selectbox("Language command", ALL_COMMANDS,
                               index=ALL_COMMANDS.index(default_cmd))
        speed = st.slider("Animation speed (steps/s)", 1, 30, 9)

        st.divider()
        st.caption(
            "Pipeline: `64×64 RGB` → Conv2d encoder → fused with command embedding "
            "and joint state → MLP → `[Δθ₁, Δθ₂, gripper]`."
        )

    # ---------------- training ----------------
    bundle = st.session_state.get("bundle")
    if train_clicked or bundle is None:
        prog = st.progress(0.0, text="Warming up the VLA trainer…")

        def _cb(frac, text=""):
            prog.progress(frac, text=text)

        bundle = train_policy(episodes, epochs, lr, int(seed), progress=_cb)
        st.session_state["bundle"] = bundle
        prog.empty()

    if bundle is not None:
        st.sidebar.success(
            f"Trained · {bundle['episodes']} eps · {bundle['epochs']} epochs\n\n"
            f"Success {bundle['final_success']*100:.0f}% · {bundle['train_seconds']:.1f}s"
        )

    # ---------------- metrics ----------------
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Policy params", f"{bundle['n_params']/1000:.0f}K")
    m2.metric("Training episodes", f"{bundle['episodes']}")
    m3.metric("BC samples", f"{bundle['samples']:,}")
    m4.metric("Final action loss", f"{bundle['final_loss']:.4f}")
    m5.metric("Eval success", f"{bundle['final_success']*100:.0f}%")

    # ---------------- simulator ----------------
    st.markdown("### 🕹️ Interactive VLA simulator")
    ctrl_left, ctrl_right = st.columns([3, 1])
    with ctrl_left:
        st.markdown(
            f"**🗣️ Command:** `{command}` &nbsp;&nbsp; "
            f"**🎯 Target:** {bundle['model'].__class__.__name__} rolling out from raw pixels"
        )
    with ctrl_right:
        run_clicked = st.button("▶ Run VLA episode", type="primary", width="stretch")

    env = PickPlaceEnv(command, seed=int(seed))
    left, right = st.columns([1.55, 1.0], gap="large")

    with left:
        ws_ph = st.empty()
        status_ph = st.empty()
    with right:
        st.markdown("**📷 Camera observation** · 64×64 RGB")
        patch_ph = st.empty()
        strip_ph = st.empty()
        st.markdown("**🎛️ Action tokens**")
        action_ph = st.empty()

    def draw(env_, trail_, patch_, action_, step_, status=None):
        ws_ph.plotly_chart(workspace_figure(env_, trail_), width="stretch")
        patch_ph.image(upscale(patch_, 256), width=280)
        strip_ph.image(filmstrip(list(patch_history)), width=280)
        if action_ is not None:
            action_ph.markdown(action_html(action_, step_, MAX_STEPS), unsafe_allow_html=True)
        if status is not None:
            status_ph.markdown(status)

    # initial scene
    patch = env.render()
    patch_history = deque([patch], maxlen=5)
    draw(env, [], patch, None, 0,
         status="<span style='color:#94a3b8'>Ready — press **Run VLA episode** to watch the policy act.</span>")

    if run_clicked:
        model = bundle["model"]
        trail = []
        patch = env.render()
        patch_history = deque([patch], maxlen=5)
        delay = 1.0 / float(speed)
        action = np.zeros(3, dtype=np.float32)

        for step in range(1, MAX_STEPS + 1):
            action = model.predict(patch, command, env.state_vector())
            env.step(action)
            patch = env.render()
            patch_history.append(patch)
            trail.append(tuple(env.ee()))
            status_ph.progress(
                step / MAX_STEPS,
                text=f"Executing step {step}/{MAX_STEPS} · EE=({env.ee()[0]:.0f}, {env.ee()[1]:.0f})",
            )
            draw(env, trail, patch, action, step)
            time.sleep(delay)
            if env.done:
                break

        if env.success:
            status_ph.success(
                f"✅ Task complete in {env.steps} steps — **{command}**"
            )
        else:
            status_ph.warning(
                f"⚠️ Episode ended after {env.steps} steps without a successful place. "
                f"Object at ({env.target_object().pos[0]:.0f}, {env.target_object().pos[1]:.0f}), "
                f"goal zone {env.zone}."
            )

    # ---------------- charts ----------------
    st.markdown("### 📊 Training dashboard")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Policy action loss**")
        st.plotly_chart(loss_figure(bundle["loss_df"], bundle["dagger_epoch"]), width="stretch")
    with c2:
        st.markdown("**Task success rate**")
        st.plotly_chart(success_figure(bundle["success_df"]), width="stretch")

    with st.expander("🔬 Model & environment details"):
        st.markdown(
            f"""
**Environment** — top-down 200×200 workspace, shoulder+elbow 2-link arm
(L1={L1:.0f}, L2={L2:.0f}), continuous joint deltas (±{MAX_DELTA} rad/step),
parallel-jaw gripper, three coloured bodies (red cube, blue cylinder, green sphere)
and three drop zones (A/B/C). Every step is rendered to a **64×64 RGB** patch.

**Policy** — `VisionEncoder` (3×Conv2d → 3×3 pooled features → 96-d) +
`LanguageEncoder` (32-d word embeddings → masked mean → 48-d) +
proprioception (θ₁/π, θ₂/π, gripper → 16-d) fused into a 192-d MLP trunk with a
3-d action head: `Δθ₁`, `Δθ₂` (tanh) and `gripper` (sigmoid).

**Training** — behaviour cloning on analytic-IK demonstrations with action noise,
followed by one DAgger round (roll out the learned policy, relabel with the expert).
Loss = 10·MSE(joint deltas) + BCE(gripper). Success is measured on fresh rollouts.
            """
        )
        st.caption(
            f"Run: seed={bundle['seed']} · lr={lr} · {bundle['samples']:,} samples · "
            f"{bundle['train_seconds']:.1f}s on CPU"
        )


if __name__ == "__main__":
    main()
