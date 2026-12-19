"""Double DQN agent in PyTorch."""

from __future__ import annotations

from collections import deque
import random

import numpy as np
import torch
import torch.nn as nn

from offload.rl.baselines import evaluate_policy
from offload.rl.env import OffloadEnv, load_all_clips


class ReplayBuffer:
    """Fixed-capacity ring buffer storing (s, a, r, s_next, done) transitions."""

    def __init__(self, capacity: int = 50_000, seed: int = 0) -> None:
        self.buf: deque[tuple[np.ndarray, int, float, np.ndarray, bool]] = deque(maxlen=capacity)
        self.rng = random.Random(seed)

    def push(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool,
    ) -> None:
        self.buf.append((state, int(action), float(reward), next_state, bool(done)))

    def sample(self, batch_size: int) -> tuple[torch.Tensor, ...]:
        batch = self.rng.sample(self.buf, batch_size)
        s, a, r, ns, d = zip(*batch)
        return (
            torch.as_tensor(np.asarray(s, dtype=np.float32)),
            torch.as_tensor(np.asarray(a, dtype=np.int64)),
            torch.as_tensor(np.asarray(r, dtype=np.float32)),
            torch.as_tensor(np.asarray(ns, dtype=np.float32)),
            torch.as_tensor(np.asarray(d, dtype=np.float32)),
        )

    def __len__(self) -> int:
        return len(self.buf)


class QNetwork(nn.Module):
    """Small MLP mapping state vector -> [Q(s, 0), Q(s, 1)]."""

    def __init__(self, state_dim: int, n_actions: int = 2, hidden_dim: int = 64) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, n_actions),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class DoubleDQNAgent:
    """Double DQN with online + target Q-networks and epsilon-greedy exploration."""

    def __init__(
        self,
        state_dim: int = 8,
        n_actions: int = 2,
        lr: float = 1e-3,
        gamma: float = 0.90,
        batch_size: int = 64,
        target_update_steps: int = 500,
        eps: float = 1.0,
        eps_min: float = 0.05,
        eps_decay: float = 0.99995,
        seed: int = 0,
    ) -> None:
        torch.manual_seed(seed)
        self.n_actions = int(n_actions)
        self.gamma = float(gamma)
        self.batch_size = int(batch_size)
        self.target_update_steps = int(target_update_steps)
        self.eps = float(eps)
        self.eps_min = float(eps_min)
        self.eps_decay = float(eps_decay)
        self.rng = np.random.default_rng(seed)

        self.online_net = QNetwork(state_dim, n_actions)
        self.target_net = QNetwork(state_dim, n_actions)
        self.target_net.load_state_dict(self.online_net.state_dict())
        self.target_net.eval()

        self.optim = torch.optim.Adam(self.online_net.parameters(), lr=lr)
        self.loss_fn = nn.SmoothL1Loss()
        self.buffer = ReplayBuffer(seed=seed)
        self.steps = 0

    def select_action(self, state: np.ndarray, eval_mode: bool = False) -> int:
        if not eval_mode and float(self.rng.random()) < self.eps:
            return int(self.rng.integers(0, self.n_actions))
        with torch.no_grad():
            q = self.online_net(torch.as_tensor(state, dtype=torch.float32).unsqueeze(0))
            return int(torch.argmax(q, dim=-1).item())

    def store(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool,
    ) -> None:
        self.buffer.push(state, action, reward, next_state, done)

    def train_step(self) -> float | None:
        if len(self.buffer) < max(self.batch_size, 500):
            return None

        s, a, r, ns, d = self.buffer.sample(self.batch_size)
        q_pred = self.online_net(s).gather(1, a.unsqueeze(1)).squeeze(1)

        with torch.no_grad():
            # Double DQN: online net chooses best next action, target net evaluates it
            next_actions = self.online_net(ns).argmax(dim=1, keepdim=True)
            next_q = self.target_net(ns).gather(1, next_actions).squeeze(1)
            q_target = r + self.gamma * (1.0 - d) * next_q

        loss = self.loss_fn(q_pred, q_target)
        self.optim.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.online_net.parameters(), max_norm=5.0)
        self.optim.step()

        self.steps += 1
        self.eps = max(self.eps_min, self.eps * self.eps_decay)
        if self.steps % self.target_update_steps == 0:
            self.target_net.load_state_dict(self.online_net.state_dict())
        return float(loss.item())

    def save(self, path: str) -> None:
        torch.save(
            {
                "state_dict": self.online_net.state_dict(),
                "state_dim": self.online_net.net[0].in_features,
                "n_actions": self.n_actions,
            },
            path,
        )


def train_dqn(
    env: OffloadEnv,
    episodes: int = 50,
    gamma: float = 0.90,
    train_freq: int = 8,
    batch_size: int = 128,
    seed: int = 0,
) -> DoubleDQNAgent:
    avg_len = sum(len(c.gap8_x) for c in env.clips) / len(env.clips)
    total_grad_steps = max(1, int((episodes * avg_len * 0.7) / train_freq))
    eps_decay = float((0.05 / 1.0) ** (1.0 / total_grad_steps))
    agent = DoubleDQNAgent(
        state_dim=len(env.reset(0)),
        gamma=gamma,
        batch_size=batch_size,
        lr=5e-4,
        target_update_steps=400,
        eps_decay=eps_decay,
        seed=seed,
    )
    step_count = 0
    for ep in range(episodes):
        s = env.reset(ep % len(env.clips))
        done = False
        while not done:
            a = agent.select_action(s)
            ns, r, done, _ = env.step(a)
            agent.store(s, a, r, ns, done)
            step_count += 1
            if step_count % train_freq == 0:
                agent.train_step()
            s = ns
    return agent


if __name__ == "__main__":
    train_env = OffloadEnv(load_all_clips(train=True), lam=0.05, delay_s=0.075)
    test_env = OffloadEnv(load_all_clips(train=False), lam=0.05, delay_s=0.075)
    agent = train_dqn(train_env, episodes=24)
    res = evaluate_policy(test_env, lambda s: agent.select_action(s, eval_mode=True))
    print(
        f"double_dqn      | MAE={res['mae_xy']:.4f}m | offload={100*res['offload_rate']:5.1f}% | "
        f"reward={res['mean_reward']:.4f}"
    )
