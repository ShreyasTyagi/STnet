"""Tabular Q-learning warm-up agent (pure NumPy)."""

from __future__ import annotations

import numpy as np

from offload.rl.baselines import evaluate_policy
from offload.rl.env import OffloadEnv, load_all_clips


def discretize_state(state: np.ndarray) -> tuple[int, int, int, int]:
    """Bucket continuous state into a hashable 4-tuple key (128 total states)."""
    jump = float(np.hypot(state[2], state[3]))
    innov = float(np.hypot(state[4], state[5]))
    j_bin = int(np.digitize(jump, [0.05, 0.12, 0.25]))
    inn_bin = int(np.digitize(innov, [0.10, 0.25, 0.50]))
    age_bin = int(np.digitize(float(state[6]), [0.10, 0.30, 0.70]))
    busy = int(state[7] > 0.5)
    return (j_bin, inn_bin, age_bin, busy)


class TabularQAgent:
    """Q-table agent with epsilon-greedy exploration and Bellman TD(0) updates."""

    def __init__(
        self,
        n_actions: int = 2,
        lr: float = 0.1,
        gamma: float = 0.90,
        eps: float = 1.0,
        eps_min: float = 0.05,
        eps_decay: float = 0.99995,
        seed: int = 0,
    ) -> None:
        self.n_actions = int(n_actions)
        self.lr = float(lr)
        self.gamma = float(gamma)
        self.eps = float(eps)
        self.eps_min = float(eps_min)
        self.eps_decay = float(eps_decay)
        self.rng = np.random.default_rng(seed)
        self.q: dict[tuple[int, ...], np.ndarray] = {}

    def _get_q(self, key: tuple[int, ...]) -> np.ndarray:
        return self.q.setdefault(key, np.zeros(self.n_actions, dtype=np.float64))

    def select_action(self, state: np.ndarray, eval_mode: bool = False) -> int:
        if not eval_mode and float(self.rng.random()) < self.eps:
            return int(self.rng.integers(0, self.n_actions))
        return int(np.argmax(self._get_q(discretize_state(state))))

    def update(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool,
    ) -> None:
        best_next = 0.0 if done else float(np.max(self._get_q(discretize_state(next_state))))
        target = reward + self.gamma * best_next
        q_vals = self._get_q(discretize_state(state))
        q_vals[action] += self.lr * (target - q_vals[action])
        self.eps = max(self.eps_min, self.eps * self.eps_decay)


def train_tabular_q(
    env: OffloadEnv,
    episodes: int = 30,
    gamma: float = 0.90,
    seed: int = 0,
) -> TabularQAgent:
    agent = TabularQAgent(gamma=gamma, seed=seed)
    for ep in range(episodes):
        s = env.reset(ep % len(env.clips))
        done = False
        while not done:
            a = agent.select_action(s)
            ns, r, done, _ = env.step(a)
            agent.update(s, a, r, ns, done)
            s = ns
    return agent


if __name__ == "__main__":
    train_env = OffloadEnv(load_all_clips(train=True), lam=0.05, delay_s=0.075)
    test_env = OffloadEnv(load_all_clips(train=False), lam=0.05, delay_s=0.075)
    agent = train_tabular_q(train_env, episodes=30)
    res = evaluate_policy(test_env, lambda s: agent.select_action(s, eval_mode=True))
    print(
        f"tabular_q       | MAE={res['mae_xy']:.4f}m | offload={100*res['offload_rate']:5.1f}% | "
        f"reward={res['mean_reward']:.4f} | states={len(agent.q)}"
    )
