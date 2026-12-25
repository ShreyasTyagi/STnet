from typing import Callable

import numpy as np

from offload.rl.env import OffloadEnv, load_all_clips


def always_gap8(state: np.ndarray) -> int:
    return 0


def always_offload(state: np.ndarray) -> int:
    return 1


def jump_threshold(state: np.ndarray, thresh_m: float = 0.15) -> int:
    val = float(np.hypot(state[2], state[3]))
    return 1 if val > thresh_m else 0


def evaluate_policy(env: OffloadEnv, policy_fn: Callable[[np.ndarray], int]) -> dict[str, float]:
    errs, offs, rewards = [], [], []
    for clip_idx in range(len(env.clips)):
        s = env.reset(clip_idx)
        done = False
        while not done:
            action = policy_fn(s)
            s, r, done, info = env.step(action)
            errs.append(info["err"])
            offs.append(float(info["offloaded"]))
            rewards.append(r)
    errs_arr = np.asarray(errs, dtype=np.float64)
    return {
        "mae_xy": float(np.mean(errs_arr)),
        "rmse_xy": float(np.sqrt(np.mean(errs_arr ** 2))),
        "offload_rate": float(np.mean(offs)),
        "mean_reward": float(np.mean(rewards)),
    }


if __name__ == "__main__":
    env = OffloadEnv(load_all_clips(train=False), lam=0.05, delay_s=0.075)
    policies = [
        ("always_gap8", always_gap8),
        ("always_offload", always_offload),
        ("jump_0.05", lambda s: jump_threshold(s, thresh_m=0.05)),
        ("jump_0.10", lambda s: jump_threshold(s, thresh_m=0.10)),
        ("jump_0.15", lambda s: jump_threshold(s, thresh_m=0.15)),
    ]
    for name, fn in policies:
        res = evaluate_policy(env, fn)
        print(
            f"{name:15s} | MAE={res['mae_xy']:.4f}m | offload={100*res['offload_rate']:5.1f}% | reward={res['mean_reward']:.4f}"
        )
