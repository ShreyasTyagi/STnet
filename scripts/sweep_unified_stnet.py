"""Explore unified single-NN Frontnet+STNet architectures across learning rates and epochs.

Trains UnifiedFrontnetSTNet (image + prior6 -> x, y, action) jointly with:
  - Double DQN loss on the action Q-head
  - SmoothL1 pose anchor loss against server ref_x/ref_y + small teacher_raw anchor
  - Differential LR (0.1x on pretrained Frontnet trunk, 1.0x on new fusion/policy layers)

Evaluates at epoch milestones on held-out AE=1 (3 clips) and AE=0 (striped_full_seleves) splits.
"""

from __future__ import annotations

import argparse
from collections import deque
import copy
import json
from pathlib import Path
import random
import time

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from offload.geometry import crop_top_96
from offload.models.gap8_frontnet import Gap8Frontnet
from offload.models.stnet import UNIFIED_ARCHS, UnifiedFrontnetSTNet
from offload.rl.env import Data, SimpleKF2D, load_data, load_wifi_delays


CLIP_SPECS: list[tuple[str, Path, bool]] = [
    ("qplain black", Path("data/ae1_session/qplain black"), True),
    ("qwhite full selves", Path("data/ae1_session/qwhite full selves"), True),
    ("selves", Path("data/ae1_session/selves"), True),
    ("striped_full_seleves", Path("data/session_20261210_164913/striped_full_seleves"), False),
]


class UnifiedClip:
    """Clip data + preloaded (N, 96, 160) uint8 frames + cached predictions."""

    def __init__(
        self,
        data: Data,
        frames_u8: np.ndarray,
        is_ae1: bool,
        teacher_raw: np.ndarray | None = None,
    ) -> None:
        self.data = data
        self.frames_u8 = frames_u8
        self.is_ae1 = is_ae1
        self.teacher_raw = teacher_raw
        # Cached model outputs for fast rollout (updated periodically during training)
        self.gx = data.gap8_x.copy()
        self.gy = data.gap8_y.copy()
        self.vis: np.ndarray | None = None


def load_all_unified_clips(
    frontnet_ckpt: str = "models/gap8_frontnet_xy.pt",
) -> tuple[list[UnifiedClip], list[UnifiedClip]]:
    """Load train and test splits with preloaded uint8 frames and teacher raw outputs."""
    f_ck = torch.load(frontnet_ckpt, map_location="cpu", weights_only=False)
    teacher = Gap8Frontnet.from_config(
        f_ck.get("config_name", "160x32"),
        head_mode=f_ck.get("head_mode", "unorm"),
        dropout=0.0,
    ).to(memory_format=torch.channels_last)
    teacher.load_state_dict(f_ck["fp32_ema_state_dict"])
    teacher.eval()

    train_clips: list[UnifiedClip] = []
    test_clips: list[UnifiedClip] = []

    for name, clip_dir, is_ae1 in CLIP_SPECS:
        df = pd.read_csv(clip_dir / "rl_data.csv")
        n = len(df)
        frames = np.empty((n, 96, 160), dtype=np.uint8)
        raw_dir = clip_dir / "frames_raw"
        for i, seq in enumerate(df["seq"].to_numpy(dtype=np.int64)):
            im = cv2.imread(str(raw_dir / f"{seq:05d}.png"), cv2.IMREAD_GRAYSCALE)
            if im is None:
                raise FileNotFoundError(f"Missing frame {raw_dir / f'{seq:05d}.png'}")
            frames[i] = crop_top_96(im) if im.shape[0] > 96 else im

        # Compute teacher raw outputs once for all frames
        t_raw = np.empty((n, teacher.out_dim), dtype=np.float32)
        with torch.no_grad():
            for start in range(0, n, 256):
                end = min(n, start + 256)
                x = torch.from_numpy(frames[start:end]).unsqueeze(1).float().to(
                    memory_format=torch.channels_last
                )
                t_raw[start:end] = teacher(x).numpy()

        cut = int(n * 0.8)
        guard = 15
        delays_s = load_wifi_delays(clip_dir, n)
        d_tr = load_data(name, df, train=True, train_fract=0.8, guard=guard, delay_samples_s=delays_s)
        d_te = load_data(name, df, train=False, train_fract=0.8, guard=guard, delay_samples_s=delays_s)
        train_clips.append(UnifiedClip(d_tr, frames[:cut], is_ae1=is_ae1, teacher_raw=t_raw[:cut]))
        test_clips.append(UnifiedClip(d_te, frames[cut + guard :], is_ae1=is_ae1, teacher_raw=t_raw[cut + guard :]))

    return train_clips, test_clips


@torch.no_grad()
def refresh_clip_cache(model: UnifiedFrontnetSTNet, clips: list[UnifiedClip]) -> None:
    """Run batched CNN forward pass to cache (gx, gy, vis) for each clip."""
    model.eval()
    for uc in clips:
        n = len(uc.frames_u8)
        gx = np.empty(n, dtype=np.float64)
        gy = np.empty(n, dtype=np.float64)
        vis_list: list[np.ndarray] = []
        for start in range(0, n, 256):
            end = min(n, start + 256)
            x_in = torch.from_numpy(uc.frames_u8[start:end]).unsqueeze(1).float().to(
                memory_format=torch.channels_last
            )
            feat = model.frontnet._forward_trunk(x_in)
            flat = feat.flatten(1)
            raw = model.frontnet.fc(flat)
            px, py = model._decode_xy(raw)
            gx[start:end] = px.numpy()
            gy[start:end] = py.numpy()
            if model.vis_proj is not None:
                v_in = model.vis_pool(feat).flatten(1) if model.vis_pool is not None else flat
                vis_list.append(model.vis_proj(v_in).numpy())
        uc.gx = gx
        uc.gy = gy
        uc.vis = np.concatenate(vis_list, axis=0) if vis_list else None


def build_fused_tensor(
    uc: UnifiedClip, t: int, prior7: np.ndarray
) -> torch.Tensor:
    """Construct policy_head input from cached (gx, gy, vis) + prior7."""
    gx, gy = float(uc.gx[t]), float(uc.gy[t])
    dx = gx - float(prior7[0])
    dy = gy - float(prior7[1])
    innov_x = float(prior7[2]) - gx
    innov_y = float(prior7[3]) - gy
    state9 = np.array(
        [gx, gy, dx, dy, innov_x, innov_y, prior7[4], prior7[5], prior7[6]],
        dtype=np.float32,
    )
    if uc.vis is not None:
        fused = np.concatenate([state9, uc.vis[t]], axis=0)
    else:
        fused = state9
    return torch.from_numpy(fused).unsqueeze(0)


class UnifiedReplayBuffer:
    """Stores (clip_idx, t, prior6, action, reward, next_t, next_prior6, done)."""

    def __init__(self, capacity: int = 40_000, seed: int = 0) -> None:
        self.buf: deque[tuple[int, int, np.ndarray, int, float, int, np.ndarray, bool]] = deque(
            maxlen=capacity
        )
        self.rng = random.Random(seed)

    def push(
        self,
        clip_idx: int,
        t: int,
        prior6: np.ndarray,
        action: int,
        reward: float,
        next_t: int,
        next_prior6: np.ndarray,
        done: bool,
    ) -> None:
        self.buf.append((clip_idx, t, prior6, action, reward, next_t, next_prior6, done))

    def sample(self, batch_size: int) -> list[tuple[int, int, np.ndarray, int, float, int, np.ndarray, bool]]:
        return self.rng.sample(self.buf, batch_size)

    def __len__(self) -> int:
        return len(self.buf)


def rollout_clip(
    model: UnifiedFrontnetSTNet,
    uc: UnifiedClip,
    clip_idx: int,
    lam: float,
    delay_s: float,
    eps: float,
    rng: np.random.Generator,
    buf: UnifiedReplayBuffer | None = None,
    delay_scale: float = 1.0,
) -> dict[str, float]:
    """Roll out one clip using dynamic trace-driven delay + live policy_head."""
    d = uc.data
    kf = SimpleKF2D()
    kf.reset(float(uc.gx[0]), float(uc.gy[0]))
    pending: tuple[int, float] | None = None
    last_offload_ts = float(d.ts_s[0])
    last_rtt_s = (
        float(d.delay_samples_s[0]) * delay_scale
        if d.delay_samples_s is not None
        else float(delay_s) * delay_scale
    )

    errs: list[float] = []
    pose_errs: list[float] = []
    offs = 0
    rews: list[float] = []
    n = len(d.ts_s)

    model.eval()
    with torch.no_grad():
        for t in range(1, n - 1):
            prior7 = np.array(
                [
                    float(uc.gx[t - 1]),
                    float(uc.gy[t - 1]),
                    float(kf.x[0]),
                    float(kf.x[1]),
                    min(float(d.ts_s[t] - last_offload_ts), 2.0),
                    1.0 if pending is not None else 0.0,
                    min(last_rtt_s, 0.5),
                ],
                dtype=np.float32,
            )

            if eps > 0.0 and float(rng.random()) < eps:
                action = int(rng.integers(0, 2))
            else:
                fused = build_fused_tensor(uc, t, prior7)
                q = model.policy_head(fused)
                action = int(torch.argmax(q, dim=-1).item())

            dt = max(1e-3, float(d.ts_s[t] - d.ts_s[t - 1]))
            gx_t, gy_t = float(uc.gx[t]), float(uc.gy[t])

            if pending is not None and float(d.ts_s[t]) >= pending[1]:
                src_t = pending[0]
                pending = None
                last_rtt_s = float(d.ts_s[t] - d.ts_s[src_t])
                if d.srv_detected[src_t]:
                    kf.apply_delayed_server(src_t, float(d.srv_x[src_t]), float(d.srv_y[src_t]))
                    last_offload_ts = float(d.ts_s[t])
            kf.step_onboard(t, dt, gx_t, gy_t)

            did_offload = action == 1 and pending is None
            if did_offload:
                base_d = float(d.delay_samples_s[t]) if d.delay_samples_s is not None else float(delay_s)
                pending = (t, float(d.ts_s[t]) + base_d * delay_scale)

            err = float(np.hypot(kf.x[0] - d.ref_x[t], kf.x[1] - d.ref_y[t]))
            pose_err = float(np.hypot(uc.gx[t] - d.ref_x[t], uc.gy[t] - d.ref_y[t]))
            reward = -err - lam * float(did_offload)

            errs.append(err)
            pose_errs.append(pose_err)
            offs += int(did_offload)
            rews.append(reward)

            if buf is not None:
                nt = t + 1
                next_prior7 = np.array(
                    [
                        float(uc.gx[t]),
                        float(uc.gy[t]),
                        float(kf.x[0]),
                        float(kf.x[1]),
                        min(float(d.ts_s[nt] - last_offload_ts), 2.0),
                        1.0 if pending is not None else 0.0,
                        min(last_rtt_s, 0.5),
                    ],
                    dtype=np.float32,
                )
                done = nt >= n - 1
                buf.push(clip_idx, t, prior7, action, reward, nt, next_prior7, done)

    return {
        "mae_xy": float(np.mean(errs)),
        "pose_mae_xy": float(np.mean(pose_errs)),
        "offload_rate": float(offs / max(1, len(errs))),
        "mean_reward": float(np.mean(rews)),
    }


def evaluate_split(
    model: UnifiedFrontnetSTNet,
    clips: list[UnifiedClip],
    lam: float,
    delay_s: float,
) -> dict[str, float]:
    """Evaluate model on a list of UnifiedClips."""
    refresh_clip_cache(model, clips)
    rng = np.random.default_rng(0)
    res = [rollout_clip(model, uc, i, lam, delay_s, eps=0.0, rng=rng, buf=None) for i, uc in enumerate(clips)]
    return {
        "mae_xy": float(np.mean([r["mae_xy"] for r in res])),
        "pose_mae_xy": float(np.mean([r["pose_mae_xy"] for r in res])),
        "offload_rate": float(np.mean([r["offload_rate"] for r in res])),
        "mean_reward": float(np.mean([r["mean_reward"] for r in res])),
    }


def train_and_evaluate(
    arch: str,
    lr: float,
    epochs: int,
    checkpoints: list[int],
    train_clips: list[UnifiedClip],
    test_clips: list[UnifiedClip],
    lam: float = 0.10,
    delay_s: float = 0.075,
    gamma: float = 0.90,
    batch_size: int = 64,
    steps_per_epoch: int = 25,
    w_xy: float = 0.5,
    w_teacher: float = 0.05,
    seed: int = 0,
    out_dir: Path = Path("results/unified_stnet_sweep"),
) -> list[dict]:
    """Train one (arch, lr) configuration and evaluate at each epoch checkpoint."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    online = UnifiedFrontnetSTNet.from_pretrained_frontnet(arch=arch).to(
        memory_format=torch.channels_last
    )
    target = copy.deepcopy(online)
    target.eval()
    for p in target.parameters():
        p.requires_grad_(False)

    trunk_params = list(online.frontnet.parameters())
    head_params = list(online.policy_head.parameters())
    if online.vis_proj is not None:
        head_params += list(online.vis_proj.parameters())

    optim = torch.optim.Adam(
        [
            {"params": trunk_params, "lr": lr * 0.1},
            {"params": head_params, "lr": lr},
        ]
    )
    huber = nn.SmoothL1Loss()
    mse = nn.MSELoss()
    buf = UnifiedReplayBuffer(capacity=40_000, seed=seed)

    ae1_test = [c for c in test_clips if c.is_ae1]
    ae0_test = [c for c in test_clips if not c.is_ae1]

    eps = 1.0
    eps_min = 0.05
    total_steps = epochs * steps_per_epoch
    eps_decay = (eps_min / eps) ** (1.0 / max(1, int(0.8 * total_steps)))
    target_update_every = 50
    grad_steps = 0

    records: list[dict] = []
    t_start = time.perf_counter()

    for ep in range(1, epochs + 1):
        if ep == 1 or (ep - 1) % 5 == 0:
            refresh_clip_cache(online, train_clips)

        # Roll out all 4 train clips with dynamic delay scaling so STnet adapts via last_rtt_s
        for idx, uc in enumerate(train_clips):
            d_scale = float(rng.uniform(0.8, 3.0))
            rollout_clip(
                online, uc, idx, lam=lam, delay_s=delay_s, eps=eps, rng=rng, buf=buf, delay_scale=d_scale
            )

        # Joint end-to-end Double DQN + pose anchor updates
        online.train()
        losses: list[float] = []
        for _ in range(steps_per_epoch):
            if len(buf) < batch_size:
                continue
            batch = buf.sample(batch_size)
            c_idx, t_arr, p6_arr, a_arr, r_arr, nt_arr, np6_arr, d_arr = zip(*batch)

            frames = torch.stack(
                [torch.from_numpy(train_clips[c].frames_u8[t]) for c, t in zip(c_idx, t_arr)]
            ).unsqueeze(1).float().to(memory_format=torch.channels_last)
            n_frames = torch.stack(
                [torch.from_numpy(train_clips[c].frames_u8[nt]) for c, nt in zip(c_idx, nt_arr)]
            ).unsqueeze(1).float().to(memory_format=torch.channels_last)

            prior6 = torch.as_tensor(np.asarray(p6_arr, dtype=np.float32))
            n_prior6 = torch.as_tensor(np.asarray(np6_arr, dtype=np.float32))
            actions = torch.as_tensor(np.asarray(a_arr, dtype=np.int64))
            rewards = torch.as_tensor(np.asarray(r_arr, dtype=np.float32))
            dones = torch.as_tensor(np.asarray(d_arr, dtype=np.float32))

            ref_x = torch.as_tensor(
                np.asarray([train_clips[c].data.ref_x[t] for c, t in zip(c_idx, t_arr)], dtype=np.float32)
            )
            ref_y = torch.as_tensor(
                np.asarray([train_clips[c].data.ref_y[t] for c, t in zip(c_idx, t_arr)], dtype=np.float32)
            )
            t_raw = torch.as_tensor(
                np.asarray([train_clips[c].teacher_raw[t] for c, t in zip(c_idx, t_arr)], dtype=np.float32)
            )

            raw_pose, px, py, q_all = online.forward_train(frames, prior6)
            q_pred = q_all.gather(1, actions.unsqueeze(1)).squeeze(1)

            with torch.no_grad():
                _, _, _, nq_online = online.forward_train(n_frames, n_prior6)
                next_act = nq_online.argmax(dim=1, keepdim=True)
                _, _, _, nq_target = target.forward_train(n_frames, n_prior6)
                next_q = nq_target.gather(1, next_act).squeeze(1)
                q_target = rewards + gamma * (1.0 - dones) * next_q

            loss_dqn = huber(q_pred, q_target)
            loss_xy = huber(px, ref_x) + huber(py, ref_y)
            loss_t = mse(raw_pose, t_raw)
            loss = loss_dqn + w_xy * loss_xy + w_teacher * loss_t

            optim.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(online.parameters(), max_norm=5.0)
            optim.step()

            losses.append(float(loss.item()))
            grad_steps += 1
            eps = max(eps_min, eps * eps_decay)
            if grad_steps % target_update_every == 0:
                target.load_state_dict(online.state_dict())

        if ep in checkpoints:
            r_ae1 = evaluate_split(online, ae1_test, lam=lam, delay_s=delay_s)
            r_ae0 = evaluate_split(online, ae0_test, lam=lam, delay_s=delay_s)
            avg_rew = 0.5 * (r_ae1["mean_reward"] + r_ae0["mean_reward"])
            elapsed = time.perf_counter() - t_start
            rec = {
                "arch": arch,
                "lr": lr,
                "epochs": ep,
                "params": sum(p.numel() for p in online.parameters()),
                "loss": float(np.mean(losses)) if losses else 0.0,
                "ae1_mae": r_ae1["mae_xy"],
                "ae1_pose_mae": r_ae1["pose_mae_xy"],
                "ae1_offload": r_ae1["offload_rate"],
                "ae1_reward": r_ae1["mean_reward"],
                "ae0_mae": r_ae0["mae_xy"],
                "ae0_pose_mae": r_ae0["pose_mae_xy"],
                "ae0_offload": r_ae0["offload_rate"],
                "ae0_reward": r_ae0["mean_reward"],
                "avg_reward": avg_rew,
                "elapsed_s": elapsed,
            }
            records.append(rec)
            print(
                f"[{arch:13s} | lr={lr:.0e} | ep={ep:2d}] "
                f"AE1: MAE={r_ae1['mae_xy']:.4f}m (pose={r_ae1['pose_mae_xy']:.4f}m) off={100*r_ae1['offload_rate']:4.1f}% | "
                f"AE0: MAE={r_ae0['mae_xy']:.4f}m (pose={r_ae0['pose_mae_xy']:.4f}m) off={100*r_ae0['offload_rate']:4.1f}% | "
                f"avg_rew={avg_rew:.4f} ({elapsed:.0f}s)",
                flush=True,
            )
            ckpt_path = out_dir / f"unified_{arch}_lr{lr:.0e}_ep{ep}.pt"
            online.save(ckpt_path, extra_meta=rec)

    return records


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--archs", nargs="+", default=list(UNIFIED_ARCHS))
    ap.add_argument("--lrs", nargs="+", type=float, default=[3e-4, 1e-3, 3e-3])
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--checkpoints", nargs="+", type=int, default=[8, 16, 25])
    ap.add_argument("--steps-per-epoch", type=int, default=25)
    ap.add_argument("--lam", type=float, default=0.10)
    ap.add_argument("--delay-s", type=float, default=0.075)
    ap.add_argument("--out-dir", default="results/unified_stnet_sweep")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Loading clips & precomputing teacher pose anchors...", flush=True)
    t0 = time.perf_counter()
    train_clips, test_clips = load_all_unified_clips()
    print(f"Loaded {len(train_clips)} train + {len(test_clips)} test clips in {time.perf_counter()-t0:.1f}s", flush=True)

    all_records: list[dict] = []
    for arch in args.archs:
        for lr in args.lrs:
            recs = train_and_evaluate(
                arch=arch,
                lr=lr,
                epochs=args.epochs,
                checkpoints=args.checkpoints,
                train_clips=train_clips,
                test_clips=test_clips,
                lam=args.lam,
                delay_s=args.delay_s,
                steps_per_epoch=args.steps_per_epoch,
                out_dir=out_dir,
            )
            all_records.extend(recs)

    # Save summary JSON and select best overall checkpoint
    all_records.sort(key=lambda r: r["avg_reward"], reverse=True)
    with open(out_dir / "sweep_results.json", "w") as f:
        json.dump(all_records, f, indent=2)

    best = all_records[0]
    best_ckpt = out_dir / f"unified_{best['arch']}_lr{best['lr']:.0e}_ep{best['epochs']}.pt"
    best_model = UnifiedFrontnetSTNet.load(best_ckpt)
    best_model.save("models/STnet.pt", extra_meta=best)
    print("\n=== BEST UNIFIED SINGLE-NN MODEL ===")
    print(json.dumps(best, indent=2))


if __name__ == "__main__":
    main()
