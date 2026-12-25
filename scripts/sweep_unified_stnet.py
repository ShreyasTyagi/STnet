#!/usr/bin/env python3
"""Step 5: Train unmodified UnifiedSTNet (gap_fusion) on raw MeTRAbs (x, y) + Step-4 action labels.

Uses appearance-only clothing invariance (apply_clothing_invariant_v2 paired consistency, w=0.30)
with zero geometric flip/shift/zoom so prior7, raw (srv_x, srv_y), and action_label stay aligned.
Stops after FP32 evaluation & report (no DORY export, no GAP8 build, no flashing).
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import random
import time
from typing import Any

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from offload.models.stnet_backbone import (
    STnetBackbone,
    decode_pose_outputs,
    preprocess_frame_for_gap8,
)
from offload.models.stnet import UnifiedSTNet
from offload.rl.dqn import QNetwork
from offload.rl.env import Data, SimpleKF2D
from scripts.train_stnet_backbone import apply_clothing_invariant_v2, load_idsia_pickle_clip


PRIOR_COLS = ["prior0", "prior1", "prior2", "prior3", "prior4", "prior5", "prior6"]


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _worker_init_fn(_worker_id: int) -> None:
    info = torch.utils.data.get_worker_info()
    if info is not None and hasattr(info.dataset, "_rng"):
        info.dataset._rng = np.random.default_rng(int(info.seed) % (2**32))


def _safe_corr(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 2 or float(np.std(a)) < 1e-9 or float(np.std(b)) < 1e-9:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def _pose_metrics(px: np.ndarray, py: np.ndarray, gx: np.ndarray, gy: np.ndarray) -> dict[str, float]:
    dx = px - gx
    dy = py - gy
    err_xy = np.hypot(dx, dy)
    return {
        "n": int(len(gx)),
        "rmse_x": float(np.sqrt(np.mean(dx ** 2))),
        "rmse_y": float(np.sqrt(np.mean(dy ** 2))),
        "rmse_xy": float(np.sqrt(np.mean(err_xy ** 2))),
        "mae_x": float(np.mean(np.abs(dx))),
        "mae_y": float(np.mean(np.abs(dy))),
        "mae_xy": float(np.mean(err_xy)),
        "corr_x": _safe_corr(px, gx),
        "corr_y": _safe_corr(py, gy),
    }


def _is_ae1_clip(clip_name: str) -> bool:
    return clip_name.startswith("ae1_session/")


def _load_frames_u8(data_root: Path, df: pd.DataFrame) -> np.ndarray:
    n = len(df)
    imgs = np.empty((n, 96, 160), dtype=np.uint8)
    for i, (clip, ffile) in enumerate(zip(df["clip"].tolist(), df["frame_file"].tolist())):
        p = data_root / str(clip) / str(ffile)
        im = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if im is None:
            raise FileNotFoundError(f"Missing frame {p}")
        proc = preprocess_frame_for_gap8(im, target_h=96, target_w=160)
        imgs[i] = np.clip(np.rint(proc), 0.0, 255.0).astype(np.uint8)
    return imgs


class SupervisedSTNetDataset(Dataset):
    """Dataset returning raw or paired appearance-only clothing-invariant views with exact labels."""

    def __init__(
        self,
        images_u8: np.ndarray,
        prior7: np.ndarray,
        srv_xy: np.ndarray,
        actions: np.ndarray,
        paired_clothing: bool = False,
        fx_eff: float = 91.67,
        seed: int = 42,
    ) -> None:
        self.images_u8 = images_u8
        self.prior7 = prior7.astype(np.float32)
        self.srv_xy = srv_xy.astype(np.float32)
        self.actions = actions.astype(np.int64)
        self.paired_clothing = bool(paired_clothing)
        self.fx_eff = float(fx_eff)
        self._rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.images_u8)

    def __getitem__(self, idx: int):
        img = self.images_u8[idx].astype(np.float32)
        sx, sy = float(self.srv_xy[idx, 0]), float(self.srv_xy[idx, 1])
        prior = torch.from_numpy(self.prior7[idx])
        xy = torch.tensor([sx, sy], dtype=torch.float32)
        act = torch.tensor(int(self.actions[idx]), dtype=torch.long)

        if self.paired_clothing:
            im1 = apply_clothing_invariant_v2(img, target_xy=(sx, sy), fx_eff=self.fx_eff, rng=self._rng)
            im2 = apply_clothing_invariant_v2(img, target_xy=(sx, sy), fx_eff=self.fx_eff, rng=self._rng)
            t1 = torch.from_numpy(np.ascontiguousarray(im1, dtype=np.float32)).unsqueeze(0)
            t2 = torch.from_numpy(np.ascontiguousarray(im2, dtype=np.float32)).unsqueeze(0)
            return t1, t2, prior, xy, act

        t1 = torch.from_numpy(np.ascontiguousarray(img, dtype=np.float32)).unsqueeze(0)
        return t1, prior, xy, act


def _split_train_val_per_clip(
    df: pd.DataFrame, val_frac: float = 0.10, guard: int = 15
) -> tuple[np.ndarray, np.ndarray]:
    tr_idx: list[int] = []
    va_idx: list[int] = []
    for _, grp in df.groupby("clip", sort=False):
        idxs = grp.index.to_numpy(dtype=np.int64)
        n = len(idxs)
        if n < 30:
            tr_idx.extend(idxs.tolist())
            continue
        n_val = max(1, int(round(n * val_frac)))
        eff_guard = min(guard, max(0, (n - n_val - 1) // 2))
        cut = n - n_val - eff_guard
        if cut < 1:
            tr_idx.extend(idxs.tolist())
            continue
        tr_idx.extend(idxs[:cut].tolist())
        va_idx.extend(idxs[n - n_val :].tolist())
    return np.asarray(tr_idx, dtype=np.int64), np.asarray(va_idx, dtype=np.int64)


def _eval_backbone_pose(
    backbone: STnetBackbone, images_u8: np.ndarray, gt_xy: np.ndarray, batch_size: int = 128
) -> dict[str, float]:
    backbone.eval()
    px_l, py_l = [], []
    with torch.inference_mode():
        for start in range(0, len(images_u8), batch_size):
            end = min(len(images_u8), start + batch_size)
            bx = torch.from_numpy(images_u8[start:end].astype(np.float32)).unsqueeze(1).to(
                memory_format=torch.channels_last
            )
            raw = backbone(bx)
            px, py, _, _ = decode_pose_outputs(raw, head_mode=backbone.head_mode)
            px_l.append(px.cpu().numpy())
            py_l.append(py.cpu().numpy())
    return _pose_metrics(np.concatenate(px_l), np.concatenate(py_l), gt_xy[:, 0], gt_xy[:, 1])


def _eval_stnet_supervised(
    model: UnifiedSTNet,
    loader: DataLoader,
) -> dict[str, float]:
    model.eval()
    loss_xy_sum = 0.0
    loss_act_sum = 0.0
    n_tot = 0
    px_l, py_l, gx_l, gy_l, ap_l, ag_l = [], [], [], [], [], []
    with torch.inference_mode():
        for bx, bp, bxy, ba in loader:
            bx = bx.to(memory_format=torch.channels_last)
            _, px, py, logits = model.forward_train(bx, bp)
            l_xy = F.smooth_l1_loss(px, bxy[:, 0]) + F.smooth_l1_loss(py, bxy[:, 1])
            l_act = F.cross_entropy(logits, ba)
            bs = int(bx.shape[0])
            loss_xy_sum += float(l_xy.item()) * bs
            loss_act_sum += float(l_act.item()) * bs
            n_tot += bs
            px_l.append(px.cpu().numpy())
            py_l.append(py.cpu().numpy())
            gx_l.append(bxy[:, 0].cpu().numpy())
            gy_l.append(bxy[:, 1].cpu().numpy())
            ap_l.append(torch.argmax(logits, dim=-1).cpu().numpy())
            ag_l.append(ba.cpu().numpy())

    pm = _pose_metrics(np.concatenate(px_l), np.concatenate(py_l), np.concatenate(gx_l), np.concatenate(gy_l))
    ap = np.concatenate(ap_l)
    ag = np.concatenate(ag_l)
    loss_xy = loss_xy_sum / max(1, n_tot)
    loss_act = loss_act_sum / max(1, n_tot)
    return {
        **pm,
        "loss_xy": float(loss_xy),
        "loss_act": float(loss_act),
        "loss_total": float(loss_xy + loss_act),
        "action_acc": float(np.mean(ap == ag)),
        "pred_action1_rate": float(np.mean(ap == 1)),
        "gt_action1_rate": float(np.mean(ag == 1)),
    }


def _rollout_closed_loop_kf2(
    df_clip: pd.DataFrame,
    imgs_u8: np.ndarray,
    lam: float,
    stnet: UnifiedSTNet | None = None,
    backbone: STnetBackbone | None = None,
    dqn_net: QNetwork | None = None,
) -> dict[str, float]:
    """Closed-loop GAP8 kalman 2 (16-frame ring buffer, stale discard) rollout on one clip."""
    n = len(df_clip)
    ts_s = df_clip["ts_s"].to_numpy(dtype=np.float64)
    delay_s = df_clip["delay_s"].to_numpy(dtype=np.float64)
    srv_x = df_clip["srv_x"].to_numpy(dtype=np.float64)
    srv_y = df_clip["srv_y"].to_numpy(dtype=np.float64)

    # Precompute CNN outputs & optional pooled visual features in eval mode
    gx = np.empty(n, dtype=np.float64)
    gy = np.empty(n, dtype=np.float64)
    vis: np.ndarray | None = None
    with torch.inference_mode():
        if stnet is not None:
            stnet.eval()
            vis_list: list[np.ndarray] = []
            for start in range(0, n, 256):
                end = min(n, start + 256)
                bx = torch.from_numpy(imgs_u8[start:end].astype(np.float32)).unsqueeze(1).to(
                    memory_format=torch.channels_last
                )
                feat = stnet.backbone._forward_trunk(bx)
                raw = stnet.backbone.fc(feat.flatten(1))
                px, py = stnet._decode_xy(raw)
                gx[start:end] = px.cpu().numpy()
                gy[start:end] = py.cpu().numpy()
                if stnet.vis_proj is not None:
                    v_in = stnet.vis_pool(feat).flatten(1) if stnet.vis_pool is not None else feat.flatten(1)
                    vis_list.append(stnet.vis_proj(v_in).cpu().numpy())
            vis = np.concatenate(vis_list, axis=0) if vis_list else None
        else:
            assert backbone is not None and dqn_net is not None
            backbone.eval()
            dqn_net.eval()
            for start in range(0, n, 256):
                end = min(n, start + 256)
                bx = torch.from_numpy(imgs_u8[start:end].astype(np.float32)).unsqueeze(1).to(
                    memory_format=torch.channels_last
                )
                raw = backbone(bx)
                px, py, _, _ = decode_pose_outputs(raw, head_mode=backbone.head_mode)
                gx[start:end] = px.cpu().numpy()
                gy[start:end] = py.cpu().numpy()

    kf = SimpleKF2D(history_len=16)
    kf.reset(float(gx[0]), float(gy[0]))
    pending: tuple[int, float] | None = None
    last_offload_ts = float(ts_s[0])
    last_rtt_s = min(max(0.0, float(delay_s[0])), 0.5)

    errs: list[float] = []
    offs: list[int] = []
    acts: list[int] = []
    rews: list[float] = []

    with torch.no_grad():
        for t in range(1, n - 1):
            gx_t, gy_t = float(gx[t]), float(gy[t])
            dx = gx_t - float(gx[t - 1])
            dy = gy_t - float(gy[t - 1])
            innov_x = float(kf.x[0]) - gx_t
            innov_y = float(kf.x[1]) - gy_t
            age_s = max(0.0, min(float(ts_s[t] - last_offload_ts), 2.0))
            busy = 1.0 if pending is not None else 0.0
            state9 = np.array(
                [gx_t, gy_t, dx, dy, innov_x, innov_y, age_s, busy, min(max(0.0, last_rtt_s), 0.5)],
                dtype=np.float32,
            )
            if stnet is not None:
                fused = np.concatenate([state9, vis[t]], axis=0) if vis is not None else state9
                q = stnet.policy_head(torch.from_numpy(fused).unsqueeze(0))
            else:
                assert dqn_net is not None
                q = dqn_net(torch.from_numpy(state9).unsqueeze(0))
            action = int(torch.argmax(q, dim=-1).item())

            dt = max(1e-3, min(0.50, float(ts_s[t] - ts_s[t - 1])))
            if pending is not None and float(ts_s[t]) >= pending[1]:
                src_t = pending[0]
                pending = None
                last_rtt_s = min(max(0.0, float(ts_s[t] - ts_s[src_t])), 0.5)
                kf.apply_delayed_server(src_t, float(srv_x[src_t]), float(srv_y[src_t]))
                last_offload_ts = float(ts_s[t])
            kf.step_onboard(t, dt, gx_t, gy_t)

            did_off = 1 if (action == 1 and pending is None) else 0
            if did_off:
                pending = (t, float(ts_s[t]) + float(delay_s[t]))

            err = float(np.hypot(kf.x[0] - srv_x[t], kf.x[1] - srv_y[t]))
            errs.append(err)
            offs.append(did_off)
            acts.append(action)
            rews.append(-err - lam * float(did_off))

    err_arr = np.asarray(errs, dtype=np.float64)
    return {
        "n": int(len(errs)),
        "mae_xy": float(np.mean(err_arr)) if len(err_arr) else float("nan"),
        "rmse_xy": float(np.sqrt(np.mean(err_arr ** 2))) if len(err_arr) else float("nan"),
        "action1_rate": float(np.mean(acts)) if acts else float("nan"),
        "offload_rate": float(np.mean(offs)) if offs else float("nan"),
        "mean_reward": float(np.mean(rews)) if rews else float("nan"),
    }


def _eval_closed_loop_split(
    df: pd.DataFrame,
    imgs_u8: np.ndarray,
    lam: float,
    stnet: UnifiedSTNet | None = None,
    backbone: STnetBackbone | None = None,
    dqn_net: QNetwork | None = None,
) -> dict[str, Any]:
    per_clip: dict[str, dict[str, float]] = {}
    for clip_name in df["clip"].unique().tolist():
        mask = (df["clip"] == clip_name).to_numpy()
        df_c = df.loc[mask].reset_index(drop=True)
        if len(df_c) < 3:
            continue
        per_clip[str(clip_name)] = _rollout_closed_loop_kf2(
            df_c, imgs_u8[mask], lam=lam, stnet=stnet, backbone=backbone, dqn_net=dqn_net
        )

    def _agg(keys: list[str]) -> dict[str, float] | None:
        if not keys:
            return None
        tot_n = sum(per_clip[k]["n"] for k in keys)
        if tot_n == 0:
            return None
        return {
            "n": int(tot_n),
            "mae_xy": float(sum(per_clip[k]["mae_xy"] * per_clip[k]["n"] for k in keys) / tot_n),
            "rmse_xy": float(math.sqrt(sum((per_clip[k]["rmse_xy"] ** 2) * per_clip[k]["n"] for k in keys) / tot_n)),
            "action1_rate": float(sum(per_clip[k]["action1_rate"] * per_clip[k]["n"] for k in keys) / tot_n),
            "offload_rate": float(sum(per_clip[k]["offload_rate"] * per_clip[k]["n"] for k in keys) / tot_n),
            "mean_reward": float(sum(per_clip[k]["mean_reward"] * per_clip[k]["n"] for k in keys) / tot_n),
        }

    all_keys = list(per_clip.keys())
    ae1_keys = [k for k in all_keys if _is_ae1_clip(k)]
    ae0_keys = [k for k in all_keys if not _is_ae1_clip(k)]
    return {
        "overall": _agg(all_keys),
        "ae1": _agg(ae1_keys),
        "ae0": _agg(ae0_keys),
        "per_clip": per_clip,
    }


def _train_step5(args: argparse.Namespace) -> None:
    _set_seed(args.seed)
    torch.set_num_threads(int(args.threads))

    data_root = Path(args.data_root)
    labels_dir = Path(args.action_labels_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_model = Path(args.out_model)
    out_model.parent.mkdir(parents=True, exist_ok=True)

    df_tr_all = pd.read_csv(labels_dir / "action_labels_train.csv")
    df_te20 = pd.read_csv(labels_dir / "action_labels_test20.csv") if (labels_dir / "action_labels_test20.csv").exists() else pd.DataFrame()
    df_unseen = pd.read_csv(labels_dir / "action_labels_unseen_testset.csv") if (labels_dir / "action_labels_unseen_testset.csv").exists() else pd.DataFrame()

    print(f"[load] train_all={len(df_tr_all)}, test20={len(df_te20)}, unseen={len(df_unseen)}", flush=True)
    tr_all_imgs = _load_frames_u8(data_root, df_tr_all)
    te20_imgs = _load_frames_u8(data_root, df_te20) if not df_te20.empty else np.zeros((0, 96, 160), dtype=np.uint8)
    unseen_imgs = _load_frames_u8(data_root, df_unseen) if not df_unseen.empty else np.zeros((0, 96, 160), dtype=np.uint8)

    tr_idx, va_idx = _split_train_val_per_clip(df_tr_all, val_frac=0.10, guard=15)
    print(f"[split] Step 5 train={len(tr_idx)}, val={len(va_idx)} (90/10 per clip, 15-frame guard)", flush=True)

    def _make_arrays(df: pd.DataFrame, idxs: np.ndarray | None = None):
        sub = df if idxs is None else df.iloc[idxs]
        return (
            sub[PRIOR_COLS].to_numpy(dtype=np.float32),
            sub[["srv_x", "srv_y"]].to_numpy(dtype=np.float32),
            sub["action_label"].to_numpy(dtype=np.int64),
        )

    tr_p, tr_xy, tr_a = _make_arrays(df_tr_all, tr_idx)
    va_p, va_xy, va_a = _make_arrays(df_tr_all, va_idx)

    train_ds = SupervisedSTNetDataset(
        tr_all_imgs[tr_idx], tr_p, tr_xy, tr_a, paired_clothing=True, fx_eff=91.67, seed=args.seed
    )
    val_ds = SupervisedSTNetDataset(va_imgs := tr_all_imgs[va_idx], va_p, va_xy, va_a, paired_clothing=False)
    train_loader = DataLoader(
        train_ds,
        batch_size=int(args.batch_size),
        shuffle=True,
        num_workers=int(args.num_workers),
        worker_init_fn=_worker_init_fn,
    )
    val_loader = DataLoader(val_ds, batch_size=int(args.batch_size), shuffle=False, num_workers=0)

    # Load Step-2 fresh base checkpoint
    f_ck = torch.load(args.backbone_ckpt, map_location="cpu", weights_only=False)
    fresh_backbone = STnetBackbone.from_config(
        f_ck.get("config_name", "160x32"),
        head_mode=f_ck.get("head_mode", "unorm"),
        dropout=0.0,
    ).to(memory_format=torch.channels_last)
    fresh_backbone.load_state_dict(f_ck["model_state_dict"], strict=True)
    fresh_backbone.eval()

    # Instantiate exact unmodified Step-1 UnifiedSTNet(gap_fusion)
    model = UnifiedSTNet(
        arch="gap_fusion", config_name="160x32", head_mode="unorm", n_actions=2, prior_dim=7
    ).to(memory_format=torch.channels_last)
    model.backbone.load_state_dict(f_ck["model_state_dict"], strict=True)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[model] UnifiedSTNet(gap_fusion) total_params={n_params} (backbone init from {args.backbone_ckpt})", flush=True)

    trunk_params = list(model.backbone.parameters())
    head_params = list(model.policy_head.parameters()) + (list(model.vis_proj.parameters()) if model.vis_proj is not None else [])
    freeze_backbone = bool(args.freeze_backbone)
    if freeze_backbone:
        for p in trunk_params:
            p.requires_grad_(False)
        model.backbone.eval()
        optim = torch.optim.Adam(head_params, lr=float(args.lr))
        print(
            f"[freeze] backbone frozen ({sum(p.numel() for p in trunk_params)} params); "
            f"training vis_proj + policy_head ({sum(p.numel() for p in head_params)} params) at lr={args.lr}",
            flush=True,
        )
    else:
        optim = torch.optim.Adam(
            [
                {"params": trunk_params, "lr": float(args.lr) * 0.1},
                {"params": head_params, "lr": float(args.lr)},
            ]
        )

    best_val_metric = float("inf")
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    best_val_metrics: dict[str, float] = {}
    history: list[dict[str, Any]] = []

    for ep in range(1, int(args.epochs) + 1):
        t0 = time.perf_counter()
        model.train()
        if freeze_backbone:
            model.backbone.eval()
        tr_loss_sum = 0.0
        tr_xy_sum = 0.0
        tr_act_sum = 0.0
        tr_cons_sum = 0.0
        n_seen = 0

        for t1, t2, bp, bxy, ba in train_loader:
            bs = int(t1.shape[0])
            bx_both = torch.cat([t1, t2], dim=0).to(memory_format=torch.channels_last)
            bp_both = torch.cat([bp, bp], dim=0)
            optim.zero_grad()
            raw_b, px_b, py_b, logits_b = model.forward_train(bx_both, bp_both)
            raw1, raw2 = raw_b[:bs], raw_b[bs:]
            px1, px2 = px_b[:bs], px_b[bs:]
            py1, py2 = py_b[:bs], py_b[bs:]
            logits1, logits2 = logits_b[:bs], logits_b[bs:]

            loss_xy = F.smooth_l1_loss(px1, bxy[:, 0]) + F.smooth_l1_loss(py1, bxy[:, 1])
            loss_act = F.cross_entropy(logits1, ba)
            if freeze_backbone:
                loss_cons = 0.30 * F.smooth_l1_loss(logits2, logits1, beta=0.10)
                loss = loss_act + loss_cons
            else:
                loss_cons = 0.30 * (
                    F.smooth_l1_loss(px2, px1, beta=0.08)
                    + F.smooth_l1_loss(raw2[:, 1], raw1[:, 1], beta=0.06)
                    + F.smooth_l1_loss(py2, py1, beta=0.08)
                )
                loss = loss_xy + loss_act + loss_cons
            loss.backward()
            nn.utils.clip_grad_norm_(head_params if freeze_backbone else model.parameters(), max_norm=5.0)
            optim.step()

            tr_loss_sum += float(loss.item()) * bs
            tr_xy_sum += float(loss_xy.item()) * bs
            tr_act_sum += float(loss_act.item()) * bs
            tr_cons_sum += float(loss_cons.item()) * bs
            n_seen += bs

        val_m = _eval_stnet_supervised(model, val_loader)
        dt_s = time.perf_counter() - t0
        rec = {
            "epoch": ep,
            "train_loss": tr_loss_sum / max(1, n_seen),
            "train_xy": tr_xy_sum / max(1, n_seen),
            "train_act": tr_act_sum / max(1, n_seen),
            "train_cons": tr_cons_sum / max(1, n_seen),
            "val": val_m,
            "elapsed_s": dt_s,
        }
        history.append(rec)
        print(
            f"[ep {ep:02d}/{int(args.epochs):02d}] ({dt_s:5.1f}s) "
            f"tr={rec['train_loss']:.4f} (xy={rec['train_xy']:.4f}, act={rec['train_act']:.4f}, cons={rec['train_cons']:.4f}) | "
            f"val act={val_m['loss_act']:.4f} tot={val_m['loss_total']:.4f} RMSE_xy={val_m['rmse_xy']:.4f}m MAE_xy={val_m['mae_xy']:.4f}m "
            f"act_acc={100*val_m['action_acc']:.1f}% (pred1={100*val_m['pred_action1_rate']:.1f}%, gt1={100*val_m['gt_action1_rate']:.1f}%)",
            flush=True,
        )

        sel_metric = val_m["loss_act"] if freeze_backbone else val_m["loss_total"]
        if math.isfinite(sel_metric) and sel_metric < best_val_metric:
            best_val_metric = sel_metric
            best_epoch = ep
            best_val_metrics = val_m
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            tmp_pt = out_model.with_suffix(".pt.tmp")
            model.save(
                tmp_pt,
                extra_meta={
                    "best_epoch": best_epoch,
                    "val": best_val_metrics,
                    "freeze_backbone": freeze_backbone,
                },
            )
            os.replace(tmp_pt, out_model)

    final_epoch_val = history[-1]["val"]
    assert best_state is not None
    model.load_state_dict(best_state)
    model.eval()
    if freeze_backbone:
        ref_sd = f_ck["model_state_dict"]
        cur_sd = model.backbone.state_dict()
        assert set(ref_sd.keys()) == set(cur_sd.keys()), "backbone state_dict key mismatch"
        for k in ref_sd:
            assert torch.equal(cur_sd[k], ref_sd[k]), f"backbone drifted on key: {k}"
        print("[verify] Bit-exact match confirmed: model.backbone == models/stnet_backbone.pt (all weights & BN stats)", flush=True)

    tmp_pt = out_model.with_suffix(".pt.tmp")
    model.save(
        tmp_pt,
        extra_meta={
            "best_epoch": best_epoch,
            "val": best_val_metrics,
            "params": n_params,
            "freeze_backbone": freeze_backbone,
        },
    )
    os.replace(tmp_pt, out_model)
    sel_name = "val_act" if freeze_backbone else "val_tot"
    print(f"\n[save] Best STnet (ep={best_epoch}/{args.epochs}, {sel_name}={best_val_metric:.4f}) -> {out_model}", flush=True)

    # Load Step-4 RL policy for closed-loop comparison
    dqn_ckpt_path = labels_dir / f"dqn_state9_lam{args.lam:.2f}.pt"
    p_ck = torch.load(dqn_ckpt_path, map_location="cpu", weights_only=False)
    dqn_net = QNetwork(int(p_ck["state_dim"]), int(p_ck["n_actions"]))
    dqn_net.load_state_dict(p_ck["state_dict"])
    dqn_net.eval()

    # Load official StrangersTestset (never trained on)
    st_clip = load_idsia_pickle_clip(args.idsia_test, target_h=96, target_w=160, min_x_m=0.0, max_abs_unorm=0.0)
    st_imgs = st_clip.images
    st_xy = st_clip.targets[:, :2].astype(np.float64)

    # 1. Step 2 standalone pose
    step2_pose = {
        "strangers_test": _eval_backbone_pose(fresh_backbone, st_imgs, st_xy),
    }
    if not df_te20.empty:
        step2_pose["test20"] = _eval_backbone_pose(fresh_backbone, te20_imgs, df_te20[["srv_x", "srv_y"]].to_numpy(dtype=np.float64))
    if not df_unseen.empty:
        step2_pose["unseen_testset"] = _eval_backbone_pose(fresh_backbone, unseen_imgs, df_unseen[["srv_x", "srv_y"]].to_numpy(dtype=np.float64))

    # 2. Step 4 closed-loop GAP8 kalman 2 rollout
    step4_closed_loop: dict[str, Any] = {}
    if not df_te20.empty:
        step4_closed_loop["test20"] = _eval_closed_loop_split(df_te20, te20_imgs, lam=args.lam, backbone=fresh_backbone, dqn_net=dqn_net)
    if not df_unseen.empty:
        step4_closed_loop["unseen_testset"] = _eval_closed_loop_split(df_unseen, unseen_imgs, lam=args.lam, backbone=fresh_backbone, dqn_net=dqn_net)

    # 3. Step 5 standalone pose + action accuracy + closed-loop GAP8 kalman 2 rollout
    step5_pose_action: dict[str, Any] = {
        "strangers_test": _eval_backbone_pose(model.backbone, st_imgs, st_xy),
    }
    step5_closed_loop: dict[str, Any] = {}
    for split_name, df_sp, imgs_sp in [("test20", df_te20, te20_imgs), ("unseen_testset", df_unseen, unseen_imgs)]:
        if df_sp.empty:
            continue
        sp_p, sp_xy, sp_a = _make_arrays(df_sp)
        sp_loader = DataLoader(SupervisedSTNetDataset(imgs_sp, sp_p, sp_xy, sp_a, paired_clothing=False), batch_size=128, shuffle=False)
        step5_pose_action[split_name] = _eval_stnet_supervised(model, sp_loader)
        step5_closed_loop[split_name] = _eval_closed_loop_split(df_sp, imgs_sp, lam=args.lam, stnet=model)

    report = {
        "config": vars(args),
        "model_params": int(n_params),
        "best_epoch": int(best_epoch),
        "best_val_metrics": best_val_metrics,
        "final_epoch_val_metrics": final_epoch_val,
        "step2_backbone_fresh_pose": step2_pose,
        "step4_dqn_state9_closed_loop_kf2": step4_closed_loop,
        "step5_stnet_pose_and_action": step5_pose_action,
        "step5_stnet_closed_loop_kf2": step5_closed_loop,
        "history": history,
    }
    report_path = out_dir / "clean_pipeline_report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print("\n================ FINAL FP32 CLEAN PIPELINE REPORT ================", flush=True)
    for tag, m in step2_pose.items():
        print(
            f"[Step 2 pose] {tag:<16} | N={m['n']:>5} | RMSE_xy={m['rmse_xy']:.4f}m (x={m['rmse_x']:.4f}, y={m['rmse_y']:.4f}) | "
            f"MAE_xy={m['mae_xy']:.4f}m | rx={m['corr_x']:+.3f} ry={m['corr_y']:+.3f}",
            flush=True,
        )
    for tag, cl in step4_closed_loop.items():
        ov = cl["overall"]
        if ov:
            print(
                f"[Step 4 KF2 ] {tag:<16} | N={ov['n']:>5} | RMSE_xy={ov['rmse_xy']:.4f}m | MAE_xy={ov['mae_xy']:.4f}m | "
                f"off={100*ov['offload_rate']:.1f}% | rew={ov['mean_reward']:.4f}",
                flush=True,
            )
    for tag, m in step5_pose_action.items():
        act_str = f" | act_acc={100*m['action_acc']:.1f}%" if "action_acc" in m else ""
        print(
            f"[Step 5 pose] {tag:<16} | N={m['n']:>5} | RMSE_xy={m['rmse_xy']:.4f}m (x={m['rmse_x']:.4f}, y={m['rmse_y']:.4f}) | "
            f"MAE_xy={m['mae_xy']:.4f}m | rx={m['corr_x']:+.3f} ry={m['corr_y']:+.3f}{act_str}",
            flush=True,
        )
    for tag, cl in step5_closed_loop.items():
        ov = cl["overall"]
        if ov:
            print(
                f"[Step 5 KF2 ] {tag:<16} | N={ov['n']:>5} | RMSE_xy={ov['rmse_xy']:.4f}m | MAE_xy={ov['mae_xy']:.4f}m | "
                f"off={100*ov['offload_rate']:.1f}% | rew={ov['mean_reward']:.4f}",
                flush=True,
            )
    print(f"[save] Report JSON -> {report_path}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-root", default="data")
    ap.add_argument("--action-labels-dir", default="results/rl_clean")
    ap.add_argument("--backbone-ckpt", default="models/stnet_backbone.pt")
    ap.add_argument("--idsia-test", default="data/idsia_mocap/160x96StrangersTestset.pickle")
    ap.add_argument("--out-model", default="models/STnet.pt")
    ap.add_argument("--out-dir", default="results/final_stnet_clean")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--lam", type=float, default=0.10)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--freeze-backbone", action="store_true", help="Freeze backbone weights & BN stats; train vis_proj + policy_head only")
    args = ap.parse_args()
    _train_step5(args)


if __name__ == "__main__":
    main()
