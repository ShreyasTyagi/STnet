#!/usr/bin/env python3
"""Train & INT8-QAT fine-tune a GAP8-compatible IDSIA Baseline model with decoupled pinhole y."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import pickle
import random
from typing import Any, Sequence

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from offload.geometry import enhance_grayscale, wrap_angle_rad
from offload.models.dory_export import evaluate_dory_hex_dataset, export_gap8_dory_160x32
from offload.models.stnet_backbone import (
    BACKBONE_CONFIGS,
    HEAD_MODES,
    STnetBackbone,
    calibrate_act_alphas,
    decode_pose_outputs,
    export_backbone_checkpoint,
    forward_int8_sim,
    generate_gap8_postprocess_header,
    load_backbone_weights,
    preprocess_frame_for_gap8,
)


@dataclass
class ClipData:
    """Chronologically ordered clip images and metric 4D targets [x, y, z, phi]."""

    name: str
    images: np.ndarray  # (N, H, W) uint8
    targets: np.ndarray  # (N, 4) float32: [x, y, z, phi]
    seqs: np.ndarray  # (N,) int64
    scores: np.ndarray  # (N,) float32


def _normalize_paths(paths: str | Path | Sequence[str | Path]) -> list[Path]:
    if isinstance(paths, (str, Path)):
        return [Path(paths)]
    return [Path(p) for p in paths]


def _discover_unified_csvs(paths: list[Path]) -> list[Path]:
    session_csvs: dict[Path, Path] = {}
    for root in paths:
        if root.is_file():
            session_csvs[root.parent] = root
            continue
        if not root.exists():
            continue
        for fname in ("unified_crop_160x96.csv", "unified_full_160x160.csv"):
            direct = root / fname
            if direct.exists():
                session_csvs[root] = direct
            for cand in sorted(root.glob(f"**/{fname}")):
                # Prefer unified_full_160x160.csv over crop when both exist in the same clip dir.
                if cand.parent not in session_csvs or fname == "unified_full_160x160.csv":
                    session_csvs[cand.parent] = cand
    return [session_csvs[k] for k in sorted(session_csvs)]


def _filter_spatial_jumps(
    seqs: np.ndarray,
    xy: np.ndarray,
    max_jump_m: float,
) -> np.ndarray:
    """Reject isolated glitches and >max_jump_m single-step jumps on consecutive seqs."""
    n = len(seqs)
    keep = np.ones(n, dtype=bool)
    if n <= 1 or max_jump_m <= 0.0:
        return keep

    # Handle an outlier on frame 0 if frames 1 and 2 form a consistent track.
    if n >= 3 and (seqs[1] - seqs[0]) <= 3 and (seqs[2] - seqs[1]) <= 3:
        d01 = float(np.hypot(xy[1, 0] - xy[0, 0], xy[1, 1] - xy[0, 1]))
        d12 = float(np.hypot(xy[2, 0] - xy[1, 0], xy[2, 1] - xy[1, 1]))
        if d01 > max_jump_m and d12 <= max_jump_m:
            keep[0] = False

    prev_idx = 0 if keep[0] else 1
    for i in range(prev_idx + 1, n):
        d_seq = int(seqs[i] - seqs[prev_idx])
        if 1 <= d_seq <= 3:
            dist = float(np.hypot(xy[i, 0] - xy[prev_idx, 0], xy[i, 1] - xy[prev_idx, 1]))
            if dist > max_jump_m:
                keep[i] = False
                continue
        prev_idx = i
    return keep


def load_distillation_sessions(
    paths: str | Path | Sequence[str | Path],
    target_h: int = 96,
    target_w: int = 160,
    min_score: float = 0.25,
    max_jump_m: float = 0.35,
    use_kf_labels: bool = False,
    enhance_mode: str = "none",
    fx: float = 91.67,
) -> list[ClipData]:
    """Load high-confidence, jump-filtered server pseudo-labels from unified_*.csv sessions."""
    del fx
    csv_paths = _discover_unified_csvs(_normalize_paths(paths))
    clips: list[ClipData] = []
    p95_values: list[float] = []

    use_enhance = bool(enhance_mode) and enhance_mode.lower().strip() not in ("none", "raw", "nanocockpit")

    for ucsv in csv_paths:
        sdir = ucsv.parent
        df = pd.read_csv(ucsv)
        if df.empty:
            continue

        file_map: dict[int, str] = {}
        fcsv = sdir / "frames.csv"
        if fcsv.exists():
            fdf = pd.read_csv(fcsv)
            if "seq" in fdf.columns and "frame_file" in fdf.columns:
                file_map = {int(r["seq"]): str(r["frame_file"]) for _, r in fdf.iterrows()}

        x_col = "srv_kf_x" if use_kf_labels and "srv_kf_x" in df.columns else "srv_x"
        y_col = "srv_kf_y" if use_kf_labels and "srv_kf_y" in df.columns else "srv_y"
        phi_col = "srv_kf_phi" if use_kf_labels and "srv_kf_phi" in df.columns else "srv_phi"

        candidates: list[tuple[int, float, float, float, float, float]] = []
        for _, row in df.iterrows():
            if int(row.get("srv_detected", 0)) != 1:
                continue
            sc = float(row.get("score", 0.0))
            if not math.isfinite(sc) or sc < min_score:
                continue
            sx = float(row.get(x_col, float("nan")))
            sy = float(row.get(y_col, float("nan")))
            if not (math.isfinite(sx) and math.isfinite(sy)):
                continue
            if not (0.25 <= sx <= 4.5 and abs(sy) <= 3.0 and abs(-sy / sx) <= 1.25):
                continue

            sz_raw = row.get("srv_z", 0.0)
            sz = float(sz_raw) if pd.notna(sz_raw) and math.isfinite(float(sz_raw)) else 0.0
            sphi_raw = row.get(phi_col, 0.0)
            sphi = wrap_angle_rad(float(sphi_raw)) if pd.notna(sphi_raw) and math.isfinite(float(sphi_raw)) else 0.0
            seq = int(row["seq"])
            candidates.append((seq, sx, sy, sz, sphi, sc))

        if not candidates:
            continue

        candidates.sort(key=lambda r: r[0])
        seqs_arr = np.asarray([c[0] for c in candidates], dtype=np.int64)
        xy_arr = np.asarray([[c[1], c[2]] for c in candidates], dtype=np.float32)
        keep_mask = _filter_spatial_jumps(seqs_arr, xy_arr, max_jump_m=max_jump_m)

        imgs: list[np.ndarray] = []
        tgts: list[list[float]] = []
        kept_seqs: list[int] = []
        kept_scores: list[float] = []

        for idx, ok in enumerate(keep_mask):
            if not ok:
                continue
            seq, sx, sy, sz, sphi, sc = candidates[idx]
            rel = file_map.get(seq, f"frames_raw/{seq:05d}.png")
            im = cv2.imread(str(sdir / rel), cv2.IMREAD_GRAYSCALE)
            if im is None:
                continue
            p95_values.append(float(np.percentile(im, 95)))
            if use_enhance:
                im = enhance_grayscale(im, mode=enhance_mode)
            proc = preprocess_frame_for_gap8(im, target_h=target_h, target_w=target_w)
            imgs.append(np.clip(np.rint(proc), 0.0, 255.0).astype(np.uint8))
            tgts.append([sx, sy, sz, sphi])
            kept_seqs.append(seq)
            kept_scores.append(sc)

        if imgs:
            clips.append(
                ClipData(
                    name=sdir.name,
                    images=np.stack(imgs),
                    targets=np.asarray(tgts, dtype=np.float32),
                    seqs=np.asarray(kept_seqs, dtype=np.int64),
                    scores=np.asarray(kept_scores, dtype=np.float32),
                )
            )

    if p95_values:
        med_p95 = float(np.median(p95_values))
        if med_p95 < 40.0:
            print(
                f"[WARN] Loaded frames are very dark (median p95={med_p95:.1f} < 40.0); "
                "this looks like HIMAX_AE=0 data. Re-record with HIMAX_AE=1 for deployment quality."
            )

    return clips


def load_static_gt_sessions(
    paths: str | Path | Sequence[str | Path],
    target_h: int = 96,
    target_w: int = 160,
) -> list[ClipData]:
    """Load Part-A static ground-truth labeled sessions from frames.csv."""
    csvs: list[Path] = []
    for root in _normalize_paths(paths):
        if root.is_file() and root.name == "frames.csv":
            csvs.append(root)
        elif root.exists():
            if (root / "frames.csv").exists():
                csvs.append(root / "frames.csv")
            csvs.extend(sorted(root.glob("**/frames.csv")))

    seen: set[Path] = set()
    clips: list[ClipData] = []
    for csv_path in csvs:
        resolved = csv_path.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        sdir = csv_path.parent
        df = pd.read_csv(csv_path)
        if df.empty or "gt_x" not in df.columns or "gt_y" not in df.columns:
            continue
        if "seq" in df.columns:
            df = df.sort_values("seq")

        imgs: list[np.ndarray] = []
        tgts: list[list[float]] = []
        seqs: list[int] = []
        for row_idx, (_, row) in enumerate(df.iterrows()):
            gx = row.get("gt_x")
            gy = row.get("gt_y")
            if pd.isna(gx) or pd.isna(gy):
                continue
            x, y = float(gx), float(gy)
            if not (math.isfinite(x) and math.isfinite(y) and 0.25 <= x <= 4.5 and abs(y) <= 3.0):
                continue
            gz = float(row["gt_z"]) if "gt_z" in row and pd.notna(row["gt_z"]) else 0.0
            gphi = wrap_angle_rad(float(row["gt_phi"])) if "gt_phi" in row and pd.notna(row["gt_phi"]) else 0.0
            seq = int(row["seq"]) if "seq" in row and pd.notna(row["seq"]) else row_idx
            rel = str(row["frame_file"]) if "frame_file" in row and pd.notna(row["frame_file"]) else f"frames_raw/{seq:05d}.png"
            im = cv2.imread(str(sdir / rel), cv2.IMREAD_GRAYSCALE)
            if im is None:
                continue
            proc = preprocess_frame_for_gap8(im, target_h=target_h, target_w=target_w)
            imgs.append(np.clip(np.rint(proc), 0.0, 255.0).astype(np.uint8))
            tgts.append([x, y, gz, gphi])
            seqs.append(seq)

        if imgs:
            clips.append(
                ClipData(
                    name=f"static:{sdir.name}",
                    images=np.stack(imgs),
                    targets=np.asarray(tgts, dtype=np.float32),
                    seqs=np.asarray(seqs, dtype=np.int64),
                    scores=np.ones(len(imgs), dtype=np.float32),
                )
            )
    return clips


def load_idsia_pickle_clip(
    pickle_path: str | Path,
    target_h: int = 96,
    target_w: int = 160,
    max_samples: int = 0,
    seed: int = 42,
    min_x_m: float = 0.0,
    max_abs_unorm: float = 0.0,
) -> ClipData:
    """Load IDSIA STnet pickle (DataFrame, dict, or tuple) in raw [0, 255] uint8 scale."""
    path = Path(pickle_path)
    try:
        data: Any = pd.read_pickle(path)
    except Exception:
        with path.open("rb") as fh:
            data = pickle.load(fh)

    if isinstance(data, pd.DataFrame):
        h = int(data["h"].values[0])
        w = int(data["w"].values[0])
        c = int(data["c"].values[0])
        imgs = np.vstack(data["x"].values).reshape(-1, h, w, c)
        imgs = imgs[:, :, :, 0]
        ys = np.vstack(data["y"].values).astype(np.float32)
    elif isinstance(data, dict):
        imgs = np.asarray(data.get("x") if "x" in data else data.get("images"))
        ys = np.asarray(data.get("y") if "y" in data else data.get("targets"), dtype=np.float32)
    elif isinstance(data, (tuple, list)) and len(data) >= 2:
        imgs = np.asarray(data[0])
        ys = np.asarray(data[1], dtype=np.float32)
    else:
        raise ValueError(f"Unrecognized IDSIA pickle layout in {path}")

    if imgs.ndim == 4 and imgs.shape[1] == 1:
        imgs = imgs[:, 0]
    elif imgs.ndim == 4 and imgs.shape[-1] == 1:
        imgs = imgs[:, :, :, 0]

    ys = ys[:, :4].astype(np.float32)
    if min_x_m > 0.0 or max_abs_unorm > 0.0:
        x_vals = ys[:, 0]
        y_vals = ys[:, 1]
        keep = np.isfinite(x_vals) & np.isfinite(y_vals)
        if min_x_m > 0.0:
            keep &= x_vals >= float(min_x_m)
        if max_abs_unorm > 0.0:
            safe_x = np.where(np.abs(x_vals) > 1e-4, np.abs(x_vals), 1e-4)
            keep &= (np.abs(y_vals) / safe_x) <= float(max_abs_unorm)
        imgs = imgs[keep]
        ys = ys[keep]

    n = len(imgs)
    if max_samples > 0 and n > max_samples:
        rng = np.random.default_rng(seed)
        sel = np.sort(rng.choice(n, size=max_samples, replace=False))
        imgs = imgs[sel]
        ys = ys[sel]

    if len(imgs) == 0:
        return ClipData(
            name=f"idsia:{path.stem}",
            images=np.zeros((0, target_h, target_w), dtype=np.uint8),
            targets=np.zeros((0, 4), dtype=np.float32),
            seqs=np.zeros(0, dtype=np.int64),
            scores=np.zeros(0, dtype=np.float32),
        )

    proc_imgs = [
        np.clip(np.rint(preprocess_frame_for_gap8(im, target_h=target_h, target_w=target_w)), 0.0, 255.0).astype(
            np.uint8
        )
        for im in imgs
    ]
    n_out = len(proc_imgs)
    return ClipData(
        name=f"idsia:{path.stem}",
        images=np.stack(proc_imgs),
        targets=ys[:, :4].astype(np.float32),
        seqs=np.arange(n_out, dtype=np.int64),
        scores=np.ones(n_out, dtype=np.float32),
    )


def split_clips_chronologically(
    clips: Sequence[ClipData],
    val_frac: float = 0.15,
    guard_frames: int = 15,
) -> tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]:
    """Split each clip chronologically into train / dropped guard gap / validation blocks."""
    tr_imgs: list[np.ndarray] = []
    tr_tgts: list[np.ndarray] = []
    va_imgs: list[np.ndarray] = []
    va_tgts: list[np.ndarray] = []

    for clip in clips:
        n = len(clip.images)
        if n == 0:
            continue
        if n == 1 or val_frac <= 0.0:
            tr_imgs.append(clip.images)
            tr_tgts.append(clip.targets)
            continue

        n_val = max(1, min(n - 1, int(round(n * val_frac))))
        eff_guard = min(int(guard_frames), max(0, (n - n_val - 1) // 2))
        n_train = n - n_val - eff_guard
        tr_imgs.append(clip.images[:n_train])
        tr_tgts.append(clip.targets[:n_train])
        va_imgs.append(clip.images[n - n_val :])
        va_tgts.append(clip.targets[n - n_val :])

    if not tr_imgs:
        raise ValueError("No training frames available after chronological split.")
    if not va_imgs:
        raise ValueError("No validation frames available after chronological split.")

    return (
        (np.concatenate(tr_imgs, axis=0), np.concatenate(tr_tgts, axis=0)),
        (np.concatenate(va_imgs, axis=0), np.concatenate(va_tgts, axis=0)),
    )


def split_clips_train_val_test(
    clips: Sequence[ClipData],
    val_frac: float = 0.10,
    test_frac: float = 0.20,
    n_blocks: int = 5,
    guard_frames: int = 15,
) -> dict[str, Any]:
    """Chronological block split (train / val / test) with temporal guard gaps per clip."""
    if not clips:
        raise ValueError("No clips provided to split_clips_train_val_test")
    train_frac = 1.0 - float(val_frac) - float(test_frac)
    if train_frac <= 0.0 or val_frac < 0.0 or test_frac <= 0.0:
        raise ValueError(f"Invalid fractions: train={train_frac:.3f}, val={val_frac}, test={test_frac}")

    tr_imgs, tr_tgts, tr_cids = [], [], []
    va_imgs, va_tgts, va_cids = [], [], []
    te_imgs, te_tgts, te_cids = [], [], []
    per_clip_counts: dict[str, dict[str, int]] = {}

    for cid, clip in enumerate(clips):
        n = len(clip.images)
        eff_blocks = max(1, min(int(n_blocks), n // 12))
        edges = np.linspace(0, n, eff_blocks + 1, dtype=int)
        c_tr = c_va = c_te = 0

        for b in range(eff_blocks):
            b0, b1 = int(edges[b]), int(edges[b + 1])
            blen = b1 - b0
            eff_guard = min(int(guard_frames), max(0, (blen - 8) // 8))
            g1 = eff_guard if val_frac > 0.0 else 0
            g2 = eff_guard
            g3 = eff_guard if (b + 1 < eff_blocks) else 0
            usable = blen - (g1 + g2 + g3)
            te_len = max(1, min(usable - 2, int(round(blen * test_frac))))
            v_len = max(1, min(usable - te_len - 1, int(round(blen * val_frac)))) if val_frac > 0.0 else 0
            t_len = max(1, usable - v_len - te_len)

            t_start = b0
            t_end = t_start + t_len
            v_start = t_end + g1
            v_end = v_start + v_len
            te_start = v_end + g2
            te_end = te_start + te_len

            if t_end > t_start:
                tr_imgs.append(clip.images[t_start:t_end])
                tr_tgts.append(clip.targets[t_start:t_end])
                tr_cids.append(np.full(t_end - t_start, cid, dtype=np.int64))
                c_tr += t_end - t_start
            if v_len > 0 and v_end > v_start and v_end <= b1:
                va_imgs.append(clip.images[v_start:v_end])
                va_tgts.append(clip.targets[v_start:v_end])
                va_cids.append(np.full(v_end - v_start, cid, dtype=np.int64))
                c_va += v_end - v_start
            if te_end > te_start and te_end <= b1:
                te_imgs.append(clip.images[te_start:te_end])
                te_tgts.append(clip.targets[te_start:te_end])
                te_cids.append(np.full(te_end - te_start, cid, dtype=np.int64))
                c_te += te_end - te_start

        per_clip_counts[clip.name] = {"total": n, "train": c_tr, "val": c_va, "test": c_te}

    def _pack(im_l, tg_l, cid_l, h_fallback=96, w_fallback=160):
        if not im_l:
            return (
                np.zeros((0, h_fallback, w_fallback), dtype=np.uint8),
                np.zeros((0, 4), dtype=np.float32),
                np.zeros(0, dtype=np.int64),
            )
        return np.concatenate(im_l, axis=0), np.concatenate(tg_l, axis=0), np.concatenate(cid_l, axis=0)

    h0, w0 = clips[0].images.shape[1], clips[0].images.shape[2]
    return {
        "train": _pack(tr_imgs, tr_tgts, tr_cids, h0, w0),
        "val": _pack(va_imgs, va_tgts, va_cids, h0, w0),
        "test": _pack(te_imgs, te_tgts, te_cids, h0, w0),
        "clip_names": [c.name for c in clips],
        "per_clip_counts": per_clip_counts,
    }


def apply_horizontal_shift(
    img: np.ndarray,
    x: float,
    y: float,
    phi: float,
    fx_eff: float,
    max_shift_px: int = 28,
    max_abs_unorm: float = 0.85,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, float, float, float]:
    """Shift image horizontally by du px and update (y, u_norm, phi) using exact pinhole geometry."""
    if rng is None:
        rng = np.random.default_rng()

    x_safe = max(float(x), 1e-3)
    u_norm = -float(y) / x_safe
    du_lo = max(-int(max_shift_px), int(math.ceil((-float(max_abs_unorm) - u_norm) * float(fx_eff))))
    du_hi = min(int(max_shift_px), int(math.floor((float(max_abs_unorm) - u_norm) * float(fx_eff))))

    arr = np.asarray(img, dtype=np.float32)
    if du_lo > du_hi:
        return np.clip(arr, 0.0, 255.0), float(y), float(u_norm), float(phi)

    du = int(rng.integers(du_lo, du_hi + 1))
    if du == 0:
        return np.clip(arr, 0.0, 255.0), float(y), float(u_norm), float(phi)

    h, w = arr.shape
    out = arr.copy()
    if du > 0:
        shift = min(du, w - 1)
        out[:, shift:] = arr[:, :-shift]
        edge_col = arr[:, :1]
        noise = rng.normal(0.0, 3.0, size=(h, shift)).astype(np.float32)
        out[:, :shift] = np.clip(edge_col + noise, 0.0, 255.0)
        du = shift
    else:
        shift = min(-du, w - 1)
        out[:, :-shift] = arr[:, shift:]
        edge_col = arr[:, -1:]
        noise = rng.normal(0.0, 3.0, size=(h, shift)).astype(np.float32)
        out[:, -shift:] = np.clip(edge_col + noise, 0.0, 255.0)
        du = -shift

    u_norm_new = u_norm + float(du) / float(fx_eff)
    y_new = -u_norm_new * x_safe
    phi_new = wrap_angle_rad(float(phi) - math.atan(float(du) / float(fx_eff)))
    return np.clip(out, 0.0, 255.0), float(y_new), float(u_norm_new), float(phi_new)


def apply_pinhole_zoom(
    img: np.ndarray,
    x: float,
    y: float,
    fx_eff: float,
    scale_range: tuple[float, float] = (0.85, 1.18),
    max_abs_unorm: float = 0.90,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, float, float]:
    """Scale image around optical center by s to simulate closer/farther depth x/s with constant y."""
    if rng is None:
        rng = np.random.default_rng()
    arr = np.asarray(img, dtype=np.float32)
    h, w = arr.shape
    x_safe = max(float(x), 0.25)
    u_abs = abs(float(y)) / x_safe
    s_lo = max(float(scale_range[0]), x_safe / 4.8)
    s_hi = min(float(scale_range[1]), x_safe / 0.45)
    if u_abs > 1e-4:
        s_hi = min(s_hi, float(max_abs_unorm) / u_abs)
    if s_hi < s_lo - 1e-6:
        return np.clip(arr, 0.0, 255.0), float(x), float(y)

    s = float(s_lo) if abs(s_hi - s_lo) < 1e-5 else float(rng.uniform(s_lo, s_hi))
    if abs(s - 1.0) < 0.01:
        return np.clip(arr, 0.0, 255.0), float(x), float(y)

    cx = 0.5 * float(w - 1)
    cy = 0.5 * float(h - 1)
    mat = np.array([[s, 0.0, (1.0 - s) * cx], [0.0, s, (1.0 - s) * cy]], dtype=np.float32)
    warped = cv2.warpAffine(arr, mat, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    x_new = x_safe / s
    return np.clip(warped, 0.0, 255.0).astype(np.float32), float(x_new), float(y)


def _feathered_ellipse_mask(h: int, w: int, cy: float, cx: float, ry: float, rx: float) -> np.ndarray:
    """Raised-cosine feathered mask in [0, 1] without sharp rectangular edges."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    dist = np.sqrt(((yy - cy) / max(ry, 1.0)) ** 2 + ((xx - cx) / max(rx, 1.0)) ** 2)
    mask = np.zeros_like(dist, dtype=np.float32)
    inner = dist <= 0.65
    trans = (dist > 0.65) & (dist < 1.0)
    mask[inner] = 1.0
    mask[trans] = 0.5 * (1.0 + np.cos(math.pi * (dist[trans] - 0.65) / 0.35))
    return mask


def apply_clothing_invariant_v2(
    img: np.ndarray,
    target_xy: tuple[float, float] | None = None,
    fx_eff: float = 91.67,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Strong raw-[0, 255] clothing albedo/pattern/illumination augmentation without sharp fake edges."""
    if rng is None:
        rng = np.random.default_rng()
    out = np.asarray(img, dtype=np.float32).copy()
    if out.ndim != 2:
        raise ValueError(f"Expected 2D grayscale image, got shape {out.shape}")
    h, w = out.shape

    # Estimate horizontal subject location if (x, y) is available, with jitter
    if target_xy is not None and target_xy[0] > 0.2:
        x_val, y_val = float(target_xy[0]), float(target_xy[1])
        u_px = 0.5 * float(w - 1) + (-y_val / x_val) * float(fx_eff)
        u_px = float(np.clip(u_px, 6.0, w - 7.0))
        torso_rx = float(np.clip(0.28 * float(fx_eff) / max(x_val, 0.5), 10.0, w * 0.28))
    else:
        u_px = float(rng.uniform(0.15 * w, 0.85 * w))
        torso_rx = float(rng.uniform(0.10 * w, 0.26 * w))

    # 1. Feathered torso clothing appearance transform (albedo shift/invert, solid garment, stripes/plaid)
    if rng.random() < 0.85:
        n_regions = 2 if rng.random() < 0.30 else 1
        for r_idx in range(n_regions):
            if r_idx == 0 and rng.random() < 0.70:
                cx = u_px + float(rng.uniform(-0.35 * torso_rx, 0.35 * torso_rx))
                cy = float(rng.uniform(0.42 * h, 0.85 * h))
                rx = float(rng.uniform(0.75 * torso_rx, 1.35 * torso_rx))
                ry = float(rng.uniform(0.22 * h, 0.48 * h))
            else:
                cx = float(rng.uniform(0.08 * w, 0.92 * w))
                cy = float(rng.uniform(0.15 * h, 0.90 * h))
                rx = float(rng.uniform(0.08 * w, 0.28 * w))
                ry = float(rng.uniform(0.14 * h, 0.42 * h))
            mask = _feathered_ellipse_mask(h, w, cy, cx, ry, rx)
            if float(mask.max()) < 0.05:
                continue

            mode = float(rng.random())
            transformed = out.copy()
            if mode < 0.35:
                # Contrast/polarity inversion + albedo shift (black<->white clothing while preserving fold edges)
                alpha = float(rng.uniform(-1.1, -0.45)) if rng.random() < 0.75 else float(rng.uniform(0.45, 1.55))
                piv = float(np.median(out[mask > 0.3]))
                target_mean = float(rng.uniform(25.0, 225.0))
                transformed = np.clip((out - piv) * alpha + target_mean, 0.0, 255.0)
            elif mode < 0.75:
                # Stripes / plaid / checkerboard overlaid smoothly on shaded surface
                yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
                theta = float(rng.uniform(0.0, math.pi))
                freq = float(rng.uniform(0.18, 0.65))
                coord1 = (math.cos(theta) * xx + math.sin(theta) * yy) * freq + float(rng.uniform(0.0, 2.0 * math.pi))
                pat = np.sin(coord1)
                if rng.random() < 0.40:
                    coord2 = (-math.sin(theta) * xx + math.cos(theta) * yy) * freq * float(rng.uniform(0.7, 1.4))
                    pat = 0.5 * (pat + np.sin(coord2))
                amp = float(rng.uniform(22.0, 72.0))
                base_shift = float(rng.uniform(-35.0, 35.0))
                transformed = np.clip(out + base_shift + pat * amp, 0.0, 255.0)
            else:
                # Flat/textured plain garment albedo replacement (blended with local high-pass detail)
                low = cv2.GaussianBlur(out, (9, 9), 2.5)
                detail = out - low
                albedo = float(rng.uniform(20.0, 225.0))
                detail_scale = float(rng.uniform(0.15, 0.85))
                transformed = np.clip(albedo + detail * detail_scale, 0.0, 255.0)

            strength = float(rng.uniform(0.65, 1.0))
            out = out * (1.0 - strength * mask) + transformed * (strength * mask)

    # 2. Multi-patch random erasing / occlusion
    for _ in range(2):
        if rng.random() < 0.30:
            ch = int(rng.integers(max(6, h // 12), max(8, h // 3)))
            cw = int(rng.integers(max(6, w // 12), max(8, w // 4)))
            y0 = int(rng.integers(0, max(1, h - ch + 1)))
            x0 = int(rng.integers(0, max(1, w - cw + 1)))
            fill_val = float(rng.uniform(12.0, 220.0))
            noise_p = rng.normal(0.0, 4.0, size=(ch, cw)).astype(np.float32)
            out[y0 : y0 + ch, x0 : x0 + cw] = np.clip(fill_val + noise_p, 0.0, 255.0)

    # 3. 2D smooth illumination gradient (directional light / shadow ramp)
    if rng.random() < 0.55:
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        yn = (yy / max(h - 1, 1)) - 0.5
        xn = (xx / max(w - 1, 1)) - 0.5
        gx = float(rng.uniform(-0.35, 0.35))
        gy = float(rng.uniform(-0.25, 0.25))
        illum = np.clip(1.0 + gx * xn + gy * yn, 0.60, 1.40)
        out = np.clip(out * illum, 0.0, 255.0)

    # 4. Global exposure, gamma, mild defocus blur, and sensor noise in raw [0, 255]
    gain = float(rng.uniform(0.65, 1.42))
    bias = float(rng.uniform(-22.0, 22.0))
    out = np.clip(out * gain + bias, 0.0, 255.0)

    if rng.random() < 0.55:
        gamma = float(rng.uniform(0.75, 1.35))
        out = 255.0 * np.power(np.clip(out / 255.0, 0.0, 1.0), gamma)

    if rng.random() < 0.20:
        out = cv2.GaussianBlur(out, (3, 3), float(rng.uniform(0.4, 0.9)))

    sigma = float(rng.uniform(0.0, 4.2))
    if sigma > 0.0:
        out = out + rng.normal(0.0, sigma, size=out.shape).astype(np.float32)

    return np.clip(out, 0.0, 255.0).astype(np.float32)


def apply_gap8_photometric_and_clothing_augment(
    img: np.ndarray,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Apply raw-[0, 255] clothing pattern, occlusion, exposure/gamma, and sensor noise augmentations."""
    if rng is None:
        rng = np.random.default_rng()
    out = np.asarray(img, dtype=np.float32).copy()
    if out.ndim != 2:
        raise ValueError(f"Expected 2D grayscale image, got shape {out.shape}")
    h, w = out.shape

    # 1. Synthetic striped / patterned clothing patches
    if rng.random() < 0.55:
        ph = int(rng.integers(max(12, h // 4), max(16, int(0.60 * h))))
        pw = int(rng.integers(max(10, w // 6), max(14, int(0.36 * w))))
        y0 = int(rng.integers(0, max(1, h - ph + 1)))
        x0 = int(rng.integers(0, max(1, w - pw + 1)))
        patch = out[y0 : y0 + ph, x0 : x0 + pw]
        n_stripes = int(rng.integers(2, 7))
        orient = int(rng.integers(0, 3))
        yy, xx = np.mgrid[0:ph, 0:pw]
        if orient == 0:
            coord = yy / max(1.0, float(ph))
        elif orient == 1:
            coord = xx / max(1.0, float(pw))
        else:
            coord = 0.6 * (yy / max(1.0, float(ph))) + 0.4 * (xx / max(1.0, float(pw)))
        bands = (np.floor(coord * n_stripes * 2.0) % 2) * 2.0 - 1.0
        amp = float(rng.uniform(25.0, 75.0))
        patch[:] = np.clip(patch + bands * amp, 0.0, 255.0)

    # 2. Local contrast/polarity patch
    if rng.random() < 0.25:
        ph = int(rng.integers(max(8, h // 5), max(12, int(0.40 * h))))
        pw = int(rng.integers(max(8, w // 6), max(12, int(0.30 * w))))
        y0 = int(rng.integers(0, max(1, h - ph + 1)))
        x0 = int(rng.integers(0, max(1, w - pw + 1)))
        patch = out[y0 : y0 + ph, x0 : x0 + pw]
        patch[:] = np.clip(255.0 - patch, 0.0, 255.0)

    # 3. Random rectangular cutout
    if rng.random() < 0.30:
        ch = int(rng.integers(max(6, h // 10), max(8, h // 3)))
        cw = int(rng.integers(max(6, w // 10), max(8, w // 4)))
        y0 = int(rng.integers(0, max(1, h - ch + 1)))
        x0 = int(rng.integers(0, max(1, w - cw + 1)))
        out[y0 : y0 + ch, x0 : x0 + cw] = float(rng.uniform(10.0, 200.0))

    # 4. Exposure, gamma, and mild Gaussian sensor noise strictly in raw [0, 255] space
    gain = float(rng.uniform(0.65, 1.40))
    bias = float(rng.uniform(-20.0, 20.0))
    out = np.clip(out * gain + bias, 0.0, 255.0)

    if rng.random() < 0.60:
        gamma = float(rng.uniform(0.75, 1.35))
        out = 255.0 * np.power(np.clip(out / 255.0, 0.0, 1.0), gamma)

    sigma = float(rng.uniform(0.0, 4.0))
    if sigma > 0.0:
        out = out + rng.normal(0.0, sigma, size=out.shape).astype(np.float32)

    return np.clip(out, 0.0, 255.0).astype(np.float32)


class BackbonePoseDataset(Dataset):
    """Dataset returning raw-[0, 255] (1, H, W) frames, [x, y, z, phi, u_norm] targets, and sample weights."""

    def __init__(
        self,
        images: np.ndarray,
        targets: np.ndarray,
        fx: float = 91.67,
        augment: bool = False,
        max_shift_px: int = 28,
        max_abs_unorm: float = 0.85,
        edge_weight: float = 1.5,
    ) -> None:
        self.images = np.asarray(images)
        self.targets = np.asarray(targets, dtype=np.float32)
        self.augment = bool(augment)
        self.max_shift_px = int(max_shift_px)
        self.max_abs_unorm = float(max_abs_unorm)
        self.edge_weight = float(edge_weight)
        w = self.images.shape[2]
        self.fx_eff = float(fx) * (float(w) / 160.0)
        self._rng = np.random.default_rng()

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        img = self.images[idx].astype(np.float32)
        x, y, z, phi = [float(v) for v in self.targets[idx]]

        if self.augment:
            if self._rng.random() < 0.5:
                img = np.fliplr(img).copy()
                y = -y
                phi = wrap_angle_rad(-phi)

            if self.max_shift_px > 0 and self._rng.random() < 0.75:
                img, y, _u_new, phi = apply_horizontal_shift(
                    img=img,
                    x=x,
                    y=y,
                    phi=phi,
                    fx_eff=self.fx_eff,
                    max_shift_px=self.max_shift_px,
                    max_abs_unorm=self.max_abs_unorm,
                    rng=self._rng,
                )

            img = apply_gap8_photometric_and_clothing_augment(img, rng=self._rng)

        u_norm = -y / max(x, 1e-3)
        weight = 1.0
        if self.augment and self.edge_weight > 0.0:
            weight = 1.0 + self.edge_weight * min(abs(u_norm), 1.0) + 0.25 * self.edge_weight * max(0.0, x - 1.5)

        tensor = torch.from_numpy(np.ascontiguousarray(img, dtype=np.float32)).unsqueeze(0)
        target_5 = torch.tensor([x, y, z, phi, u_norm], dtype=torch.float32)
        sample_weight = torch.tensor(weight, dtype=torch.float32)
        return tensor, target_5, sample_weight


class PairedClothingDataset(Dataset):
    """Training/eval dataset generating shared-geometry paired clothing views for consistency."""

    def __init__(
        self,
        images: np.ndarray,
        targets: np.ndarray,
        fx: float = 91.67,
        augment: bool = False,
        paired: bool = False,
        max_shift_px: int = 28,
        max_abs_unorm: float = 0.85,
        zoom_range: tuple[float, float] = (0.85, 1.18),
        edge_weight: float = 1.5,
        seed: int = 42,
    ) -> None:
        self.images = np.asarray(images)
        self.targets = np.asarray(targets, dtype=np.float32)
        self.augment = bool(augment)
        self.paired = bool(paired)
        self.max_shift_px = int(max_shift_px)
        self.max_abs_unorm = float(max_abs_unorm)
        self.zoom_range = zoom_range
        self.edge_weight = float(edge_weight)
        w = self.images.shape[2]
        self.fx_eff = float(fx) * (float(w) / 160.0)
        self._rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, ...]:
        img = self.images[idx].astype(np.float32)
        x, y, z, phi = [float(v) for v in self.targets[idx]]

        if self.augment:
            if self._rng.random() < 0.5:
                img = np.fliplr(img).copy()
                y = -y
                phi = wrap_angle_rad(-phi)

            if self.max_shift_px > 0 and self._rng.random() < 0.75:
                img, y, _u_new, phi = apply_horizontal_shift(
                    img=img,
                    x=x,
                    y=y,
                    phi=phi,
                    fx_eff=self.fx_eff,
                    max_shift_px=self.max_shift_px,
                    max_abs_unorm=self.max_abs_unorm,
                    rng=self._rng,
                )

            if self._rng.random() < 0.55:
                img, x, y = apply_pinhole_zoom(
                    img=img,
                    x=x,
                    y=y,
                    fx_eff=self.fx_eff,
                    scale_range=self.zoom_range,
                    max_abs_unorm=0.90,
                    rng=self._rng,
                )

            img1 = apply_clothing_invariant_v2(img, target_xy=(x, y), fx_eff=self.fx_eff, rng=self._rng)
            if self.paired:
                img2 = apply_clothing_invariant_v2(img, target_xy=(x, y), fx_eff=self.fx_eff, rng=self._rng)
            else:
                img2 = None
        else:
            img1 = img
            img2 = None

        u_norm = -y / max(x, 1e-3)
        weight = 1.0
        if self.augment and self.edge_weight > 0.0:
            weight = 1.0 + self.edge_weight * min(abs(u_norm), 1.0) + 0.30 * self.edge_weight * max(0.0, x - 1.5)

        t1 = torch.from_numpy(np.ascontiguousarray(img1, dtype=np.float32)).unsqueeze(0)
        target_5 = torch.tensor([x, y, z, phi, u_norm], dtype=torch.float32)
        sample_weight = torch.tensor(weight, dtype=torch.float32)
        if self.paired:
            assert img2 is not None
            t2 = torch.from_numpy(np.ascontiguousarray(img2, dtype=np.float32)).unsqueeze(0)
            return t1, t2, target_5, sample_weight
        return t1, target_5, sample_weight


def compute_pose_loss(
    raw_pred: torch.Tensor,
    target_5: torch.Tensor,
    head_mode: str = "unorm",
    sample_weights: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute pinhole-coupled pose loss with circular-safe orientation loss."""
    x_gt, y_gt, z_gt, phi_gt, u_gt = target_5.unbind(dim=-1)
    x_pred = raw_pred[:, 0]
    loss_x = F.smooth_l1_loss(x_pred, x_gt, beta=0.15, reduction="none")

    if head_mode in ("unorm", "unorm_sincos"):
        u_pred = raw_pred[:, 1]
        loss_u = F.smooth_l1_loss(u_pred, u_gt, beta=0.10, reduction="none")
        y_pred = -u_pred * x_pred
        loss_y = F.smooth_l1_loss(y_pred, y_gt, beta=0.15, reduction="none")
    elif head_mode == "direct":
        loss_u = torch.zeros_like(loss_x)
        loss_y = F.smooth_l1_loss(raw_pred[:, 1], y_gt, beta=0.15, reduction="none")
    else:
        raise ValueError(f"Unsupported head_mode '{head_mode}', expected one of {HEAD_MODES}")

    loss_z = F.smooth_l1_loss(raw_pred[:, 2], z_gt, beta=0.10, reduction="none")

    if head_mode == "unorm_sincos":
        loss_phi = F.smooth_l1_loss(raw_pred[:, 3], torch.sin(phi_gt), beta=0.10, reduction="none") + F.smooth_l1_loss(
            raw_pred[:, 4], torch.cos(phi_gt), beta=0.10, reduction="none"
        )
    else:
        ang_err = 2.0 * torch.abs(torch.sin(0.5 * (raw_pred[:, 3] - phi_gt)))
        loss_phi = F.smooth_l1_loss(ang_err, torch.zeros_like(ang_err), beta=0.15, reduction="none") + 0.05 * F.relu(
            torch.abs(raw_pred[:, 3]) - math.pi
        )

    if head_mode == "direct":
        per_sample = 1.0 * loss_x + 2.0 * loss_y + 0.5 * loss_z + 0.5 * loss_phi
    else:
        per_sample = 1.0 * loss_x + 1.5 * loss_u + 1.5 * loss_y + 0.5 * loss_z + 0.5 * loss_phi

    if sample_weights is not None:
        w = sample_weights.to(device=per_sample.device, dtype=per_sample.dtype)
        w = w / torch.clamp(w.mean(), min=1e-6)
        total = (per_sample * w).mean()
    else:
        total = per_sample.mean()

    stats = {
        "loss": float(total.detach().item()),
        "loss_x": float(loss_x.detach().mean().item()),
        "loss_u": float(loss_u.detach().mean().item()),
        "loss_y": float(loss_y.detach().mean().item()),
        "loss_z": float(loss_z.detach().mean().item()),
        "loss_phi": float(loss_phi.detach().mean().item()),
    }
    return total, stats


def compute_xy_only_loss(
    raw_pred: torch.Tensor,
    target_5: torch.Tensor,
    head_mode: str = "unorm",
    sample_weights: torch.Tensor | None = None,
    pred_paired: torch.Tensor | None = None,
    consistency_weight: float = 0.30,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Log-depth + metric x/u_norm/y Smooth-L1 loss with paired clothing consistency (zero loss on z/phi)."""
    x_gt, y_gt, _z_gt, _phi_gt, u_gt = target_5.unbind(dim=-1)
    x_pred = raw_pred[:, 0]
    loss_x = F.smooth_l1_loss(x_pred, x_gt, beta=0.12, reduction="none")
    loss_logx = F.smooth_l1_loss(
        torch.log(torch.clamp(x_pred, min=0.15)),
        torch.log(torch.clamp(x_gt, min=0.15)),
        beta=0.06,
        reduction="none",
    )

    if head_mode in ("unorm", "unorm_sincos"):
        u_pred = raw_pred[:, 1]
        loss_u = F.smooth_l1_loss(u_pred, u_gt, beta=0.08, reduction="none")
        y_pred = -u_pred * x_pred
        loss_y = F.smooth_l1_loss(y_pred, y_gt, beta=0.12, reduction="none")
    elif head_mode == "direct":
        u_pred = torch.zeros_like(x_pred)
        loss_u = torch.zeros_like(x_pred)
        y_pred = raw_pred[:, 1]
        loss_y = F.smooth_l1_loss(y_pred, y_gt, beta=0.12, reduction="none")
    else:
        raise ValueError(f"Unsupported head_mode '{head_mode}', expected one of {HEAD_MODES}")

    per_sample = 1.0 * loss_x + 0.8 * loss_logx + 1.5 * loss_u + 1.5 * loss_y
    if sample_weights is not None:
        w = sample_weights.to(device=per_sample.device, dtype=per_sample.dtype)
        w = w / torch.clamp(w.mean(), min=1e-6)
        sup_loss = (per_sample * w).mean()
    else:
        sup_loss = per_sample.mean()

    cons_loss = torch.zeros((), device=raw_pred.device, dtype=raw_pred.dtype)
    if pred_paired is not None and len(pred_paired) > 0 and consistency_weight > 0.0:
        k = len(pred_paired)
        cx = F.smooth_l1_loss(pred_paired[:, 0], raw_pred[:k, 0], beta=0.08)
        if head_mode in ("unorm", "unorm_sincos"):
            cu = F.smooth_l1_loss(pred_paired[:, 1], raw_pred[:k, 1], beta=0.06)
            yp2 = -pred_paired[:, 1] * pred_paired[:, 0]
            cy = F.smooth_l1_loss(yp2, y_pred[:k], beta=0.08)
        else:
            cu = torch.zeros_like(cx)
            cy = F.smooth_l1_loss(pred_paired[:, 1], y_pred[:k], beta=0.08)
        cons_loss = float(consistency_weight) * (cx + cu + cy)

    total = sup_loss + cons_loss
    stats = {
        "loss": float(total.detach().item()),
        "loss_sup": float(sup_loss.detach().item()),
        "loss_cons": float(cons_loss.detach().item()),
        "loss_x": float(loss_x.detach().mean().item()),
        "loss_logx": float(loss_logx.detach().mean().item()),
        "loss_u": float(loss_u.detach().mean().item()),
        "loss_y": float(loss_y.detach().mean().item()),
    }
    return total, stats


def _safe_corr(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 2 or float(np.std(a)) < 1e-9 or float(np.std(b)) < 1e-9:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def evaluate_model(
    model: STnetBackbone,
    loader: DataLoader,
    head_mode: str,
    device: torch.device | str,
    int8_sim: bool = False,
    act_alphas: dict[str, float] | None = None,
    w_bits: int = 8,
    a_bits: int = 8,
) -> dict[str, float]:
    """Evaluate decoded metric accuracy, edge-y MAE, far-x MAE, and correlations."""
    dev = torch.device(device)
    was_training = model.training
    model.eval()

    pred_x_list: list[np.ndarray] = []
    pred_y_list: list[np.ndarray] = []
    pred_z_list: list[np.ndarray] = []
    pred_phi_list: list[np.ndarray] = []
    pred_u_list: list[np.ndarray] = []
    tgt_list: list[np.ndarray] = []
    loss_sum = 0.0
    total_n = 0

    try:
        with torch.inference_mode():
            for bx, by_5, bw in loader:
                bx = bx.to(dev)
                by_5 = by_5.to(dev)
                bw = bw.to(dev)
                if int8_sim:
                    if act_alphas is None:
                        raise ValueError("act_alphas must be provided when int8_sim=True")
                    raw = forward_int8_sim(model, bx, act_alphas, w_bits=w_bits, a_bits=a_bits)
                else:
                    raw = model(bx)

                loss, _ = compute_pose_loss(raw, by_5, head_mode=head_mode, sample_weights=bw)
                bs = int(bx.shape[0])
                loss_sum += float(loss.item()) * bs
                total_n += bs

                px, py, pz, pphi = decode_pose_outputs(raw, head_mode=head_mode)
                if head_mode == "direct":
                    pu = -py / torch.clamp(px, min=0.1)
                else:
                    pu = raw[:, 1]

                pred_x_list.append(px.cpu().numpy())
                pred_y_list.append(py.cpu().numpy())
                pred_z_list.append(pz.cpu().numpy())
                pred_phi_list.append(pphi.cpu().numpy())
                pred_u_list.append(pu.cpu().numpy())
                tgt_list.append(by_5.cpu().numpy())
    finally:
        model.train(was_training)

    if total_n == 0:
        return {k: float("nan") for k in ("loss", "mae_x", "mae_y", "mae_xy", "mae_z", "mae_phi_deg", "mae_unorm", "edge_mae_y", "far_mae_x", "corr_x", "corr_y", "n")}

    px_all = np.concatenate(pred_x_list)
    py_all = np.concatenate(pred_y_list)
    pz_all = np.concatenate(pred_z_list)
    pphi_all = np.concatenate(pred_phi_list)
    pu_all = np.concatenate(pred_u_list)
    tgts = np.concatenate(tgt_list, axis=0)
    gx, gy, gz, gphi, gu = tgts[:, 0], tgts[:, 1], tgts[:, 2], tgts[:, 3], tgts[:, 4]

    err_x = np.abs(px_all - gx)
    err_y = np.abs(py_all - gy)
    err_xy = np.hypot(px_all - gx, py_all - gy)
    err_phi = np.abs(np.arctan2(np.sin(pphi_all - gphi), np.cos(pphi_all - gphi))) * (180.0 / math.pi)

    edge_mask = np.abs(gy) >= 0.4
    far_mask = gx >= 1.8

    return {
        "n": float(total_n),
        "loss": float(loss_sum / total_n),
        "mae_x": float(np.mean(err_x)),
        "mae_y": float(np.mean(err_y)),
        "mae_xy": float(np.mean(err_xy)),
        "mae_z": float(np.mean(np.abs(pz_all - gz))),
        "mae_phi_deg": float(np.mean(err_phi)),
        "mae_unorm": float(np.mean(np.abs(pu_all - gu))),
        "edge_mae_y": float(np.mean(err_y[edge_mask])) if np.any(edge_mask) else float("nan"),
        "far_mae_x": float(np.mean(err_x[far_mask])) if np.any(far_mask) else float("nan"),
        "corr_x": _safe_corr(px_all, gx),
        "corr_y": _safe_corr(py_all, gy),
    }


def _fmt(v: float, spec: str = ".3f") -> str:
    return "nan" if (v is None or not math.isfinite(v)) else format(v, spec)


def _sanitize_json(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    return obj


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _worker_init_fn(_worker_id: int) -> None:
    info = torch.utils.data.get_worker_info()
    if info is not None and hasattr(info.dataset, "_rng"):
        info.dataset._rng = np.random.default_rng(int(info.seed) % (2**32))


def _compute_official_unorm_l1_loss(
    raw1: torch.Tensor,
    target_5: torch.Tensor,
    raw2: torch.Tensor | None = None,
    consistency_weight: float = 0.30,
    head_mode: str = "unorm",
) -> tuple[torch.Tensor, dict[str, float]]:
    """Official L1 loss on all 4 (x, y, z, phi) (+ u_norm when head_mode=='unorm') with optional clothing consistency."""
    x_gt, y_gt, z_gt, phi_gt, u_gt = target_5.unbind(dim=-1)
    if head_mode == "unorm":
        x1 = raw1[:, 0]
        u1 = raw1[:, 1]
        y1 = -u1 * x1
        z1 = raw1[:, 2]
        phi1 = raw1[:, 3]

        loss_x = F.l1_loss(x1, x_gt)
        loss_u = F.l1_loss(u1, u_gt)
        loss_y = F.l1_loss(y1, y_gt)
        loss_z = F.l1_loss(z1, z_gt)
        loss_phi = F.l1_loss(phi1, phi_gt)
        loss_sup = loss_x + loss_u + loss_y + loss_z + loss_phi

        loss_cons = torch.zeros((), device=raw1.device, dtype=raw1.dtype)
        if raw2 is not None and consistency_weight > 0.0:
            x2 = raw2[:, 0]
            u2 = raw2[:, 1]
            y2 = -u2 * x2
            z2 = raw2[:, 2]
            phi2 = raw2[:, 3]
            loss_cons = float(consistency_weight) * (
                F.l1_loss(x2, x1)
                + F.l1_loss(u2, u1)
                + F.l1_loss(y2, y1)
                + F.l1_loss(z2, z1)
                + F.l1_loss(phi2, phi1)
            )
    elif head_mode == "direct":
        x1 = raw1[:, 0]
        y1 = raw1[:, 1]
        z1 = raw1[:, 2]
        phi1 = raw1[:, 3]

        loss_sup = F.l1_loss(x1, x_gt) + F.l1_loss(y1, y_gt) + F.l1_loss(z1, z_gt) + F.l1_loss(phi1, phi_gt)

        loss_cons = torch.zeros((), device=raw1.device, dtype=raw1.dtype)
        if raw2 is not None and consistency_weight > 0.0:
            x2 = raw2[:, 0]
            y2 = raw2[:, 1]
            z2 = raw2[:, 2]
            phi2 = raw2[:, 3]
            loss_cons = float(consistency_weight) * (
                F.l1_loss(x2, x1)
                + F.l1_loss(y2, y1)
                + F.l1_loss(z2, z1)
                + F.l1_loss(phi2, phi1)
            )
    else:
        raise ValueError(f"Unsupported head_mode for fresh-official: {head_mode}")

    total = loss_sup + loss_cons
    return total, {
        "loss": float(total.detach().item()),
        "loss_sup": float(loss_sup.detach().item()),
        "loss_cons": float(loss_cons.detach().item()),
    }


def _evaluate_fresh_official(
    model: STnetBackbone,
    loader: DataLoader,
    device: torch.device,
    head_mode: str = "unorm",
) -> dict[str, float]:
    """Evaluate FP32 STnetBackbone returning RMSE, MAE, and Pearson correlations."""
    was_training = model.training
    model.eval()
    px_l, py_l, pz_l, pphi_l, tgt_l = [], [], [], [], []
    loss_sum = 0.0
    total_n = 0
    try:
        with torch.inference_mode():
            for batch in loader:
                bx, by_5 = batch[0], batch[1]
                bx = bx.to(device, memory_format=torch.channels_last)
                by_5 = by_5.to(device)
                raw = model(bx)
                loss, _ = _compute_official_unorm_l1_loss(
                    raw, by_5, raw2=None, consistency_weight=0.0, head_mode=head_mode
                )
                bs = int(bx.shape[0])
                loss_sum += float(loss.item()) * bs
                total_n += bs
                px, py, pz, pphi = decode_pose_outputs(raw, head_mode=head_mode)
                px_l.append(px.cpu().numpy())
                py_l.append(py.cpu().numpy())
                pz_l.append(pz.cpu().numpy())
                pphi_l.append(pphi.cpu().numpy())
                tgt_l.append(by_5.cpu().numpy())
    finally:
        model.train(was_training)

    px_all = np.concatenate(px_l)
    py_all = np.concatenate(py_l)
    pz_all = np.concatenate(pz_l)
    pphi_all = np.concatenate(pphi_l)
    tgts = np.concatenate(tgt_l, axis=0)
    gx, gy, gz, gphi = tgts[:, 0], tgts[:, 1], tgts[:, 2], tgts[:, 3]
    dx = px_all - gx
    dy = py_all - gy
    err_xy = np.hypot(dx, dy)
    err_phi = np.abs(np.arctan2(np.sin(pphi_all - gphi), np.cos(pphi_all - gphi))) * (180.0 / math.pi)
    return {
        "n": int(total_n),
        "loss": float(loss_sum / max(1, total_n)),
        "rmse_x": float(np.sqrt(np.mean(dx ** 2))),
        "rmse_y": float(np.sqrt(np.mean(dy ** 2))),
        "rmse_xy": float(np.sqrt(np.mean(err_xy ** 2))),
        "mae_x": float(np.mean(np.abs(dx))),
        "mae_y": float(np.mean(np.abs(dy))),
        "mae_xy": float(np.mean(err_xy)),
        "mae_z": float(np.mean(np.abs(pz_all - gz))),
        "mae_phi_deg": float(np.mean(err_phi)),
        "corr_x": _safe_corr(px_all, gx),
        "corr_y": _safe_corr(py_all, gy),
    }


def _run_fresh_official(args: argparse.Namespace) -> None:
    """Step 2: Train fresh random-init 160x32 STnetBackbone on official MoCap GT with clothing invariance."""
    if not args.idsia_pickle:
        raise SystemExit("--fresh-official requires --idsia-pickle")
    head_mode = str(args.head_mode)
    if head_mode not in ("unorm", "direct"):
        raise ValueError(f"Unsupported head_mode for fresh-official: {head_mode}")
    _set_seed(args.seed)
    torch.set_num_threads(int(args.threads))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    id_clip = load_idsia_pickle_clip(
        args.idsia_pickle,
        target_h=96,
        target_w=160,
        max_samples=args.idsia_max_samples,
        seed=args.seed,
        min_x_m=float(args.min_x_m),
        max_abs_unorm=0.0,
    )
    if not (np.isfinite(id_clip.targets).all() and (id_clip.targets[:, 0] >= float(args.min_x_m)).all()):
        raise RuntimeError("Loaded IDSIA targets failed finiteness or min_x_m verification")

    n = len(id_clip.images)
    n_val = int(float(n) * 0.2)
    rng_split = np.random.default_rng(1749)
    perm = rng_split.permutation(n)
    ix_val, ix_tr = perm[:n_val], perm[n_val:]
    tr_imgs, tr_tgts = id_clip.images[ix_tr], id_clip.targets[ix_tr]
    va_imgs, va_tgts = id_clip.images[ix_val], id_clip.targets[ix_val]
    print(
        f"[fresh-official] Loaded {n} rows (min_x_m={args.min_x_m}) -> "
        f"train={len(tr_imgs)}, val={len(va_imgs)} (80/20 random split, seed=1749)",
        flush=True,
    )

    train_ds = PairedClothingDataset(
        tr_imgs,
        tr_tgts,
        fx=float(args.fx),
        augment=True,
        paired=True,
        max_shift_px=int(args.max_shift_px),
        max_abs_unorm=float(args.max_abs_unorm),
        zoom_range=(0.85, 1.18),
        edge_weight=0.0,
        seed=int(args.seed),
    )
    val_ds = PairedClothingDataset(va_imgs, va_tgts, fx=float(args.fx), augment=False, paired=False)
    train_loader = DataLoader(
        train_ds,
        batch_size=int(args.batch_size),
        shuffle=True,
        num_workers=int(args.num_workers),
        worker_init_fn=_worker_init_fn,
    )
    val_loader = DataLoader(val_ds, batch_size=int(args.batch_size), shuffle=False, num_workers=0)

    strangers_loader: DataLoader | None = None
    if args.idsia_test:
        st_clip = load_idsia_pickle_clip(
            args.idsia_test, target_h=96, target_w=160, min_x_m=0.0, max_abs_unorm=0.0
        )
        st_ds = PairedClothingDataset(st_clip.images, st_clip.targets, fx=float(args.fx), augment=False, paired=False)
        strangers_loader = DataLoader(st_ds, batch_size=int(args.batch_size), shuffle=False, num_workers=0)
        print(f"[fresh-official] Held-out Strangers test: {len(st_clip.images)} rows", flush=True)

    model = STnetBackbone.from_config("160x32", head_mode=head_mode, dropout=float(args.dropout)).to(
        device, memory_format=torch.channels_last
    )
    opt = torch.optim.Adam(model.parameters(), lr=float(args.lr))

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    best_val_mae_xy = float("inf")
    best_epoch = 0
    best_val_metrics: dict[str, float] = {}
    best_state: dict[str, torch.Tensor] | None = None
    no_improve = 0
    history: list[dict[str, Any]] = []
    patience = int(args.patience)

    import time as _time

    for epoch in range(1, int(args.epochs) + 1):
        t0 = _time.perf_counter()
        model.train()
        tr_loss_sum = 0.0
        tr_sup_sum = 0.0
        tr_cons_sum = 0.0
        n_seen = 0
        for t1, t2, by_5, _ in train_loader:
            bs = int(t1.shape[0])
            bx = torch.cat([t1, t2], dim=0).to(device, memory_format=torch.channels_last)
            by_5 = by_5.to(device)
            opt.zero_grad()
            raw_both = model(bx)
            raw1, raw2 = raw_both[:bs], raw_both[bs:]
            loss, stats = _compute_official_unorm_l1_loss(
                raw1, by_5, raw2=raw2, consistency_weight=float(args.consistency_weight), head_mode=head_mode
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            opt.step()
            tr_loss_sum += stats["loss"] * bs
            tr_sup_sum += stats["loss_sup"] * bs
            tr_cons_sum += stats["loss_cons"] * bs
            n_seen += bs

        val_m = _evaluate_fresh_official(model, val_loader, device, head_mode=head_mode)
        dt_s = _time.perf_counter() - t0
        rec = {
            "epoch": epoch,
            "train_loss": tr_loss_sum / max(1, n_seen),
            "train_sup": tr_sup_sum / max(1, n_seen),
            "train_cons": tr_cons_sum / max(1, n_seen),
            "val": val_m,
            "elapsed_s": dt_s,
        }
        history.append(rec)
        print(
            f"[ep {epoch:03d}/{int(args.epochs):03d}] ({dt_s:5.1f}s) "
            f"tr={rec['train_loss']:.4f} (sup={rec['train_sup']:.4f}, cons={rec['train_cons']:.4f}) | "
            f"val MAE_xy={val_m['mae_xy']:.4f}m RMSE_xy={val_m['rmse_xy']:.4f}m "
            f"(x={val_m['mae_x']:.4f}, y={val_m['mae_y']:.4f}, z={val_m['mae_z']:.4f}, "
            f"phi={val_m['mae_phi_deg']:.2f}deg, rx={val_m['corr_x']:+.3f}, ry={val_m['corr_y']:+.3f})",
            flush=True,
        )

        if math.isfinite(val_m["mae_xy"]) and val_m["mae_xy"] < best_val_mae_xy:
            best_val_mae_xy = val_m["mae_xy"]
            best_epoch = epoch
            best_val_metrics = val_m
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
            tmp_pt = out_path.with_suffix(".pt.tmp")
            torch.save(
                {
                    "model_state_dict": best_state,
                    "config_name": "160x32",
                    "head_mode": head_mode,
                    "best_epoch": best_epoch,
                    "val_metrics": _sanitize_json(best_val_metrics),
                },
                tmp_pt,
            )
            os.replace(tmp_pt, out_path)
        else:
            no_improve += 1
            if patience > 0 and no_improve >= patience:
                print(f"[early-stop] No val MAE_xy improvement for {patience} epochs (best ep={best_epoch}).", flush=True)
                break

    assert best_state is not None
    model.load_state_dict(best_state)
    final_val = _evaluate_fresh_official(model, val_loader, device, head_mode=head_mode)
    strangers_m = (
        _evaluate_fresh_official(model, strangers_loader, device, head_mode=head_mode)
        if strangers_loader is not None
        else None
    )

    payload = {
        "model_state_dict": best_state,
        "config_name": "160x32",
        "head_mode": head_mode,
        "best_epoch": int(best_epoch),
        "val_metrics": _sanitize_json(final_val),
        "strangers_metrics": _sanitize_json(strangers_m) if strangers_m is not None else None,
    }
    tmp_pt = out_path.with_suffix(".pt.tmp")
    torch.save(payload, tmp_pt)
    os.replace(tmp_pt, out_path)

    metrics_path = out_path.with_name(f"{out_path.stem}_metrics.json")
    metrics_payload = {
        "args": _sanitize_json(vars(args)),
        "n_total_after_filter": int(n),
        "n_train": int(len(tr_imgs)),
        "n_val": int(len(va_imgs)),
        "best_epoch": int(best_epoch),
        "epochs_run": int(len(history)),
        "val_metrics": _sanitize_json(final_val),
        "strangers_metrics": _sanitize_json(strangers_m) if strangers_m is not None else None,
        "history": _sanitize_json(history),
    }
    metrics_path.write_text(json.dumps(metrics_payload, indent=2) + "\n", encoding="utf-8")

    print("\n=== Step 2 Fresh Official Base Network Summary (FP32) ===", flush=True)
    print(f"Best epoch: {best_epoch}/{len(history)} -> {out_path}", flush=True)
    print(
        f"Val (20%):      N={final_val['n']} MAE_xy={final_val['mae_xy']:.4f}m RMSE_xy={final_val['rmse_xy']:.4f}m "
        f"(RMSE_x={final_val['rmse_x']:.4f}, RMSE_y={final_val['rmse_y']:.4f}, "
        f"MAE_x={final_val['mae_x']:.4f}, MAE_y={final_val['mae_y']:.4f}, "
        f"MAE_z={final_val['mae_z']:.4f}, MAE_phi={final_val['mae_phi_deg']:.2f}deg, "
        f"corr_x={final_val['corr_x']:+.3f}, corr_y={final_val['corr_y']:+.3f})",
        flush=True,
    )
    if strangers_m is not None:
        print(
            f"StrangersTest:  N={strangers_m['n']} MAE_xy={strangers_m['mae_xy']:.4f}m RMSE_xy={strangers_m['rmse_xy']:.4f}m "
            f"(RMSE_x={strangers_m['rmse_x']:.4f}, RMSE_y={strangers_m['rmse_y']:.4f}, "
            f"MAE_x={strangers_m['mae_x']:.4f}, MAE_y={strangers_m['mae_y']:.4f}, "
            f"MAE_z={strangers_m['mae_z']:.4f}, MAE_phi={strangers_m['mae_phi_deg']:.2f}deg, "
            f"corr_x={strangers_m['corr_x']:+.3f}, corr_y={strangers_m['corr_y']:+.3f})",
            flush=True,
        )
    print(f"[save] Metrics JSON -> {metrics_path}", flush=True)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session-dir", nargs="+", default=None, help="Session dir(s) or root(s) with unified_*.csv")
    parser.add_argument("--static-dir", nargs="+", default=None, help="Optional Part-A static GT session dir(s)/root(s)")
    parser.add_argument("--idsia-pickle", default=None, help="Optional IDSIA .pickle training dataset")
    parser.add_argument("--idsia-max-samples", type=int, default=0, help="Max IDSIA samples to include (0 = all)")
    parser.add_argument("--config", choices=list(BACKBONE_CONFIGS.keys()), default="160x32")
    parser.add_argument("--head-mode", choices=list(HEAD_MODES), default="unorm")
    parser.add_argument("--init-from", default=None, help="Optional checkpoint to warm-start backbone weights")
    parser.add_argument("--load-fc", action="store_true", help="Also load fc weights from --init-from if shape matches")
    parser.add_argument("--min-score", type=float, default=0.25, help="Minimum server confidence for distillation")
    parser.add_argument("--max-jump-m", type=float, default=0.35, help="Max per-step jump [m] before glitch rejection")
    parser.add_argument("--use-kf-labels", action="store_true", help="Use srv_kf_x/srv_kf_y/srv_kf_phi targets")
    parser.add_argument("--enhance", default="none", help="Optional grayscale enhancement before training (default: none)")
    parser.add_argument("--val-frac", type=float, default=0.15, help="Trailing chronological validation fraction")
    parser.add_argument("--guard-frames", type=int, default=15, help="Dropped guard gap frames between train and val")
    parser.add_argument("--fx", type=float, default=91.67, help="Himax focal length fx at 160px width")
    parser.add_argument("--cx", type=float, default=79.5, help="Himax principal point cx at 160px width")
    parser.add_argument("--max-shift-px", type=int, default=28, help="Max geometry-consistent horizontal pixel shift")
    parser.add_argument("--max-abs-unorm", type=float, default=0.85, help="Max |u_norm| allowed during shift augmentation")
    parser.add_argument("--edge-weight", type=float, default=1.5, help="Lateral/far sample weighting strength")
    parser.add_argument("--dropout", type=float, default=0.2, help="Dropout probability before fc head")
    parser.add_argument("--epochs", type=int, default=30, help="FP32 training epochs")
    parser.add_argument("--qat-epochs", type=int, default=5, help="INT8-simulated QAT fine-tuning epochs (0=skip)")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3, help="FP32 learning rate")
    parser.add_argument("--qat-lr", type=float, default=1e-4, help="QAT fine-tuning learning rate")
    parser.add_argument("--w-bits", type=int, default=8, help="Weight bitwidth for GAP8 INT8 simulation")
    parser.add_argument("--a-bits", type=int, default=8, help="Activation bitwidth for GAP8 INT8 simulation")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", default="models/gap8_backbone.pt", help="Output checkpoint path")
    parser.add_argument(
        "--export-dory-dir",
        default=None,
        help="Optional output directory for flashable DORY C + .hex files (160x32 unorm/direct only)",
    )
    parser.add_argument("--fresh-official", action="store_true", help="Step 2: fresh random-init official L1 + clothing invariance mode")
    parser.add_argument("--idsia-test", default=None, help="Optional held-out IDSIA StrangersTestset .pickle for evaluation only")
    parser.add_argument("--min-x-m", type=float, default=0.30, help="Filter rows with x_gt < min_x_m in --fresh-official mode")
    parser.add_argument("--patience", type=int, default=10, help="Early stopping patience on val MAE_xy in --fresh-official mode")
    parser.add_argument("--consistency-weight", type=float, default=0.30, help="Paired clothing consistency loss weight")
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.fresh_official:
        _run_fresh_official(args)
        return

    _set_seed(args.seed)
    torch.set_num_threads(int(args.threads))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    cfg = BACKBONE_CONFIGS[args.config]
    target_h, target_w = int(cfg["h"]), int(cfg["w"])

    clips: list[ClipData] = []
    if args.session_dir:
        dist_clips = load_distillation_sessions(
            args.session_dir,
            target_h=target_h,
            target_w=target_w,
            min_score=args.min_score,
            max_jump_m=args.max_jump_m,
            use_kf_labels=args.use_kf_labels,
            enhance_mode=args.enhance,
            fx=args.fx,
        )
        clips.extend(dist_clips)
        print(f"[data] Loaded {sum(len(c.images) for c in dist_clips)} distilled frames from {len(dist_clips)} clip(s)")

    if args.static_dir:
        st_clips = load_static_gt_sessions(args.static_dir, target_h=target_h, target_w=target_w)
        clips.extend(st_clips)
        print(f"[data] Loaded {sum(len(c.images) for c in st_clips)} static GT frames from {len(st_clips)} clip(s)")

    if args.idsia_pickle:
        id_clip = load_idsia_pickle_clip(
            args.idsia_pickle,
            target_h=target_h,
            target_w=target_w,
            max_samples=args.idsia_max_samples,
            seed=args.seed,
        )
        clips.append(id_clip)
        print(f"[data] Loaded {len(id_clip.images)} IDSIA frames from {args.idsia_pickle}")

    if not clips:
        raise SystemExit("No labeled frames found. Provide --session-dir, --static-dir, and/or --idsia-pickle.")

    (tr_imgs, tr_tgts), (va_imgs, va_tgts) = split_clips_chronologically(
        clips, val_frac=args.val_frac, guard_frames=args.guard_frames
    )
    print(f"[split] train={len(tr_imgs)} frames, val={len(va_imgs)} frames (guard={args.guard_frames})")

    train_ds = BackbonePoseDataset(
        tr_imgs,
        tr_tgts,
        fx=args.fx,
        augment=True,
        max_shift_px=args.max_shift_px,
        max_abs_unorm=args.max_abs_unorm,
        edge_weight=args.edge_weight,
    )
    val_ds = BackbonePoseDataset(va_imgs, va_tgts, fx=args.fx, augment=False)
    calib_ds = BackbonePoseDataset(tr_imgs, tr_tgts, fx=args.fx, augment=False)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
    calib_loader = DataLoader(calib_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    model = STnetBackbone.from_config(args.config, head_mode=args.head_mode, dropout=args.dropout).to(device)
    if args.init_from:
        loaded, skipped = load_backbone_weights(model, args.init_from, load_fc_if_matching=args.load_fc)
        print(f"[init] Warm-started from {args.init_from}: loaded {len(loaded)} tensors, initialized {len(skipped)} tensors")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.epochs))

    best_fp32_mae_xy = float("inf")
    best_fp32_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    best_fp32_metrics: dict[str, float] = {}
    best_epoch = 0

    for epoch in range(1, args.epochs + 1):
        model.train()
        tr_loss = 0.0
        n_seen = 0
        for bx, by_5, bw in train_loader:
            bx, by_5, bw = bx.to(device), by_5.to(device), bw.to(device)
            opt.zero_grad()
            raw = model(bx)
            loss, _ = compute_pose_loss(raw, by_5, head_mode=args.head_mode, sample_weights=bw)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            opt.step()
            bs = int(bx.shape[0])
            tr_loss += float(loss.item()) * bs
            n_seen += bs
        sched.step()

        val_m = evaluate_model(model, val_loader, head_mode=args.head_mode, device=device, int8_sim=False)
        print(
            f"[fp32 {epoch:02d}/{args.epochs:02d}] tr_loss={tr_loss / max(1, n_seen):.4f} "
            f"val_xy={_fmt(val_m['mae_xy'])}m (x={_fmt(val_m['mae_x'])}, y={_fmt(val_m['mae_y'])}, "
            f"edge_y={_fmt(val_m['edge_mae_y'])}, far_x={_fmt(val_m['far_mae_x'])}, "
            f"corr_y={_fmt(val_m['corr_y'], '+.3f')})"
        )
        if math.isfinite(val_m["mae_xy"]) and val_m["mae_xy"] < best_fp32_mae_xy:
            best_fp32_mae_xy = val_m["mae_xy"]
            best_fp32_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_fp32_metrics = val_m
            best_epoch = epoch

    model.load_state_dict(best_fp32_state)
    if not best_fp32_metrics:
        best_fp32_metrics = evaluate_model(model, val_loader, head_mode=args.head_mode, device=device, int8_sim=False)

    act_alphas = calibrate_act_alphas(model, calib_loader, device=device)
    int8_metrics = evaluate_model(
        model,
        val_loader,
        head_mode=args.head_mode,
        device=device,
        int8_sim=True,
        act_alphas=act_alphas,
        w_bits=args.w_bits,
        a_bits=args.a_bits,
    )

    best_qat_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    best_qat_mae_xy = int8_metrics["mae_xy"] if math.isfinite(int8_metrics["mae_xy"]) else float("inf")

    if args.qat_epochs > 0:
        qat_opt = torch.optim.AdamW(model.parameters(), lr=args.qat_lr, weight_decay=1e-5)
        for q_ep in range(1, args.qat_epochs + 1):
            model.train()
            q_loss = 0.0
            q_seen = 0
            for bx, by_5, bw in train_loader:
                bx, by_5, bw = bx.to(device), by_5.to(device), bw.to(device)
                qat_opt.zero_grad()
                raw = forward_int8_sim(model, bx, act_alphas, w_bits=args.w_bits, a_bits=args.a_bits)
                loss, _ = compute_pose_loss(raw, by_5, head_mode=args.head_mode, sample_weights=bw)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
                qat_opt.step()
                bs = int(bx.shape[0])
                q_loss += float(loss.item()) * bs
                q_seen += bs

            q_val = evaluate_model(
                model,
                val_loader,
                head_mode=args.head_mode,
                device=device,
                int8_sim=True,
                act_alphas=act_alphas,
                w_bits=args.w_bits,
                a_bits=args.a_bits,
            )
            print(
                f"[qat  {q_ep:02d}/{args.qat_epochs:02d}] tr_loss={q_loss / max(1, q_seen):.4f} "
                f"int8_xy={_fmt(q_val['mae_xy'])}m (y={_fmt(q_val['mae_y'])}, edge_y={_fmt(q_val['edge_mae_y'])}, "
                f"corr_y={_fmt(q_val['corr_y'], '+.3f')})"
            )
            if math.isfinite(q_val["mae_xy"]) and q_val["mae_xy"] < best_qat_mae_xy:
                best_qat_mae_xy = q_val["mae_xy"]
                best_qat_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                int8_metrics = q_val

        model.load_state_dict(best_qat_state)
        act_alphas = calibrate_act_alphas(model, calib_loader, device=device)
        int8_metrics = evaluate_model(
            model,
            val_loader,
            head_mode=args.head_mode,
            device=device,
            int8_sim=True,
            act_alphas=act_alphas,
            w_bits=args.w_bits,
            a_bits=args.a_bits,
        )

    final_fp32_metrics = evaluate_model(model, val_loader, head_mode=args.head_mode, device=device, int8_sim=False)

    dory_export_summary: dict[str, Any] | None = None
    dory_metrics: dict[str, float] | None = None
    if args.export_dory_dir:
        dory_export_summary = export_gap8_dory_160x32(
            model=model,
            act_alphas=act_alphas,
            out_dir=Path(args.export_dory_dir),
            golden_input_u8=va_imgs[0],
        )
        dory_metrics = evaluate_dory_hex_dataset(
            args.export_dory_dir,
            va_imgs,
            va_tgts,
            head_mode=args.head_mode,
        )

    print("\n=== Validation Summary (FP32 vs INT8-Simulated) ===")
    print(f"{'Mode':<8} {'MAE_x':>7} {'MAE_y':>7} {'Edge_y':>7} {'Far_x':>7} {'MAE_xy':>7} {'MAE_phi':>8} {'corr_x':>7} {'corr_y':>7}")
    summary_rows: list[tuple[str, dict[str, float]]] = [("FP32", final_fp32_metrics), ("INT8", int8_metrics)]
    if dory_metrics is not None:
        summary_rows.append(("DORY-HEX", dory_metrics))
    for tag, m in summary_rows:
        print(
            f"{tag:<8} {_fmt(m['mae_x']):>7} {_fmt(m['mae_y']):>7} {_fmt(m['edge_mae_y']):>7} "
            f"{_fmt(m['far_mae_x']):>7} {_fmt(m['mae_xy']):>7} {_fmt(m['mae_phi_deg'], '.2f'):>8} "
            f"{_fmt(m['corr_x'], '+.3f'):>7} {_fmt(m['corr_y'], '+.3f'):>7}"
        )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ckpt_payload = {
        "model_state_dict": model.state_dict(),
        "config_name": args.config,
        "head_mode": args.head_mode,
        "camera_fx": float(args.fx),
        "camera_cx": float(args.cx),
        "act_alphas": act_alphas,
        "w_bits": int(args.w_bits),
        "a_bits": int(args.a_bits),
        "best_fp32_epoch": int(best_epoch),
        "fp32_metrics": _sanitize_json(final_fp32_metrics),
        "int8_metrics": _sanitize_json(int8_metrics),
        "init_fp32_metrics": _sanitize_json(best_fp32_metrics),
        "dory_metrics": _sanitize_json(dory_metrics) if dory_metrics is not None else None,
        "dory_export": _sanitize_json(dory_export_summary) if dory_export_summary is not None else None,
    }
    torch.save(ckpt_payload, out_path)
    print(f"[save] Offload checkpoint -> {out_path}")

    if args.head_mode in ("direct", "unorm") and args.config in ("160x32", "160x16", "80x32"):
        pulp_path = out_path.with_name(f"{out_path.stem}.backbone.pt")
        export_backbone_checkpoint(model, epoch=args.epochs + args.qat_epochs, out_path=pulp_path)
        print(f"[save] IDSIA Baseline NEMO checkpoint -> {pulp_path}")

    if dory_export_summary is not None:
        print(
            f"[save] DORY C/.hex network -> {args.export_dory_dir} "
            f"(golden max_abs_diff_vs_fp32={dory_export_summary['max_abs_diff_vs_fp32']:.5f})"
        )

    header_path = out_path.with_name(f"{out_path.stem}_gap8_postprocess.h")
    generate_gap8_postprocess_header(args.head_mode, header_path)
    print(f"[save] GAP8 C postprocess header -> {header_path}")

    metrics_path = out_path.with_name(f"{out_path.stem}_metrics.json")
    metrics_payload = {
        "args": vars(args),
        "n_train": int(len(tr_imgs)),
        "n_val": int(len(va_imgs)),
        "fp32_metrics": _sanitize_json(final_fp32_metrics),
        "int8_metrics": _sanitize_json(int8_metrics),
        "dory_metrics": _sanitize_json(dory_metrics) if dory_metrics is not None else None,
        "dory_export": _sanitize_json(dory_export_summary) if dory_export_summary is not None else None,
        "act_alphas": _sanitize_json(act_alphas),
    }
    metrics_path.write_text(json.dumps(metrics_payload, indent=2) + "\n", encoding="utf-8")
    print(f"[save] Metrics JSON -> {metrics_path}")


if __name__ == "__main__":
    main()
