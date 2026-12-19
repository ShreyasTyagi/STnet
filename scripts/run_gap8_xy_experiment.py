#!/usr/bin/env python3
"""Train, INT8-QAT calibrate, DORY-export, and benchmark a (x, y)-only clothing-invariant GAP8 160x32 Frontnet."""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
from pathlib import Path
import random
import shutil
import sys
import tempfile
import time
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler  # noqa: E402

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
for p in (str(PROJECT_ROOT / "src"), str(SCRIPT_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from offload.models.dory_export import (  # noqa: E402
    DEFAULT_DORY_TEMPLATE_DIR,
    FLASH_WEIGHTS_SIZE_160X32,
    _load_hex_layers,
    evaluate_dory_hex_dataset,
    export_gap8_dory_160x32,
    parse_network_c_metadata,
)
from offload.models.gap8_frontnet import (  # noqa: E402
    Gap8Frontnet,
    calibrate_act_alphas,
    decode_frontnet_outputs,
    export_pulp_frontnet_checkpoint,
    forward_int8_sim,
    generate_gap8_postprocess_header,
    load_pulp_frontnet_backbone,
)
from train_gap8_frontnet import (  # noqa: E402
    ClipData,
    Gap8FrontnetDataset,
    PairedClothingDataset,
    compute_xy_only_loss,
    load_distillation_sessions,
    load_idsia_pickle_clip,
    split_clips_chronologically,
    split_clips_train_val_test,
)


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _atomic_torch_save(obj: Any, path: Path) -> None:
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def _worker_init_fn(_worker_id: int) -> None:
    info = torch.utils.data.get_worker_info()
    if info is not None and hasattr(info.dataset, "_rng"):
        info.dataset._rng = np.random.default_rng(int(info.seed) % (2**32))


def _zero_unused_fc_rows(model: Gap8Frontnet) -> None:
    """Keep z and phi linear rows exactly zero since only (x, y) is predicted."""
    with torch.no_grad():
        if model.fc.weight.shape[0] > 2:
            model.fc.weight.data[2:].zero_()
            if model.fc.bias is not None:
                model.fc.bias.data[2:].zero_()
    if model.fc.weight.grad is not None and model.fc.weight.grad.shape[0] > 2:
        model.fc.weight.grad[2:].zero_()
    if model.fc.bias is not None and model.fc.bias.grad is not None and model.fc.bias.grad.shape[0] > 2:
        model.fc.bias.grad[2:].zero_()


def _ema_update(ema_model: Gap8Frontnet, model: Gap8Frontnet, decay: float) -> None:
    one_minus = 1.0 - float(decay)
    with torch.no_grad():
        for p_ema, p_src in zip(ema_model.parameters(), model.parameters()):
            p_ema.data.mul_(decay).add_(p_src.data, alpha=one_minus)
        for b_ema, b_src in zip(ema_model.buffers(), model.buffers()):
            if b_ema.dtype.is_floating_point:
                b_ema.data.mul_(decay).add_(b_src.data, alpha=one_minus)
            else:
                b_ema.data.copy_(b_src.data)
    _zero_unused_fc_rows(ema_model)


def _recalibrate_bn(
    model: Gap8Frontnet,
    images_u8: np.ndarray,
    device: torch.device,
    max_samples: int = 3000,
    batch_size: int = 128,
    seed: int = 42,
) -> None:
    """Refresh BatchNorm running mean/var using unaugmented forward passes."""
    n = len(images_u8)
    if n == 0:
        return
    if n > max_samples:
        rng = np.random.default_rng(seed)
        idx = np.sort(rng.choice(n, size=max_samples, replace=False))
        sub = images_u8[idx]
    else:
        sub = images_u8

    was_training = model.training
    for mod in model.modules():
        if isinstance(mod, nn.BatchNorm2d):
            mod.reset_running_stats()
            mod.momentum = None  # cumulative moving average
    model.train()
    with torch.no_grad():
        for i in range(0, len(sub), batch_size):
            xb = torch.from_numpy(sub[i : i + batch_size].astype(np.float32)).unsqueeze(1).to(device)
            _ = model(xb)
    for mod in model.modules():
        if isinstance(mod, nn.BatchNorm2d):
            mod.momentum = 0.1
    model.train(was_training)


def _safe_corr(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 2 or float(np.std(a)) < 1e-9 or float(np.std(b)) < 1e-9:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def compute_xy_metrics(
    px: np.ndarray,
    py: np.ndarray,
    gx: np.ndarray,
    gy: np.ndarray,
) -> dict[str, float]:
    """Compute exact (x, y) error, correlation, bias, and regime metrics."""
    n = len(gx)
    if n == 0:
        return {k: float("nan") for k in ("n", "mae_x", "mae_y", "mae_xy", "rmse_x", "rmse_y", "median_xy", "p90_xy", "bias_x", "bias_y", "corr_x", "corr_y", "edge_mae_y", "far_mae_x", "near_mae_x")}

    dx = px - gx
    dy = py - gy
    err_xy = np.hypot(dx, dy)
    edge_mask = np.abs(gy) >= 0.40
    far_mask = gx >= 1.80
    near_mask = gx < 1.80

    return {
        "n": int(n),
        "mae_x": float(np.mean(np.abs(dx))),
        "mae_y": float(np.mean(np.abs(dy))),
        "mae_xy": float(np.mean(err_xy)),
        "rmse_x": float(np.sqrt(np.mean(dx**2))),
        "rmse_y": float(np.sqrt(np.mean(dy**2))),
        "median_xy": float(np.median(err_xy)),
        "p90_xy": float(np.percentile(err_xy, 90.0)),
        "bias_x": float(np.mean(dx)),
        "bias_y": float(np.mean(dy)),
        "corr_x": _safe_corr(px, gx),
        "corr_y": _safe_corr(py, gy),
        "edge_mae_y": float(np.mean(np.abs(dy[edge_mask]))) if np.any(edge_mask) else float("nan"),
        "n_edge": int(np.sum(edge_mask)),
        "far_mae_x": float(np.mean(np.abs(dx[far_mask]))) if np.any(far_mask) else float("nan"),
        "n_far": int(np.sum(far_mask)),
        "near_mae_x": float(np.mean(np.abs(dx[near_mask]))) if np.any(near_mask) else float("nan"),
        "n_near": int(np.sum(near_mask)),
    }


def predict_fp32(
    model: Gap8Frontnet,
    images_u8: np.ndarray,
    head_mode: str,
    device: torch.device,
    batch_size: int = 128,
) -> tuple[np.ndarray, np.ndarray]:
    was_training = model.training
    model.eval()
    px_list, py_list = [], []
    with torch.inference_mode():
        for i in range(0, len(images_u8), batch_size):
            xb = torch.from_numpy(images_u8[i : i + batch_size].astype(np.float32)).unsqueeze(1).to(device)
            raw = model(xb)
            px, py, _, _ = decode_frontnet_outputs(raw, head_mode=head_mode)
            px_list.append(px.cpu().numpy())
            py_list.append(py.cpu().numpy())
    model.train(was_training)
    return np.concatenate(px_list), np.concatenate(py_list)


def predict_dory_hex(
    dory_dir: str | Path,
    images_u8: np.ndarray,
    head_mode: str | None = None,
    batch_size: int = 128,
) -> tuple[np.ndarray, np.ndarray]:
    ddir = Path(dory_dir)
    eps, parsed_mode = parse_network_c_metadata(ddir / "src/network.c")
    eff_mode = parsed_mode if head_mode is None else str(head_mode)
    conv_layers, w8, b8 = _load_hex_layers(ddir)
    w_nchw_list = [
        torch.from_numpy(
            np.transpose(l["w_i32"].reshape(l["cout"], l["ksize"], l["ksize"], l["cin"]), (0, 3, 1, 2)).astype(np.float64)
        )
        for l in conv_layers
    ]
    k_list = [torch.from_numpy(l["k_i64"]).view(1, -1, 1, 1) for l in conv_layers]
    lam_list = [torch.from_numpy(l["lam_i64"]).view(1, -1, 1, 1) for l in conv_layers]

    imgs = np.asarray(images_u8, dtype=np.uint8)
    n = len(imgs)
    px = np.empty(n, dtype=np.float32)
    py = np.empty(n, dtype=np.float32)
    with torch.no_grad():
        for start in range(0, n, batch_size):
            end = min(n, start + batch_size)
            x = torch.from_numpy(imgs[start:end].astype(np.float64)).unsqueeze(1)
            for idx, l in enumerate(conv_layers):
                phi = F.conv2d(x, w_nchw_list[idx], stride=l["stride"], padding=l["pad"]).to(torch.int64)
                y = torch.clamp((phi * k_list[idx] + lam_list[idx]) >> int(l["out_shift"]), 0, 255)
                if idx == 0:
                    y = F.max_pool2d(y.to(torch.float64), kernel_size=2, stride=2).to(torch.int64)
                x = y.to(torch.float64)
            in_flat = x.to(torch.int32).permute(0, 2, 3, 1).contiguous().view(end - start, 1920).numpy()
            out_i32 = (in_flat @ w8.T + b8[None, :]).astype(np.int32)
            raw_f32 = (out_i32.astype(np.float64) * eps[None, :]).astype(np.float32)
            px[start:end] = raw_f32[:, 0]
            if eff_mode in ("unorm", "unorm_sincos"):
                py[start:end] = -raw_f32[:, 1] * raw_f32[:, 0]
            elif eff_mode == "direct":
                py[start:end] = raw_f32[:, 1]
            else:
                raise ValueError(f"Unsupported head_mode '{eff_mode}'")
    return px, py


def make_calib_loader(images_u8: np.ndarray, targets_4: np.ndarray, batch_size: int = 128, max_samples: int = 4000, seed: int = 42) -> DataLoader:
    n = len(images_u8)
    if n > max_samples:
        rng = np.random.default_rng(seed)
        idx = np.sort(rng.choice(n, size=max_samples, replace=False))
        ds = Gap8FrontnetDataset(images_u8[idx], targets_4[idx], augment=False)
    else:
        ds = Gap8FrontnetDataset(images_u8, targets_4, augment=False)
    return DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)


def build_balanced_sampler_weights(
    ae1_cids: np.ndarray,
    ae1_tgts: np.ndarray,
    idsia_tgts: np.ndarray,
    ae1_share: float = 0.50,
) -> torch.DoubleTensor:
    """Balance AE=1 (~50%, sqrt-balanced across clips) vs IDSIA (~50%), boosting edge & far frames."""
    n_ae = len(ae1_cids)
    n_id = len(idsia_tgts)
    w_ae = np.zeros(n_ae, dtype=np.float64)

    uniq_cids = np.unique(ae1_cids)
    raw_cid_mass = {int(c): math.sqrt(float(np.sum(ae1_cids == c))) for c in uniq_cids}
    total_cid_mass = sum(raw_cid_mass.values())
    for c in uniq_cids:
        mask = ae1_cids == c
        cnt = float(np.sum(mask))
        clip_prob = ae1_share * (raw_cid_mass[int(c)] / max(total_cid_mass, 1e-9))
        w_ae[mask] = clip_prob / max(cnt, 1.0)

    # Slight within-clip regime boost for lateral edge and far samples
    x_ae = np.maximum(ae1_tgts[:, 0], 0.25)
    u_ae = np.abs(ae1_tgts[:, 1]) / x_ae
    w_ae *= 1.0 + 0.35 * (u_ae >= 0.25) + 0.35 * (x_ae >= 1.80)
    w_ae *= ae1_share / max(float(w_ae.sum()), 1e-12)

    id_share = 1.0 - ae1_share
    w_id = np.full(n_id, id_share / max(n_id, 1), dtype=np.float64)
    x_id = np.maximum(idsia_tgts[:, 0], 0.25)
    u_id = np.abs(idsia_tgts[:, 1]) / x_id
    w_id *= 1.0 + 0.35 * (u_id >= 0.25) + 0.35 * (x_id >= 1.80)
    w_id *= id_share / max(float(w_id.sum()), 1e-12)

    all_w = np.concatenate([w_ae, w_id])
    all_w /= float(all_w.sum())
    return torch.from_numpy(all_w)


def lr_multiplier_for_epoch(epoch: int, total_epochs: int, warmup_epochs: int = 3, min_mult: float = 0.05) -> float:
    if epoch <= warmup_epochs:
        return 0.15 + 0.85 * (float(epoch) / float(max(1, warmup_epochs)))
    progress = float(epoch - warmup_epochs) / float(max(1, total_epochs - warmup_epochs))
    progress = min(max(progress, 0.0), 1.0)
    return min_mult + 0.5 * (1.0 - min_mult) * (1.0 + math.cos(math.pi * progress))


def plot_training_curves(history: list[dict[str, Any]], best_epoch: int, out_path: Path) -> None:
    epochs = [h["epoch"] for h in history]
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.4), dpi=160)

    ax = axes[0]
    ax.plot(epochs, [h["train_sup_loss"] for h in history], label="Train (aug paired)", color="#2563eb", lw=2.0)
    ax.plot(epochs, [h["train_clean_loss"] for h in history], label="Train (clean sub)", color="#0891b2", lw=1.6, ls="--")
    ax.plot(epochs, [h["val_combined_loss"] for h in history], label="Val (50% AE1 + 50% IDSIA)", color="#dc2626", lw=2.2)
    ax.axvline(best_epoch, color="#16a34a", ls=":", lw=1.6, label=f"Best epoch ({best_epoch})")
    ax.set_title("Loss Curves (Overfit Check)")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Smooth-L1 + LogDepth Loss")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)

    ax = axes[1]
    ax.plot(epochs, [h["train_clean_mae_xy"] for h in history], label="Train MAE_xy", color="#0891b2", lw=1.6, ls="--")
    ax.plot(epochs, [h["ae1_val_mae_xy"] for h in history], label="AE=1 Val MAE_xy", color="#7c3aed", lw=2.0)
    ax.plot(epochs, [h["idsia_val_mae_xy"] for h in history], label="IDSIA Val MAE_xy", color="#ea580c", lw=2.0)
    ax.plot(epochs, [h["val_score"] for h in history], label="Combined Val MAE_xy", color="#111827", lw=2.3)
    ax.axvline(best_epoch, color="#16a34a", ls=":", lw=1.6)
    ax.set_title("Euclidean (x, y) Error Across Splits")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("MAE_xy [m]")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)

    ax = axes[2]
    ax.plot(epochs, [h["ae1_val_corr_x"] for h in history], label="AE=1 Val corr_x", color="#2563eb", lw=1.9)
    ax.plot(epochs, [h["ae1_val_corr_y"] for h in history], label="AE=1 Val corr_y", color="#059669", lw=1.9)
    ax.plot(epochs, [h["idsia_val_corr_x"] for h in history], label="IDSIA Val corr_x", color="#9333ea", lw=1.8, ls="--")
    ax.plot(epochs, [h["idsia_val_corr_y"] for h in history], label="IDSIA Val corr_y", color="#d97706", lw=1.8, ls="--")
    ax.axvline(best_epoch, color="#16a34a", ls=":", lw=1.6)
    ax.set_title("Validation Correlation Progress")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Pearson r")
    ax.set_ylim(-0.1, 1.02)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_scatter_comparison(
    ae1_gt: np.ndarray,
    ae1_stock: tuple[np.ndarray, np.ndarray],
    ae1_new: tuple[np.ndarray, np.ndarray],
    strangers_gt: np.ndarray,
    strangers_stock: tuple[np.ndarray, np.ndarray],
    strangers_new: tuple[np.ndarray, np.ndarray],
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 10.2), dpi=160)
    rng = np.random.default_rng(123)

    panels = [
        (axes[0, 0], ae1_gt[:, 0], ae1_stock[0], ae1_new[0], "AE=1 20% Test: Depth x [m]", (0.4, 4.0)),
        (axes[0, 1], ae1_gt[:, 1], ae1_stock[1], ae1_new[1], "AE=1 20% Test: Lateral y [m]", (-1.8, 1.8)),
        (axes[1, 0], strangers_gt[:, 0], strangers_stock[0], strangers_new[0], "IDSIA Strangers Test: Depth x [m]", (0.3, 4.0)),
        (axes[1, 1], strangers_gt[:, 1], strangers_stock[1], strangers_new[1], "IDSIA Strangers Test: Lateral y [m]", (-1.8, 1.8)),
    ]

    for ax, gt, p_old, p_new, title, lims in panels:
        if len(gt) > 2500:
            idx = rng.choice(len(gt), size=2500, replace=False)
        else:
            idx = np.arange(len(gt))

        ax.scatter(gt[idx], p_old[idx], s=7, alpha=0.30, color="#94a3b8", label=f"Stock INT8 (MAE={np.mean(np.abs(p_old - gt)):.3f}m, r={_safe_corr(p_old, gt):+.3f})")
        ax.scatter(gt[idx], p_new[idx], s=7, alpha=0.35, color="#2563eb", label=f"New XY INT8 (MAE={np.mean(np.abs(p_new - gt)):.3f}m, r={_safe_corr(p_new, gt):+.3f})")
        ax.plot([lims[0], lims[1]], [lims[0], lims[1]], "k--", lw=1.4, label="Ideal y = gt")
        ax.set_xlim(lims)
        ax.set_ylim(lims)
        ax.set_title(title)
        ax.set_xlabel("Ground Truth [m]")
        ax.set_ylabel("Predicted [m]")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8, loc="upper left")

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_clothing_and_regime_bars(
    per_clip_stock: dict[str, dict[str, float]],
    per_clip_new: dict[str, dict[str, float]],
    suite_stock: dict[str, dict[str, float]],
    suite_new: dict[str, dict[str, float]],
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(15.0, 5.2), dpi=160)

    # Panel A: Per-clothing clip MAE_xy on AE=1 20% Test
    clip_keys = list(per_clip_stock.keys())
    x_pos = np.arange(len(clip_keys))
    w = 0.36
    stock_vals = [per_clip_stock[k]["mae_xy"] for k in clip_keys]
    new_vals = [per_clip_new[k]["mae_xy"] for k in clip_keys]
    ax = axes[0]
    b1 = ax.bar(x_pos - w / 2, stock_vals, width=w, color="#94a3b8", label="Stock INT8 DORY")
    b2 = ax.bar(x_pos + w / 2, new_vals, width=w, color="#2563eb", label="New XY INT8 DORY")
    ax.set_xticks(x_pos)
    ax.set_xticklabels([f"{k}\n(n={per_clip_new[k]['n']})" for k in clip_keys], fontsize=9)
    ax.set_ylabel("MAE_xy [m]")
    ax.set_title("Per-Clothing Held-Out Test (AE=1 20%)")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.012, f"{h:.3f}", ha="center", va="bottom", fontsize=8)

    # Panel B: Benchmark & Hard Regimes
    labels = [
        ("AE=1 20%\nMAE_x", suite_stock["ae1_test"]["mae_x"], suite_new["ae1_test"]["mae_x"]),
        ("AE=1 20%\nMAE_y", suite_stock["ae1_test"]["mae_y"], suite_new["ae1_test"]["mae_y"]),
        ("AE=1 Edge\n(|y|>=0.4)", suite_stock["ae1_test"]["edge_mae_y"], suite_new["ae1_test"]["edge_mae_y"]),
        ("AE=1 Far\n(x>=1.8)", suite_stock["ae1_test"]["far_mae_x"], suite_new["ae1_test"]["far_mae_x"]),
        ("Strangers\nMAE_x", suite_stock["strangers_test"]["mae_x"], suite_new["strangers_test"]["mae_x"]),
        ("Strangers\nMAE_y", suite_stock["strangers_test"]["mae_y"], suite_new["strangers_test"]["mae_y"]),
        ("Combined\nMAE_xy", suite_stock["combined_test"]["mae_xy"], suite_new["combined_test"]["mae_xy"]),
    ]
    xp = np.arange(len(labels))
    ax = axes[1]
    b1 = ax.bar(xp - w / 2, [r[1] for r in labels], width=w, color="#94a3b8", label="Stock INT8 DORY")
    b2 = ax.bar(xp + w / 2, [r[2] for r in labels], width=w, color="#059669", label="New XY INT8 DORY")
    ax.set_xticks(xp)
    ax.set_xticklabels([r[0] for r in labels], fontsize=8.5)
    ax.set_ylabel("MAE [m]")
    ax.set_title("Benchmark & Challenging Regimes Comparison")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        if math.isfinite(h):
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.012, f"{h:.3f}", ha="center", va="bottom", fontsize=7.5)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _fmt(v: float, spec: str = ".3f") -> str:
    if v is None or not math.isfinite(float(v)):
        return "NaN"
    return format(float(v), spec)


def _table_md(rows: list[tuple[str, dict[str, float]]]) -> str:
    lines = [
        "| Model | N | MAE_x [m] | MAE_y [m] | MAE_xy [m] | Edge_y (|y|>=0.4) | Far_x (x>=1.8) | Bias_x | Bias_y | corr_x | corr_y |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, m in rows:
        lines.append(
            f"| {name} | {int(m['n'])} | {_fmt(m['mae_x'])} | {_fmt(m['mae_y'])} | {_fmt(m['mae_xy'])} | "
            f"{_fmt(m['edge_mae_y'])} | {_fmt(m['far_mae_x'])} | {_fmt(m['bias_x'], '+.3f')} | {_fmt(m['bias_y'], '+.3f')} | "
            f"{_fmt(m['corr_x'], '+.3f')} | {_fmt(m['corr_y'], '+.3f')} |"
        )
    return "\n".join(lines)


def write_benchmark_report(summary: dict[str, Any], out_dir: Path) -> None:
    res = summary["results"]
    best_ep = summary["training"]["best_epoch"]
    total_ep = summary["training"]["epochs_run"]
    quant_mode = summary["training"]["selected_quant_mode"]

    md_lines = [
        "# GAP8 (x, y)-Only Clothing-Invariant 160x32 Frontnet Benchmark Report",
        "",
        "## 1. Configuration & Data Splits",
        f"- **Architecture**: Exact 8-layer `Gap8Frontnet` (`160x32`, `(1, 96, 160)` raw `[0, 255]` input, DORY weights `{FLASH_WEIGHTS_SIZE_160X32:,} B` = {summary['export']['weights_bin_bytes']:,} B verified)",
        f"- **Head & Supervision**: `head_mode='unorm'` (`y = -u_norm * x`), **only `(x, y)` supervised** (`fc.weight[2:] = 0, fc.bias[2:] = 0`), log-depth + Smooth-L1 `(x, u_norm, y)` + paired clothing consistency (`weight={summary['config']['consistency_weight']}`).",
        f"- **Training regimen**: `epochs={total_ep}` (max `{summary['config']['epochs']}`, early-stop `patience={summary['config']['patience']}`, best EMA checkpoint at **epoch {best_ep}**), quant selection: **`{quant_mode}`**.",
        "",
        "### Dataset Split Summary (Zero Chronological Leakage, 15-frame Guard Gaps)",
        "| Clip / Dataset | Total (after QC) | Train | Val | Held-Out Test |",
        "|---|---:|---:|---:|---:|",
    ]
    for cname, cnts in summary["data"]["ae1_per_clip"].items():
        md_lines.append(f"| AE=1 `{cname}` | {cnts['total']} | {cnts['train']} | {cnts['val']} | {cnts['test']} |")
    md_lines.append(
        f"| IDSIA `160x96OthersTrainsetAug` | {summary['data']['idsia_train_total']} | "
        f"{summary['data']['idsia_train_split_tr']} | {summary['data']['idsia_train_split_va']} | 0 |"
    )
    md_lines.append(
        f"| IDSIA `160x96StrangersTestset` | {summary['data']['strangers_total']} | 0 | 0 | {summary['data']['strangers_total']} |"
    )

    for suite_key, suite_title in [
        ("ae1_test", "AE=1 20% Held-Out Test Set"),
        ("strangers_test", "Official IDSIA `160x96StrangersTestset`"),
        ("combined_test", "Combined Test Set (AE=1 20% + IDSIA Strangers)"),
    ]:
        md_lines.extend(
            [
                "",
                f"## Benchmark: {suite_title}",
                _table_md(
                    [
                        ("Stock PULP-Frontnet FP32", res["stock_fp32"][suite_key]),
                        ("Stock PULP-Frontnet INT8 DORY", res["stock_dory"][suite_key]),
                        ("New XY-Invariant FP32 (EMA)", res["new_fp32"][suite_key]),
                        ("New XY-Invariant INT8 DORY", res["new_dory"][suite_key]),
                    ]
                ),
            ]
        )

    md_lines.extend(
        [
            "",
            "## Per-Clothing Clip Breakdown (AE=1 20% Held-Out Test)",
            _table_md(
                [(f"Stock INT8 | {c}", res["stock_dory"]["per_clip"][c]) for c in res["stock_dory"]["per_clip"]]
                + [(f"New XY INT8 | {c}", res["new_dory"]["per_clip"][c]) for c in res["new_dory"]["per_clip"]]
            ),
            "",
            "## Training Curves & Parity Check",
            f"- Final INT8 DORY-HEX vs FP32 parity delta on Combined Test MAE_xy: "
            f"`{abs(res['new_dory']['combined_test']['mae_xy'] - res['new_fp32']['combined_test']['mae_xy']):.4f} m`.",
            f"- DORY export artifacts: `{summary['export']['dory_dir']}` (`weights.bin`: {summary['export']['weights_bin_bytes']:,} bytes, `golden_max_abs_diff`: {summary['export']['golden_max_abs_diff']:.6f}).",
            "",
            "![Training Curves](fig1_training_curves.png)",
            "",
            "![Scatter Comparison](fig2_scatter_x_y_comparison.png)",
            "",
            "![Clothing and Regime Bars](fig3_clothing_and_regime_bars.png)",
            "",
        ]
    )

    md_text = "\n".join(md_lines)
    (out_dir / "report.md").write_text(md_text, encoding="utf-8")

    html_body = [
        "<!doctype html><html><head><meta charset='utf-8'>",
        "<title>GAP8 XY Clothing-Invariant Frontnet Benchmark</title>",
        "<style>body{font-family:system-ui,sans-serif;max-width:1180px;margin:24px auto;padding:0 16px;color:#111827;line-height:1.5}",
        "table{border-collapse:collapse;width:100%;margin:12px 0;font-size:13px}",
        "th,td{border:1px solid #cbd5e1;padding:6px 8px;text-align:right}th:first-child,td:first-child{text-align:left}",
        "th{background:#f1f5f9}img{max-width:100%;border:1px solid #e2e8f0;margin:10px 0}</style></head><body>",
        f"<pre style='white-space:pre-wrap;font-family:inherit'>{md_text}</pre>",
        "</body></html>",
    ]
    (out_dir / "report.html").write_text("\n".join(html_body), encoding="utf-8")


def main(argv: list[str] | None = None) -> dict[str, Any]:
    parser = argparse.ArgumentParser(description="Full (x, y)-only clothing-invariant GAP8 160x32 training & benchmark")
    parser.add_argument("--ae1-dir", default="data/ae1_session")
    parser.add_argument("--idsia-train", default="data/pulp_frontnet/160x96OthersTrainsetAug.pickle")
    parser.add_argument("--idsia-test", default="data/pulp_frontnet/160x96StrangersTestset.pickle")
    parser.add_argument("--pretrained", default="/home/shreyastyagi/pulp-frontnet/PyTorch/Models/Frontnet160x32.pt")
    parser.add_argument("--stock-dory-dir", default=str(DEFAULT_DORY_TEMPLATE_DIR))
    parser.add_argument("--out-dir", default="results/gap8_xy_benchmark")
    parser.add_argument("--ckpt-path", default="models/gap8_frontnet_xy.pt")
    parser.add_argument("--dory-dir", default="models/gap8_frontnet_xy_dory")
    parser.add_argument(
        "--firmware-dory-dir",
        default="firmware/gap8_streamer/networks/gap8_frontnet_xy",
        help="Optional GAP8 streamer custom network directory (empty to skip)",
    )
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--qat-epochs", type=int, default=4)
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--samples-per-epoch", type=int, default=22000)
    parser.add_argument("--lr", type=float, default=6e-4)
    parser.add_argument("--qat-lr", type=float, default=8e-5)
    parser.add_argument("--weight-decay", type=float, default=2e-4)
    parser.add_argument("--ema-decay", type=float, default=0.995)
    parser.add_argument("--consistency-weight", type=float, default=0.30)
    parser.add_argument("--dropout", type=float, default=0.25)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fresh", action="store_true", help="Ignore any existing resume checkpoints in --out-dir")
    args = parser.parse_args(argv)

    _set_seed(args.seed)
    torch.set_num_threads(int(args.threads))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stock_cache_path = out_dir / "stock_baseline_cache.npz"
    fp32_resume_path = out_dir / "resume_fp32.pt"
    qat_resume_path = out_dir / "resume_qat.pt"
    t_start = time.time()

    # 1. Load & split datasets strictly without temporal leakage
    ae1_clips = load_distillation_sessions(
        [args.ae1_dir],
        target_h=96,
        target_w=160,
        min_score=0.25,
        max_jump_m=0.35,
        use_kf_labels=False,
        enhance_mode="none",
        fx=91.67,
    )
    ae1_split = split_clips_train_val_test(ae1_clips, val_frac=0.10, test_frac=0.20, n_blocks=5, guard_frames=15)
    ae1_tr_imgs, ae1_tr_tgts, ae1_tr_cids = ae1_split["train"]
    ae1_va_imgs, ae1_va_tgts, _ = ae1_split["val"]
    ae1_te_imgs, ae1_te_tgts, ae1_te_cids = ae1_split["test"]
    ae1_clip_names: list[str] = ae1_split["clip_names"]

    idsia_train_clip = load_idsia_pickle_clip(
        args.idsia_train, target_h=96, target_w=160, min_x_m=0.30, max_abs_unorm=1.25
    )
    (id_tr_imgs, id_tr_tgts), (id_va_imgs, id_va_tgts) = split_clips_chronologically(
        [idsia_train_clip], val_frac=0.10, guard_frames=30
    )
    strangers_clip = load_idsia_pickle_clip(args.idsia_test, target_h=96, target_w=160, min_x_m=0.0, max_abs_unorm=0.0)
    st_te_imgs, st_te_tgts = strangers_clip.images, strangers_clip.targets

    print(
        f"[data] AE=1 train={len(ae1_tr_imgs)}, val={len(ae1_va_imgs)}, test={len(ae1_te_imgs)} | "
        f"IDSIA train={len(id_tr_imgs)}, val={len(id_va_imgs)}, strangers_test={len(st_te_imgs)}"
    )

    comb_te_imgs = np.concatenate([ae1_te_imgs, st_te_imgs], axis=0)
    comb_te_tgts = np.concatenate([ae1_te_tgts, st_te_tgts], axis=0)

    # 2. Evaluate Stock PULP-Frontnet FP32 & INT8 DORY baselines first (cached for fast resume)
    stock_fp32 = Gap8Frontnet.from_config("160x32", head_mode="direct", dropout=0.0).to(device)
    load_pulp_frontnet_backbone(stock_fp32, args.pretrained, load_fc_if_matching=True)

    if (not args.fresh) and stock_cache_path.exists():
        c = np.load(stock_cache_path)
        stock_fp32_ae_px, stock_fp32_ae_py = c["fp32_ae_px"], c["fp32_ae_py"]
        stock_fp32_st_px, stock_fp32_st_py = c["fp32_st_px"], c["fp32_st_py"]
        px_ae_d, py_ae_d = c["dory_ae_px"], c["dory_ae_py"]
        px_st_d, py_st_d = c["dory_st_px"], c["dory_st_py"]
    else:
        stock_fp32_ae_px, stock_fp32_ae_py = predict_fp32(stock_fp32, ae1_te_imgs, "direct", device, batch_size=args.batch_size)
        stock_fp32_st_px, stock_fp32_st_py = predict_fp32(stock_fp32, st_te_imgs, "direct", device, batch_size=args.batch_size)
        px_ae_d, py_ae_d = predict_dory_hex(args.stock_dory_dir, ae1_te_imgs, "direct")
        px_st_d, py_st_d = predict_dory_hex(args.stock_dory_dir, st_te_imgs, "direct")
        np.savez(
            stock_cache_path,
            fp32_ae_px=stock_fp32_ae_px,
            fp32_ae_py=stock_fp32_ae_py,
            fp32_st_px=stock_fp32_st_px,
            fp32_st_py=stock_fp32_st_py,
            dory_ae_px=px_ae_d,
            dory_ae_py=py_ae_d,
            dory_st_px=px_st_d,
            dory_st_py=py_st_d,
        )

    stock_fp32_results = {
        "ae1_test": compute_xy_metrics(stock_fp32_ae_px, stock_fp32_ae_py, ae1_te_tgts[:, 0], ae1_te_tgts[:, 1]),
        "strangers_test": compute_xy_metrics(stock_fp32_st_px, stock_fp32_st_py, st_te_tgts[:, 0], st_te_tgts[:, 1]),
        "combined_test": compute_xy_metrics(
            np.concatenate([stock_fp32_ae_px, stock_fp32_st_px]),
            np.concatenate([stock_fp32_ae_py, stock_fp32_st_py]),
            comb_te_tgts[:, 0],
            comb_te_tgts[:, 1],
        ),
    }

    ae1_stock_dory_preds = (px_ae_d, py_ae_d)
    st_stock_dory_preds = (px_st_d, py_st_d)
    stock_dory_results = {
        "ae1_test": compute_xy_metrics(px_ae_d, py_ae_d, ae1_te_tgts[:, 0], ae1_te_tgts[:, 1]),
        "strangers_test": compute_xy_metrics(px_st_d, py_st_d, st_te_tgts[:, 0], st_te_tgts[:, 1]),
        "combined_test": compute_xy_metrics(
            np.concatenate([px_ae_d, px_st_d]),
            np.concatenate([py_ae_d, py_st_d]),
            comb_te_tgts[:, 0],
            comb_te_tgts[:, 1],
        ),
    }

    stock_dory_per_clip: dict[str, dict[str, float]] = {}
    for cid, cname in enumerate(ae1_clip_names):
        m = ae1_te_cids == cid
        stock_dory_per_clip[cname] = compute_xy_metrics(
            ae1_stock_dory_preds[0][m], ae1_stock_dory_preds[1][m], ae1_te_tgts[m, 0], ae1_te_tgts[m, 1]
        )

    print(
        f"[baseline] Stock INT8 DORY -> AE1_20% MAE_xy={stock_dory_results['ae1_test']['mae_xy']:.3f}m "
        f"(x={stock_dory_results['ae1_test']['mae_x']:.3f}, y={stock_dory_results['ae1_test']['mae_y']:.3f}) | "
        f"Strangers MAE_xy={stock_dory_results['strangers_test']['mae_xy']:.3f}m "
        f"(x={stock_dory_results['strangers_test']['mae_x']:.3f}, y={stock_dory_results['strangers_test']['mae_y']:.3f})"
    )

    # 3. Prepare combined training dataset + weighted sampler + validation clean datasets
    tr_imgs = np.concatenate([ae1_tr_imgs, id_tr_imgs], axis=0)
    tr_tgts = np.concatenate([ae1_tr_tgts, id_tr_tgts], axis=0)
    sample_weights = build_balanced_sampler_weights(ae1_tr_cids, ae1_tr_tgts, id_tr_tgts, ae1_share=0.50)
    sampler = WeightedRandomSampler(sample_weights, num_samples=int(args.samples_per_epoch), replacement=True)

    train_ds = PairedClothingDataset(
        tr_imgs,
        tr_tgts,
        fx=91.67,
        augment=True,
        paired=True,
        max_shift_px=28,
        max_abs_unorm=0.85,
        zoom_range=(0.85, 1.18),
        edge_weight=1.5,
        seed=args.seed,
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=int(args.batch_size),
        sampler=sampler,
        num_workers=int(args.num_workers),
        worker_init_fn=_worker_init_fn,
        drop_last=False,
    )

    # Clean subset of train to track clean train_loss vs val_loss honestly
    rng_sub = np.random.default_rng(args.seed + 99)
    tr_sub_idx = np.sort(rng_sub.choice(len(tr_imgs), size=min(2000, len(tr_imgs)), replace=False))
    tr_clean_loader = DataLoader(
        PairedClothingDataset(tr_imgs[tr_sub_idx], tr_tgts[tr_sub_idx], augment=False, paired=False),
        batch_size=int(args.batch_size),
        shuffle=False,
    )
    ae1_va_loader = DataLoader(PairedClothingDataset(ae1_va_imgs, ae1_va_tgts, augment=False, paired=False), batch_size=int(args.batch_size), shuffle=False)
    id_va_loader = DataLoader(PairedClothingDataset(id_va_imgs, id_va_tgts, augment=False, paired=False), batch_size=int(args.batch_size), shuffle=False)

    # 4. Initialize new XY-only 160x32 model with warm backbone & warm-started fc[:2], zeroed fc[2:]
    model = Gap8Frontnet.from_config("160x32", head_mode="unorm", dropout=float(args.dropout)).to(device)
    loaded, skipped = load_pulp_frontnet_backbone(model, args.pretrained, load_fc_if_matching=False)
    with torch.no_grad():
        model.fc.weight.data[0].copy_(stock_fp32.fc.weight.data[0])
        model.fc.weight.data[1].copy_(-stock_fp32.fc.weight.data[1] / 1.5)
        if model.fc.bias is not None and stock_fp32.fc.bias is not None:
            model.fc.bias.data[0].copy_(stock_fp32.fc.bias.data[0])
            model.fc.bias.data[1].copy_(-stock_fp32.fc.bias.data[1] / 1.5)
    _zero_unused_fc_rows(model)
    print(f"[init] Loaded {len(loaded)} backbone tensors (skipped {len(skipped)}), warm-started fc[:2], zeroed fc[2:]")

    ema_model = copy.deepcopy(model).to(device)
    _zero_unused_fc_rows(ema_model)

    optimizer = torch.optim.AdamW(model.parameters(), lr=float(args.lr), weight_decay=float(args.weight_decay))

    def _eval_loader_loss_and_xy(m: Gap8Frontnet, dl: DataLoader) -> tuple[float, dict[str, float]]:
        m.eval()
        loss_sum = 0.0
        n_tot = 0
        pxs, pys, gxs, gys = [], [], [], []
        with torch.inference_mode():
            for t1, tgt5, _ in dl:
                t1, tgt5 = t1.to(device), tgt5.to(device)
                raw = m(t1)
                loss, _ = compute_xy_only_loss(raw, tgt5, head_mode="unorm", sample_weights=None, pred_paired=None, consistency_weight=0.0)
                bs = int(t1.shape[0])
                loss_sum += float(loss.item()) * bs
                n_tot += bs
                px, py, _, _ = decode_frontnet_outputs(raw, head_mode="unorm")
                pxs.append(px.cpu().numpy())
                pys.append(py.cpu().numpy())
                gxs.append(tgt5[:, 0].cpu().numpy())
                gys.append(tgt5[:, 1].cpu().numpy())
        metrics = compute_xy_metrics(np.concatenate(pxs), np.concatenate(pys), np.concatenate(gxs), np.concatenate(gys))
        return loss_sum / max(1, n_tot), metrics

    history: list[dict[str, Any]] = []
    best_val_score = float("inf")
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    no_improve = 0
    global_step = 0
    start_epoch = 1
    fp32_done = False

    if (not args.fresh) and fp32_resume_path.exists():
        ck = torch.load(fp32_resume_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        ema_model.load_state_dict(ck["ema_model"])
        optimizer.load_state_dict(ck["optimizer"])
        history = list(ck["history"])
        best_val_score = float(ck["best_val_score"])
        best_epoch = int(ck["best_epoch"])
        best_state = ck["best_state"]
        no_improve = int(ck["no_improve"])
        global_step = int(ck["global_step"])
        start_epoch = int(ck["epoch"]) + 1
        fp32_done = bool(ck.get("fp32_done", False))
        print(f"[resume] Restored FP32 state from epoch {ck['epoch']} (best={best_epoch}, score={best_val_score:.4f}, done={fp32_done})")

    if not fp32_done:
        for epoch in range(start_epoch, int(args.epochs) + 1):
            mult = lr_multiplier_for_epoch(epoch, int(args.epochs), warmup_epochs=3, min_mult=0.05)
            cur_lr = float(args.lr) * mult
            for pg in optimizer.param_groups:
                pg["lr"] = cur_lr

            model.train()
            ep_loss_sum = 0.0
            ep_sup_sum = 0.0
            ep_cons_sum = 0.0
            ep_seen = 0
            t_ep = time.time()

            for t1, t2, tgt5, sw in train_loader:
                bs = int(t1.shape[0])
                k = max(1, bs // 3)
                xb = torch.cat([t1, t2[:k]], dim=0).to(device)
                tgt5 = tgt5.to(device)
                sw = sw.to(device)

                optimizer.zero_grad()
                pred_all = model(xb)
                loss, st = compute_xy_only_loss(
                    pred_all[:bs],
                    tgt5,
                    head_mode="unorm",
                    sample_weights=sw,
                    pred_paired=pred_all[bs:],
                    consistency_weight=float(args.consistency_weight),
                )
                loss.backward()
                _zero_unused_fc_rows(model)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
                optimizer.step()
                _zero_unused_fc_rows(model)
                global_step += 1
                eff_ema_decay = min(float(args.ema_decay), (1.0 + global_step) / (10.0 + global_step))
                _ema_update(ema_model, model, eff_ema_decay)

                ep_loss_sum += st["loss"] * bs
                ep_sup_sum += st["loss_sup"] * bs
                ep_cons_sum += st["loss_cons"] * bs
                ep_seen += bs

            tr_clean_loss, tr_clean_m = _eval_loader_loss_and_xy(ema_model, tr_clean_loader)
            ae_va_loss, ae_va_m = _eval_loader_loss_and_xy(ema_model, ae1_va_loader)
            id_va_loss, id_va_m = _eval_loader_loss_and_xy(ema_model, id_va_loader)
            val_score = 0.5 * ae_va_m["mae_xy"] + 0.5 * id_va_m["mae_xy"]
            val_comb_loss = 0.5 * ae_va_loss + 0.5 * id_va_loss

            row = {
                "epoch": epoch,
                "lr": cur_lr,
                "dt_s": round(time.time() - t_ep, 2),
                "train_total_loss": ep_loss_sum / max(1, ep_seen),
                "train_sup_loss": ep_sup_sum / max(1, ep_seen),
                "train_cons_loss": ep_cons_sum / max(1, ep_seen),
                "train_clean_loss": tr_clean_loss,
                "train_clean_mae_xy": tr_clean_m["mae_xy"],
                "ae1_val_loss": ae_va_loss,
                "ae1_val_mae_xy": ae_va_m["mae_xy"],
                "ae1_val_corr_x": ae_va_m["corr_x"],
                "ae1_val_corr_y": ae_va_m["corr_y"],
                "idsia_val_loss": id_va_loss,
                "idsia_val_mae_xy": id_va_m["mae_xy"],
                "idsia_val_corr_x": id_va_m["corr_x"],
                "idsia_val_corr_y": id_va_m["corr_y"],
                "val_combined_loss": val_comb_loss,
                "val_score": val_score,
            }
            history.append(row)

            improved = val_score < (best_val_score - 1e-4)
            if improved:
                best_val_score = val_score
                best_epoch = epoch
                best_state = {k_: v_.detach().cpu().clone() for k_, v_ in ema_model.state_dict().items()}
                no_improve = 0
            elif epoch >= 8:
                no_improve += 1

            print(
                f"[ep {epoch:02d}/{args.epochs:02d} {row['dt_s']:4.1f}s lr={cur_lr:.1e}] "
                f"tr_sup={row['train_sup_loss']:.3f} cln_xy={row['train_clean_mae_xy']:.3f} | "
                f"AE1_val={ae_va_m['mae_xy']:.3f}(rx={ae_va_m['corr_x']:+.3f},ry={ae_va_m['corr_y']:+.3f}) | "
                f"ID_val={id_va_m['mae_xy']:.3f}(rx={id_va_m['corr_x']:+.3f},ry={id_va_m['corr_y']:+.3f}) | "
                f"score={val_score:.4f}{'*' if improved else ''}"
            )

            hit_early_stop = (epoch >= 8 and no_improve >= int(args.patience))
            is_last_ep = (epoch == int(args.epochs)) or hit_early_stop
            _atomic_torch_save(
                {
                    "epoch": epoch,
                    "fp32_done": is_last_ep,
                    "model": model.state_dict(),
                    "ema_model": ema_model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "history": history,
                    "best_val_score": best_val_score,
                    "best_epoch": best_epoch,
                    "best_state": best_state,
                    "no_improve": no_improve,
                    "global_step": global_step,
                },
                fp32_resume_path,
            )

            if hit_early_stop:
                print(f"[early-stop] No val improvement >=1e-4 for {args.patience} epochs; stopping at epoch {epoch} (best={best_epoch})")
                break

    if best_state is None:
        raise RuntimeError("No best checkpoint saved during training")

    rng_bn = np.random.default_rng(args.seed + 55)
    ae_bn_idx = np.sort(rng_bn.choice(len(ae1_tr_imgs), size=min(1500, len(ae1_tr_imgs)), replace=False))
    id_bn_idx = np.sort(rng_bn.choice(len(id_tr_imgs), size=min(1500, len(id_tr_imgs)), replace=False))
    bn_cal_imgs = np.concatenate([ae1_tr_imgs[ae_bn_idx], id_tr_imgs[id_bn_idx]], axis=0)

    def _guarded_recalibrate_bn(m: Gap8Frontnet, bn_seed: int, tag: str) -> None:
        pre_score = 0.5 * _eval_loader_loss_and_xy(m, ae1_va_loader)[1]["mae_xy"] + 0.5 * _eval_loader_loss_and_xy(m, id_va_loader)[1]["mae_xy"]
        pre_state = {k_: v_.detach().cpu().clone() for k_, v_ in m.state_dict().items()}
        _recalibrate_bn(m, bn_cal_imgs, device, max_samples=len(bn_cal_imgs), batch_size=int(args.batch_size), seed=bn_seed)
        _zero_unused_fc_rows(m)
        post_score = 0.5 * _eval_loader_loss_and_xy(m, ae1_va_loader)[1]["mae_xy"] + 0.5 * _eval_loader_loss_and_xy(m, id_va_loader)[1]["mae_xy"]
        if post_score > pre_score:
            m.load_state_dict(pre_state)
            _zero_unused_fc_rows(m)
            print(f"[bn-{tag}] Keeping pre-recal BN (post={post_score:.4f}m > pre={pre_score:.4f}m)")
        else:
            print(f"[bn-{tag}] Accepted 50/50 BN recal (post={post_score:.4f}m <= pre={pre_score:.4f}m)")

    best_fp32 = Gap8Frontnet.from_config("160x32", head_mode="unorm", dropout=float(args.dropout)).to(device)
    best_fp32.load_state_dict(best_state)
    _zero_unused_fc_rows(best_fp32)
    _guarded_recalibrate_bn(best_fp32, args.seed, "fp32")

    # Combined validation set for PTQ vs QAT DORY-HEX selection
    comb_va_imgs = np.concatenate([ae1_va_imgs, id_va_imgs], axis=0)
    comb_va_tgts = np.concatenate([ae1_va_tgts, id_va_tgts], axis=0)
    calib_loader = make_calib_loader(tr_imgs, tr_tgts, batch_size=int(args.batch_size), max_samples=4000, seed=args.seed)
    ptq_alphas = calibrate_act_alphas(best_fp32, calib_loader, device=device, percentile=99.9)

    with tempfile.TemporaryDirectory() as tmp_dory_str:
        tmp_ptq_dir = Path(tmp_dory_str) / "ptq"
        export_gap8_dory_160x32(best_fp32, ptq_alphas, out_dir=tmp_ptq_dir, golden_input_u8=ae1_va_imgs[0])
        ptq_ae_px, ptq_ae_py = predict_dory_hex(tmp_ptq_dir, ae1_va_imgs, "unorm", batch_size=64)
        ptq_id_px, ptq_id_py = predict_dory_hex(tmp_ptq_dir, id_va_imgs, "unorm", batch_size=64)
        ptq_score = 0.5 * compute_xy_metrics(ptq_ae_px, ptq_ae_py, ae1_va_tgts[:, 0], ae1_va_tgts[:, 1])["mae_xy"] + \
                    0.5 * compute_xy_metrics(ptq_id_px, ptq_id_py, id_va_tgts[:, 0], id_va_tgts[:, 1])["mae_xy"]
    print(f"[ptq] DORY-HEX balanced val score = {ptq_score:.4f}m")

    # 5. INT8 QAT fine-tuning candidate
    final_model = copy.deepcopy(best_fp32).to(device)
    final_alphas = ptq_alphas
    selected_quant_mode = "PTQ"
    qat_score = float("inf")

    if int(args.qat_epochs) > 0:
        qat_model = copy.deepcopy(best_fp32).to(device)
        qat_opt = torch.optim.AdamW(qat_model.parameters(), lr=float(args.qat_lr), weight_decay=float(args.weight_decay))
        qat_ds = PairedClothingDataset(
            tr_imgs,
            tr_tgts,
            fx=91.67,
            augment=True,
            paired=True,
            max_shift_px=24,
            max_abs_unorm=0.85,
            zoom_range=(0.88, 1.14),
            edge_weight=1.5,
            seed=args.seed + 777,
        )
        qat_sampler = WeightedRandomSampler(sample_weights, num_samples=min(14000, int(args.samples_per_epoch)), replacement=True)
        qat_loader = DataLoader(
            qat_ds,
            batch_size=int(args.batch_size),
            sampler=qat_sampler,
            num_workers=int(args.num_workers),
            worker_init_fn=_worker_init_fn,
        )
        qat_alphas = dict(ptq_alphas)
        best_qat_score = float("inf")
        best_qat_state = None
        q_start = 1

        if (not args.fresh) and qat_resume_path.exists():
            qck = torch.load(qat_resume_path, map_location=device, weights_only=False)
            qat_model.load_state_dict(qck["qat_model"])
            qat_opt.load_state_dict(qck["qat_opt"])
            best_qat_score = float(qck["best_qat_score"])
            best_qat_state = qck["best_qat_state"]
            qat_alphas = dict(qck["qat_alphas"])
            q_start = int(qck["q_ep"]) + 1
            print(f"[resume-qat] Restored QAT state from epoch {qck['q_ep']} (best_score={best_qat_score:.4f})")

        for q_ep in range(q_start, int(args.qat_epochs) + 1):
            qat_model.train()
            for t1, t2, tgt5, sw in qat_loader:
                bs = int(t1.shape[0])
                k = max(1, bs // 3)
                xb = torch.cat([t1, t2[:k]], dim=0).to(device)
                tgt5 = tgt5.to(device)
                sw = sw.to(device)

                qat_opt.zero_grad()
                raw = forward_int8_sim(qat_model, xb, qat_alphas, w_bits=8, a_bits=8)
                loss, _ = compute_xy_only_loss(
                    raw[:bs], tgt5, head_mode="unorm", sample_weights=sw, pred_paired=raw[bs:], consistency_weight=float(args.consistency_weight)
                )
                loss.backward()
                _zero_unused_fc_rows(qat_model)
                torch.nn.utils.clip_grad_norm_(qat_model.parameters(), max_norm=2.0)
                qat_opt.step()
                _zero_unused_fc_rows(qat_model)

            qat_model.eval()
            with torch.inference_mode():
                # Evaluate INT8 sim on val
                def _eval_int8_val(va_im: np.ndarray, va_tg: np.ndarray) -> float:
                    pxl, pyl = [], []
                    for i in range(0, len(va_im), int(args.batch_size)):
                        xb = torch.from_numpy(va_im[i : i + int(args.batch_size)].astype(np.float32)).unsqueeze(1).to(device)
                        rw = forward_int8_sim(qat_model, xb, qat_alphas, w_bits=8, a_bits=8)
                        px_, py_, _, _ = decode_frontnet_outputs(rw, head_mode="unorm")
                        pxl.append(px_.cpu().numpy())
                        pyl.append(py_.cpu().numpy())
                    return compute_xy_metrics(np.concatenate(pxl), np.concatenate(pyl), va_tg[:, 0], va_tg[:, 1])["mae_xy"]

                qs = 0.5 * _eval_int8_val(ae1_va_imgs, ae1_va_tgts) + 0.5 * _eval_int8_val(id_va_imgs, id_va_tgts)
            print(f"[qat {q_ep:02d}/{args.qat_epochs:02d}] int8_sim val score = {qs:.4f}m")
            if qs < best_qat_score:
                best_qat_score = qs
                best_qat_state = {k_: v_.detach().cpu().clone() for k_, v_ in qat_model.state_dict().items()}
            _atomic_torch_save(
                {
                    "q_ep": q_ep,
                    "qat_model": qat_model.state_dict(),
                    "qat_opt": qat_opt.state_dict(),
                    "best_qat_score": best_qat_score,
                    "best_qat_state": best_qat_state,
                    "qat_alphas": qat_alphas,
                },
                qat_resume_path,
            )

        if best_qat_state is not None:
            qat_model.load_state_dict(best_qat_state)
            _zero_unused_fc_rows(qat_model)
            _guarded_recalibrate_bn(qat_model, args.seed + 1, "qat")
            qat_alphas_recal = calibrate_act_alphas(qat_model, calib_loader, device=device, percentile=99.9)
            with tempfile.TemporaryDirectory() as tmp_dory_str:
                tmp_qat_dir = Path(tmp_dory_str) / "qat"
                export_gap8_dory_160x32(qat_model, qat_alphas_recal, out_dir=tmp_qat_dir, golden_input_u8=ae1_va_imgs[0])
                q_ae_px, q_ae_py = predict_dory_hex(tmp_qat_dir, ae1_va_imgs, "unorm", batch_size=64)
                q_id_px, q_id_py = predict_dory_hex(tmp_qat_dir, id_va_imgs, "unorm", batch_size=64)
                qat_score = 0.5 * compute_xy_metrics(q_ae_px, q_ae_py, ae1_va_tgts[:, 0], ae1_va_tgts[:, 1])["mae_xy"] + \
                            0.5 * compute_xy_metrics(q_id_px, q_id_py, id_va_tgts[:, 0], id_va_tgts[:, 1])["mae_xy"]
            print(f"[qat] DORY-HEX balanced val score = {qat_score:.4f}m (vs PTQ {ptq_score:.4f}m)")
            if qat_score < ptq_score - 1e-4:
                final_model = qat_model
                final_alphas = qat_alphas_recal
                selected_quant_mode = "QAT"

    _zero_unused_fc_rows(final_model)

    # 6. Export final checkpoint, PULP checkpoint, postprocess header, and DORY-HEX C files
    dory_dir = Path(args.dory_dir)
    if dory_dir.exists():
        shutil.rmtree(dory_dir)
    dory_summary = export_gap8_dory_160x32(
        model=final_model,
        act_alphas=final_alphas,
        out_dir=dory_dir,
        golden_input_u8=ae1_te_imgs[0],
    )
    fw_dory_dir_str = str(args.firmware_dory_dir).strip()
    if fw_dory_dir_str:
        fw_dory_dir = Path(fw_dory_dir_str)
        if fw_dory_dir.exists():
            shutil.rmtree(fw_dory_dir)
        fw_dory_dir.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(dory_dir, fw_dory_dir)
        print(f"[export] Copied DORY firmware network -> {fw_dory_dir}")
    print(
        f"[export] DORY C/.hex exported -> {dory_dir} "
        f"(total_weight_bytes={dory_summary['total_weight_bytes']} B, "
        f"max_abs_diff={dory_summary['max_abs_diff_vs_fp32']:.6f})"
    )

    ckpt_path = Path(args.ckpt_path)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    pulp_path = ckpt_path.with_name(f"{ckpt_path.stem}.pulp_frontnet.pt")
    export_pulp_frontnet_checkpoint(final_model, epoch=best_epoch, out_path=pulp_path)
    header_path = ckpt_path.with_name(f"{ckpt_path.stem}_gap8_postprocess.h")
    generate_gap8_postprocess_header(head_mode="unorm", out_path=header_path)

    # 7. Benchmark New XY FP32 (EMA) & New XY INT8 DORY across all test sets & clothing splits
    new_fp32_ae_px, new_fp32_ae_py = predict_fp32(best_fp32, ae1_te_imgs, "unorm", device, batch_size=int(args.batch_size))
    new_fp32_st_px, new_fp32_st_py = predict_fp32(best_fp32, st_te_imgs, "unorm", device, batch_size=int(args.batch_size))
    new_fp32_results = {
        "ae1_test": compute_xy_metrics(new_fp32_ae_px, new_fp32_ae_py, ae1_te_tgts[:, 0], ae1_te_tgts[:, 1]),
        "strangers_test": compute_xy_metrics(new_fp32_st_px, new_fp32_st_py, st_te_tgts[:, 0], st_te_tgts[:, 1]),
        "combined_test": compute_xy_metrics(
            np.concatenate([new_fp32_ae_px, new_fp32_st_px]),
            np.concatenate([new_fp32_ae_py, new_fp32_st_py]),
            comb_te_tgts[:, 0],
            comb_te_tgts[:, 1],
        ),
    }

    px_new_ae_d, py_new_ae_d = predict_dory_hex(dory_dir, ae1_te_imgs, "unorm")
    px_new_st_d, py_new_st_d = predict_dory_hex(dory_dir, st_te_imgs, "unorm")
    ae1_new_dory_preds = (px_new_ae_d, py_new_ae_d)
    st_new_dory_preds = (px_new_st_d, py_new_st_d)
    new_dory_results = {
        "ae1_test": compute_xy_metrics(px_new_ae_d, py_new_ae_d, ae1_te_tgts[:, 0], ae1_te_tgts[:, 1]),
        "strangers_test": compute_xy_metrics(px_new_st_d, py_new_st_d, st_te_tgts[:, 0], st_te_tgts[:, 1]),
        "combined_test": compute_xy_metrics(
            np.concatenate([px_new_ae_d, px_new_st_d]),
            np.concatenate([py_new_ae_d, py_new_st_d]),
            comb_te_tgts[:, 0],
            comb_te_tgts[:, 1],
        ),
    }

    # Cross-check evaluate_dory_hex_dataset parity
    dory_hex_verify = evaluate_dory_hex_dataset(dory_dir, ae1_te_imgs[:128], ae1_te_tgts[:128], head_mode="unorm", batch_size=64)

    new_dory_per_clip: dict[str, dict[str, float]] = {}
    for cid, cname in enumerate(ae1_clip_names):
        m = ae1_te_cids == cid
        new_dory_per_clip[cname] = compute_xy_metrics(
            ae1_new_dory_preds[0][m], ae1_new_dory_preds[1][m], ae1_te_tgts[m, 0], ae1_te_tgts[m, 1]
        )

    stock_dory_results["per_clip"] = stock_dory_per_clip
    new_dory_results["per_clip"] = new_dory_per_clip

    ckpt_payload = {
        "model_state_dict": final_model.state_dict(),
        "fp32_ema_state_dict": best_fp32.state_dict(),
        "config_name": "160x32",
        "head_mode": "unorm",
        "xy_only": True,
        "camera_fx": 91.67,
        "camera_cx": 79.5,
        "act_alphas": final_alphas,
        "w_bits": 8,
        "a_bits": 8,
        "best_epoch": int(best_epoch),
        "selected_quant_mode": selected_quant_mode,
        "dory_dir": str(dory_dir),
    }
    torch.save(ckpt_payload, ckpt_path)

    # 8. Plots & Reports
    plot_training_curves(history, best_epoch, out_dir / "fig1_training_curves.png")
    plot_scatter_comparison(
        ae1_gt=ae1_te_tgts,
        ae1_stock=ae1_stock_dory_preds,
        ae1_new=ae1_new_dory_preds,
        strangers_gt=st_te_tgts,
        strangers_stock=st_stock_dory_preds,
        strangers_new=st_new_dory_preds,
        out_path=out_dir / "fig2_scatter_x_y_comparison.png",
    )
    plot_clothing_and_regime_bars(
        per_clip_stock=stock_dory_per_clip,
        per_clip_new=new_dory_per_clip,
        suite_stock=stock_dory_results,
        suite_new=new_dory_results,
        out_path=out_dir / "fig3_clothing_and_regime_bars.png",
    )

    summary = {
        "config": vars(args),
        "elapsed_s": round(time.time() - t_start, 2),
        "data": {
            "ae1_per_clip": ae1_split["per_clip_counts"],
            "idsia_train_total": len(idsia_train_clip.images),
            "idsia_train_split_tr": len(id_tr_imgs),
            "idsia_train_split_va": len(id_va_imgs),
            "strangers_total": len(st_te_imgs),
        },
        "training": {
            "epochs_run": len(history),
            "best_epoch": best_epoch,
            "best_val_score": best_val_score,
            "ptq_val_score": ptq_score,
            "qat_val_score": qat_score,
            "selected_quant_mode": selected_quant_mode,
        },
        "export": {
            "ckpt_path": str(ckpt_path),
            "pulp_path": str(pulp_path),
            "header_path": str(header_path),
            "dory_dir": str(dory_dir),
            "firmware_dory_dir": fw_dory_dir_str,
            "weights_bin_bytes": int(dory_summary["total_weight_bytes"]),
            "golden_max_abs_diff": float(dory_summary["max_abs_diff_vs_fp32"]),
            "dory_hex_verify_128": dory_hex_verify,
        },
        "results": {
            "stock_fp32": stock_fp32_results,
            "stock_dory": stock_dory_results,
            "new_fp32": new_fp32_results,
            "new_dory": new_dory_results,
        },
    }
    (out_dir / "training_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    (out_dir / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    write_benchmark_report(summary, out_dir)
    for tmp_p in (fp32_resume_path, qat_resume_path, stock_cache_path):
        tmp_p.unlink(missing_ok=True)

    print(
        f"\n[DONE in {summary['elapsed_s']:.1f}s] Report -> {out_dir / 'report.md'}\n"
        f"  AE1_20%:   Stock INT8 MAE_xy={stock_dory_results['ae1_test']['mae_xy']:.3f}m -> New INT8 MAE_xy={new_dory_results['ae1_test']['mae_xy']:.3f}m\n"
        f"  Strangers: Stock INT8 MAE_xy={stock_dory_results['strangers_test']['mae_xy']:.3f}m -> New INT8 MAE_xy={new_dory_results['strangers_test']['mae_xy']:.3f}m\n"
        f"  Combined:  Stock INT8 MAE_xy={stock_dory_results['combined_test']['mae_xy']:.3f}m -> New INT8 MAE_xy={new_dory_results['combined_test']['mae_xy']:.3f}m"
    )
    return summary


if __name__ == "__main__":
    main()
