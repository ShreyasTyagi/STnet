"""Metrics, diagnostics, plotting, and Go/Yellow/Red Gate evaluation for the Two-Model Frame Check."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Optional

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from offload.geometry import enhance_grayscale, wrap_angle_rad
from offload.kalman import (
    allan_first_diff_variance,
    run_kf_on_series,
    simulate_naive_delay,
)


def _ang_diff_series(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    out = np.full(a.shape, np.nan, dtype=np.float64)
    mask = np.isfinite(a) & np.isfinite(b)
    for i in np.where(mask)[0]:
        out[i] = wrap_angle_rad(float(a[i]) - float(b[i]))
    return out


def _err_stats(pred: np.ndarray, gt: np.ndarray) -> dict[str, float]:
    mask = np.isfinite(pred) & np.isfinite(gt)
    if not np.any(mask):
        return {
            "n": 0,
            "bias": float("nan"),
            "mae": float("nan"),
            "rmse": float("nan"),
            "std": float("nan"),
            "allan_std": float("nan"),
            "var_static": float("nan"),
            "var_allan": float("nan"),
        }
    err = pred[mask] - gt[mask]
    std = float(np.std(pred[mask], ddof=1)) if np.sum(mask) > 1 else 0.0
    allan_var = allan_first_diff_variance(pred[mask])
    allan_std = float(math.sqrt(allan_var)) if math.isfinite(allan_var) else float("nan")
    return {
        "n": int(np.sum(mask)),
        "bias": float(np.mean(err)),
        "mae": float(np.mean(np.abs(err))),
        "rmse": float(math.sqrt(np.mean(err * err))),
        "std": std,
        "allan_std": allan_std,
        "var_static": float(std * std),
        "var_allan": allan_var,
    }


def _ensure_kf_columns(df: pd.DataFrame, srv_r_xx: float = 0.0025) -> pd.DataFrame:
    """Compute gap8_kf_* and srv_kf_* columns via 1:1 Frontnet KF if missing or all-NaN."""
    has_gkf = (
        all(c in df.columns for c in ("gap8_kf_x", "gap8_kf_y", "gap8_kf_phi"))
        and bool(df["gap8_kf_x"].notna().any())
    )
    has_skf = (
        all(c in df.columns for c in ("srv_kf_x", "srv_kf_y", "srv_kf_phi"))
        and bool(df["srv_kf_x"].notna().any())
    )
    if has_gkf and has_skf:
        return df

    out = df.copy()
    ts = out["host_rx_ts_s"].to_numpy(dtype=np.float64)
    if not has_gkf:
        gz = out["gap8_z"].to_numpy(dtype=np.float64) if "gap8_z" in out.columns else None
        gkf = run_kf_on_series(
            ts,
            out["gap8_x"].to_numpy(dtype=np.float64),
            out["gap8_y"].to_numpy(dtype=np.float64),
            zs=gz,
            phis=out["gap8_phi"].to_numpy(dtype=np.float64),
        )
        out["gap8_kf_x"] = gkf["x"]
        out["gap8_kf_y"] = gkf["y"]
        out["gap8_kf_phi"] = gkf["phi"]
    if not has_skf:
        det = out["srv_detected"].to_numpy(dtype=bool)
        sz = out["srv_z"].to_numpy(dtype=np.float64) if "srv_z" in out.columns else None
        skf = run_kf_on_series(
            ts,
            out["srv_x"].to_numpy(dtype=np.float64),
            out["srv_y"].to_numpy(dtype=np.float64),
            zs=sz,
            phis=out["srv_phi"].to_numpy(dtype=np.float64),
            valid=det,
            r_xx_xy=srv_r_xx,
        )
        out["srv_kf_x"] = skf["x"]
        out["srv_kf_y"] = skf["y"]
        out["srv_kf_phi"] = skf["phi"]
    return out


def compute_static_table(df_static: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Compute per-spot and overall Part A static accuracy, jitter (R_loc vs R_srv), and latency."""
    if "spot_label" not in df_static.columns:
        df_static = df_static.copy()
        df_static["spot_label"] = df_static.apply(
            lambda r: f"({r['gt_x']:.2f}, {r['gt_y']:.2f})", axis=1
        )

    rows: list[dict[str, Any]] = []
    enriched_groups: list[pd.DataFrame] = []
    for label, grp in df_static.groupby("spot_label", sort=False):
        grp = _ensure_kf_columns(grp)
        enriched_groups.append(grp)
        gt_x = grp["gt_x"].to_numpy(dtype=np.float64)
        gt_y = grp["gt_y"].to_numpy(dtype=np.float64)
        gt_phi = (
            grp["gt_phi"].to_numpy(dtype=np.float64)
            if "gt_phi" in grp.columns
            else np.full(len(grp), np.nan)
        )

        gx = grp["gap8_x"].to_numpy(dtype=np.float64)
        gy = grp["gap8_y"].to_numpy(dtype=np.float64)
        gphi = grp["gap8_phi"].to_numpy(dtype=np.float64)
        gkfx = grp["gap8_kf_x"].to_numpy(dtype=np.float64)
        gkfy = grp["gap8_kf_y"].to_numpy(dtype=np.float64)

        det = grp["srv_detected"].to_numpy(dtype=bool)
        sx = np.where(det, grp["srv_x"].to_numpy(dtype=np.float64), np.nan)
        sy = np.where(det, grp["srv_y"].to_numpy(dtype=np.float64), np.nan)
        sphi = np.where(det, grp["srv_phi"].to_numpy(dtype=np.float64), np.nan)
        skfx = grp["srv_kf_x"].to_numpy(dtype=np.float64)
        skfy = grp["srv_kf_y"].to_numpy(dtype=np.float64)
        inf_ms = grp["srv_infer_ms"].to_numpy(dtype=np.float64)
        inf_ms_valid = inf_ms[np.isfinite(inf_ms)]

        g_sx = _err_stats(gx, gt_x)
        g_sy = _err_stats(gy, gt_y)
        gkf_sx = _err_stats(gkfx, gt_x)
        gkf_sy = _err_stats(gkfy, gt_y)
        s_sx = _err_stats(sx, gt_x)
        s_sy = _err_stats(sy, gt_y)
        skf_sx = _err_stats(skfx, gt_x)
        skf_sy = _err_stats(skfy, gt_y)

        g_xy_err = np.hypot(gx - gt_x, gy - gt_y)
        gkf_xy_err = np.hypot(gkfx - gt_x, gkfy - gt_y)
        s_xy_err = np.hypot(sx - gt_x, sy - gt_y)
        skf_xy_err = np.hypot(skfx - gt_x, skfy - gt_y)
        g_phi_err = np.abs(_ang_diff_series(gphi, gt_phi))
        s_phi_err = np.abs(_ang_diff_series(sphi, gt_phi))

        rows.append(
            {
                "spot_label": str(label),
                "n_frames": int(len(grp)),
                "gt_x": float(np.nanmean(gt_x)),
                "gt_y": float(np.nanmean(gt_y)),
                "gt_phi_deg": float(np.degrees(np.nanmean(gt_phi))) if np.any(np.isfinite(gt_phi)) else float("nan"),
                "gap8_bias_x_m": g_sx["bias"],
                "gap8_bias_y_m": g_sy["bias"],
                "gap8_mae_x_m": g_sx["mae"],
                "gap8_mae_y_m": g_sy["mae"],
                "gap8_mae_xy_m": float(np.nanmean(g_xy_err)),
                "gap8_std_x_m": g_sx["std"],
                "gap8_std_y_m": g_sy["std"],
                "gap8_allan_std_x_m": g_sx["allan_std"],
                "gap8_allan_std_y_m": g_sy["allan_std"],
                "gap8_kf_mae_xy_m": float(np.nanmean(gkf_xy_err)) if np.any(np.isfinite(gkf_xy_err)) else float("nan"),
                "gap8_kf_std_x_m": gkf_sx["std"],
                "gap8_kf_std_y_m": gkf_sy["std"],
                "gap8_phi_mae_deg": float(np.degrees(np.nanmean(g_phi_err))) if np.any(np.isfinite(g_phi_err)) else float("nan"),
                "srv_det_rate_pct": float(np.mean(det) * 100.0),
                "srv_bias_x_m": s_sx["bias"],
                "srv_bias_y_m": s_sy["bias"],
                "srv_mae_x_m": s_sx["mae"],
                "srv_mae_y_m": s_sy["mae"],
                "srv_mae_xy_m": float(np.nanmean(s_xy_err)) if np.any(np.isfinite(s_xy_err)) else float("nan"),
                "srv_std_x_m": s_sx["std"],
                "srv_std_y_m": s_sy["std"],
                "srv_allan_std_x_m": s_sx["allan_std"],
                "srv_allan_std_y_m": s_sy["allan_std"],
                "srv_kf_mae_xy_m": float(np.nanmean(skf_xy_err)) if np.any(np.isfinite(skf_xy_err)) else float("nan"),
                "srv_kf_std_x_m": skf_sx["std"],
                "srv_kf_std_y_m": skf_sy["std"],
                "srv_phi_mae_deg": float(np.degrees(np.nanmean(s_phi_err))) if np.any(np.isfinite(s_phi_err)) else float("nan"),
                "srv_infer_median_ms": float(np.median(inf_ms_valid)) if inf_ms_valid.size else float("nan"),
                "srv_infer_p95_ms": float(np.percentile(inf_ms_valid, 95)) if inf_ms_valid.size else float("nan"),
            }
        )

    table = pd.DataFrame(rows)
    df_all = pd.concat(enriched_groups, ignore_index=True) if enriched_groups else df_static

    # Empirical noise covariances (median static variance across spots, plus Allan variance)
    def _med_var(col_std: str) -> float:
        vals = table[col_std].to_numpy(dtype=np.float64)
        vals = vals[np.isfinite(vals)]
        return float(np.median(vals * vals)) if vals.size else float("nan")

    det_all = df_all["srv_detected"].to_numpy(dtype=bool)
    inf_all = df_all["srv_infer_ms"].to_numpy(dtype=np.float64)
    inf_all = inf_all[np.isfinite(inf_all)]

    summary = {
        "n_spots": int(len(table)),
        "n_frames": int(len(df_all)),
        "gap8_overall_mae_xy_m": float(
            np.nanmean(
                np.hypot(
                    df_all["gap8_x"].to_numpy(dtype=np.float64) - df_all["gt_x"].to_numpy(dtype=np.float64),
                    df_all["gap8_y"].to_numpy(dtype=np.float64) - df_all["gt_y"].to_numpy(dtype=np.float64),
                )
            )
        ),
        "gap8_kf_overall_mae_xy_m": float(
            np.nanmean(
                np.hypot(
                    df_all["gap8_kf_x"].to_numpy(dtype=np.float64) - df_all["gt_x"].to_numpy(dtype=np.float64),
                    df_all["gap8_kf_y"].to_numpy(dtype=np.float64) - df_all["gt_y"].to_numpy(dtype=np.float64),
                )
            )
        ),
        "srv_overall_mae_xy_m": float(
            np.nanmean(
                np.hypot(
                    np.where(det_all, df_all["srv_x"].to_numpy(dtype=np.float64), np.nan)
                    - df_all["gt_x"].to_numpy(dtype=np.float64),
                    np.where(det_all, df_all["srv_y"].to_numpy(dtype=np.float64), np.nan)
                    - df_all["gt_y"].to_numpy(dtype=np.float64),
                )
            )
        )
        if np.any(det_all)
        else float("nan"),
        "srv_kf_overall_mae_xy_m": float(
            np.nanmean(
                np.hypot(
                    df_all["srv_kf_x"].to_numpy(dtype=np.float64) - df_all["gt_x"].to_numpy(dtype=np.float64),
                    df_all["srv_kf_y"].to_numpy(dtype=np.float64) - df_all["gt_y"].to_numpy(dtype=np.float64),
                )
            )
        )
        if np.any(np.isfinite(df_all["srv_kf_x"].to_numpy(dtype=np.float64)))
        else float("nan"),
        "srv_det_rate_pct": float(np.mean(det_all) * 100.0),
        "srv_median_std_x_m": float(np.nanmedian(table["srv_std_x_m"])),
        "srv_median_std_y_m": float(np.nanmedian(table["srv_std_y_m"])),
        "gap8_median_std_x_m": float(np.nanmedian(table["gap8_std_x_m"])),
        "gap8_median_std_y_m": float(np.nanmedian(table["gap8_std_y_m"])),
        "R_loc": {
            "static_var_x_m2": _med_var("gap8_std_x_m"),
            "static_var_y_m2": _med_var("gap8_std_y_m"),
            "allan_var_x_m2": _med_var("gap8_allan_std_x_m"),
            "allan_var_y_m2": _med_var("gap8_allan_std_y_m"),
        },
        "R_srv": {
            "static_var_x_m2": _med_var("srv_std_x_m"),
            "static_var_y_m2": _med_var("srv_std_y_m"),
            "allan_var_x_m2": _med_var("srv_allan_std_x_m"),
            "allan_var_y_m2": _med_var("srv_allan_std_y_m"),
        },
        "srv_infer_median_ms": float(np.median(inf_all)) if inf_all.size else float("nan"),
        "srv_infer_p95_ms": float(np.percentile(inf_all, 95)) if inf_all.size else float("nan"),
    }
    return table, summary


def compute_glitch_stats(
    df: pd.DataFrame,
    jump_thresh_m: float = 0.25,
    max_dt_s: float = 0.08,
) -> dict[str, Any]:
    """Compute frame-to-frame physically impossible jump rate (> jump_thresh_m) for GAP8, GAP8+KF, Server, Server+KF."""
    df_kf = _ensure_kf_columns(df)
    ts = df_kf["host_rx_ts_s"].to_numpy(dtype=np.float64)
    dt = np.diff(ts)
    valid_dt = np.isfinite(dt) & (dt > 0.0) & (dt <= max_dt_s)

    def _stats_for(x: np.ndarray, y: np.ndarray, mask_ok: Optional[np.ndarray] = None) -> dict[str, Any]:
        ok_pair = valid_dt & np.isfinite(x[:-1]) & np.isfinite(x[1:]) & np.isfinite(y[:-1]) & np.isfinite(y[1:])
        if mask_ok is not None:
            ok_pair = ok_pair & mask_ok[:-1] & mask_ok[1:]
        if not np.any(ok_pair):
            return {"pairs": 0, "glitch_count": 0, "glitch_rate_pct": 0.0, "burst_count": 0, "max_jump_m": 0.0, "p99_jump_m": 0.0}
        jumps = np.hypot(np.diff(x), np.diff(y))[ok_pair]
        glitches = jumps > jump_thresh_m
        # Count contiguous glitch bursts
        bursts = 0
        in_burst = False
        for g in glitches:
            if g and not in_burst:
                bursts += 1
                in_burst = True
            elif not g:
                in_burst = False
        return {
            "pairs": int(jumps.size),
            "glitch_count": int(np.sum(glitches)),
            "glitch_rate_pct": float(np.mean(glitches) * 100.0),
            "burst_count": int(bursts),
            "max_jump_m": float(np.max(jumps)),
            "p99_jump_m": float(np.percentile(jumps, 99)),
        }

    gx = df_kf["gap8_x"].to_numpy(dtype=np.float64)
    gy = df_kf["gap8_y"].to_numpy(dtype=np.float64)
    gkfx = df_kf["gap8_kf_x"].to_numpy(dtype=np.float64)
    gkfy = df_kf["gap8_kf_y"].to_numpy(dtype=np.float64)
    det = df_kf["srv_detected"].to_numpy(dtype=bool)
    sx = np.where(det, df_kf["srv_x"].to_numpy(dtype=np.float64), np.nan)
    sy = np.where(det, df_kf["srv_y"].to_numpy(dtype=np.float64), np.nan)
    skfx = df_kf["srv_kf_x"].to_numpy(dtype=np.float64)
    skfy = df_kf["srv_kf_y"].to_numpy(dtype=np.float64)

    return {
        "jump_thresh_m": float(jump_thresh_m),
        "gap8": _stats_for(gx, gy),
        "gap8_kf": _stats_for(gkfx, gkfy),
        "server": _stats_for(sx, sy, det),
        "server_kf": _stats_for(skfx, skfy),
    }


def compute_error_decoupling(
    df: pd.DataFrame,
    fail_thresh_m: float = 0.35,
) -> dict[str, Any]:
    """Compute error decoupling quadrants and stratified MAE across range, lateral offset, and speed."""
    df_kf = _ensure_kf_columns(df)
    gt_x = df_kf["gt_x"].to_numpy(dtype=np.float64)
    gt_y = df_kf["gt_y"].to_numpy(dtype=np.float64)
    gx = df_kf["gap8_x"].to_numpy(dtype=np.float64)
    gy = df_kf["gap8_y"].to_numpy(dtype=np.float64)
    gkfx = df_kf["gap8_kf_x"].to_numpy(dtype=np.float64)
    gkfy = df_kf["gap8_kf_y"].to_numpy(dtype=np.float64)
    det = df_kf["srv_detected"].to_numpy(dtype=bool)
    sx = np.where(det, df_kf["srv_x"].to_numpy(dtype=np.float64), np.nan)
    sy = np.where(det, df_kf["srv_y"].to_numpy(dtype=np.float64), np.nan)
    skfx = df_kf["srv_kf_x"].to_numpy(dtype=np.float64)
    skfy = df_kf["srv_kf_y"].to_numpy(dtype=np.float64)

    err_g = np.hypot(gx - gt_x, gy - gt_y)
    err_gkf = np.hypot(gkfx - gt_x, gkfy - gt_y)
    err_s = np.hypot(sx - gt_x, sy - gt_y)
    err_skf = np.hypot(skfx - gt_x, skfy - gt_y)
    valid = np.isfinite(gt_x) & np.isfinite(gt_y) & np.isfinite(err_g)

    # Missed server detections count as server failure in decoupling stats
    srv_fail = (~det) | (err_s > fail_thresh_m)
    gap_fail = err_g > fail_thresh_m

    def _subset_metrics(mask: np.ndarray) -> dict[str, Any]:
        m = valid & mask
        n = int(np.sum(m))
        if n == 0:
            return {
                "n": 0,
                "gap8_mae_m": float("nan"),
                "gap8_kf_mae_m": float("nan"),
                "srv_mae_m": float("nan"),
                "srv_kf_mae_m": float("nan"),
                "srv_det_pct": float("nan"),
                "mae_reduction_pct": float("nan"),
                "srv_vs_gap8_kf_mae_reduction_pct": float("nan"),
            }
        g_mae = float(np.mean(err_g[m]))
        gkf_valid = m & np.isfinite(err_gkf)
        gkf_mae = float(np.mean(err_gkf[gkf_valid])) if np.any(gkf_valid) else float("nan")
        s_valid = m & det & np.isfinite(err_s)
        s_mae = float(np.mean(err_s[s_valid])) if np.any(s_valid) else float("nan")
        skf_valid = m & np.isfinite(err_skf)
        skf_mae = float(np.mean(err_skf[skf_valid])) if np.any(skf_valid) else float("nan")
        red = ((g_mae - s_mae) / g_mae * 100.0) if (g_mae > 1e-9 and math.isfinite(s_mae)) else float("nan")
        red_kf = ((gkf_mae - s_mae) / gkf_mae * 100.0) if (math.isfinite(gkf_mae) and gkf_mae > 1e-9 and math.isfinite(s_mae)) else float("nan")
        return {
            "n": n,
            "gap8_mae_m": g_mae,
            "gap8_kf_mae_m": gkf_mae,
            "srv_mae_m": s_mae,
            "srv_kf_mae_m": skf_mae,
            "srv_det_pct": float(np.mean(det[m]) * 100.0),
            "mae_reduction_pct": red,
            "srv_vs_gap8_kf_mae_reduction_pct": red_kf,
        }

    # Estimate GT speed [m/s]
    ts = df["host_rx_ts_s"].to_numpy(dtype=np.float64)
    speed = np.zeros(len(df), dtype=np.float64)
    if len(df) >= 2:
        dt = np.diff(ts)
        disp = np.hypot(np.diff(gt_x), np.diff(gt_y))
        spd = np.where((dt > 1e-3) & np.isfinite(disp), disp / dt, np.nan)
        speed[1:] = spd
        speed[0] = spd[0] if len(spd) > 0 else 0.0

    n_val = int(np.sum(valid))
    q_gap_fail_srv_ok = int(np.sum(valid & gap_fail & (~srv_fail)))
    q_both_ok = int(np.sum(valid & (~gap_fail) & (~srv_fail)))
    q_both_fail = int(np.sum(valid & gap_fail & srv_fail))
    q_gap_ok_srv_fail = int(np.sum(valid & (~gap_fail) & srv_fail))

    hard_mask = (gt_x >= 2.2) | (np.abs(gt_y) >= 0.6)
    return {
        "fail_thresh_m": float(fail_thresh_m),
        "n_valid_gt": n_val,
        "quadrants": {
            "gap8_fail_srv_ok_pct": (q_gap_fail_srv_ok / n_val * 100.0) if n_val else 0.0,
            "both_ok_pct": (q_both_ok / n_val * 100.0) if n_val else 0.0,
            "both_fail_pct": (q_both_fail / n_val * 100.0) if n_val else 0.0,
            "gap8_ok_srv_fail_pct": (q_gap_ok_srv_fail / n_val * 100.0) if n_val else 0.0,
            "gap8_fail_srv_ok_rate_among_gap8_fails_pct": (
                q_gap_fail_srv_ok / max(1, int(np.sum(valid & gap_fail))) * 100.0
            ),
        },
        "overall": _subset_metrics(np.ones(len(df), dtype=bool)),
        "stratified": {
            "range_lt_2.0m": _subset_metrics(gt_x < 2.0),
            "range_ge_2.0m": _subset_metrics(gt_x >= 2.0),
            "range_ge_2.2m": _subset_metrics(gt_x >= 2.2),
            "lateral_lt_0.5m": _subset_metrics(np.abs(gt_y) < 0.5),
            "lateral_ge_0.5m": _subset_metrics(np.abs(gt_y) >= 0.5),
            "hard_frames": _subset_metrics(hard_mask),
            "slow_lt_0.5mps": _subset_metrics(speed < 0.5),
            "fast_ge_0.5mps": _subset_metrics(speed >= 0.5),
        },
    }


def _allan_std(arr: np.ndarray) -> float:
    vals = arr[np.isfinite(arr)]
    if vals.size < 2:
        return float("nan")
    var = allan_first_diff_variance(vals)
    return float(math.sqrt(var)) if math.isfinite(var) and var >= 0.0 else float("nan")


def _safe_pearsonr(a: np.ndarray, b: np.ndarray) -> float:
    if a.size < 3 or b.size < 3:
        return float("nan")
    sa = float(np.std(a))
    sb = float(np.std(b))
    if sa <= 1e-6 or sb <= 1e-6:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def compute_direct_comparison(df: pd.DataFrame) -> dict[str, Any]:
    """Compare GAP8 Frontnet vs. Server directly without requiring ground truth."""
    df_kf = _ensure_kf_columns(df)
    if df_kf.empty:
        return {
            "n_frames": 0,
            "n_both_valid": 0,
            "srv_det_rate_pct": 0.0,
            "srv_infer_median_ms": float("nan"),
            "srv_infer_p95_ms": float("nan"),
            "gap8_x_median_m": float("nan"),
            "gap8_x_min_m": float("nan"),
            "gap8_x_max_m": float("nan"),
            "srv_x_median_m": float("nan"),
            "srv_x_min_m": float("nan"),
            "srv_x_max_m": float("nan"),
            "gap8_allan_std_x_m": float("nan"),
            "gap8_allan_std_y_m": float("nan"),
            "gap8_kf_allan_std_x_m": float("nan"),
            "gap8_kf_allan_std_y_m": float("nan"),
            "srv_allan_std_x_m": float("nan"),
            "srv_allan_std_y_m": float("nan"),
            "srv_kf_allan_std_x_m": float("nan"),
            "srv_kf_allan_std_y_m": float("nan"),
            "diff_x_mean_m": float("nan"),
            "diff_x_mae_m": float("nan"),
            "diff_y_mean_m": float("nan"),
            "diff_y_mae_m": float("nan"),
            "diff_xy_mae_m": float("nan"),
            "diff_xy_max_m": float("nan"),
            "diff_phi_mae_deg": float("nan"),
            "corr_x": float("nan"),
            "corr_y": float("nan"),
        }

    gx = df_kf["gap8_x"].to_numpy(dtype=np.float64)
    gy = df_kf["gap8_y"].to_numpy(dtype=np.float64)
    gphi = df_kf["gap8_phi"].to_numpy(dtype=np.float64)
    gkfx = df_kf["gap8_kf_x"].to_numpy(dtype=np.float64)
    gkfy = df_kf["gap8_kf_y"].to_numpy(dtype=np.float64)

    det = df_kf["srv_detected"].to_numpy(dtype=bool)
    sx = np.where(det, df_kf["srv_x"].to_numpy(dtype=np.float64), np.nan)
    sy = np.where(det, df_kf["srv_y"].to_numpy(dtype=np.float64), np.nan)
    sphi = np.where(det, df_kf["srv_phi"].to_numpy(dtype=np.float64), np.nan)
    skfx = df_kf["srv_kf_x"].to_numpy(dtype=np.float64)
    skfy = df_kf["srv_kf_y"].to_numpy(dtype=np.float64)

    inf_ms = df_kf["srv_infer_ms"].to_numpy(dtype=np.float64)
    inf_valid = inf_ms[np.isfinite(inf_ms)]

    gx_ok = gx[np.isfinite(gx)]
    sx_ok = sx[np.isfinite(sx)]
    both = det & np.isfinite(sx) & np.isfinite(sy) & np.isfinite(gx) & np.isfinite(gy)

    if np.any(both):
        dx = sx[both] - gx[both]
        dy = sy[both] - gy[both]
        dxy = np.hypot(dx, dy)
        dphi = np.abs(_ang_diff_series(sphi[both], gphi[both]))
        diff_x_mean = float(np.mean(dx))
        diff_x_mae = float(np.mean(np.abs(dx)))
        diff_y_mean = float(np.mean(dy))
        diff_y_mae = float(np.mean(np.abs(dy)))
        diff_xy_mae = float(np.mean(dxy))
        diff_xy_max = float(np.max(dxy))
        diff_phi_mae = float(np.degrees(np.nanmean(dphi))) if np.any(np.isfinite(dphi)) else float("nan")
        corr_x = _safe_pearsonr(gx[both], sx[both])
        corr_y = _safe_pearsonr(gy[both], sy[both])
    else:
        diff_x_mean = diff_x_mae = diff_y_mean = diff_y_mae = float("nan")
        diff_xy_mae = diff_xy_max = diff_phi_mae = corr_x = corr_y = float("nan")

    return {
        "n_frames": int(len(df_kf)),
        "n_both_valid": int(np.sum(both)),
        "srv_det_rate_pct": float(np.mean(det) * 100.0),
        "srv_infer_median_ms": float(np.median(inf_valid)) if inf_valid.size else float("nan"),
        "srv_infer_p95_ms": float(np.percentile(inf_valid, 95)) if inf_valid.size else float("nan"),
        "gap8_x_median_m": float(np.median(gx_ok)) if gx_ok.size else float("nan"),
        "gap8_x_min_m": float(np.min(gx_ok)) if gx_ok.size else float("nan"),
        "gap8_x_max_m": float(np.max(gx_ok)) if gx_ok.size else float("nan"),
        "srv_x_median_m": float(np.median(sx_ok)) if sx_ok.size else float("nan"),
        "srv_x_min_m": float(np.min(sx_ok)) if sx_ok.size else float("nan"),
        "srv_x_max_m": float(np.max(sx_ok)) if sx_ok.size else float("nan"),
        "gap8_allan_std_x_m": _allan_std(gx),
        "gap8_allan_std_y_m": _allan_std(gy),
        "gap8_kf_allan_std_x_m": _allan_std(gkfx),
        "gap8_kf_allan_std_y_m": _allan_std(gkfy),
        "srv_allan_std_x_m": _allan_std(sx),
        "srv_allan_std_y_m": _allan_std(sy),
        "srv_kf_allan_std_x_m": _allan_std(skfx),
        "srv_kf_allan_std_y_m": _allan_std(skfy),
        "diff_x_mean_m": diff_x_mean,
        "diff_x_mae_m": diff_x_mae,
        "diff_y_mean_m": diff_y_mean,
        "diff_y_mae_m": diff_y_mae,
        "diff_xy_mae_m": diff_xy_mae,
        "diff_xy_max_m": diff_xy_max,
        "diff_phi_mae_deg": diff_phi_mae,
        "corr_x": corr_x,
        "corr_y": corr_y,
    }


def evaluate_go_no_go(
    static_summary: Optional[dict[str, Any]],
    decoupling: Optional[dict[str, Any]],
    glitch_stats: Optional[dict[str, Any]],
    direct_summary: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Evaluate Section 5 Green / Yellow / Red light gate criteria (or NO_GT when uncalibrated/GT-free)."""
    det_pct = float("nan")
    infer_ms = float("nan")
    std_srv = float("nan")
    overall_red_pct = float("nan")
    hard_red_pct = float("nan")
    both_fail_pct = float("nan")
    gap_glitch_pct = float("nan")
    srv_glitch_pct = float("nan")

    if static_summary:
        det_pct = static_summary.get("srv_det_rate_pct", float("nan"))
        infer_ms = static_summary.get("srv_infer_median_ms", float("nan"))
        sx = static_summary.get("srv_median_std_x_m", float("nan"))
        sy = static_summary.get("srv_median_std_y_m", float("nan"))
        if math.isfinite(sx) and math.isfinite(sy):
            std_srv = max(sx, sy)

    if direct_summary:
        if not math.isfinite(det_pct):
            det_pct = direct_summary.get("srv_det_rate_pct", float("nan"))
        if not math.isfinite(infer_ms):
            infer_ms = direct_summary.get("srv_infer_median_ms", float("nan"))

    if decoupling:
        if not math.isfinite(det_pct):
            det_pct = decoupling["overall"].get("srv_det_pct", float("nan"))
        overall_red_pct = decoupling["overall"].get("mae_reduction_pct", float("nan"))
        hard_red_pct = decoupling["stratified"]["hard_frames"].get("mae_reduction_pct", float("nan"))
        both_fail_pct = decoupling["quadrants"].get("both_fail_pct", float("nan"))

    if glitch_stats:
        gap_glitch_pct = glitch_stats["gap8"].get("glitch_rate_pct", float("nan"))
        srv_glitch_pct = glitch_stats["server"].get("glitch_rate_pct", float("nan"))

    has_gt = bool(static_summary is not None or decoupling is not None)
    checks = {
        "det_rate_gt_95pct": bool(math.isfinite(det_pct) and det_pct >= 95.0),
        "mae_reduction_overall_ge_35pct_or_hard_ge_50pct": (
            bool(
                (math.isfinite(overall_red_pct) and overall_red_pct >= 35.0)
                or (math.isfinite(hard_red_pct) and hard_red_pct >= 50.0)
            )
            if decoupling is not None
            else None
        ),
        "static_std_lt_5cm": bool(math.isfinite(std_srv) and std_srv < 0.05) if static_summary else None,
        "infer_latency_lt_50ms": bool(math.isfinite(infer_ms) and infer_ms < 50.0),
        "glitch_rate_reduced": bool(
            math.isfinite(gap_glitch_pct)
            and math.isfinite(srv_glitch_pct)
            and (srv_glitch_pct <= gap_glitch_pct * 0.5 or srv_glitch_pct < 1.0)
        )
        if glitch_stats
        else None,
    }

    if not has_gt:
        verdict = "NO_GT"
        reason = (
            "No ground truth recorded — compare time-series overlays, glitch rates, "
            "jitter (Allan std), detection rate, and frame montages directly."
        )
    elif math.isfinite(both_fail_pct) and both_fail_pct > 25.0 and (not math.isfinite(overall_red_pct) or overall_red_pct < 15.0):
        verdict = "RED"
        reason = "Both GAP8 and Server fail on >25% of frames with minimal MAE gain; check Himax exposure/blur or HIMAX_FORMAT=1 (324x244)."
    elif (
        checks["det_rate_gt_95pct"]
        and bool(checks["mae_reduction_overall_ge_35pct_or_hard_ge_50pct"])
        and (checks["static_std_lt_5cm"] is not False)
        and checks["infer_latency_lt_50ms"]
    ):
        verdict = "GREEN"
        reason = "All Go criteria met: high detection rate, >=35% MAE reduction (or >=50% on hard frames), <5 cm jitter, and <50 ms latency."
    else:
        verdict = "YELLOW"
        reason = "Pretrained RGB model did not clear every GREEN threshold on 160x160 grayscale; consider ResNet-18 fallback or latency/detector tuning."

    return {
        "verdict": verdict,
        "reason": reason,
        "metrics": {
            "det_rate_pct": det_pct,
            "overall_mae_reduction_pct": overall_red_pct,
            "hard_mae_reduction_pct": hard_red_pct,
            "static_max_std_m": std_srv,
            "infer_median_ms": infer_ms,
            "both_fail_pct": both_fail_pct,
            "gap8_glitch_rate_pct": gap_glitch_pct,
            "srv_glitch_rate_pct": srv_glitch_pct,
        },
        "checks": checks,
    }


def plot_static_diagnostics(table: pd.DataFrame, out_path: str | Path) -> Path:
    """Diagnostic 1: Part A static MAE, bias, and jitter std per floor spot (raw + KF)."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    x_idx = np.arange(len(table))
    w4 = 0.20
    w2 = 0.36

    fig, axes = plt.subplots(2, 2, figsize=(14, 8.5))
    fig.suptitle("Diagnostic 1: Static Calibration Check (GAP8 vs. Server, Raw + KF)", fontsize=13, fontweight="bold")

    ax = axes[0, 0]
    ax.bar(x_idx - 1.5 * w4, table["gap8_mae_xy_m"], w4, label="GAP8 raw", color="#d95f02")
    ax.bar(x_idx - 0.5 * w4, table["gap8_kf_mae_xy_m"], w4, label="GAP8 + KF", color="#e7298a")
    ax.bar(x_idx + 0.5 * w4, table["srv_mae_xy_m"], w4, label="Server raw", color="#1b9e77")
    ax.bar(x_idx + 1.5 * w4, table["srv_kf_mae_xy_m"], w4, label="Server + KF", color="#386cb0")
    ax.set_ylabel("XY MAE [m]")
    ax.set_title("Localization MAE per Floor Spot")
    ax.set_xticks(x_idx, table["spot_label"], rotation=25, ha="right")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(ncol=2, fontsize=8)

    ax = axes[0, 1]
    ax.bar(x_idx - w2 / 2, table["gap8_bias_x_m"], w2, label="GAP8 bias_x", color="#e6ab02")
    ax.bar(x_idx + w2 / 2, table["srv_bias_x_m"], w2, label="Server bias_x", color="#7570b3")
    ax.axhline(0.0, color="k", linewidth=0.8, linestyle="--")
    ax.set_ylabel("Forward Bias (x_pred - x_gt) [m]")
    ax.set_title("Range Depth Bias Across Distance")
    ax.set_xticks(x_idx, table["spot_label"], rotation=25, ha="right")
    ax.grid(axis="y", alpha=0.3)
    ax.legend()

    ax = axes[1, 0]
    ax.bar(x_idx - 1.5 * w4, np.maximum(table["gap8_std_x_m"], table["gap8_std_y_m"]) * 100.0, w4, label="GAP8 raw", color="#d95f02")
    ax.bar(x_idx - 0.5 * w4, np.maximum(table["gap8_kf_std_x_m"], table["gap8_kf_std_y_m"]) * 100.0, w4, label="GAP8 + KF", color="#e7298a")
    ax.bar(x_idx + 0.5 * w4, np.maximum(table["srv_std_x_m"], table["srv_std_y_m"]) * 100.0, w4, label="Server raw", color="#1b9e77")
    ax.bar(x_idx + 1.5 * w4, np.maximum(table["srv_kf_std_x_m"], table["srv_kf_std_y_m"]) * 100.0, w4, label="Server + KF", color="#386cb0")
    ax.axhline(5.0, color="r", linestyle="--", linewidth=1.0, label="5 cm target")
    ax.set_ylabel("Static Jitter std [cm]")
    ax.set_title("Empirical Sensor Jitter (R_loc vs R_srv)")
    ax.set_xticks(x_idx, table["spot_label"], rotation=25, ha="right")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(ncol=2, fontsize=8)

    ax = axes[1, 1]
    ax.bar(x_idx, table["srv_det_rate_pct"], 0.5, color="#386cb0", label="Detection rate %")
    ax.axhline(95.0, color="g", linestyle="--", linewidth=1.0, label="95% gate")
    ax.set_ylim(0, 105)
    ax.set_ylabel("Detection Rate [%]")
    ax.set_title("Server Detection Rate per Spot")
    ax.set_xticks(x_idx, table["spot_label"], rotation=25, ha="right")
    ax.grid(axis="y", alpha=0.3)
    ax.legend()

    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


def plot_dynamic_overlay(df: pd.DataFrame, clip_name: str, out_path: str | Path, naive_delay_s: float = 0.100) -> Path:
    """Diagnostic 2: Dynamic x(t) and y(t) overlay (GT, GAP8 raw, GAP8+KF, Server 0ms, Server+KF, Server+100ms)."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    df_kf = _ensure_kf_columns(df)
    ts = df_kf["host_rx_ts_s"].to_numpy(dtype=np.float64)
    t_rel = ts - ts[0]
    gt_x = df_kf["gt_x"].to_numpy(dtype=np.float64)
    gt_y = df_kf["gt_y"].to_numpy(dtype=np.float64)
    gx = df_kf["gap8_x"].to_numpy(dtype=np.float64)
    gy = df_kf["gap8_y"].to_numpy(dtype=np.float64)
    gkfx = df_kf["gap8_kf_x"].to_numpy(dtype=np.float64)
    gkfy = df_kf["gap8_kf_y"].to_numpy(dtype=np.float64)

    det = df_kf["srv_detected"].to_numpy(dtype=bool)
    sx = np.where(det, df_kf["srv_x"].to_numpy(dtype=np.float64), np.nan)
    sy = np.where(det, df_kf["srv_y"].to_numpy(dtype=np.float64), np.nan)
    skfx = df_kf["srv_kf_x"].to_numpy(dtype=np.float64)
    skfy = df_kf["srv_kf_y"].to_numpy(dtype=np.float64)

    sx_del = simulate_naive_delay(t_rel, sx, delay_s=naive_delay_s)
    sy_del = simulate_naive_delay(t_rel, sy, delay_s=naive_delay_s)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13, 8.2), sharex=True)
    fig.suptitle(f"Diagnostic 2: Dynamic Time-Series Overlay ({clip_name})", fontsize=13, fontweight="bold")

    for ax, gt_v, g_v, gkf_v, s_v, skf_v, sd_v, ylabel in (
        (ax1, gt_x, gx, gkfx, sx, skfx, sx_del, "Forward x [m]"),
        (ax2, gt_y, gy, gkfy, sy, skfy, sy_del, "Lateral y [m]"),
    ):
        if np.any(np.isfinite(gt_v)):
            ax.plot(t_rel, gt_v, color="black", linewidth=2.0, label="GT (Homography)")
        ax.plot(t_rel, g_v, color="#d95f02", alpha=0.40, linewidth=1.0, label="GAP8 raw")
        ax.plot(t_rel, gkf_v, color="#e7298a", linewidth=1.5, label="GAP8 + KF")
        ax.plot(t_rel, s_v, color="#1b9e77", alpha=0.65, linewidth=1.4, label="Server raw (0 ms)")
        ax.plot(t_rel, skf_v, color="#386cb0", linewidth=1.6, label="Server + KF (0 ms)")
        ax.plot(t_rel, sd_v, color="#7570b3", linestyle="--", linewidth=1.2, label=f"Server + {int(naive_delay_s*1000)} ms naive delay")
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.3)
        ax.legend(loc="upper right", ncol=3, fontsize=8)

    ax2.set_xlabel("Time [s]")
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


def plot_frame_montage(
    session_dir: str | Path,
    df: pd.DataFrame,
    out_path: str | Path,
    n_samples: int = 8,
) -> Optional[Path]:
    """Render a side-by-side montage of Himax frames annotated with GAP8, GAP8+KF, and Server predictions."""
    sdir = Path(session_dir)
    frames_dir = sdir / "frames_raw"
    if not frames_dir.exists() or df.empty:
        return None

    df_kf = _ensure_kf_columns(df)
    valid_indices: list[int] = []
    for i, seq_val in enumerate(df_kf["seq"].to_numpy()):
        if (frames_dir / f"{int(seq_val):05d}.png").exists():
            valid_indices.append(i)
    if not valid_indices:
        return None

    det = df_kf["srv_detected"].to_numpy(dtype=bool)
    gx = df_kf["gap8_x"].to_numpy(dtype=np.float64)
    gy = df_kf["gap8_y"].to_numpy(dtype=np.float64)
    sx = df_kf["srv_x"].to_numpy(dtype=np.float64)
    sy = df_kf["srv_y"].to_numpy(dtype=np.float64)

    n_even = max(1, min(len(valid_indices), n_samples // 2))
    det_indices = [i for i in valid_indices if det[i]]
    even_pool = det_indices if len(det_indices) >= n_even else valid_indices
    chosen: list[int] = list(
        np.unique(np.asarray(even_pool)[np.linspace(0, len(even_pool) - 1, n_even, dtype=int)])
    )

    # Second half: frames with largest GAP8-vs-Server disagreement (or largest GAP8 jump)
    disagree = np.where(
        det & np.isfinite(sx) & np.isfinite(gx),
        np.hypot(sx - gx, sy - gy),
        -1.0,
    )
    ranked_disagree = [i for i in np.argsort(-disagree) if i in valid_indices and disagree[i] >= 0.0]
    if not ranked_disagree:
        jumps = np.zeros(len(df_kf), dtype=np.float64)
        if len(df_kf) >= 2:
            jumps[1:] = np.hypot(np.diff(gx), np.diff(gy))
        ranked_disagree = [i for i in np.argsort(-np.nan_to_num(jumps, nan=-1.0)) if i in valid_indices]

    for idx in ranked_disagree:
        if len(chosen) >= min(n_samples, len(valid_indices)):
            break
        if idx not in chosen:
            chosen.append(int(idx))

    # Fill up evenly if still short
    for idx in np.asarray(valid_indices)[np.linspace(0, len(valid_indices) - 1, min(n_samples, len(valid_indices)), dtype=int)]:
        if len(chosen) >= min(n_samples, len(valid_indices)):
            break
        if int(idx) not in chosen:
            chosen.append(int(idx))

    chosen = sorted(chosen[:n_samples], key=lambda i: int(df_kf.iloc[i]["seq"]))
    ncols = min(4, max(1, len(chosen)))
    nrows = math.ceil(len(chosen) / ncols)

    fig, axes = plt.subplots(nrows, ncols, figsize=(3.6 * ncols, 4.3 * nrows))
    axes_arr = np.atleast_1d(axes).reshape(-1)
    fig.suptitle(f"Frame Montage ({sdir.name}) — dashed red line = GAP8 160x96 top crop", fontsize=12, fontweight="bold")

    for ax_i, row_idx in enumerate(chosen):
        ax = axes_arr[ax_i]
        row = df_kf.iloc[row_idx]
        seq_v = int(row["seq"])
        enh_path = sdir / "frames_enhanced" / f"{seq_v:05d}.png"
        if enh_path.exists():
            disp = cv2.imread(str(enh_path), cv2.IMREAD_GRAYSCALE)
        else:
            disp = cv2.imread(str(frames_dir / f"{seq_v:05d}.png"), cv2.IMREAD_GRAYSCALE)
        if disp is not None:
            ax.imshow(disp, cmap="gray", vmin=0, vmax=255)
            if disp.shape[0] > 96:
                ax.axhline(95.5, color="#ff4444", linestyle="--", linewidth=1.0, alpha=0.85)

        gkfx_v = float(row["gap8_kf_x"]) if pd.notna(row["gap8_kf_x"]) else float("nan")
        gkfy_v = float(row["gap8_kf_y"]) if pd.notna(row["gap8_kf_y"]) else float("nan")
        gx_v = float(row["gap8_x"]) if pd.notna(row["gap8_x"]) else float("nan")
        gy_v = float(row["gap8_y"]) if pd.notna(row["gap8_y"]) else float("nan")
        if bool(row["srv_detected"]) and pd.notna(row["srv_x"]):
            sx_v = float(row["srv_x"])
            sy_v = float(row["srv_y"])
            sc_v = float(row["score"]) if "score" in row and pd.notna(row["score"]) else float("nan")
            srv_line = f"Srv: ({sx_v:.2f},{sy_v:+.2f}) s={sc_v:.2f}"
            color = "#0b5394"
        else:
            srv_line = "Srv: MISS"
            color = "#a61c00"

        ax.set_title(
            f"seq={seq_v}\nGAP8:({gx_v:.2f},{gy_v:+.2f}) KF:({gkfx_v:.2f},{gkfy_v:+.2f})\n{srv_line}",
            fontsize=8.2,
            color=color,
        )
        ax.set_xticks([])
        ax.set_yticks([])

    for ax_i in range(len(chosen), len(axes_arr)):
        axes_arr[ax_i].axis("off")

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.subplots_adjust(left=0.02, right=0.98, top=0.84, bottom=0.03, wspace=0.08, hspace=0.38)
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


def plot_glitch_rates(glitch_stats_by_clip: dict[str, dict[str, Any]], out_path: str | Path) -> Path:
    """Diagnostic 3: Frame-to-frame jump (>0.25 m/frame) glitch rate comparison (raw + KF)."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    labels = list(glitch_stats_by_clip.keys())
    g_rates = [glitch_stats_by_clip[k]["gap8"]["glitch_rate_pct"] for k in labels]
    gkf_rates = [glitch_stats_by_clip[k]["gap8_kf"]["glitch_rate_pct"] for k in labels]
    s_rates = [glitch_stats_by_clip[k]["server"]["glitch_rate_pct"] for k in labels]
    skf_rates = [glitch_stats_by_clip[k]["server_kf"]["glitch_rate_pct"] for k in labels]

    g_max = [glitch_stats_by_clip[k]["gap8"]["max_jump_m"] for k in labels]
    gkf_max = [glitch_stats_by_clip[k]["gap8_kf"]["max_jump_m"] for k in labels]
    s_max = [glitch_stats_by_clip[k]["server"]["max_jump_m"] for k in labels]
    skf_max = [glitch_stats_by_clip[k]["server_kf"]["max_jump_m"] for k in labels]

    x_idx = np.arange(len(labels))
    w = 0.20
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.0))
    fig.suptitle("Diagnostic 3: Frame-to-Frame Instability / Ping-Pong Glitch Rate", fontsize=13, fontweight="bold")

    ax1.bar(x_idx - 1.5 * w, g_rates, w, label="GAP8 raw", color="#d95f02")
    ax1.bar(x_idx - 0.5 * w, gkf_rates, w, label="GAP8 + KF", color="#e7298a")
    ax1.bar(x_idx + 0.5 * w, s_rates, w, label="Server raw", color="#1b9e77")
    ax1.bar(x_idx + 1.5 * w, skf_rates, w, label="Server + KF", color="#386cb0")
    ax1.set_ylabel("Frames with >0.25 m jump [%]")
    ax1.set_title("Glitch Frame Percentage")
    ax1.set_xticks(x_idx, labels, rotation=20, ha="right")
    ax1.grid(axis="y", alpha=0.3)
    ax1.legend(ncol=2, fontsize=8)

    ax2.bar(x_idx - 1.5 * w, g_max, w, label="GAP8 raw", color="#d95f02")
    ax2.bar(x_idx - 0.5 * w, gkf_max, w, label="GAP8 + KF", color="#e7298a")
    ax2.bar(x_idx + 0.5 * w, s_max, w, label="Server raw", color="#1b9e77")
    ax2.bar(x_idx + 1.5 * w, skf_max, w, label="Server + KF", color="#386cb0")
    ax2.axhline(0.25, color="r", linestyle="--", linewidth=1.0, label="0.25 m threshold")
    ax2.set_ylabel("Max 33 ms Jump [m]")
    ax2.set_title("Worst Frame-to-Frame Jump")
    ax2.set_xticks(x_idx, labels, rotation=20, ha="right")
    ax2.grid(axis="y", alpha=0.3)
    ax2.legend(ncol=2, fontsize=8)

    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


def plot_error_decoupling(df: pd.DataFrame, fail_thresh_m: float, out_path: str | Path) -> Path:
    """Diagnostic 4: Error decoupling scatter |err_gap8(t)| vs |err_srv(t)| stratified by range."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    gt_x = df["gt_x"].to_numpy(dtype=np.float64)
    gt_y = df["gt_y"].to_numpy(dtype=np.float64)
    err_g = np.hypot(df["gap8_x"].to_numpy(dtype=np.float64) - gt_x, df["gap8_y"].to_numpy(dtype=np.float64) - gt_y)
    det = df["srv_detected"].to_numpy(dtype=bool)
    err_s = np.hypot(df["srv_x"].to_numpy(dtype=np.float64) - gt_x, df["srv_y"].to_numpy(dtype=np.float64) - gt_y)

    valid = np.isfinite(err_g) & det & np.isfinite(err_s)
    near = valid & (gt_x < 2.0) & (np.abs(gt_y) < 0.5)
    hard = valid & ((gt_x >= 2.0) | (np.abs(gt_y) >= 0.5))

    fig, ax = plt.subplots(figsize=(7.5, 6.8))
    ax.scatter(err_g[near], err_s[near], s=14, alpha=0.55, color="#386cb0", label="Easy (x<2.0m, |y|<0.5m)")
    ax.scatter(err_g[hard], err_s[hard], s=16, alpha=0.65, color="#d95f02", label="Hard (x>=2.0m or |y|>=0.5m)")

    lim = max(1.2, float(np.nanpercentile(np.concatenate([err_g[valid], err_s[valid]]), 99)) * 1.1) if np.any(valid) else 1.5
    ax.plot([0, lim], [0, lim], "k--", linewidth=1.0, label="y = x (equal error)")
    ax.axvline(fail_thresh_m, color="gray", linestyle=":", linewidth=1.1)
    ax.axhline(fail_thresh_m, color="gray", linestyle=":", linewidth=1.1)

    ax.text(lim * 0.62, fail_thresh_m * 0.35, "GAP8 fails,\nServer succeeds", fontsize=10, fontweight="bold", color="#1b9e77",
            bbox=dict(boxstyle="round", facecolor="#e8f8f2", edgecolor="#1b9e77"))
    ax.text(fail_thresh_m * 0.10, lim * 0.78, "GAP8 succeeds,\nServer fails", fontsize=9, color="#7570b3")
    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    ax.set_xlabel("|err_gap8(t)| [m]")
    ax.set_ylabel("|err_srv(t)| [m]")
    ax.set_title(f"Diagnostic 4: Error Decoupling (fail threshold = {fail_thresh_m:.2f} m)")
    ax.grid(alpha=0.3)
    ax.legend(loc="upper right")

    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


def plot_wifi_diagnostics(session_dir: str | Path, out_path: str | Path) -> Optional[Path]:
    """Plot 5-6 panel Wi-Fi, TCP, stream-transport, and optional Crazyradio PA link telemetry dashboard."""
    sdir = Path(session_dir)
    ping_csv = sdir / "wifi_ping.csv"
    st_csv = sdir / "wifi_station.csv"
    tcp_csv = sdir / "wifi_tcp.csv"
    nd_csv = sdir / "wifi_netdev.csv"
    frames_csv = sdir / "frames.csv"
    radio_csv = sdir / "radio_link.csv"
    if not any(p.exists() for p in (ping_csv, st_csv, tcp_csv, nd_csv, radio_csv)):
        return None

    dfp = pd.read_csv(ping_csv) if ping_csv.exists() else pd.DataFrame()
    dfs = pd.read_csv(st_csv) if st_csv.exists() else pd.DataFrame()
    dft = pd.read_csv(tcp_csv) if tcp_csv.exists() else pd.DataFrame()
    dfn = pd.read_csv(nd_csv) if nd_csv.exists() else pd.DataFrame()
    dff = pd.read_csv(frames_csv) if frames_csv.exists() else pd.DataFrame()
    dfr = pd.read_csv(radio_csv) if radio_csv.exists() else pd.DataFrame()

    has_radio = not dfr.empty and (
        ("connected" in dfr.columns and (dfr["connected"] == 1).any())
        or ("radio_link_quality_pct" in dfr.columns and dfr["radio_link_quality_pct"].notna().any())
    )
    nrows = 6 if has_radio else 5

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(nrows, 1, figsize=(12, 2.5 * nrows), sharex=True)
    fig.suptitle(f"Wi-Fi, Stream Transport & Radio Telemetry ({sdir.name})", fontsize=12, fontweight="bold")

    t0_candidates: list[float] = []
    for d in (dfp, dfs, dft, dfn, dfr):
        if not d.empty and "host_ts_s" in d.columns and d["host_ts_s"].notna().any():
            t0_candidates.append(float(d["host_ts_s"].dropna().iloc[0]))
    if not dff.empty and "host_rx_ts_s" in dff.columns and dff["host_rx_ts_s"].notna().any():
        t0_candidates.append(float(dff["host_rx_ts_s"].dropna().iloc[0]))
    if not t0_candidates:
        plt.close(fig)
        return None
    t0 = min(t0_candidates)

    # Panel 1: Latency & Jitter
    ax = axes[0]
    if not dfp.empty and "ok" in dfp.columns:
        ok = dfp[dfp["ok"] == 1]
        if not ok.empty:
            ax.plot(ok["host_ts_s"] - t0, ok["ping_ms"], marker=".", markersize=3, linewidth=1.0, label="ICMP Ping [ms]")
        if "ping_jitter_ms" in dfp.columns and dfp["ping_jitter_ms"].notna().any():
            ax.plot(dfp["host_ts_s"] - t0, dfp["ping_jitter_ms"], alpha=0.6, linewidth=0.9, label="Ping Jitter [ms]")
    if not dft.empty and "tcp_rtt_ms" in dft.columns and dft["tcp_rtt_ms"].notna().any():
        tr = dft["host_ts_s"] - t0
        ax.plot(tr, dft["tcp_rtt_ms"], linewidth=1.3, label="TCP RTT [ms]")
        if "tcp_rttvar_ms" in dft.columns and dft["tcp_rttvar_ms"].notna().any():
            ax.plot(tr, dft["tcp_rttvar_ms"], linestyle=":", linewidth=1.0, label="TCP RTTvar [ms]")
        if "minrtt_ms" in dft.columns and dft["minrtt_ms"].notna().any():
            ax.plot(tr, dft["minrtt_ms"], linestyle="--", linewidth=1.0, label="TCP MinRTT [ms]")
    if has_radio and "radio_latency_inst_ms" in dfr.columns and dfr["radio_latency_inst_ms"].notna().any():
        ax.plot(dfr["host_ts_s"] - t0, dfr["radio_latency_inst_ms"], linewidth=1.1, label="Crazyradio CRTP [ms]")
    ax.set_ylabel("Latency [ms]")
    ax.grid(alpha=0.3)
    if ax.get_legend_handles_labels()[0]:
        ax.legend(loc="upper right", ncol=3, fontsize=8)

    # Panel 2: Signal Strength (RSSI)
    ax = axes[1]
    if not dfs.empty:
        tr = dfs["host_ts_s"] - t0
        if "signal_dbm" in dfs.columns and dfs["signal_dbm"].notna().any():
            ax.plot(tr, dfs["signal_dbm"], color="#d95f02", linewidth=1.3, label="Wi-Fi RSSI [dBm]")
        if "signal_avg_dbm" in dfs.columns and dfs["signal_avg_dbm"].notna().any():
            ax.plot(tr, dfs["signal_avg_dbm"], color="#e6ab02", linestyle="--", linewidth=1.1, label="Wi-Fi Avg RSSI")
        if "signal_ant0_dbm" in dfs.columns and dfs["signal_ant0_dbm"].notna().any():
            ax.plot(tr, dfs["signal_ant0_dbm"], alpha=0.45, linewidth=0.9, label="Ant 0")
        if "signal_ant1_dbm" in dfs.columns and dfs["signal_ant1_dbm"].notna().any():
            ax.plot(tr, dfs["signal_ant1_dbm"], alpha=0.45, linewidth=0.9, label="Ant 1")
    if has_radio and "radio_uplink_rssi_dbm" in dfr.columns and dfr["radio_uplink_rssi_dbm"].notna().any():
        ax.plot(dfr["host_ts_s"] - t0, dfr["radio_uplink_rssi_dbm"], color="#7570b3", linewidth=1.1, label="Radio Uplink RSSI")
    ax.set_ylabel("RSSI [dBm]")
    ax.grid(alpha=0.3)
    if ax.get_legend_handles_labels()[0]:
        ax.legend(loc="upper right", ncol=3, fontsize=8)

    # Panel 3: PHY Bitrate & Actual Throughput
    ax = axes[2]
    if not dfs.empty:
        tr = dfs["host_ts_s"] - t0
        if "rx_bitrate_mbps" in dfs.columns and dfs["rx_bitrate_mbps"].notna().any():
            ax.plot(tr, dfs["rx_bitrate_mbps"], color="#1b9e77", label="PHY RX [Mbps]")
        if "tx_bitrate_mbps" in dfs.columns and dfs["tx_bitrate_mbps"].notna().any():
            ax.plot(tr, dfs["tx_bitrate_mbps"], color="#66a61e", linestyle="--", alpha=0.8, label="PHY TX [Mbps]")
        if "rx_mbps" in dfs.columns and dfs["rx_mbps"].notna().any():
            ax.plot(tr, dfs["rx_mbps"], color="#386cb0", label="Station RX [Mbps]")
    if not dft.empty:
        tr = dft["host_ts_s"] - t0
        if "tcp_rx_mbps" in dft.columns and dft["tcp_rx_mbps"].notna().any():
            ax.plot(tr, dft["tcp_rx_mbps"], color="#e7298a", label="TCP RX [Mbps]")
        if "delivery_rate_mbps" in dft.columns and dft["delivery_rate_mbps"].notna().any():
            ax.plot(tr, dft["delivery_rate_mbps"], color="#7570b3", linestyle=":", label="TCP Delivery [Mbps]")
    ax.set_ylabel("Rate [Mbps]")
    ax.grid(alpha=0.3)
    if ax.get_legend_handles_labels()[0]:
        ax.legend(loc="upper right", ncol=3, fontsize=8)

    # Panel 4: Queues, Stalls & Retries
    ax = axes[3]
    ax_r = ax.twinx()
    if not dfs.empty:
        tr = dfs["host_ts_s"] - t0
        if "tx_retries_per_s" in dfs.columns and dfs["tx_retries_per_s"].notna().any():
            ax.plot(tr, dfs["tx_retries_per_s"], color="#7570b3", label="TX retries/s")
        elif "tx_retries" in dfs.columns and dfs["tx_retries"].notna().any():
            ax.plot(tr, dfs["tx_retries"] - dfs["tx_retries"].iloc[0], color="#7570b3", label="TX retries delta")
        if "rx_drop_misc" in dfs.columns and dfs["rx_drop_misc"].notna().any():
            ax.plot(tr, dfs["rx_drop_misc"] - dfs["rx_drop_misc"].iloc[0], color="#e7298a", linestyle="--", label="RX drop misc delta")
        if "inactive_ms" in dfs.columns and dfs["inactive_ms"].notna().any():
            ax_r.plot(tr, dfs["inactive_ms"], color="#d95f02", alpha=0.6, label="Inactive [ms]")
    if not dft.empty:
        tr = dft["host_ts_s"] - t0
        if "lastrcv_ms" in dft.columns and dft["lastrcv_ms"].notna().any():
            ax_r.plot(tr, dft["lastrcv_ms"], color="#386cb0", alpha=0.8, label="TCP lastrcv [ms]")
        if "recv_q_bytes" in dft.columns and dft["recv_q_bytes"].notna().any():
            ax.plot(tr, dft["recv_q_bytes"] / 1024.0, color="#1b9e77", label="Recv-Q [KB]")
    ax.set_ylabel("Retries / Recv-Q")
    ax_r.set_ylabel("Stall [ms]")
    ax.grid(alpha=0.3)
    if ax.get_legend_handles_labels()[0]:
        ax.legend(loc="upper left", fontsize=8)
    if ax_r.get_legend_handles_labels()[0]:
        ax_r.legend(loc="upper right", fontsize=8)

    # Panel 5: 30 Hz Frame Transport Jitter & Drops
    ax = axes[4]
    if not dff.empty and "host_rx_ts_s" in dff.columns and "host_dt_ms" in dff.columns:
        tr = dff["host_rx_ts_s"] - t0
        ax.plot(tr, dff["host_dt_ms"], linewidth=1.0, color="#386cb0", label="Host dt [ms]")
        if "frame_jitter_ms" in dff.columns and dff["frame_jitter_ms"].notna().any():
            ax.plot(tr, dff["frame_jitter_ms"], linewidth=0.9, alpha=0.75, color="#1b9e77", label="Frame Jitter [ms]")
        if "dropped_since_prev" in dff.columns:
            drops = dff["dropped_since_prev"].fillna(0)
            drop_pts = drops[drops > 0]
            if not drop_pts.empty:
                ax.scatter(tr.loc[drop_pts.index], dff.loc[drop_pts.index, "host_dt_ms"], color="red", s=22, zorder=5, label="Dropped ID")
        ax.axhline(33.33, color="gray", linestyle="--", linewidth=0.8, alpha=0.7)
    ax.set_ylabel("Frame dt [ms]")
    ax.grid(alpha=0.3)
    if ax.get_legend_handles_labels()[0]:
        ax.legend(loc="upper right", ncol=3, fontsize=8)

    # Panel 6: Crazyradio Link Quality, Congestion & Drone Vbat (if present)
    if has_radio:
        ax = axes[5]
        ax_v = ax.twinx()
        tr = dfr["host_ts_s"] - t0
        if "radio_link_quality_pct" in dfr.columns and dfr["radio_link_quality_pct"].notna().any():
            ax.plot(tr, dfr["radio_link_quality_pct"], color="#1b9e77", linewidth=1.3, label="Link Quality [%]")
        if "radio_uplink_congestion" in dfr.columns and dfr["radio_uplink_congestion"].notna().any():
            ax.plot(tr, dfr["radio_uplink_congestion"] * 100.0, color="#d95f02", linestyle="--", label="Uplink Cong [%]")
        if "cf_vbat_v" in dfr.columns and dfr["cf_vbat_v"].notna().any():
            ax_v.plot(tr, dfr["cf_vbat_v"], color="#386cb0", linewidth=1.2, label="CF Vbat [V]")
        ax.set_ylabel("Radio [%]")
        ax_v.set_ylabel("Vbat [V]")
        ax.grid(alpha=0.3)
        if ax.get_legend_handles_labels()[0]:
            ax.legend(loc="upper left", fontsize=8)
        if ax_v.get_legend_handles_labels()[0]:
            ax_v.legend(loc="upper right", fontsize=8)

    axes[-1].set_xlabel("Time [s]")
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out
