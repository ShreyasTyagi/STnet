"""Evaluate all 4 models on a newly recorded session and export a concise Excel comparison."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np
import openpyxl
from openpyxl.styles import Alignment, Font, PatternFill
import pandas as pd
import torch

from offload.geometry import crop_top_96
from offload.models.dory_export import (
    compute_stnet_c_vis_feats,
    eval_stnet_c_policy,
    load_stnet_c_weights,
    run_dory_xy_batch,
)
from offload.models.stnet import STNet, STnet
from offload.rl.env import SimpleKF2D, load_wifi_delays


def eval_onboard_kf(
    ts_s: np.ndarray,
    gx: np.ndarray,
    gy: np.ndarray,
    ref_x: np.ndarray,
    ref_y: np.ndarray,
) -> dict[str, float | int]:
    """Evaluate onboard-only model (0 offloads) through kalman 2."""
    kf = SimpleKF2D()
    # Find first finite sample
    valid0 = int(np.argmax(np.isfinite(gx) & np.isfinite(gy)))
    kf.reset(float(gx[valid0]), float(gy[valid0]))
    sq_x, sq_y, sq_xy, abs_xy = [], [], [], []
    for t in range(valid0 + 1, len(ts_s) - 1):
        dt = max(1e-3, float(ts_s[t] - ts_s[t - 1]))
        if np.isfinite(gx[t]) and np.isfinite(gy[t]):
            kf.step_onboard(t, dt, float(gx[t]), float(gy[t]))
        else:
            kf.predict(dt)
        ex = float(kf.x[0] - ref_x[t])
        ey = float(kf.x[1] - ref_y[t])
        sq_x.append(ex * ex)
        sq_y.append(ey * ey)
        sq_xy.append(ex * ex + ey * ey)
        abs_xy.append(np.hypot(ex, ey))
    return {
        "total_frames": len(sq_xy),
        "frames_offloaded": 0,
        "offload_pct": 0.0,
        "rmse_xy": float(np.sqrt(np.mean(sq_xy))),
        "rmse_x": float(np.sqrt(np.mean(sq_x))),
        "rmse_y": float(np.sqrt(np.mean(sq_y))),
        "mae_xy": float(np.mean(abs_xy)),
    }


def eval_offload_kf(
    ts_s: np.ndarray,
    gx: np.ndarray,
    gy: np.ndarray,
    srv_x: np.ndarray,
    srv_y: np.ndarray,
    srv_det: np.ndarray,
    ref_x: np.ndarray,
    ref_y: np.ndarray,
    delays_s: np.ndarray,
    action_fn,
) -> dict[str, float | int]:
    """Evaluate an offloading policy with kalman 2 rewind & replay + dynamic delay."""
    kf = SimpleKF2D()
    kf.reset(float(gx[0]), float(gy[0]))
    pending: tuple[int, float] | None = None
    last_offload_ts = float(ts_s[0])
    last_rtt_s = float(delays_s[0])

    sq_x, sq_y, sq_xy, abs_xy = [], [], [], []
    offs = 0
    for t in range(1, len(ts_s) - 1):
        act = action_fn(t, kf, pending, last_offload_ts, last_rtt_s)
        dt = max(1e-3, float(ts_s[t] - ts_s[t - 1]))
        if pending is not None and float(ts_s[t]) >= pending[1]:
            src_t = pending[0]
            pending = None
            last_rtt_s = float(ts_s[t] - ts_s[src_t])
            if srv_det[src_t]:
                kf.apply_delayed_server(src_t, float(srv_x[src_t]), float(srv_y[src_t]))
                last_offload_ts = float(ts_s[t])
        kf.step_onboard(t, dt, float(gx[t]), float(gy[t]))

        did_off = (act == 1 and pending is None)
        if did_off:
            pending = (t, float(ts_s[t]) + float(delays_s[t]))
        offs += int(did_off)

        ex = float(kf.x[0] - ref_x[t])
        ey = float(kf.x[1] - ref_y[t])
        sq_x.append(ex * ex)
        sq_y.append(ey * ey)
        sq_xy.append(ex * ex + ey * ey)
        abs_xy.append(np.hypot(ex, ey))

    n = len(sq_xy)
    return {
        "total_frames": n,
        "frames_offloaded": offs,
        "offload_pct": 100.0 * offs / max(1, n),
        "rmse_xy": float(np.sqrt(np.mean(sq_xy))),
        "rmse_x": float(np.sqrt(np.mean(sq_x))),
        "rmse_y": float(np.sqrt(np.mean(sq_y))),
        "mae_xy": float(np.mean(abs_xy)),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--session-dir", default="data/ae1_session/test set")
    ap.add_argument("--out-xlsx", default="results/test_set_comparison.xlsx")
    args = ap.parse_args()

    sdir = Path(args.session_dir)
    fdf = pd.read_csv(sdir / "frames.csv")
    udf = pd.read_csv(sdir / "unified_full_160x160.csv")

    # Align by seq
    m = pd.merge(
        fdf[["seq", "gap8_ts_us", "gap8_raw_x", "gap8_raw_y"]],
        udf[["seq", "srv_x", "srv_y", "srv_detected"]],
        on="seq",
        how="inner",
    ).sort_values("seq").reset_index(drop=True)

    ts_us = m["gap8_ts_us"].to_numpy(dtype=np.float64)
    ts_s = (ts_us - ts_us[0]) * 1e-6
    n = len(m)

    srv_det = m["srv_detected"].to_numpy(dtype=int) == 1
    srv_x = m["srv_x"].to_numpy(dtype=np.float64)
    srv_y = m["srv_y"].to_numpy(dtype=np.float64)
    ref_x = (
        pd.Series(srv_x).where(srv_det).interpolate(limit_direction="both").rolling(5, center=True, min_periods=1).median().to_numpy(dtype=np.float64)
    )
    ref_y = (
        pd.Series(srv_y).where(srv_det).interpolate(limit_direction="both").rolling(5, center=True, min_periods=1).median().to_numpy(dtype=np.float64)
    )
    delays_s = load_wifi_delays(sdir, n)

    # Load 96x160 uint8 frames
    frames_u8 = np.empty((n, 96, 160), dtype=np.uint8)
    for i, seq in enumerate(m["seq"].to_numpy(dtype=np.int64)):
        im = cv2.imread(str(sdir / "frames_raw" / f"{seq:05d}.png"), cv2.IMREAD_GRAYSCALE)
        frames_u8[i] = crop_top_96(im) if im.shape[0] > 96 else im

    # 1. Stock Onboard Baseline (on-drone logged)
    stock_x = m["gap8_raw_x"].to_numpy(dtype=np.float64)
    stock_y = m["gap8_raw_y"].to_numpy(dtype=np.float64)
    r_stock = eval_onboard_kf(ts_s, stock_x, stock_y, ref_x, ref_y)

    # 2. Deployed STnet Quantized (stnet_gap8 INT8 DORY + stnet_weights.h)
    stnet_dory_dir = Path("firmware/gap8_streamer/networks/stnet_gap8")
    q_gx, q_gy, q_l7_sum = run_dory_xy_batch(stnet_dory_dir, frames_u8, return_l7_sum=True)
    c_weights = load_stnet_c_weights(stnet_dory_dir / "inc/stnet_weights.h")
    q_vis_all = compute_stnet_c_vis_feats(c_weights, q_l7_sum)

    r_q_no_off = eval_onboard_kf(ts_s, q_gx, q_gy, ref_x, ref_y)

    def q_act(t, kf, pending, last_off, last_rtt):
        s9 = np.array([
            q_gx[t], q_gy[t],
            q_gx[t] - q_gx[t - 1], q_gy[t] - q_gy[t - 1],
            float(kf.x[0] - q_gx[t]), float(kf.x[1] - q_gy[t]),
            min(float(ts_s[t] - last_off), 2.0),
            1.0 if pending is not None else 0.0,
            min(float(last_rtt), 0.5),
        ], dtype=np.float32)
        return eval_stnet_c_policy(c_weights, s9, q_vis_all[t] if q_vis_all is not None else None)

    r_q_sel = eval_offload_kf(ts_s, q_gx, q_gy, srv_x, srv_y, srv_det, ref_x, ref_y, delays_s, q_act)

    # 3. Server Model (YOLOv8s-pose + MeTRAbs on Intel NPU)
    r_server = eval_offload_kf(ts_s, q_gx, q_gy, srv_x, srv_y, srv_det, ref_x, ref_y, delays_s, lambda *_: 1)

    rows = [
        ("Server Model (NPU Always Offload)", r_server, "YOLOv8s-pose + MeTRAbs on Intel NPU"),
        ("STnet Quantized (Selective Offload)", r_q_sel, "stnet_gap8 INT8 DORY + stnet_weights.h policy + kalman2"),
        ("STnet Quantized (No Offload)", r_q_no_off, "stnet_gap8 INT8 DORY onboard only (0 offloads)"),
        ("Stock Onboard Baseline (Onboard only)", r_stock, "Onboard GAP8 logged (0 offloads)"),
    ]

    # Write clean Excel workbook
    out_path = Path(args.out_xlsx)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Model Comparison"

    headers = [
        "Model",
        "Total Frames",
        "Frames Offloaded",
        "Offload Rate (%)",
        "RMSE_xy (m)",
        "RMSE_x (m)",
        "RMSE_y (m)",
        "MAE_xy (m)",
        "Notes",
    ]
    ws.append(headers)
    hdr_fill = PatternFill(start_color="1E293B", end_color="1E293B", fill_type="solid")
    hdr_font = Font(bold=True, color="FFFFFF")
    for col_idx in range(1, len(headers) + 1):
        c = ws.cell(row=1, column=col_idx)
        c.fill = hdr_fill
        c.font = hdr_font
        c.alignment = Alignment(horizontal="center")

    for name, r, note in rows:
        ws.append([
            name,
            r["total_frames"],
            r["frames_offloaded"],
            round(float(r["offload_pct"]), 2),
            round(float(r["rmse_xy"]), 4),
            round(float(r["rmse_x"]), 4),
            round(float(r["rmse_y"]), 4),
            round(float(r["mae_xy"]), 4),
            note,
        ])
        print(
            f"{name:34s} | off={r['frames_offloaded']:4d}/{r['total_frames']} ({r['offload_pct']:5.1f}%) | "
            f"RMSE_xy={r['rmse_xy']:.4f}m (x={r['rmse_x']:.4f}, y={r['rmse_y']:.4f}) | MAE={r['mae_xy']:.4f}m"
        )

    for col in ws.columns:
        max_len = max(len(str(cell.value or "")) for cell in col)
        ws.column_dimensions[col[0].column_letter].width = max_len + 4

    timing_csv = Path("results/timing_firmware_20261221_163308/timing_summary_clean.csv")
    if timing_csv.exists():
        ws_t = wb.create_sheet(title="Timing Summary")
        sec_headers = {"Time per step (mean, ms)", "Results per second (Hz)", "Run Verification & Link Health"}
        with timing_csv.open(newline="", encoding="utf-8") as fh:
            for row_idx, row in enumerate(csv.reader(fh), start=1):
                parsed = []
                for val in row:
                    try:
                        parsed.append(int(val) if val.isdigit() else float(val))
                    except ValueError:
                        parsed.append(val)
                ws_t.append(parsed)
                if row and row[0] in sec_headers:
                    for col_idx in range(1, 4):
                        c = ws_t.cell(row=row_idx, column=col_idx)
                        c.fill = hdr_fill
                        c.font = hdr_font
        for col in ws_t.columns:
            max_len = max(len(str(cell.value or "")) for cell in col)
            ws_t.column_dimensions[col[0].column_letter].width = max_len + 4

    wb.save(out_path)
    print(f"\nSaved Excel comparison -> {out_path}")


if __name__ == "__main__":
    main()
