"""Evaluate all 4 models on a newly recorded session and export a concise Excel comparison."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import openpyxl
from openpyxl.styles import Alignment, Font, PatternFill
import pandas as pd
import torch

from offload.geometry import crop_top_96
from offload.models.dory_export import (
    _conv_bn_relu_batch,
    _load_hex_layers,
    _maxpool2x2_batch,
    parse_network_c_metadata,
)
from offload.models.stnet import STNet, STnet
from offload.rl.env import SimpleKF2D, load_wifi_delays


def run_dory_xy(dory_dir: Path, frames_u8: np.ndarray, batch_size: int = 128) -> tuple[np.ndarray, np.ndarray]:
    """Run exact INT8 DORY emulator over (N, 96, 160) uint8 frames."""
    eps, eff_mode = parse_network_c_metadata(dory_dir / "src/network.c")
    conv_layers, w8, b8 = _load_hex_layers(dory_dir)
    n = len(frames_u8)
    px = np.empty(n, dtype=np.float64)
    py = np.empty(n, dtype=np.float64)
    for start in range(0, n, batch_size):
        end = min(n, start + batch_size)
        x = frames_u8[start:end].reshape(end - start, 96, 160, 1)
        x = _conv_bn_relu_batch(x, conv_layers[0])
        x = _maxpool2x2_batch(x)
        for layer in conv_layers[1:]:
            x = _conv_bn_relu_batch(x, layer)
        in_flat = x.reshape(end - start, 1920).astype(np.int32)
        out_i32 = (in_flat @ w8.T + b8[None, :]).astype(np.int32)
        raw = (out_i32.astype(np.float64) * eps[None, :]).astype(np.float64)
        px[start:end] = raw[:, 0]
        py[start:end] = -raw[:, 1] * raw[:, 0] if eff_mode == "unorm" else raw[:, 1]
    return px, py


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

    # 1. Stock PULP-Frontnet
    stock_x = m["gap8_raw_x"].to_numpy(dtype=np.float64)
    stock_y = m["gap8_raw_y"].to_numpy(dtype=np.float64)
    r_stock = eval_onboard_kf(ts_s, stock_x, stock_y, ref_x, ref_y)

    # 2. New Unified STnet (gap_fusion)
    new_stnet = STnet.load("models/STnet.pt")
    new_gx = np.empty(n, dtype=np.float64)
    new_gy = np.empty(n, dtype=np.float64)
    vis_list = []
    with torch.no_grad():
        for start in range(0, n, 256):
            end = min(n, start + 256)
            xin = torch.from_numpy(frames_u8[start:end]).unsqueeze(1).float()
            feat = new_stnet.frontnet._forward_trunk(xin)
            raw = new_stnet.frontnet.fc(feat.flatten(1))
            px, py = new_stnet._decode_xy(raw)
            new_gx[start:end] = px.numpy()
            new_gy[start:end] = py.numpy()
            if new_stnet.vis_proj is not None:
                vin = new_stnet.vis_pool(feat).flatten(1) if new_stnet.vis_pool is not None else feat.flatten(1)
                vis_list.append(new_stnet.vis_proj(vin).numpy())
    vis_all = np.concatenate(vis_list, axis=0) if vis_list else None

    def new_act(t, kf, pending, last_off, last_rtt):
        s9 = np.array([
            new_gx[t], new_gy[t],
            new_gx[t] - new_gx[t - 1], new_gy[t] - new_gy[t - 1],
            float(kf.x[0] - new_gx[t]), float(kf.x[1] - new_gy[t]),
            min(float(ts_s[t] - last_off), 2.0),
            1.0 if pending is not None else 0.0,
            min(float(last_rtt), 0.5),
        ], dtype=np.float32)
        fused = np.concatenate([s9, vis_all[t]], axis=0) if vis_all is not None else s9
        with torch.no_grad():
            return int(torch.argmax(new_stnet.policy_head(torch.from_numpy(fused).unsqueeze(0)), dim=-1).item())

    r_new = eval_offload_kf(ts_s, new_gx, new_gy, srv_x, srv_y, srv_det, ref_x, ref_y, delays_s, new_act)

    # 3. Server Model (YOLOv8s-pose + MeTRAbs on Intel NPU)
    r_server = eval_offload_kf(ts_s, new_gx, new_gy, srv_x, srv_y, srv_det, ref_x, ref_y, delays_s, lambda *_: 1)

    rows = [
        ("Server Model (NPU Always Offload)", r_server, "YOLOv8s-pose + MeTRAbs on Intel NPU"),
        ("PULP-Frontnet (Onboard only)", r_stock, "Onboard GAP8 only (0 offloads)"),
        ("STnet (gap_fusion)", r_new, "Single NN + kalman2 rewind + dynamic delay"),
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

    wb.save(out_path)
    print(f"\nSaved Excel comparison -> {out_path}")


if __name__ == "__main__":
    main()
