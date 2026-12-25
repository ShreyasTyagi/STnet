#!/usr/bin/env python3
"""Evaluate final models on official IDSIA 160x96StrangersTestset (raw MoCap GT, N=4,028)."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import time

import numpy as np
import openpyxl
from openpyxl.styles import Alignment, Font, PatternFill
import pandas as pd

from offload.geometry import default_himax_intrinsics
from offload.models.dory_export import (
    DEFAULT_DORY_TEMPLATE_DIR,
    compute_stnet_c_vis_feats,
    eval_stnet_c_policy,
    load_stnet_c_weights,
    run_dory_xy_batch,
)
from offload.models.metrabs_ov_runner import MetrabsOvRunner
from offload.rl.env import SimpleKF2D, load_wifi_delays


def load_strangers_testset(path: str | Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    df = pd.read_pickle(path)
    imgs = np.stack([np.asarray(im, dtype=np.uint8).reshape(96, 160) for im in df["x"].values])
    gt = np.vstack(df["y"].values).astype(np.float64)  # (N, 4): x, y, z, phi
    t_idx = df["t"].to_numpy(dtype=np.float64)
    return imgs, gt, t_idx


def split_subclips(t_idx: np.ndarray) -> list[tuple[int, int]]:
    dt = np.diff(t_idx)
    breaks = np.where((dt <= 0) | (dt > 5))[0] + 1
    starts = np.concatenate([[0], breaks])
    ends = np.concatenate([breaks, [len(t_idx)]])
    return [(int(s), int(e)) for s, e in zip(starts, ends)]


def metrics_xy(px: np.ndarray, py: np.ndarray, gt_xy: np.ndarray, mask: np.ndarray | None = None) -> dict[str, float | int]:
    if mask is not None:
        px, py, gt_xy = px[mask], py[mask], gt_xy[mask]
    ex = px - gt_xy[:, 0]
    ey = py - gt_xy[:, 1]
    return {
        "n": int(len(ex)),
        "rmse_xy": float(np.sqrt(np.mean(ex * ex + ey * ey))),
        "rmse_x": float(np.sqrt(np.mean(ex * ex))),
        "rmse_y": float(np.sqrt(np.mean(ey * ey))),
        "mae_xy": float(np.mean(np.hypot(ex, ey))),
    }


def eval_clips_kf(
    t_idx: np.ndarray,
    gx: np.ndarray,
    gy: np.ndarray,
    srv_x: np.ndarray,
    srv_y: np.ndarray,
    srv_det: np.ndarray,
    gt_xy: np.ndarray,
    delays_s: np.ndarray,
    action_fn,
    fps: float = 30.0,
) -> dict[str, float | int]:
    """Evaluate a model/policy with SimpleKF2D rewind & replay across contiguous sub-clips."""
    clips = split_subclips(t_idx)
    sq_x: list[float] = []
    sq_y: list[float] = []
    sq_xy: list[float] = []
    abs_xy: list[float] = []
    offs = 0

    for s, e in clips:
        kf = SimpleKF2D(history_len=128)
        kf.reset(float(gx[s]), float(gy[s]))
        pending: tuple[int, float, float] | None = None  # (src_i, arrive_ts, src_ts)
        ts_clip = 0.0
        last_offload_ts = 0.0
        last_rtt_s = float(delays_s[s])

        ex0 = float(kf.x[0] - gt_xy[s, 0])
        ey0 = float(kf.x[1] - gt_xy[s, 1])
        sq_x.append(ex0 * ex0)
        sq_y.append(ey0 * ey0)
        sq_xy.append(ex0 * ex0 + ey0 * ey0)
        abs_xy.append(float(np.hypot(ex0, ey0)))

        for i in range(s + 1, e):
            dt = max(1e-3, float(t_idx[i] - t_idx[i - 1]) / fps)
            ts_clip += dt

            act = action_fn(i, kf, pending, ts_clip, last_offload_ts, last_rtt_s)

            if pending is not None and ts_clip >= pending[1]:
                src_i, _, src_ts = pending
                pending = None
                last_rtt_s = ts_clip - src_ts
                if srv_det[src_i]:
                    kf.apply_delayed_server(src_i, float(srv_x[src_i]), float(srv_y[src_i]))
                    last_offload_ts = ts_clip

            kf.step_onboard(i, dt, float(gx[i]), float(gy[i]))

            if act == 1 and pending is None:
                pending = (i, ts_clip + float(delays_s[i]), ts_clip)
                offs += 1

            ex = float(kf.x[0] - gt_xy[i, 0])
            ey = float(kf.x[1] - gt_xy[i, 1])
            sq_x.append(ex * ex)
            sq_y.append(ey * ey)
            sq_xy.append(ex * ex + ey * ey)
            abs_xy.append(float(np.hypot(ex, ey)))

    n = len(sq_xy)
    return {
        "n": n,
        "frames_offloaded": int(offs),
        "offload_pct": float(100.0 * offs / max(1, n)),
        "rmse_xy": float(np.sqrt(np.mean(sq_xy))),
        "rmse_x": float(np.sqrt(np.mean(sq_x))),
        "rmse_y": float(np.sqrt(np.mean(sq_y))),
        "mae_xy": float(np.mean(abs_xy)),
    }


def get_server_predictions(
    imgs: np.ndarray,
    cache_path: Path,
    recompute: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if cache_path.exists() and not recompute:
        npz = np.load(cache_path)
        print(f"Loaded cached server predictions from {cache_path}", flush=True)
        return npz["srv_x"], npz["srv_y"], npz["srv_z"], npz["srv_det"].astype(bool)

    K = default_himax_intrinsics(160, 96)
    dist = np.array([-0.088, 0.0, 0.0, 0.0], dtype=np.float32)
    runner = MetrabsOvRunner(
        model_path="models/metrabs_mob3l_y4t_ov",
        device="NPU",
        distortion_coeffs=dist,
        temporal_roi_max_misses=0,
        warmup=True,
    )

    n = len(imgs)
    srv_x = np.full(n, np.nan, dtype=np.float64)
    srv_y = np.full(n, np.nan, dtype=np.float64)
    srv_z = np.full(n, np.nan, dtype=np.float64)
    srv_det = np.zeros(n, dtype=bool)
    t0 = time.perf_counter()

    for i in range(n):
        runner._last_confirmed_box = None
        pred = runner.predict(imgs[i], K, dist=dist)
        if pred.detected:
            srv_det[i] = True
            srv_x[i] = pred.x
            srv_y[i] = pred.y
            srv_z[i] = pred.z
        if (i + 1) % 1000 == 0 or (i + 1) == n:
            dt = time.perf_counter() - t0
            print(
                f"  [NPU server] {i + 1}/{n} ({100.0 * (i + 1) / n:.1f}%) | "
                f"det={100.0 * srv_det[:i + 1].mean():.1f}% | {dt:.1f}s",
                flush=True,
            )

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_path, srv_x=srv_x, srv_y=srv_y, srv_z=srv_z, srv_det=srv_det)
    print(f"Saved server predictions -> {cache_path}", flush=True)
    return srv_x, srv_y, srv_z, srv_det


def write_excel(
    out_path: Path,
    kf_rows: list[tuple[str, dict[str, float | int], str]],
    raw_rows: list[tuple[str, dict[str, float | int], str]],
    timing_csv: Path,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "MoCap Test Set Comparison"

    hdr_fill = PatternFill(start_color="1E293B", end_color="1E293B", fill_type="solid")
    hdr_font = Font(bold=True, color="FFFFFF")
    sec_fill = PatternFill(start_color="334155", end_color="334155", fill_type="solid")

    def _style_row(row_idx: int, ncols: int, fill: PatternFill) -> None:
        for col_idx in range(1, ncols + 1):
            c = ws.cell(row=row_idx, column=col_idx)
            c.fill = fill
            c.font = hdr_font
            c.alignment = Alignment(horizontal="center" if col_idx > 1 else "left")

    # Table 1: Deployed Pipeline (Kalman 2) vs Raw MoCap GT
    ws.append(["Table 1: Deployed Pipeline with Kalman 2 vs Raw MoCap GT (160x96StrangersTestset, N=4,028)"])
    _style_row(ws.max_row, 9, sec_fill)
    headers1 = [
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
    ws.append(headers1)
    _style_row(ws.max_row, len(headers1), hdr_fill)
    for name, r, note in kf_rows:
        ws.append([
            name,
            int(r["n"]),
            int(r["frames_offloaded"]),
            round(float(r["offload_pct"]), 2),
            round(float(r["rmse_xy"]), 4),
            round(float(r["rmse_x"]), 4),
            round(float(r["rmse_y"]), 4),
            round(float(r["mae_xy"]), 4),
            note,
        ])

    ws.append([])

    # Table 2: Raw Per-Frame (No Kalman Filter) vs Raw MoCap GT
    ws.append(["Table 2: Raw Per-Frame (No Kalman Filter) vs Raw MoCap GT (160x96StrangersTestset)"])
    _style_row(ws.max_row, 8, sec_fill)
    headers2 = [
        "Model",
        "Frames Evaluated",
        "Detection Rate (%)",
        "RMSE_xy (m)",
        "RMSE_x (m)",
        "RMSE_y (m)",
        "MAE_xy (m)",
        "Notes",
    ]
    ws.append(headers2)
    _style_row(ws.max_row, len(headers2), hdr_fill)
    for name, r, note in raw_rows:
        ws.append([
            name,
            int(r["n"]),
            round(float(r.get("det_rate_pct", 100.0)), 2),
            round(float(r["rmse_xy"]), 4),
            round(float(r["rmse_x"]), 4),
            round(float(r["rmse_y"]), 4),
            round(float(r["mae_xy"]), 4),
            note,
        ])

    for col in ws.columns:
        max_len = max(len(str(cell.value or "")) for cell in col)
        ws.column_dimensions[col[0].column_letter].width = min(max_len + 4, 80)

    # Sheet 2: Timing Summary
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
    print(f"Saved Excel comparison -> {out_path}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", default="data/idsia_mocap/160x96StrangersTestset.pickle")
    ap.add_argument("--server-cache", default="results/strangers_testset_server_preds.npz")
    ap.add_argument("--wifi-session", default="data/ae1_session/test set")
    ap.add_argument("--timing-csv", default="results/timing_firmware_20261221_163308/timing_summary_clean.csv")
    ap.add_argument("--out-json", default="results/strangers_testset_summary.json")
    ap.add_argument("--out-xlsx", default="results/strangers_testset_comparison.xlsx")
    ap.add_argument("--recompute-server", action="store_true")
    args = ap.parse_args()

    imgs, gt, t_idx = load_strangers_testset(args.dataset)
    gt_xy = gt[:, :2]
    n = len(imgs)
    clips = split_subclips(t_idx)
    print(f"Loaded {args.dataset}: {n} frames across {len(clips)} contiguous sub-clips", flush=True)

    # 1. Stock Onboard Baseline (INT8 DORY)
    stock_x, stock_y = run_dory_xy_batch(DEFAULT_DORY_TEMPLATE_DIR, imgs)

    # 2. Deployed STnet Quantized (stnet_gap8 INT8 DORY + stnet_weights.h)
    stnet_dir = Path("firmware/gap8_streamer/networks/stnet_gap8")
    q_gx, q_gy, q_l7_sum = run_dory_xy_batch(stnet_dir, imgs, return_l7_sum=True)
    c_weights = load_stnet_c_weights(stnet_dir / "inc/stnet_weights.h")
    q_vis_all = compute_stnet_c_vis_feats(c_weights, q_l7_sum)

    # 3. Server Model (MeTRAbs OpenVINO NPU on native 160x96 center-cropped frames)
    srv_x, srv_y, srv_z, srv_det = get_server_predictions(
        imgs, Path(args.server_cache), recompute=args.recompute_server
    )

    bias_xyz = [
        float(np.mean(srv_x[srv_det] - gt[srv_det, 0])),
        float(np.mean(srv_y[srv_det] - gt[srv_det, 1])),
        float(np.mean(srv_z[srv_det] - gt[srv_det, 2])),
    ]
    det_rate = float(np.mean(srv_det))
    print(
        f"Server framing check: det={100.0 * det_rate:.2f}% ({int(srv_det.sum())}/{n}) | "
        f"bias=(x={bias_xyz[0]:+.4f}m, y={bias_xyz[1]:+.4f}m, z={bias_xyz[2]:+.4f}m)",
        flush=True,
    )

    delays_s = load_wifi_delays(args.wifi_session, n)

    def stnet_sel_act(i, kf, pending, ts_clip, last_off, last_rtt):
        s9 = np.array(
            [
                q_gx[i],
                q_gy[i],
                q_gx[i] - q_gx[i - 1],
                q_gy[i] - q_gy[i - 1],
                float(kf.x[0] - q_gx[i]),
                float(kf.x[1] - q_gy[i]),
                min(float(ts_clip - last_off), 2.0),
                1.0 if pending is not None else 0.0,
                min(float(last_rtt), 0.5),
            ],
            dtype=np.float32,
        )
        return eval_stnet_c_policy(c_weights, s9, q_vis_all[i] if q_vis_all is not None else None)

    # Table 1: Deployed Pipeline with Kalman 2 vs Raw MoCap GT
    r_server_kf = eval_clips_kf(t_idx, q_gx, q_gy, srv_x, srv_y, srv_det, gt_xy, delays_s, lambda *_: 1)
    r_stnet_sel = eval_clips_kf(t_idx, q_gx, q_gy, srv_x, srv_y, srv_det, gt_xy, delays_s, stnet_sel_act)
    r_stnet_no = eval_clips_kf(t_idx, q_gx, q_gy, srv_x, srv_y, srv_det, gt_xy, delays_s, lambda *_: 0)
    r_stock_kf = eval_clips_kf(t_idx, stock_x, stock_y, srv_x, srv_y, srv_det, gt_xy, delays_s, lambda *_: 0)

    kf_rows = [
        ("Server Model (NPU Always Offload)", r_server_kf, "MeTRAbs NPU (native 160x96) + Kalman 2 rewind & Wi-Fi delay"),
        ("STnet Quantized (Selective Offload)", r_stnet_sel, "stnet_gap8 INT8 DORY + stnet_weights.h policy + Kalman 2"),
        ("STnet Quantized (No Offload)", r_stnet_no, "stnet_gap8 INT8 DORY + Kalman 2 (0% offload)"),
        ("Stock Onboard Baseline (Onboard only)", r_stock_kf, "Stock INT8 DORY + Kalman 2 (0% offload)"),
    ]

    # Table 2: Raw Per-Frame (No Kalman Filter) vs Raw MoCap GT
    r_srv_raw = metrics_xy(srv_x, srv_y, gt_xy, mask=srv_det)
    r_srv_raw["det_rate"] = det_rate
    r_srv_raw["det_rate_pct"] = 100.0 * det_rate
    r_stnet_raw = metrics_xy(q_gx, q_gy, gt_xy)
    r_stnet_raw["det_rate"] = 1.0
    r_stnet_raw["det_rate_pct"] = 100.0
    r_stock_raw = metrics_xy(stock_x, stock_y, gt_xy)
    r_stock_raw["det_rate"] = 1.0
    r_stock_raw["det_rate_pct"] = 100.0

    raw_rows = [
        ("Server Model (MeTRAbs NPU, raw)", r_srv_raw, "Detected frames only, native 160x96 center-crop K"),
        ("STnet Quantized (No Offload, raw)", r_stnet_raw, "stnet_gap8 INT8 DORY raw output"),
        ("Stock Onboard Baseline (Onboard, raw)", r_stock_raw, "Stock INT8 DORY raw output"),
    ]

    print("\n=== Table 1: Deployed Pipeline with Kalman 2 vs Raw MoCap GT ===", flush=True)
    for name, r, _ in kf_rows:
        print(
            f"{name:36s} | off={r['frames_offloaded']:4d}/{r['n']} ({r['offload_pct']:5.1f}%) | "
            f"RMSE_xy={r['rmse_xy']:.4f}m (x={r['rmse_x']:.4f}, y={r['rmse_y']:.4f}) | MAE={r['mae_xy']:.4f}m",
            flush=True,
        )

    print("\n=== Table 2: Raw Per-Frame (No Kalman Filter) vs Raw MoCap GT ===", flush=True)
    for name, r, _ in raw_rows:
        print(
            f"{name:36s} | det={r['det_rate_pct']:5.1f}% ({r['n']:4d}) | "
            f"RMSE_xy={r['rmse_xy']:.4f}m (x={r['rmse_x']:.4f}, y={r['rmse_y']:.4f}) | MAE={r['mae_xy']:.4f}m",
            flush=True,
        )

    summary = {
        "dataset": args.dataset,
        "n_frames": n,
        "n_subclips": len(clips),
        "server_framing": "native_160x96_center_crop",
        "server_bias_xyz": bias_xyz,
        "deployed_kf_vs_mocap": {name: r for name, r, _ in kf_rows},
        "raw_per_frame": {name: r for name, r, _ in raw_rows},
    }
    out_json = Path(args.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved JSON summary -> {out_json}", flush=True)

    write_excel(Path(args.out_xlsx), kf_rows, raw_rows, Path(args.timing_csv))


if __name__ == "__main__":
    main()
