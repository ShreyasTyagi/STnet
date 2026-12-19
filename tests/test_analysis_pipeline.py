"""End-to-end test for Part A + Part B unified diagnostics, R_loc/R_srv, and Go/No-Go gate."""

from __future__ import annotations

import json
import math
from pathlib import Path

from PIL import Image
import numpy as np
import pandas as pd

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from analyze_experiment import run_analysis  # noqa: E402
from generate_html_report import build_html_report  # noqa: E402
from offload.analysis import compute_direct_comparison, plot_frame_montage  # noqa: E402
from run_server_eval import UNIFIED_COLUMNS, discover_sessions  # noqa: E402


def _make_unified_df(
    spot_label: str,
    ts: np.ndarray,
    gt_x: np.ndarray,
    gt_y: np.ndarray,
    gt_phi: np.ndarray,
    gap8_x: np.ndarray,
    gap8_y: np.ndarray,
    srv_x: np.ndarray,
    srv_y: np.ndarray,
    srv_det: np.ndarray,
    infer_ms: float = 28.0,
) -> pd.DataFrame:
    n = len(ts)
    return pd.DataFrame(
        {
            "seq": np.arange(n),
            "gap8_ts_us": (np.arange(n) * 33333).astype(int),
            "host_rx_ts_s": ts,
            "gt_x": gt_x,
            "gt_y": gt_y,
            "gap8_x": gap8_x,
            "gap8_y": gap8_y,
            "gap8_phi": gt_phi + 0.15,
            "srv_x": srv_x,
            "srv_y": srv_y,
            "srv_phi": gt_phi + 0.04,
            "srv_detected": srv_det.astype(int),
            "srv_infer_ms": np.full(n, infer_ms),
            "gt_phi": gt_phi,
            "gap8_z": np.full(n, 0.33),
            "srv_z": np.full(n, 0.10),
            "num_detections": srv_det.astype(int),
            "score": np.where(srv_det, 0.92, 0.0),
            "spot_label": [spot_label] * n,
            "variant": ["full_160x160"] * n,
            "wifi_ping_ms": np.full(n, 4.2),
            "wifi_signal_dbm": np.full(n, -48.0),
        },
        columns=UNIFIED_COLUMNS,
    )


def test_full_analysis_pipeline_green_light(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    part_a = tmp_path / "part_a"
    part_b = tmp_path / "part_b"

    # Part A: 7 spots + +/-45 deg turns
    spots = [
        ("x1.0_y0.0_phi0", 1.0, 0.0, 0.0),
        ("x1.5_y0.0_phi0", 1.5, 0.0, 0.0),
        ("x2.0_y-0.5_phi0", 2.0, -0.5, 0.0),
        ("x2.0_y0.0_phi0", 2.0, 0.0, 0.0),
        ("x2.0_y+0.5_phi0", 2.0, 0.5, 0.0),
        ("x2.5_y0.0_phi0", 2.5, 0.0, 0.0),
        ("x3.0_y0.0_phi0", 3.0, 0.0, 0.0),
        ("x2.0_y0.0_phi+45", 2.0, 0.0, math.radians(45.0)),
        ("x2.0_y0.0_phi-45", 2.0, 0.0, math.radians(-45.0)),
    ]
    n_a = 150
    for label, gx, gy, gphi in spots:
        sdir = part_a / label
        sdir.mkdir(parents=True)
        ts = np.arange(n_a) / 30.0
        far_bias = 0.55 if gx >= 2.5 else 0.08
        edge_bias = 0.25 if abs(gy) >= 0.5 else 0.04
        gap_x = gx + far_bias + rng.normal(0.0, 0.10, size=n_a)
        gap_y = gy + edge_bias + rng.normal(0.0, 0.08, size=n_a)
        srv_x = gx + rng.normal(0.0, 0.025, size=n_a)
        srv_y = gy + rng.normal(0.0, 0.020, size=n_a)
        det = np.ones(n_a, dtype=bool)
        df_a = _make_unified_df(
            label,
            ts,
            np.full(n_a, gx),
            np.full(n_a, gy),
            np.full(n_a, gphi),
            gap_x,
            gap_y,
            srv_x,
            srv_y,
            det,
            infer_ms=29.0,
        )
        df_a.to_csv(sdir / "unified_full_160x160.csv", index=False)

    # Part B: 2 dynamic clips with GAP8 ping-pong bursts and accurate server
    n_b = 600
    t_b = np.arange(n_b) / 30.0
    for cname in ("clip1_calm", "clip2_range_speed"):
        cdir = part_b / cname
        cdir.mkdir(parents=True)
        if cname == "clip1_calm":
            gt_x = 1.7 + 0.45 * np.sin(2 * np.pi * t_b / 10.0)
            gt_y = 0.15 * np.cos(2 * np.pi * t_b / 10.0)
            gap_x = gt_x + rng.normal(0.0, 0.12, size=n_b)
            gap_y = gt_y + rng.normal(0.0, 0.09, size=n_b)
        else:
            gt_x = 2.25 + 1.05 * np.sin(2 * np.pi * t_b / 8.0)
            gt_y = 0.90 * np.sin(2 * np.pi * t_b / 5.0)
            gap_x = gt_x + np.where(gt_x >= 2.5, -0.55, 0.05) + rng.normal(0.0, 0.14, size=n_b)
            gap_y = gt_y + rng.normal(0.0, 0.12, size=n_b)
            # Inject +/-0.6 m frame-to-frame ping-pong burst matching seq 562-583
            for k in range(300, 325):
                gap_x[k] += 0.60 if (k % 2 == 0) else -0.60

        srv_x = gt_x + rng.normal(0.0, 0.03, size=n_b)
        srv_y = gt_y + rng.normal(0.0, 0.025, size=n_b)
        det = np.ones(n_b, dtype=bool)
        det[100:103] = False  # 99.5% detection rate
        df_b = _make_unified_df(
            cname,
            t_b,
            gt_x,
            gt_y,
            np.zeros(n_b),
            gap_x,
            gap_y,
            srv_x,
            srv_y,
            det,
            infer_ms=30.0,
        )
        df_b.to_csv(cdir / "unified_full_160x160.csv", index=False)

    out_dir = tmp_path / "report"
    metrics = run_analysis(part_a_dir=part_a, part_b_dir=part_b, out_dir=out_dir, variant="full")

    assert metrics["gate"]["verdict"] == "GREEN"
    assert (out_dir / "static_table.csv").exists()
    assert (out_dir / "metrics.json").exists()
    assert (out_dir / "report.md").exists()
    assert (out_dir / "diag1_static_summary.png").exists()
    assert (out_dir / "diag2_dynamic_overlay_clip1_calm.png").exists()
    assert (out_dir / "diag2_dynamic_overlay_clip2_range_speed.png").exists()
    assert (out_dir / "diag3_glitch_rate.png").exists()
    assert (out_dir / "diag4_error_decoupling.png").exists()
    assert metrics["static_summary"]["R_srv"]["allan_var_x_m2"] < metrics["static_summary"]["R_loc"]["allan_var_x_m2"]
    assert "gap8_kf_overall_mae_xy_m" in metrics["static_summary"]
    assert "srv_kf_overall_mae_xy_m" in metrics["static_summary"]
    assert "gap8_kf" in metrics["glitch_by_clip"]["clip2_range_speed"]
    assert "server_kf" in metrics["glitch_by_clip"]["clip2_range_speed"]
    assert metrics["glitch_by_clip"]["clip2_range_speed"]["server"]["glitch_rate_pct"] < 1.0
    assert metrics["glitch_by_clip"]["clip2_range_speed"]["gap8_kf"]["glitch_rate_pct"] < metrics["glitch_by_clip"]["clip2_range_speed"]["gap8"]["glitch_rate_pct"]
    assert "gap8_kf_mae_m" in metrics["decoupling"]["overall"]
    assert "srv_kf_mae_m" in metrics["decoupling"]["overall"]
    report_txt = (out_dir / "report.md").read_text(encoding="utf-8")
    assert "GAP8+KF" in report_txt and "Server+KF" in report_txt


def test_gt_free_direct_comparison_and_montage(tmp_path: Path) -> None:
    data_root = tmp_path / "data"
    empty_calib = data_root / "calib_empty"
    empty_calib.mkdir(parents=True)
    pd.DataFrame(columns=["seq", "frame_file"]).to_csv(empty_calib / "frames.csv", index=False)

    clip_dir = data_root / "clip_nogt"
    raw_dir = clip_dir / "frames_raw"
    raw_dir.mkdir(parents=True)
    n = 30
    ts = np.arange(n) / 30.0
    gap_x = 1.8 + 0.05 * np.sin(ts)
    gap_y = np.zeros(n)
    srv_x = 1.78 + 0.05 * np.sin(ts)
    srv_y = 0.02 * np.ones(n)
    det = np.ones(n, dtype=bool)
    det[10:12] = False
    nan_col = np.full(n, np.nan)

    df = _make_unified_df(
        "clip_nogt",
        ts,
        nan_col,
        nan_col,
        nan_col,
        gap_x,
        gap_y,
        srv_x,
        srv_y,
        det,
        infer_ms=34.0,
    )
    df.to_csv(clip_dir / "unified_full_160x160.csv", index=False)
    df[["seq", "gap8_ts_us", "host_rx_ts_s"]].to_csv(clip_dir / "frames.csv", index=False)
    for k in range(n):
        Image.fromarray(np.full((160, 160), 10, dtype=np.uint8), mode="L").save(raw_dir / f"{k:05d}.png")

    discovered = discover_sessions(session_dir=None, sessions_root=data_root)
    assert discovered == [clip_dir]

    dc = compute_direct_comparison(df)
    assert dc["n_frames"] == n
    assert abs(dc["srv_det_rate_pct"] - ((n - 2) / n * 100.0)) < 1e-6
    assert abs(dc["diff_x_mae_m"] - 0.02) < 1e-6

    out_dir = tmp_path / "report_nogt"
    metrics = run_analysis(data_dir=data_root, out_dir=out_dir, variant="full")
    assert metrics["gate"]["verdict"] == "NO_GT"
    assert metrics["direct_overall"]["n_frames"] == n
    assert (out_dir / "diag2_dynamic_overlay_clip_nogt.png").exists()
    assert (out_dir / "diag3_glitch_rate.png").exists()
    assert (out_dir / "montage_clip_nogt.png").exists()
    assert plot_frame_montage(clip_dir, df, out_dir / "montage_extra.png") is not None
    assert "Direct Model Comparison" in (out_dir / "report.md").read_text(encoding="utf-8")


def test_generate_html_report_with_wifi_and_both_variants(tmp_path: Path) -> None:
    sdir = tmp_path / "session_x" / "clip_a"
    raw_dir = sdir / "frames_raw"
    raw_dir.mkdir(parents=True)
    n = 40
    ts = 1796901582.0 + np.arange(n) / 30.0
    gap_x = 1.6 + 0.1 * np.sin(np.arange(n) * 0.2)
    gap_y = 0.05 * np.cos(np.arange(n) * 0.2)
    srv_x = 1.55 + 0.1 * np.sin(np.arange(n) * 0.2)
    srv_y = 0.02 * np.cos(np.arange(n) * 0.2)
    det = np.ones(n, dtype=bool)
    det[15] = False
    nan_col = np.full(n, np.nan)

    df_full = _make_unified_df("clip_a", ts, nan_col, nan_col, nan_col, gap_x, gap_y, srv_x, srv_y, det, infer_ms=42.0)
    df_full.to_csv(sdir / "unified_full_160x160.csv", index=False)
    df_crop = df_full.copy()
    df_crop["variant"] = "crop_160x96"
    df_crop.to_csv(sdir / "unified_crop_160x96.csv", index=False)

    df_frames = pd.DataFrame(
        {
            "seq": np.arange(n),
            "frame_id": np.arange(n),
            "frame_file": [f"frames_raw/{k:05d}.png" for k in range(n)],
            "gap8_ts_us": (np.arange(n) * 33333).astype(int),
            "host_rx_ts_s": ts,
            "host_dt_ms": np.where(np.arange(n) == 20, 65.0, 33.3),
            "frame_jitter_ms": np.zeros(n),
            "dropped_since_prev": np.where(np.arange(n) == 20, 1, 0),
            "stream_fps_1s": np.full(n, 30.0),
            "stream_rx_mbps_1s": np.full(n, 6.3),
            "drop_rate_win30_pct": np.where(np.arange(n) == 20, 3.3, 0.0),
            "gap8_x": gap_x,
            "gap8_y": gap_y,
            "gap8_z": np.zeros(n),
            "gap8_phi": np.zeros(n),
        }
    )
    df_frames.to_csv(sdir / "frames.csv", index=False)
    for k in range(n):
        Image.fromarray(np.full((160, 160), 25, dtype=np.uint8), mode="L").save(raw_dir / f"{k:05d}.png")

    t_w = ts[::5]
    pd.DataFrame({"host_ts_s": t_w, "ping_ms": [2.0, 18.0, 3.0, 25.0, 2.1, 4.0, 2.2, 2.3], "ok": [1]*8, "ping_jitter_ms": [1.0]*8, "ping_loss_win20_pct": [0.0]*8}).to_csv(sdir / "wifi_ping.csv", index=False)
    pd.DataFrame({"host_ts_s": t_w, "signal_dbm": [-32, -33, -41, -32, -31, -32, -33, -32], "rx_bitrate_mbps": [72.2]*8, "tx_bitrate_mbps": [72.2]*8, "tx_retries_delta": [0]*8, "rx_mbps": [6.4]*8, "inactive_ms": [4]*8, "rx_mcs": [7]*8, "tx_mcs": [7]*8}).to_csv(sdir / "wifi_station.csv", index=False)
    pd.DataFrame({"host_ts_s": t_w, "tcp_rtt_ms": [3.07]*8, "cwnd": [10]*8, "recv_q_bytes": [0, 4096, 0, 0, 0, 0, 0, 0], "lastrcv_ms": [8, 45, 9, 10, 8, 9, 10, 8], "tcp_rx_mbps": [6.1]*8}).to_csv(sdir / "wifi_tcp.csv", index=False)
    pd.DataFrame({"host_ts_s": t_w, "netdev_rx_mbps": [6.3]*8, "netdev_rx_dropped_delta": [0]*8}).to_csv(sdir / "wifi_netdev.csv", index=False)

    html_text, summary = build_html_report(tmp_path / "session_x")
    assert summary["n_frames"] == n
    assert "End-to-End Verification" in html_text
    assert "Wi-Fi, TCP, Netdev &amp; Stream Link Variation Breakdown" in html_text
    assert html_text.count("<svg") >= 6
    assert "pill warn" in html_text or "pill fail" in html_text
    assert "data:image/png;base64," in html_text


def test_generate_eyeball_sheet_and_projection(tmp_path: Path) -> None:
    from generate_eyeball_sheet import generate_all_eyeball_sheets, project_cf_head_to_pixel
    from offload.geometry import default_himax_calibration

    cal = default_himax_calibration(160, 160)
    uv = project_cf_head_to_pixel(2.0, 0.0, 0.0, cal.K, cal.dist)
    assert uv is not None
    assert abs(uv[0] - cal.K[0, 2]) < 1.0 and abs(uv[1] - cal.K[1, 2]) < 1.0
    assert project_cf_head_to_pixel(0.01, 0.0, 0.0, cal.K, cal.dist) is None

    sdir = tmp_path / "eyeball_sess"
    raw_dir = sdir / "frames_raw"
    raw_dir.mkdir(parents=True)
    n = 10
    ts = 1796901582.0 + np.arange(n) / 30.0
    df = _make_unified_df(
        "eyeball_sess",
        ts,
        np.full(n, np.nan),
        np.full(n, np.nan),
        np.full(n, np.nan),
        np.full(n, 1.5),
        np.full(n, 0.1),
        np.full(n, 2.2),
        np.full(n, -0.3),
        np.ones(n, dtype=bool),
        infer_ms=35.0,
    )
    df.to_csv(sdir / "unified_full_160x160.csv", index=False)
    df.to_csv(sdir / "unified_crop_160x96.csv", index=False)
    for k in range(n):
        Image.fromarray(np.full((160, 160), 6, dtype=np.uint8), mode="L").save(raw_dir / f"{k:05d}.png")

    groups = [("eyeball_test.png", "Test Eyeball Sheet", [(0, "Mock sample A"), (5, "Mock sample B")])]
    out_dir = tmp_path / "eyeball_out"
    figs, html_path, recs = generate_all_eyeball_sheets(sdir, out_dir, groups=groups)
    assert len(figs) == 1 and figs[0].exists()
    assert html_path.exists()
    assert len(recs) == 2
    assert recs[0]["gain"] > 10.0  # dark 6/255 frame gets pure linear boost for visibility


def test_auto_select_eyeball_groups() -> None:
    from generate_eyeball_sheet import auto_select_eyeball_groups

    n = 240
    ts = 1796901582.0 + np.arange(n) / 30.0
    gap_x = np.full(n, 1.5)
    gap_y = np.zeros(n)
    srv_x = np.full(n, 1.55)
    srv_y = np.zeros(n)
    srv_phi = np.zeros(n)
    score = np.full(n, 0.85)
    det = np.ones(n, dtype=bool)

    # Inject far, close, lateral edge, back-facing, and low-confidence frames
    srv_x[10] = 2.8
    srv_x[50] = 0.65
    srv_y[90] = 0.9
    srv_phi[130] = 2.95
    srv_phi[170] = -2.85
    score[190] = 0.12
    score[225] = 0.18

    df = _make_unified_df("auto_test", ts, np.full(n, np.nan), np.full(n, np.nan), np.full(n, np.nan), gap_x, gap_y, srv_x, srv_y, det)
    df["srv_phi"] = srv_phi
    df["score"] = score

    groups = auto_select_eyeball_groups(df, min_gap=30)
    assert len(groups) == 3
    for _, _, sels in groups:
        assert len(sels) == 4
        seqs = [s[0] for s in sels]
        assert len(set(seqs)) == 4
        assert all(0 <= seq < n for seq in seqs)

    # Short-clip fallback (< min_gap frames total)
    short_groups = auto_select_eyeball_groups(df.iloc[:8].copy(), min_gap=30)
    assert len(short_groups) == 3
    assert all(len(sels) == 4 for _, _, sels in short_groups)
