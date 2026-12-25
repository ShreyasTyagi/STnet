#!/usr/bin/env python3
"""Build complete Two-Model Frame Check & IDSIA Baseline dataset reports for ae1_session."""

from __future__ import annotations

import argparse
from datetime import datetime
import html as html_lib
import json
import math
from pathlib import Path
import re
import subprocess
import sys
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from analyze_experiment import run_analysis  # noqa: E402
from generate_eyeball_sheet import generate_all_eyeball_sheets  # noqa: E402
from generate_html_report import build_html_report  # noqa: E402
from offload.analysis import compute_direct_comparison, compute_glitch_stats  # noqa: E402
from offload.kalman import run_kf_on_series  # noqa: E402
from train_stnet_backbone import load_distillation_sessions  # noqa: E402


def _slugify(name: str) -> str:
    return re.sub(r"[^a-zA-Z0-9]+", "_", name.strip()).strip("_").lower()


def _fmt(v: Any, spec: str = ".2f", suffix: str = "") -> str:
    if v is None:
        return "N/A"
    try:
        f = float(v)
    except (TypeError, ValueError):
        return "N/A"
    if not math.isfinite(f):
        return "N/A"
    return f"{format(f, spec)}{suffix}"


def _sample_brightness_p95(clip_dir: Path, max_samples: int = 40) -> tuple[float, float]:
    pngs = sorted((clip_dir / "frames_raw").glob("*.png"))
    if not pngs:
        return float("nan"), float("nan")
    step = max(1, len(pngs) // max_samples)
    p50s, p95s = [], []
    for p in pngs[::step]:
        arr = np.asarray(Image.open(p), dtype=np.float32)
        p50s.append(float(np.percentile(arr, 50)))
        p95s.append(float(np.percentile(arr, 95)))
    return float(np.median(p50s)), float(np.median(p95s))


def _ensure_srv_kf(df: pd.DataFrame) -> pd.DataFrame:
    if "srv_kf_x" in df.columns and df["srv_kf_x"].notna().any():
        return df
    out = df.copy()
    ts = out["host_rx_ts_s"].to_numpy(dtype=np.float64)
    det = out["srv_detected"].to_numpy(dtype=int) == 1
    sx = np.where(det, out["srv_x"].to_numpy(dtype=np.float64), np.nan)
    sy = np.where(det, out["srv_y"].to_numpy(dtype=np.float64), np.nan)
    sphi = np.where(det, out["srv_phi"].to_numpy(dtype=np.float64), np.nan)
    skf = run_kf_on_series(ts, sx, sy, sphi, r_xx=0.0025, r_yy=0.0025, r_phi=0.09)
    out["srv_kf_x"] = skf["kf_x"]
    out["srv_kf_y"] = skf["kf_y"]
    out["srv_kf_phi"] = skf["kf_phi"]
    return out


def compute_clip_profile(clip_dir: Path) -> dict[str, Any]:
    meta_path = clip_dir / "session_meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    df = _ensure_srv_kf(pd.read_csv(clip_dir / "unified_full_160x160.csv"))
    comp = compute_direct_comparison(df)
    glitch = compute_glitch_stats(df)
    p50_med, p95_med = _sample_brightness_p95(clip_dir)

    det = df[(df["srv_detected"] == 1) & (df["score"] >= 0.25)].copy()
    hi_valid = det.dropna(subset=["gap8_x", "gap8_y", "srv_x", "srv_y"])

    corr_x = float(hi_valid["gap8_x"].corr(hi_valid["srv_x"])) if len(hi_valid) >= 2 else float("nan")
    corr_y = float(hi_valid["gap8_y"].corr(hi_valid["srv_y"])) if len(hi_valid) >= 2 else float("nan")

    edge = hi_valid[hi_valid["srv_y"].abs() >= 0.5]
    edge_y_mae = float(np.abs(edge["gap8_y"] - edge["srv_y"]).mean()) if len(edge) else float("nan")

    far = hi_valid[hi_valid["srv_x"] >= 2.0]
    far_gap8_x_mean = float(far["gap8_x"].mean()) if len(far) else float("nan")
    far_srv_x_mean = float(far["srv_x"].mean()) if len(far) else float("nan")
    far_x_mae = float(np.abs(far["gap8_x"] - far["srv_x"]).mean()) if len(far) else float("nan")

    back = det[det["srv_phi"].abs() > math.radians(135.0)]
    wifi = meta.get("wifi_summary") or {}

    return {
        "name": clip_dir.name,
        "slug": _slugify(clip_dir.name),
        "dir": str(clip_dir),
        "n_frames": int(len(df)),
        "fps": float(meta.get("actual_fps", float("nan"))),
        "dropped": int(meta.get("dropped_frame_ids", 0) or 0),
        "p50": p50_med,
        "p95": p95_med,
        "det_pct": float(comp.get("srv_det_rate_pct", float("nan"))),
        "infer_med_ms": float(comp.get("srv_infer_median_ms", float("nan"))),
        "infer_p95_ms": float(comp.get("srv_infer_p95_ms", float("nan"))),
        "corr_x": corr_x,
        "corr_y": corr_y,
        "gap8_x_p05": float(df["gap8_x"].quantile(0.05)),
        "gap8_x_p95": float(df["gap8_x"].quantile(0.95)),
        "gap8_y_p05": float(df["gap8_y"].quantile(0.05)),
        "gap8_y_p95": float(df["gap8_y"].quantile(0.95)),
        "srv_x_p05": float(det["srv_x"].quantile(0.05)) if len(det) else float("nan"),
        "srv_x_p95": float(det["srv_x"].quantile(0.95)) if len(det) else float("nan"),
        "srv_y_p05": float(det["srv_y"].quantile(0.05)) if len(det) else float("nan"),
        "srv_y_p95": float(det["srv_y"].quantile(0.95)) if len(det) else float("nan"),
        "edge_n": int(len(edge)),
        "edge_y_mae": edge_y_mae,
        "far_n": int(len(far)),
        "far_gap8_x_mean": far_gap8_x_mean,
        "far_srv_x_mean": far_srv_x_mean,
        "far_x_mae": far_x_mae,
        "back_n": int(len(back)),
        "back_pct": 100.0 * len(back) / max(1, len(df)),
        "gap8_glitch_raw_pct": float(glitch["gap8"]["glitch_rate_pct"]),
        "gap8_glitch_kf_pct": float(glitch["gap8_kf"]["glitch_rate_pct"]),
        "srv_glitch_raw_pct": float(glitch["server"]["glitch_rate_pct"]),
        "srv_glitch_kf_pct": float(glitch["server_kf"]["glitch_rate_pct"]),
        "rssi_mean": wifi.get("signal_mean_dbm"),
        "rssi_min": wifi.get("signal_min_dbm"),
        "ping_med_ms": wifi.get("ping_median_ms"),
        "ping_p95_ms": wifi.get("ping_p95_ms"),
        "ping_jit_ms": wifi.get("ping_jitter_median_ms"),
        "rx_mbps": wifi.get("rx_bitrate_mean_mbps"),
        "tx_retries": wifi.get("tx_retries_delta"),
    }


def _aggregate_session_profile(clip_dirs: list[Path], label: str) -> dict[str, Any]:
    dfs = []
    p95s = []
    rssis = []
    pings = []
    retries = 0
    total_drops = 0
    for d in clip_dirs:
        df = _ensure_srv_kf(pd.read_csv(d / "unified_full_160x160.csv"))
        dfs.append(df)
        _, p95 = _sample_brightness_p95(d)
        if math.isfinite(p95):
            p95s.append(p95)
        mpath = d / "session_meta.json"
        if mpath.exists():
            m = json.loads(mpath.read_text(encoding="utf-8"))
            total_drops += int(m.get("dropped_frame_ids", 0) or 0)
            w = m.get("wifi_summary") or {}
            if w.get("signal_mean_dbm") is not None:
                rssis.append(float(w["signal_mean_dbm"]))
            if w.get("ping_median_ms") is not None:
                pings.append(float(w["ping_median_ms"]))
            if w.get("tx_retries_delta") is not None:
                retries += int(w["tx_retries_delta"])

    all_df = pd.concat(dfs, ignore_index=True)
    comp = compute_direct_comparison(all_df)
    glitch = compute_glitch_stats(all_df)
    det = all_df[(all_df["srv_detected"] == 1) & (all_df["score"] >= 0.25)].dropna(subset=["gap8_x", "gap8_y", "srv_x", "srv_y"])
    edge = det[det["srv_y"].abs() >= 0.5]
    far = det[det["srv_x"] >= 2.0]
    back = det[det["srv_phi"].abs() > math.radians(135.0)]
    return {
        "name": label,
        "n_frames": int(len(all_df)),
        "dropped": total_drops,
        "p95": float(np.median(p95s)) if p95s else float("nan"),
        "det_pct": float(comp.get("srv_det_rate_pct", float("nan"))),
        "infer_med_ms": float(comp.get("srv_infer_median_ms", float("nan"))),
        "infer_p95_ms": float(comp.get("srv_infer_p95_ms", float("nan"))),
        "corr_x": float(det["gap8_x"].corr(det["srv_x"])) if len(det) >= 2 else float("nan"),
        "corr_y": float(det["gap8_y"].corr(det["srv_y"])) if len(det) >= 2 else float("nan"),
        "gap8_x_span": f"[{all_df['gap8_x'].quantile(0.05):.2f}, {all_df['gap8_x'].quantile(0.95):.2f}]",
        "srv_x_span": f"[{det['srv_x'].quantile(0.05):.2f}, {det['srv_x'].quantile(0.95):.2f}]" if len(det) else "N/A",
        "gap8_y_span": f"[{all_df['gap8_y'].quantile(0.05):+.2f}, {all_df['gap8_y'].quantile(0.95):+.2f}]",
        "srv_y_span": f"[{det['srv_y'].quantile(0.05):+.2f}, {det['srv_y'].quantile(0.95):+.2f}]" if len(det) else "N/A",
        "edge_y_mae": float(np.abs(edge["gap8_y"] - edge["srv_y"]).mean()) if len(edge) else float("nan"),
        "far_gap8_x_mean": float(far["gap8_x"].mean()) if len(far) else float("nan"),
        "far_srv_x_mean": float(far["srv_x"].mean()) if len(far) else float("nan"),
        "back_n": int(len(back)),
        "back_pct": 100.0 * len(back) / max(1, len(all_df)),
        "gap8_glitch_raw_pct": float(glitch["gap8"]["glitch_rate_pct"]),
        "gap8_glitch_kf_pct": float(glitch["gap8_kf"]["glitch_rate_pct"]),
        "srv_glitch_raw_pct": float(glitch["server"]["glitch_rate_pct"]),
        "srv_glitch_kf_pct": float(glitch["server_kf"]["glitch_rate_pct"]),
        "rssi_mean": float(np.mean(rssis)) if rssis else float("nan"),
        "ping_med_ms": float(np.mean(pings)) if pings else float("nan"),
        "tx_retries": retries,
    }


def _build_reports(
    ae1_dir: Path,
    out_dir: Path,
    pulp_summary_path: Path,
    baseline_clip: Path,
) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    clip_dirs = sorted(
        [p.parent for p in ae1_dir.glob("*/unified_full_160x160.csv")],
        key=lambda d: d.name.lower(),
    )
    if not clip_dirs:
        raise SystemExit(f"No unified_full_160x160.csv clips found under {ae1_dir}")

    # 1. Standard Two-Model Frame Check compare_full report + plots
    run_analysis(
        part_a_dir=None,
        part_b_dir=None,
        out_dir=out_dir / "compare_full",
        variant="full",
        data_dir=ae1_dir,
    )

    # 2. Per-clip HTML reports, frame explorers, and --auto eyeball sheets
    clip_profiles: list[dict[str, Any]] = []
    for cdir in clip_dirs:
        slug = _slugify(cdir.name)
        prof = compute_clip_profile(cdir)
        clip_profiles.append(prof)

        html_text, _ = build_html_report(cdir, results_dir=None, title=f"AE1 Verification — {cdir.name}")
        (out_dir / f"report_{slug}.html").write_text(html_text, encoding="utf-8")

        sub_out = out_dir / slug
        sub_out.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [
                sys.executable,
                str(SCRIPT_DIR / "generate_frame_explorer.py"),
                "--session-dir",
                str(cdir),
                "--out-dir",
                str(sub_out),
            ],
            check=True,
        )
        generate_all_eyeball_sheets(cdir, sub_out, auto=True)

    # 3. Aggregate AE=1 vs AE=0 baseline comparison
    ae1_agg = _aggregate_session_profile(clip_dirs, "ae1_session (HIMAX_AE=1, all 4 clips)")
    ae0_agg = (
        _aggregate_session_profile([baseline_clip], f"{baseline_clip.name} (HIMAX_AE=0 dark)")
        if (baseline_clip / "unified_full_160x160.csv").exists()
        else None
    )

    # 4. Load IDSIA Baseline dataset summary & check trainable ae1 distillation yield
    pulp_summary = json.loads(pulp_summary_path.read_text(encoding="utf-8")) if pulp_summary_path.exists() else {}
    dist_clips = load_distillation_sessions(ae1_dir, target_h=96, target_w=160, min_score=0.25, max_jump_m=0.35)
    dist_total = sum(len(c.images) for c in dist_clips)
    dist_tgts = np.concatenate([c.targets for c in dist_clips], axis=0) if dist_clips else np.empty((0, 4))

    # Build Markdown master report
    lines: list[str] = [
        "# AE=1 Session Evaluation & IDSIA Baseline Dataset Report",
        "",
        f"Generated: `{datetime.now().isoformat(timespec='seconds')}`",
        "",
        "## 1. `HIMAX_AE=1` (`ae1_session`) vs. Previous `HIMAX_AE=0` (`striped_full_seleves`)",
        "",
        "| Metric | `ae1_session` (`HIMAX_AE=1`) | `striped_full_seleves` (`HIMAX_AE=0`) |",
        "|---|---:|---:|",
    ]
    rows_cmp = [
        ("Total frames", str(ae1_agg["n_frames"]), str(ae0_agg["n_frames"]) if ae0_agg else "N/A"),
        ("Dropped frame IDs", str(ae1_agg["dropped"]), str(ae0_agg["dropped"]) if ae0_agg else "N/A"),
        ("Median frame brightness (`p95`)", _fmt(ae1_agg["p95"], ".1f"), _fmt(ae0_agg["p95"], ".1f") if ae0_agg else "N/A"),
        ("Server detection rate", _fmt(ae1_agg["det_pct"], ".1f", "%"), _fmt(ae0_agg["det_pct"], ".1f", "%") if ae0_agg else "N/A"),
        ("Server latency (med / P95)", f"{_fmt(ae1_agg['infer_med_ms'], '.1f')} / {_fmt(ae1_agg['infer_p95_ms'], '.1f')} ms", f"{_fmt(ae0_agg['infer_med_ms'], '.1f')} / {_fmt(ae0_agg['infer_p95_ms'], '.1f')} ms" if ae0_agg else "N/A"),
        ("`corr(gap8_x, srv_x)` (score>=0.25)", _fmt(ae1_agg["corr_x"], "+.3f"), _fmt(ae0_agg["corr_x"], "+.3f") if ae0_agg else "N/A"),
        ("`corr(gap8_y, srv_y)` (score>=0.25)", _fmt(ae1_agg["corr_y"], "+.3f"), _fmt(ae0_agg["corr_y"], "+.3f") if ae0_agg else "N/A"),
        ("GAP8 `x` p05..p95 [m]", ae1_agg["gap8_x_span"], ae0_agg["gap8_x_span"] if ae0_agg else "N/A"),
        ("Server `x` p05..p95 [m]", ae1_agg["srv_x_span"], ae0_agg["srv_x_span"] if ae0_agg else "N/A"),
        ("GAP8 `y` p05..p95 [m]", ae1_agg["gap8_y_span"], ae0_agg["gap8_y_span"] if ae0_agg else "N/A"),
        ("Server `y` p05..p95 [m]", ae1_agg["srv_y_span"], ae0_agg["srv_y_span"] if ae0_agg else "N/A"),
        ("Lateral edge `|srv_y|>=0.5m` `y` MAE", _fmt(ae1_agg["edge_y_mae"], ".3f", " m"), _fmt(ae0_agg["edge_y_mae"], ".3f", " m") if ae0_agg else "N/A"),
        ("Far `srv_x>=2.0m` mean `gap8_x` / `srv_x`", f"{_fmt(ae1_agg['far_gap8_x_mean'], '.2f')} / {_fmt(ae1_agg['far_srv_x_mean'], '.2f')} m", f"{_fmt(ae0_agg['far_gap8_x_mean'], '.2f')} / {_fmt(ae0_agg['far_srv_x_mean'], '.2f')} m" if ae0_agg else "N/A"),
        ("Back-facing frames (`|phi|>135 deg`)", f"{ae1_agg['back_n']} ({_fmt(ae1_agg['back_pct'], '.1f', '%')})", f"{ae0_agg['back_n']} ({_fmt(ae0_agg['back_pct'], '.1f', '%')})" if ae0_agg else "N/A"),
        ("GAP8 glitch (>0.25m/frame) raw -> KF", f"{_fmt(ae1_agg['gap8_glitch_raw_pct'], '.2f')}% -> {_fmt(ae1_agg['gap8_glitch_kf_pct'], '.2f')}%", f"{_fmt(ae0_agg['gap8_glitch_raw_pct'], '.2f')}% -> {_fmt(ae0_agg['gap8_glitch_kf_pct'], '.2f')}%" if ae0_agg else "N/A"),
        ("Server glitch (>0.25m/frame) raw -> KF", f"{_fmt(ae1_agg['srv_glitch_raw_pct'], '.2f')}% -> {_fmt(ae1_agg['srv_glitch_kf_pct'], '.2f')}%", f"{_fmt(ae0_agg['srv_glitch_raw_pct'], '.2f')}% -> {_fmt(ae0_agg['srv_glitch_kf_pct'], '.2f')}%" if ae0_agg else "N/A"),
        ("Mean Wi-Fi RSSI / Ping med / TX retries", f"{_fmt(ae1_agg['rssi_mean'], '.1f')} dBm / {_fmt(ae1_agg['ping_med_ms'], '.2f')} ms / {ae1_agg['tx_retries']}", f"{_fmt(ae0_agg['rssi_mean'], '.1f')} dBm / {_fmt(ae0_agg['ping_med_ms'], '.2f')} ms / {ae0_agg['tx_retries']}" if ae0_agg else "N/A"),
    ]
    for label, v1, v0 in rows_cmp:
        lines.append(f"| {label} | {v1} | {v0} |")

    lines.extend([
        "",
        "## 2. Per-Clip Breakdown (`data/ae1_session`)",
        "",
        "| Clip | Frames | FPS | `p95` | Srv Det% | Infer med/P95 (ms) | `corr_x` | `corr_y` | Edge `y` MAE | Far `gap8/srv x` | Back-facing | GAP8 Glitch (raw/KF) | Srv Glitch (raw/KF) | RSSI mean | Ping med/P95 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for p in clip_profiles:
        lines.append(
            f"| `{p['name']}` | {p['n_frames']} | {_fmt(p['fps'], '.2f')} | {_fmt(p['p95'], '.1f')} | "
            f"{_fmt(p['det_pct'], '.1f')}% | {_fmt(p['infer_med_ms'], '.1f')}/{_fmt(p['infer_p95_ms'], '.1f')} | "
            f"{_fmt(p['corr_x'], '+.3f')} | {_fmt(p['corr_y'], '+.3f')} | {_fmt(p['edge_y_mae'], '.3f')}m | "
            f"{_fmt(p['far_gap8_x_mean'], '.2f')}/{_fmt(p['far_srv_x_mean'], '.2f')}m | {p['back_n']} ({_fmt(p['back_pct'], '.1f')}%) | "
            f"{_fmt(p['gap8_glitch_raw_pct'], '.2f')}%/{_fmt(p['gap8_glitch_kf_pct'], '.2f')}% | "
            f"{_fmt(p['srv_glitch_raw_pct'], '.2f')}%/{_fmt(p['srv_glitch_kf_pct'], '.2f')}% | "
            f"{_fmt(p['rssi_mean'], '.1f')} dBm | {_fmt(p['ping_med_ms'], '.2f')}/{_fmt(p['ping_p95_ms'], '.1f')} ms |"
        )

    lines.extend([
        "",
        "## 3. Official IDSIA IDSIA Baseline Datasets vs. `ae1_session` Distillation Labels",
        "",
        f"Filtered `ae1_session` distillation yield (`score >= 0.25`, `max_jump_m <= 0.35`): **{dist_total} frames** across {len(dist_clips)} clip(s).",
        "",
        "| Dataset | SHA256 OK | Samples | Shape `(H,W,C)` | `p50` / `p95` | `x` p05..p95 [m] | `y` p05..p95 [m] | `z` med [m] | `phi` p05..p95 [rad] |",
        "|---|---|---:|---|---:|---:|---:|---:|---:|",
    ])
    for fname, info in pulp_summary.items():
        tx, ty, tz, tphi = (info["targets"][k] for k in ("x", "y", "z", "phi"))
        lines.append(
            f"| `{fname}` | {'PASS' if info.get('sha256_verified') else 'FAIL'} | {info['n_samples']} | "
            f"`{tuple(info['image_shape'])}` | {info['brightness_p50_median']:.1f} / {info['brightness_p95_median']:.1f} | "
            f"[{tx['p05']:.2f}, {tx['p95']:.2f}] | [{ty['p05']:+.2f}, {ty['p95']:+.2f}] | "
            f"{tz['median']:+.2f} | [{tphi['p05']:+.2f}, {tphi['p95']:+.2f}] |"
        )
    if len(dist_tgts) > 0:
        lines.append(
            f"| `ae1_session` (distilled) | N/A | {dist_total} | `(96, 160, 1)` | "
            f"~ / {_fmt(ae1_agg['p95'], '.1f')} | "
            f"[{np.percentile(dist_tgts[:,0], 5):.2f}, {np.percentile(dist_tgts[:,0], 95):.2f}] | "
            f"[{np.percentile(dist_tgts[:,1], 5):+.2f}, {np.percentile(dist_tgts[:,1], 95):+.2f}] | "
            f"{np.median(dist_tgts[:,2]):+.2f} | "
            f"[{np.percentile(dist_tgts[:,3], 5):+.2f}, {np.percentile(dist_tgts[:,3], 95):+.2f}] |"
        )

    lines.extend([
        "",
        "## 4. Artifact Index",
        "",
        "- Aggregate Two-Model comparison report & plots: `compare_full/report.md`",
    ])
    for p in clip_profiles:
        s = p["slug"]
        lines.append(
            f"- `{p['name']}`: `report_{s}.html` | `{s}/eyeball_comparison.html` | `{s}/frame_explorer.html` | `{s}/frame_table.csv`"
        )

    md_path = out_dir / "dataset_and_eval_report.md"
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Build lightweight HTML index linking everything
    clip_cards = []
    for p in clip_profiles:
        s = html_lib.escape(p["slug"])
        nm = html_lib.escape(p["name"])
        clip_cards.append(
            f"<tr><td><strong>{nm}</strong></td>"
            f"<td>{p['n_frames']}</td><td>{_fmt(p['p95'], '.1f')}</td>"
            f"<td>{_fmt(p['det_pct'], '.1f')}%</td>"
            f"<td>{_fmt(p['infer_med_ms'], '.1f')} / {_fmt(p['infer_p95_ms'], '.1f')} ms</td>"
            f"<td>{_fmt(p['corr_x'], '+.3f')} / {_fmt(p['corr_y'], '+.3f')}</td>"
            f"<td>{_fmt(p['edge_y_mae'], '.3f')} m</td>"
            f"<td>{_fmt(p['rssi_mean'], '.1f')} dBm</td>"
            f"<td><a href='report_{s}.html'>Full Report</a> | "
            f"<a href='{s}/eyeball_comparison.html'>Eyeball Sheets</a> | "
            f"<a href='{s}/frame_explorer.html'>Frame Explorer</a></td></tr>"
        )

    pulp_rows = []
    for fname, info in pulp_summary.items():
        tx, ty, tz, tphi = (info["targets"][k] for k in ("x", "y", "z", "phi"))
        pulp_rows.append(
            f"<tr><td><code>{html_lib.escape(fname)}</code></td>"
            f"<td>{'PASS' if info.get('sha256_verified') else 'FAIL'}</td>"
            f"<td>{info['n_samples']}</td><td>{tuple(info['image_shape'])}</td>"
            f"<td>{info['brightness_p50_median']:.1f} / {info['brightness_p95_median']:.1f}</td>"
            f"<td>[{tx['p05']:.2f}, {tx['p95']:.2f}]</td>"
            f"<td>[{ty['p05']:+.2f}, {ty['p95']:+.2f}]</td>"
            f"<td>{tz['median']:+.2f}</td>"
            f"<td>[{tphi['p05']:+.2f}, {tphi['p95']:+.2f}]</td></tr>"
        )

    index_html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>AE=1 Session &amp; IDSIA Baseline Dataset Index</title>
<style>
  body {{ font-family: system-ui, -apple-system, sans-serif; background: #0d1117; color: #e6edf3; margin: 24px; }}
  h1, h2 {{ color: #f0f6fc; }}
  a {{ color: #58a6ff; text-decoration: none; }}
  a:hover {{ text-decoration: underline; }}
  table {{ border-collapse: collapse; width: 100%; margin: 16px 0; background: #161b22; }}
  th, td {{ border: 1px solid #30363d; padding: 8px 10px; text-align: left; font-size: 13px; }}
  th {{ background: #21262d; }}
  .note {{ color: #8b949e; font-size: 13px; }}
</style>
</head>
<body>
<h1>AE=1 Session ({ae1_agg['n_frames']} Frames) &amp; IDSIA Baseline Dataset Report</h1>
<p class="note">Generated {html_lib.escape(datetime.now().isoformat(timespec='seconds'))} |
<a href="compare_full/report.md">compare_full/report.md</a> |
<a href="dataset_and_eval_report.md">dataset_and_eval_report.md</a> |
Distilled trainable frames (score &ge; 0.25, jump-filtered): <strong>{dist_total}</strong></p>

<h2>1. Per-Clip Summary &amp; Viewers (<code>data/ae1_session</code>)</h2>
<table>
  <thead><tr><th>Clip</th><th>Frames</th><th>p95</th><th>Srv Det%</th><th>Latency (med/P95)</th><th>corr x / y</th><th>Edge y MAE</th><th>RSSI</th><th>Links</th></tr></thead>
  <tbody>{''.join(clip_cards)}</tbody>
</table>

<h2>2. Downloaded IDSIA IDSIA Baseline Datasets (<code>data/idsia_mocap</code>)</h2>
<table>
  <thead><tr><th>File</th><th>SHA256</th><th>Samples</th><th>Shape</th><th>p50 / p95</th><th>x p05..p95</th><th>y p05..p95</th><th>z med</th><th>phi p05..p95</th></tr></thead>
  <tbody>{''.join(pulp_rows)}</tbody>
</table>
</body>
</html>
"""
    html_path = out_dir / "index.html"
    html_path.write_text(index_html, encoding="utf-8")
    print(f"[report] Wrote {md_path}")
    print(f"[report] Wrote {html_path}")
    return md_path, html_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ae1-dir", default="data/ae1_session", help="AE=1 capture session root")
    parser.add_argument("--out-dir", default="results/ae1_session", help="Output report directory")
    parser.add_argument("--pulp-summary", default="data/idsia_mocap/dataset_summary.json", help="PULP dataset summary JSON")
    parser.add_argument("--baseline-clip", default="data/session_20261210_164913/striped_full_seleves", help="Optional AE=0 baseline clip")
    args = parser.parse_args()
    _build_reports(
        ae1_dir=Path(args.ae1_dir),
        out_dir=Path(args.out_dir),
        pulp_summary_path=Path(args.pulp_summary),
        baseline_clip=Path(args.baseline_clip),
    )


if __name__ == "__main__":
    main()
