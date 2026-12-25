#!/usr/bin/env python3
"""Generate high-resolution visual eyeball comparison sheets (IDSIA Baseline vs. Server Model)."""

from __future__ import annotations

import argparse
import base64
import html
import math
from pathlib import Path
from typing import Any, Optional

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import pandas as pd

from offload.geometry import default_himax_calibration, wrap_angle_rad


DEFAULT_EYEBALL_GROUPS: list[tuple[str, str, list[tuple[int, str]]]] = [
    (
        "eyeball_1_biggest_diffs.png",
        "Group 1 — Biggest IDSIA Baseline vs. Server Disagreements (Far, Close, Left Crop Cutoff, Edge+Back)",
        [
            (429, "Far Range (~3.7 m) Disagreement"),
            (3398, "Very Close (~0.3 m) Disagreement"),
            (1800, "Close Left + Crop Cutoff"),
            (2527, "Far Left Edge + Back Turned"),
        ],
    ),
    (
        "eyeball_2_backfacing_and_outliers.png",
        "Group 2 — Back-Facing Detection (|phi| > 150 deg) & Honest Server Low-Confidence Outliers",
        [
            (1173, "Back Turned (Close-Mid)"),
            (873, "Back Turned (Mid-Range)"),
            (458, "Server Low-Conf 1-Frame Glitch"),
            (516, "Dark Far-Left Corner (Low Conf)"),
        ],
    ),
    (
        "eyeball_3_normal_frames.png",
        "Group 3 — Normal Mid-Range Frames (1.5-1.8 m, Centered, Facing Drone)",
        [
            (1947, "Normal Centered (~1.7 m)"),
            (2275, "Normal Centered (~1.5 m)"),
            (2665, "Normal Mid-Range (~1.5 m)"),
            (3128, "Normal Slight Left (~1.6 m)"),
        ],
    ),
]


def linear_gain_for_display(raw: np.ndarray) -> tuple[np.ndarray, float]:
    """Apply pure single-frame linear gain ONLY if raw image is dark (p90 < 25)."""
    arr = np.asarray(raw, dtype=np.uint8)
    p90 = float(np.percentile(arr, 90))
    if p90 >= 25.0:
        return arr, 1.0
    p95 = float(np.percentile(arr, 95))
    gain = min(26.0, 170.0 / max(p95, 4.0))
    disp = np.clip(arr.astype(np.float32) * gain, 0.0, 255.0).astype(np.uint8)
    return disp, float(gain)


def project_cf_head_to_pixel(
    x_m: float,
    y_m: float,
    z_m: float,
    K: np.ndarray,
    dist: Optional[np.ndarray],
) -> Optional[tuple[float, float]]:
    """Project Crazyflie body-frame (x fwd, y left, z up) point [m] onto 160x160 image pixel (u, v)."""
    if not (math.isfinite(x_m) and math.isfinite(y_m) and math.isfinite(z_m)) or x_m <= 0.05:
        return None
    obj_cam = np.array([[[-y_m, -z_m, x_m]]], dtype=np.float64)
    rvec = np.zeros((3, 1), dtype=np.float64)
    tvec = np.zeros((3, 1), dtype=np.float64)
    K_f = np.asarray(K, dtype=np.float64)
    dist_f = np.zeros((5,), dtype=np.float64) if dist is None else np.asarray(dist, dtype=np.float64)
    pts, _ = cv2.projectPoints(obj_cam, rvec, tvec, K_f, dist_f)
    u = float(pts[0, 0, 0])
    v = float(pts[0, 0, 1])
    if not (math.isfinite(u) and math.isfinite(v)):
        return None
    return u, v


def _wrap_deg(rad: float) -> float:
    return math.degrees(wrap_angle_rad(float(rad))) if math.isfinite(rad) else float("nan")


def _ang_diff_deg(a_rad: float, b_rad: float) -> float:
    if not (math.isfinite(a_rad) and math.isfinite(b_rad)):
        return float("nan")
    return math.degrees(wrap_angle_rad(float(a_rad) - float(b_rad)))


def _fmt(v: float, spec: str = "+.2f", suffix: str = "") -> str:
    return "N/A" if (v is None or not math.isfinite(v)) else f"{format(v, spec)}{suffix}"


def _lookup_row(df: pd.DataFrame, seq: int) -> Optional[pd.Series]:
    m = df[df["seq"] == seq]
    if m.empty:
        return None
    return m.iloc[0]


def render_eyeball_group(
    session_dir: Path,
    df_full: pd.DataFrame,
    df_crop: Optional[pd.DataFrame],
    selections: list[tuple[int, str]],
    title: str,
    out_path: Path,
    K: np.ndarray,
    dist: Optional[np.ndarray],
) -> list[dict[str, Any]]:
    """Render a 4-row x 2-panel (image + top-down map & readings) comparison PNG."""
    n_rows = max(1, len(selections))
    fig, axes = plt.subplots(
        n_rows,
        2,
        figsize=(13.5, 3.85 * n_rows),
        gridspec_kw={"width_ratios": [1.0, 1.55]},
        facecolor="#0d1117",
    )
    if n_rows == 1:
        axes = np.asarray([axes])

    fig.suptitle(title, color="#e6edf3", fontsize=13.5, fontweight="bold", y=0.992)

    t0 = float(df_full["host_rx_ts_s"].iloc[0]) if len(df_full) else 0.0
    records: list[dict[str, Any]] = []
    half_hfov_rad = math.radians(43.5)

    for r_i, (seq, tag) in enumerate(selections):
        ax_img = axes[r_i, 0]
        ax_map = axes[r_i, 1]
        ax_img.set_facecolor("#000000")
        ax_map.set_facecolor("#11161d")

        rf = _lookup_row(df_full, seq)
        rc = _lookup_row(df_crop, seq) if df_crop is not None else None
        raw_path = session_dir / "frames_raw" / f"{seq:05d}.png"
        raw = cv2.imread(str(raw_path), cv2.IMREAD_GRAYSCALE)

        t_rel = float(rf["host_rx_ts_s"]) - t0 if rf is not None else float("nan")
        gx = float(rf["gap8_x"]) if rf is not None else float("nan")
        gy = float(rf["gap8_y"]) if rf is not None else float("nan")
        gz = float(rf["gap8_z"]) if rf is not None and pd.notna(rf.get("gap8_z")) else 0.0
        gphi = float(rf["gap8_phi"]) if rf is not None else float("nan")
        gkx = float(rf["gap8_kf_x"]) if rf is not None and pd.notna(rf.get("gap8_kf_x")) else float("nan")
        gky = float(rf["gap8_kf_y"]) if rf is not None and pd.notna(rf.get("gap8_kf_y")) else float("nan")

        sdet = int(rf["srv_detected"]) == 1 if rf is not None else False
        sx = float(rf["srv_x"]) if rf is not None and sdet else float("nan")
        sy = float(rf["srv_y"]) if rf is not None and sdet else float("nan")
        sz = float(rf["srv_z"]) if rf is not None and sdet and pd.notna(rf.get("srv_z")) else float("nan")
        sphi = float(rf["srv_phi"]) if rf is not None and sdet else float("nan")
        sconf = float(rf["score"]) if rf is not None and sdet and pd.notna(rf.get("score")) else float("nan")

        cdet = int(rc["srv_detected"]) == 1 if rc is not None else False
        cx = float(rc["srv_x"]) if rc is not None and cdet else float("nan")
        cy = float(rc["srv_y"]) if rc is not None and cdet else float("nan")

        # Panel A: Camera Frame
        gain = 1.0
        if raw is not None:
            disp, gain = linear_gain_for_display(raw)
            ax_img.imshow(disp, cmap="gray", vmin=0, vmax=255, interpolation="bilinear")
            h_img, w_img = disp.shape[:2]
        else:
            h_img, w_img = 160, 160
            ax_img.text(0.5, 0.5, f"Missing {raw_path.name}", color="#ff7b72", ha="center", va="center", transform=ax_img.transAxes)

        ax_img.axhline(95.5, color="#ff4d4d", linestyle="--", linewidth=1.1, alpha=0.9)
        ax_img.text(4, 93, "GAP8 160x96 cutoff (row 96)", color="#ff6b6b", fontsize=7.5, va="bottom")

        uv_gap = project_cf_head_to_pixel(gx, gy, gz, K, dist)
        uv_srv = project_cf_head_to_pixel(sx, sy, sz if math.isfinite(sz) else 0.0, K, dist) if sdet else None

        if uv_gap is not None:
            ug, vg = uv_gap
            in_b = 0.0 <= ug <= w_img - 1 and 0.0 <= vg <= h_img - 1
            uc = min(max(ug, 4.0), w_img - 5.0)
            vc = min(max(vg, 4.0), h_img - 5.0)
            ax_img.plot(
                uc, vc, marker="o", markersize=11, markerfacecolor="none",
                markeredgecolor="#ff9f43", markeredgewidth=2.1,
                label="IDSIA Baseline head",
            )
            if not in_b:
                ax_img.text(uc, max(12.0, vc - 7), f"GAP8 off ({ug:.0f},{vg:.0f})", color="#ff9f43", fontsize=7, ha="center")

        if uv_srv is not None:
            us, vs = uv_srv
            in_b = 0.0 <= us <= w_img - 1 and 0.0 <= vs <= h_img - 1
            ucs = min(max(us, 4.0), w_img - 5.0)
            vcs = min(max(vs, 4.0), h_img - 5.0)
            ax_img.plot(
                ucs, vcs, marker="+", markersize=13, markeredgewidth=2.3,
                color="#39d0ff", label="Server 160x160 head",
            )
            if not in_b:
                ax_img.text(ucs, max(12.0, vcs - 7), f"Srv off ({us:.0f},{vs:.0f})", color="#39d0ff", fontsize=7, ha="center")

        ax_img.set_xlim(-0.5, w_img - 0.5)
        ax_img.set_ylim(h_img - 0.5, -0.5)
        ax_img.set_xticks([])
        ax_img.set_yticks([])
        gain_tag = "raw" if abs(gain - 1.0) < 1e-3 else f"lin {gain:.1f}x"
        ax_img.set_title(
            f"seq={seq} (t={t_rel:.1f}s) — {tag} [{gain_tag}]",
            color="#e6edf3", fontsize=9.8, fontweight="bold", pad=5,
        )
        if r_i == 0:
            ax_img.legend(loc="lower right", fontsize=7.5, framealpha=0.75, facecolor="#161b22", edgecolor="#30363d", labelcolor="#e6edf3")

        # Panel B: Top-Down Metric Room Map ([-1.6, 1.6] x [0, 4.0]) + Unobstructed Readout Panel ([1.8, 3.9])
        ax_map.set_xlim(-1.65, 3.95)
        ax_map.set_ylim(-0.15, 4.05)
        ax_map.set_aspect("equal", adjustable="box")
        ax_map.set_xticks([-1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5])
        ax_map.set_yticks([0.0, 1.0, 2.0, 3.0, 4.0])
        ax_map.tick_params(colors="#8b949e", labelsize=7.8)
        for sp in ax_map.spines.values():
            sp.set_color("#30363d")

        # Room grid & HFOV cone
        for r_ring in (1.0, 2.0, 3.0, 4.0):
            arc = patches.Arc((0.0, 0.0), 2 * r_ring, 2 * r_ring, angle=0, theta1=46.5, theta2=133.5, color="#26303d", linestyle=":", linewidth=0.9)
            ax_map.add_patch(arc)
            if r_ring <= 3.5:
                ax_map.text(0.05, r_ring + 0.04, f"{r_ring:.0f}m", color="#6e7681", fontsize=7.0)
        for xg in (-1.0, -0.5, 0.0, 0.5, 1.0):
            ax_map.plot([xg, xg], [0.0, 4.0], color="#1c222b", linewidth=0.7, zorder=0)

        cone_x = 4.0 * math.tan(half_hfov_rad)
        ax_map.plot([0.0, -min(1.6, cone_x)], [0.0, min(1.6, cone_x) / math.tan(half_hfov_rad)], color="#3b4453", linestyle="--", linewidth=0.9)
        ax_map.plot([0.0, min(1.6, cone_x)], [0.0, min(1.6, cone_x) / math.tan(half_hfov_rad)], color="#3b4453", linestyle="--", linewidth=0.9)
        ax_map.axvline(1.72, color="#30363d", linewidth=1.0)
        ax_map.plot(0.0, 0.0, marker="^", markersize=8, color="#8b949e")
        ax_map.text(0.0, -0.10, "Drone", color="#8b949e", fontsize=7.2, ha="center", va="top")
        ax_map.set_xlabel("<- Left (+y)   [m]   Right (-y) ->", color="#8b949e", fontsize=8.0)
        ax_map.set_ylabel("Forward x [m]", color="#8b949e", fontsize=8.0)

        # Plot IDSIA Baseline point + arrow
        if math.isfinite(gx) and math.isfinite(gy):
            px_g, py_g = -gy, gx
            ax_map.plot(px_g, py_g, marker="o", markersize=8, color="#ff9f43", label="IDSIA Baseline", zorder=4)
            if math.isfinite(gphi):
                dx_a = 0.34 * math.sin(gphi)
                dy_a = -0.34 * math.cos(gphi)
                ax_map.arrow(px_g, py_g, dx_a, dy_a, head_width=0.09, head_length=0.10, fc="#ff9f43", ec="#ff9f43", length_includes_head=True, zorder=4)

        # Plot Server point + arrow
        if sdet and math.isfinite(sx) and math.isfinite(sy):
            px_s, py_s = -sy, sx
            ax_map.plot(px_s, py_s, marker="s", markersize=7.5, color="#39d0ff", label="Server (160x160)", zorder=5)
            if math.isfinite(sphi):
                dx_s = 0.34 * math.sin(sphi)
                dy_s = -0.34 * math.cos(sphi)
                ax_map.arrow(px_s, py_s, dx_s, dy_s, head_width=0.09, head_length=0.10, fc="#39d0ff", ec="#39d0ff", length_includes_head=True, zorder=5)

        if r_i == 0:
            ax_map.legend(loc="upper left", fontsize=7.4, framealpha=0.8, facecolor="#161b22", edgecolor="#30363d", labelcolor="#e6edf3")

        # Metrics panel on right side of Panel B (X in [1.80, 3.90])
        dx = sx - gx if (sdet and math.isfinite(gx)) else float("nan")
        dy = sy - gy if (sdet and math.isfinite(gy)) else float("nan")
        dxy = math.hypot(dx, dy) if (math.isfinite(dx) and math.isfinite(dy)) else float("nan")
        dphi_deg = _ang_diff_deg(sphi, gphi) if sdet else float("nan")
        gphi_deg = _wrap_deg(gphi)
        sphi_deg = _wrap_deg(sphi)

        lines = [
            f"IDSIA Baseline (160x96):",
            f"  x={_fmt(gx, '.2f')} m  y={_fmt(gy, '+.2f')} m",
            f"  z={_fmt(gz, '+.2f')} m  phi={_fmt(gphi_deg, '+.0f', 'd')}",
            f"  KF=({_fmt(gkx, '.2f')}, {_fmt(gky, '+.2f')})",
            "",
            f"Server (160x160 full):",
            f"  x={_fmt(sx, '.2f')} m  y={_fmt(sy, '+.2f')} m",
            f"  z={_fmt(sz, '+.2f')} m  phi={_fmt(sphi_deg, '+.0f', 'd')}",
            f"  conf={_fmt(sconf, '.2f')} | crop=({_fmt(cx, '.2f')},{_fmt(cy, '+.2f')})",
            "",
            f"Difference (Srv - GAP8):",
            f"  dx={_fmt(dx, '+.2f')}m  dy={_fmt(dy, '+.2f')}m",
            f"  |dXY|={_fmt(dxy, '.2f')}m  dPhi={_fmt(dphi_deg, '+.0f', 'd')}",
        ]
        ax_map.text(
            1.80,
            3.88,
            "\n".join(lines),
            color="#e6edf3",
            fontsize=8.2,
            family="monospace",
            va="top",
            ha="left",
            bbox={"boxstyle": "round,pad=0.4", "facecolor": "#161b22", "edgecolor": "#30363d"},
        )
        ax_map.set_title("Top-Down Map (phi=0 faces Drone, +/-180 back) & Readings", color="#8b949e", fontsize=9.0, pad=5)

        records.append(
            {
                "group": out_path.name,
                "seq": seq,
                "t_s": t_rel,
                "tag": tag,
                "gain": gain,
                "gap8_x": gx,
                "gap8_y": gy,
                "gap8_phi_deg": gphi_deg,
                "srv_x": sx,
                "srv_y": sy,
                "srv_phi_deg": sphi_deg,
                "srv_conf": sconf,
                "crop_x": cx,
                "crop_y": cy,
                "dxy": dxy,
                "dphi_deg": dphi_deg,
            }
        )

    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.968])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160, facecolor=fig.get_facecolor())
    plt.close(fig)
    return records


def build_eyeball_html(
    session_dir: Path,
    fig_paths: list[Path],
    all_records: list[dict[str, Any]],
    out_html: Path,
) -> Path:
    """Build standalone HTML sheet embedding the 3 eyeball figures and readings table."""
    img_blocks: list[str] = []
    for p in fig_paths:
        b64 = base64.b64encode(p.read_bytes()).decode("ascii")
        img_blocks.append(f"<h2>{html.escape(p.stem)}</h2>\n<img class='sheet' src='data:image/png;base64,{b64}'/>")

    rows_html = "\n".join(
        "<tr>"
        f"<td>{r['seq']}</td>"
        f"<td>{r['t_s']:.1f}s</td>"
        f"<td>{html.escape(r['tag'])}</td>"
        f"<td>({_fmt(r['gap8_x'], '.2f')}, {_fmt(r['gap8_y'], '+.2f')}, {_fmt(r['gap8_phi_deg'], '+.0f', 'd')})</td>"
        f"<td>({_fmt(r['srv_x'], '.2f')}, {_fmt(r['srv_y'], '+.2f')}, {_fmt(r['srv_phi_deg'], '+.0f', 'd')})</td>"
        f"<td>{_fmt(r['srv_conf'], '.2f')}</td>"
        f"<td>({_fmt(r['crop_x'], '.2f')}, {_fmt(r['crop_y'], '+.2f')})</td>"
        f"<td><b>{_fmt(r['dxy'], '.2f', ' m')}</b></td>"
        f"<td>{_fmt(r['dphi_deg'], '+.0f', 'd')}</td>"
        "</tr>"
        for r in all_records
    )

    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>IDSIA Baseline vs Server Eyeball Frame Comparison ({html.escape(session_dir.name)})</title>
<style>
  body {{ margin: 0; padding: 20px; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, monospace; background: #0d1117; color: #e6edf3; }}
  h1 {{ font-size: 20px; margin: 0 0 8px 0; }}
  h2 {{ font-size: 14px; color: #8b949e; text-transform: uppercase; letter-spacing: 0.7px; margin: 22px 0 8px 0; }}
  .sub {{ color: #8b949e; font-size: 13px; margin-bottom: 16px; }}
  table {{ width: 100%; border-collapse: collapse; background: #161b22; border: 1px solid #30363d; font-size: 12px; margin-bottom: 18px; }}
  th, td {{ padding: 7px 9px; border-bottom: 1px solid #21262d; text-align: left; font-variant-numeric: tabular-nums; }}
  th {{ color: #8b949e; background: #1c2128; }}
  img.sheet {{ width: 100%; max-width: 1400px; border: 1px solid #30363d; border-radius: 8px; display: block; margin-bottom: 18px; }}
</style>
</head>
<body>
  <h1>IDSIA Baseline vs. Server Model — Eyeball Frame Comparison ({html.escape(session_dir.name)})</h1>
  <div class="sub">
    Orange circle/arrow = IDSIA Baseline (GAP8 160x96) &nbsp;|&nbsp;
    Cyan cross/arrow = Server YOLOv8s-Pose + MeTRAbs (160x160) &nbsp;|&nbsp;
    Dashed red line = GAP8 96-row crop cutoff &nbsp;|&nbsp;
    Dark raw frames shown with pure linear constant gain (zero blur / zero EMA).
  </div>
  <table>
    <thead>
      <tr><th>seq</th><th>t</th><th>Regime</th><th>IDSIA Baseline (x, y, phi)</th><th>Server 160x160 (x, y, phi)</th><th>Conf</th><th>Server 160x96 Crop</th><th>|dXY|</th><th>dPhi</th></tr>
    </thead>
    <tbody>
      {rows_html}
    </tbody>
  </table>
  {''.join(img_blocks)}
</body>
</html>
"""
    out_html.write_text(doc, encoding="utf-8")
    return out_html


def auto_select_eyeball_groups(
    df_full: pd.DataFrame,
    min_gap: int = 30,
) -> list[tuple[str, str, list[tuple[int, str]]]]:
    """Automatically pick 3 groups x 4 representative frames from any evaluated session."""
    df = df_full.copy()
    det_mask = df["srv_detected"].fillna(0).astype(int) == 1
    det = df[det_mask].copy()
    if det.empty:
        det = df.copy()
    det["dxy"] = np.hypot(
        det["srv_x"].astype(float) - det["gap8_x"].astype(float),
        det["srv_y"].astype(float) - det["gap8_y"].astype(float),
    )
    det["abs_y"] = det["srv_y"].astype(float).abs()
    det["abs_phi"] = det["srv_phi"].astype(float).abs()
    det["score_f"] = det["score"].astype(float).fillna(0.0)

    def _pick_spaced(
        cand_df: pd.DataFrame,
        sort_col: str,
        ascending: bool,
        limit: int,
        used_seqs: set[int],
        label_fn,
    ) -> list[tuple[int, str]]:
        if cand_df.empty or limit <= 0:
            return []
        ordered = cand_df.sort_values(sort_col, ascending=ascending, na_position="last")
        picked: list[tuple[int, str]] = []
        for gap in (min_gap, 1):
            for _, row in ordered.iterrows():
                if len(picked) >= limit:
                    break
                seq = int(row["seq"])
                if seq in used_seqs:
                    continue
                if any(abs(seq - prev) < gap for prev in used_seqs):
                    continue
                used_seqs.add(seq)
                picked.append((seq, label_fn(row)))
            if len(picked) >= limit or gap == 1:
                break
        return picked

    # Group 1: Biggest disagreements (far, close, lateral edge, overall)
    hi = det[det["score_f"] >= 0.35]
    if hi.empty:
        hi = det
    used1: set[int] = set()
    g1: list[tuple[int, str]] = []
    g1.extend(
        _pick_spaced(
            hi[hi["srv_x"] >= 2.0],
            "dxy",
            False,
            1,
            used1,
            lambda r: f"Far Range (~{r['srv_x']:.1f} m) Disagreement",
        )
    )
    g1.extend(
        _pick_spaced(
            hi[hi["srv_x"] <= 0.9],
            "dxy",
            False,
            1,
            used1,
            lambda r: f"Very Close (~{r['srv_x']:.1f} m) Disagreement",
        )
    )
    g1.extend(
        _pick_spaced(
            hi[hi["abs_y"] >= 0.5],
            "dxy",
            False,
            1,
            used1,
            lambda r: f"Lateral Edge (y={r['srv_y']:+.2f} m) Disagreement",
        )
    )
    if len(g1) < 4:
        g1.extend(
            _pick_spaced(
                hi,
                "dxy",
                False,
                4 - len(g1),
                used1,
                lambda r: f"Large Disagreement (|dXY|={r['dxy']:.2f} m)" if math.isfinite(float(r["dxy"])) else "Large Disagreement",
            )
        )

    # Group 2: Back-facing detections + lowest-confidence outliers
    used2: set[int] = set()
    g2: list[tuple[int, str]] = []
    back_cand = det[(det["score_f"] >= 0.30) & (det["abs_phi"] >= 2.35)]
    if back_cand.empty:
        back_cand = det[det["score_f"] >= 0.25] if not det[det["score_f"] >= 0.25].empty else det
    g2.extend(
        _pick_spaced(
            back_cand,
            "abs_phi",
            False,
            2,
            used2,
            lambda r: f"Back-Facing / High Yaw ({math.degrees(wrap_angle_rad(float(r['srv_phi']))):+.0f} deg)",
        )
    )
    low_cand = det[det["score_f"] < 0.25]
    if low_cand.empty:
        low_cand = det
    g2.extend(
        _pick_spaced(
            low_cand,
            "score_f",
            True,
            4 - len(g2),
            used2,
            lambda r: f"Low-Confidence Detection (conf={r['score_f']:.2f})",
        )
    )

    # Group 3: Normal mid-range centered facing frames
    used3: set[int] = set()
    norm_cand = det[
        (det["score_f"] >= 0.50)
        & (det["srv_x"] >= 1.1)
        & (det["srv_x"] <= 2.1)
        & (det["abs_y"] <= 0.35)
        & (det["abs_phi"] <= 0.8)
    ]
    if norm_cand.empty:
        norm_cand = det.sort_values("score_f", ascending=False)
    g3 = _pick_spaced(
        norm_cand,
        "dxy",
        True,
        4,
        used3,
        lambda r: f"Normal Mid-Range (~{r['srv_x']:.1f} m)",
    )

    return [
        (
            "eyeball_1_biggest_diffs.png",
            "Group 1 — Biggest IDSIA Baseline vs. Server Disagreements",
            g1,
        ),
        (
            "eyeball_2_backfacing_and_outliers.png",
            "Group 2 — Back-Facing Detection & Low-Confidence Outliers",
            g2,
        ),
        (
            "eyeball_3_normal_frames.png",
            "Group 3 — Normal Mid-Range Frames (Centered, Facing Drone)",
            g3,
        ),
    ]


def generate_all_eyeball_sheets(
    session_dir: Path,
    out_dir: Path,
    groups: Optional[list[tuple[str, str, list[tuple[int, str]]]]] = None,
    auto: bool = False,
) -> tuple[list[Path], Path, list[dict[str, Any]]]:
    df_full = pd.read_csv(session_dir / "unified_full_160x160.csv")
    crop_csv = session_dir / "unified_crop_160x96.csv"
    df_crop = pd.read_csv(crop_csv) if crop_csv.exists() else None
    cal = default_himax_calibration(160, 160)

    selected_groups = groups if groups is not None else (auto_select_eyeball_groups(df_full) if auto else DEFAULT_EYEBALL_GROUPS)
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_paths: list[Path] = []
    all_records: list[dict[str, Any]] = []
    for fname, title, selections in selected_groups:
        fpath = out_dir / fname
        recs = render_eyeball_group(
            session_dir=session_dir,
            df_full=df_full,
            df_crop=df_crop,
            selections=selections,
            title=title,
            out_path=fpath,
            K=cal.K,
            dist=cal.dist,
        )
        fig_paths.append(fpath)
        all_records.extend(recs)

    out_html = build_eyeball_html(session_dir, fig_paths, all_records, out_dir / "eyeball_comparison.html")
    return fig_paths, out_html, all_records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session-dir", required=True, help="Session folder with frames_raw and unified_*.csv")
    parser.add_argument("--out-dir", required=True, help="Output directory for PNG sheets and HTML")
    parser.add_argument("--auto", action="store_true", help="Automatically select representative frames from unified CSV")
    args = parser.parse_args()

    fig_paths, out_html, recs = generate_all_eyeball_sheets(Path(args.session_dir), Path(args.out_dir), auto=args.auto)
    for p in fig_paths:
        print(f"[eyeball] {p} ({p.stat().st_size} B)")
    print(f"[eyeball] HTML -> {out_html} ({len(recs)} frames)")


if __name__ == "__main__":
    main()
