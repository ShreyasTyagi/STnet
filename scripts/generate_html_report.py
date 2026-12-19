#!/usr/bin/env python3
"""Generate a self-contained dark-theme HTML report comparing GAP8 Frontnet, Server models, KF, and Wi-Fi link telemetry."""

from __future__ import annotations

import argparse
import base64
from datetime import datetime
import html
import json
import math
from pathlib import Path
import sys
from typing import Any, Optional, Sequence

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from offload.analysis import (  # noqa: E402
    _ensure_kf_columns,
    compute_direct_comparison,
    compute_glitch_stats,
)
from offload.geometry import enhance_grayscale, wrap_angle_rad  # noqa: E402
from offload.kalman import allan_first_diff_variance  # noqa: E402


# Palette matching the dark GitHub-style verification dashboard
BG_CARD = "#161b22"
BG_PAGE = "#0d1117"
BORDER = "#30363d"
GRID_LINE = "#21262d"
TEXT_MAIN = "#e6edf3"
TEXT_MUTED = "#8b949e"
TEXT_LEGEND = "#c9d1d9"

CLR_AMBER = "#d29922"
CLR_GREEN = "#3fb950"
CLR_BLUE = "#58a6ff"
CLR_PURPLE = "#bc8cff"
CLR_RED = "#ff7b72"
CLR_CYAN = "#39c5cf"


def _fmt(val: Optional[float], spec: str = ".3f", scale: float = 1.0, suffix: str = "") -> str:
    if val is None or not isinstance(val, (int, float, np.floating, np.integer)):
        return "N/A"
    fval = float(val)
    if not math.isfinite(fval):
        return "N/A"
    return f"{format(fval * scale, spec)}{suffix}"


def _esc(val: Any) -> str:
    return html.escape(str(val), quote=True)


def discover_session_dir(path: Path) -> Path:
    """Resolve either a session dir directly or the newest child dir containing frames.csv / unified_*.csv."""
    if (path / "frames.csv").exists() or any(path.glob("unified_*.csv")):
        return path
    candidates = sorted(
        {p.parent for p in list(path.glob("**/frames.csv")) + list(path.glob("**/unified_*.csv"))}
    )
    if not candidates:
        raise FileNotFoundError(f"No session containing frames.csv or unified_*.csv found under {path}")
    return candidates[-1]


def _load_manifest(session_dir: Path) -> dict[str, Any]:
    for cand in (session_dir / "session_manifest.json", session_dir.parent / "session_manifest.json"):
        if cand.exists():
            try:
                return json.loads(cand.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                pass
    return {}


def _series_axis_stats(raw: np.ndarray, filt: Optional[np.ndarray] = None, is_angle: bool = False) -> dict[str, float]:
    """Compute raw + filtered mean, std, first-diff jitter RMS, TV, Allan white sigma, and reductions."""
    valid = np.isfinite(raw)
    if not np.any(valid):
        return {
            "raw_mean": float("nan"),
            "raw_std": float("nan"),
            "filt_std": float("nan"),
            "raw_jitter_rms": float("nan"),
            "filt_jitter_rms": float("nan"),
            "jitter_red_pct": float("nan"),
            "tv_red_pct": float("nan"),
            "allan_sigma": float("nan"),
        }

    def _diffs(arr: np.ndarray) -> np.ndarray:
        ok = np.isfinite(arr[:-1]) & np.isfinite(arr[1:])
        if not np.any(ok):
            return np.empty(0, dtype=np.float64)
        d = np.diff(arr)[ok]
        if is_angle:
            d = np.array([wrap_angle_rad(float(v)) for v in d], dtype=np.float64)
        return d

    r_diffs = _diffs(raw)
    r_jrms = float(math.sqrt(np.mean(r_diffs * r_diffs))) if r_diffs.size else float("nan")
    r_tv = float(np.sum(np.abs(r_diffs))) if r_diffs.size else float("nan")
    allan_var = allan_first_diff_variance(raw[valid])
    allan_sig = float(math.sqrt(allan_var)) if (math.isfinite(allan_var) and allan_var >= 0.0) else float("nan")

    out: dict[str, float] = {
        "raw_mean": float(np.mean(raw[valid])),
        "raw_std": float(np.std(raw[valid], ddof=1)) if np.sum(valid) > 1 else 0.0,
        "filt_std": float("nan"),
        "raw_jitter_rms": r_jrms,
        "filt_jitter_rms": float("nan"),
        "jitter_red_pct": float("nan"),
        "tv_red_pct": float("nan"),
        "allan_sigma": allan_sig,
    }
    if filt is not None:
        f_ok = np.isfinite(filt)
        if np.any(f_ok):
            out["filt_std"] = float(np.std(filt[f_ok], ddof=1)) if np.sum(f_ok) > 1 else 0.0
            f_diffs = _diffs(filt)
            if f_diffs.size and math.isfinite(r_jrms) and r_jrms > 1e-12:
                f_jrms = float(math.sqrt(np.mean(f_diffs * f_diffs)))
                f_tv = float(np.sum(np.abs(f_diffs)))
                out["filt_jitter_rms"] = f_jrms
                out["jitter_red_pct"] = (1.0 - f_jrms / r_jrms) * 100.0
                if math.isfinite(r_tv) and r_tv > 1e-12:
                    out["tv_red_pct"] = (1.0 - f_tv / r_tv) * 100.0
    return out


def _downsample_minmax(
    x: np.ndarray,
    y: np.ndarray,
    max_points: int = 480,
) -> tuple[np.ndarray, np.ndarray]:
    """Preserve sharp spikes and drops while keeping SVG polylines lightweight."""
    mask = np.isfinite(x) & np.isfinite(y)
    xv = x[mask]
    yv = y[mask]
    n = xv.size
    if n <= max_points:
        return xv, yv
    bins = max(2, max_points // 2)
    edges = np.linspace(0, n, bins + 1, dtype=int)
    idx_keep: list[int] = []
    for i in range(bins):
        lo, hi = int(edges[i]), int(edges[i + 1])
        if lo >= hi:
            continue
        seg = yv[lo:hi]
        i_min = lo + int(np.argmin(seg))
        i_max = lo + int(np.argmax(seg))
        if i_min == i_max:
            idx_keep.append(i_min)
        elif i_min < i_max:
            idx_keep.extend([i_min, i_max])
        else:
            idx_keep.extend([i_max, i_min])
    return xv[idx_keep], yv[idx_keep]


def _render_svg_timeseries(
    title: str,
    unit: str,
    t_s: np.ndarray,
    series: Sequence[dict[str, Any]],
    *,
    width: int = 560,
    height: int = 230,
    ref_lines: Sequence[tuple[float, str, str]] = (),
    markers: Optional[tuple[np.ndarray, np.ndarray, str, str]] = None,
) -> str:
    """Render a crisp dark-theme SVG time-series chart with auto y-range, grid, and legend."""
    x_left, x_right = 54.0, float(width - 16)
    y_top, y_bot = 36.0, float(height - 28)

    all_t: list[np.ndarray] = []
    all_y: list[np.ndarray] = []
    for s in series:
        st = s.get("t", t_s)
        sy = np.asarray(s["y"], dtype=np.float64)
        mask = np.isfinite(st) & np.isfinite(sy)
        if np.any(mask):
            all_t.append(st[mask])
            all_y.append(sy[mask])
    for rv, _, _ in ref_lines:
        if math.isfinite(rv):
            all_y.append(np.array([rv], dtype=np.float64))

    t_min = float(min(a.min() for a in all_t)) if all_t else 0.0
    t_max = float(max(a.max() for a in all_t)) if all_t else 1.0
    if t_max <= t_min:
        t_max = t_min + 1.0

    y_min = float(min(a.min() for a in all_y)) if all_y else 0.0
    y_max = float(max(a.max() for a in all_y)) if all_y else 1.0
    span = y_max - y_min
    if span <= 1e-6:
        pad = max(0.1, abs(y_min) * 0.1)
    else:
        pad = span * 0.08
    y_lo, y_hi = y_min - pad, y_max + pad

    def _px_x(tv: float) -> float:
        return x_left + ((tv - t_min) / (t_max - t_min)) * (x_right - x_left)

    def _px_y(yv: float) -> float:
        return y_bot - ((yv - y_lo) / (y_hi - y_lo)) * (y_bot - y_top)

    parts: list[str] = [
        f"<svg viewBox='0 0 {width} {height}' width='{width}' height='{height}' xmlns='http://www.w3.org/2000/svg'>",
        f"<rect x='0' y='0' width='{width}' height='{height}' rx='8' fill='{BG_PAGE}' stroke='{BORDER}'/>",
        f"<text x='{int(x_left)}' y='18' fill='{TEXT_MAIN}' font-size='12' font-family='monospace' font-weight='700'>{_esc(title)}</text>",
        f"<text x='{int(x_right)}' y='18' fill='{TEXT_MUTED}' font-size='10' font-family='monospace' text-anchor='end'>{_esc(unit)}</text>",
    ]

    # 5 horizontal grid lines + labels
    for i in range(5):
        frac = i / 4.0
        yv = y_lo + frac * (y_hi - y_lo)
        py = y_bot - frac * (y_bot - y_top)
        parts.append(f"<line x1='{x_left:.1f}' y1='{py:.1f}' x2='{x_right:.1f}' y2='{py:.1f}' stroke='{GRID_LINE}'/>")
        parts.append(
            f"<text x='{x_left - 6:.1f}' y='{py + 3:.1f}' fill='{TEXT_MUTED}' font-size='10' "
            f"font-family='monospace' text-anchor='end'>{yv:.2f}</text>"
        )

    # X axis labels
    for frac in (0.0, 0.5, 1.0):
        tv = t_min + frac * (t_max - t_min)
        px = x_left + frac * (x_right - x_left)
        parts.append(
            f"<text x='{px:.1f}' y='{height - 10}' fill='{TEXT_MUTED}' font-size='10' "
            f"font-family='monospace' text-anchor='middle'>{tv:.1f}s</text>"
        )

    # Reference lines
    for rv, r_color, r_label in ref_lines:
        if math.isfinite(rv):
            py = _px_y(rv)
            parts.append(
                f"<line x1='{x_left:.1f}' y1='{py:.1f}' x2='{x_right:.1f}' y2='{py:.1f}' "
                f"stroke='{r_color}' stroke-width='1.0' stroke-dasharray='4,4' opacity='0.7'/>"
            )

    # Series polylines
    for s in series:
        st = np.asarray(s.get("t", t_s), dtype=np.float64)
        sy = np.asarray(s["y"], dtype=np.float64)
        if not np.any(np.isfinite(st) & np.isfinite(sy)):
            continue
        tx, ty = _downsample_minmax(st, sy, max_points=480)
        pts = " ".join(f"{_px_x(float(a)):.1f},{_px_y(float(b)):.1f}" for a, b in zip(tx, ty))
        sw = s.get("width", 1.5)
        dash = f" stroke-dasharray='{s['dash']}'" if s.get("dash") else ""
        op = f" opacity='{s['opacity']}'" if s.get("opacity") is not None else ""
        parts.append(
            f"<polyline fill='none' stroke='{s['color']}' stroke-width='{sw}'{dash}{op} points='{pts}'/>"
        )

    # Optional event markers (e.g. dropped frame spikes)
    if markers is not None:
        mt, my, m_color, m_label = markers
        if mt.size > 0:
            for tv, yv in zip(mt, my):
                if math.isfinite(tv) and math.isfinite(yv):
                    parts.append(
                        f"<circle cx='{_px_x(float(tv)):.1f}' cy='{_px_y(float(yv)):.1f}' r='3.0' fill='{m_color}'/>"
                    )

    # Legend strip at top
    lx = 60.0
    for s in series:
        if not np.any(np.isfinite(np.asarray(s["y"], dtype=np.float64))):
            continue
        lbl = s["label"]
        parts.append(f"<rect x='{lx:.1f}' y='24' width='10' height='3' fill='{s['color']}'/>")
        parts.append(f"<text x='{lx + 14:.1f}' y='29' fill='{TEXT_LEGEND}' font-size='10' font-family='monospace'>{_esc(lbl)}</text>")
        lx += 22.0 + len(lbl) * 6.3
    if markers is not None and markers[0].size > 0:
        parts.append(f"<circle cx='{lx + 5:.1f}' cy='25.5' r='3' fill='{markers[2]}'/>")
        parts.append(f"<text x='{lx + 13:.1f}' y='29' fill='{TEXT_LEGEND}' font-size='10' font-family='monospace'>{_esc(markers[3])}</text>")

    parts.append("</svg>")
    return "\n".join(parts)


def _render_svg_topdown(
    gx: np.ndarray,
    gy: np.ndarray,
    gkfx: np.ndarray,
    gkfy: np.ndarray,
    sx: Optional[np.ndarray],
    sy: Optional[np.ndarray],
    skfx: Optional[np.ndarray],
    skfy: Optional[np.ndarray],
    width: int = 560,
    height: int = 300,
) -> str:
    """Top-down X (up) vs Y (left) trajectory SVG matching user reference layout."""
    x_left, x_right = 54.0, float(width - 18)
    y_top, y_bot = 36.0, float(height - 34)

    xs_all = [a[np.isfinite(a)] for a in (gx, gkfx, sx, skfx) if a is not None]
    ys_all = [a[np.isfinite(a)] for a in (gy, gkfy, sy, skfy) if a is not None]
    xs_cat = np.concatenate([a for a in xs_all if a.size > 0]) if any(a.size > 0 for a in xs_all) else np.array([0.0, 3.0])
    ys_cat = np.concatenate([a for a in ys_all if a.size > 0]) if any(a.size > 0 for a in ys_all) else np.array([-1.0, 1.0])

    # Top-down camera frame: +X up (forward range), +Y left (negative screen X shifts left)
    x_min, x_max = float(np.percentile(xs_cat, 1)) - 0.15, float(np.percentile(xs_cat, 99)) + 0.15
    y_min, y_max = float(np.percentile(ys_cat, 1)) - 0.15, float(np.percentile(ys_cat, 99)) + 0.15
    x_min = min(0.0, x_min)
    if x_max <= x_min:
        x_max = x_min + 1.0
    if y_max <= y_min:
        y_max = y_min + 1.0
    y_abs = max(abs(y_min), abs(y_max), 0.5)
    y_lo, y_hi = -y_abs, y_abs

    def _screen_x(y_left_m: float) -> float:
        # +Y is left on top-down camera plane
        return x_left + ((y_hi - y_left_m) / (y_hi - y_lo)) * (x_right - x_left)

    def _screen_y(x_fwd_m: float) -> float:
        return y_bot - ((x_fwd_m - x_min) / (x_max - x_min)) * (y_bot - y_top)

    def _poly(xa: Optional[np.ndarray], ya: Optional[np.ndarray], color: str, sw: float, opacity: float = 0.9) -> str:
        if xa is None or ya is None:
            return ""
        ok = np.isfinite(xa) & np.isfinite(ya)
        if not np.any(ok):
            return ""
        xv, yv = xa[ok], ya[ok]
        step = max(1, xv.size // 450)
        xv, yv = xv[::step], yv[::step]
        pts = " ".join(f"{_screen_x(float(b)):.1f},{_screen_y(float(a)):.1f}" for a, b in zip(xv, yv))
        return f"<polyline fill='none' stroke='{color}' stroke-width='{sw}' opacity='{opacity}' points='{pts}'/>"

    parts = [
        f"<svg viewBox='0 0 {width} {height}' width='{width}' height='{height}' xmlns='http://www.w3.org/2000/svg'>",
        f"<rect x='0' y='0' width='{width}' height='{height}' rx='8' fill='{BG_PAGE}' stroke='{BORDER}'/>",
        f"<text x='{int(x_left)}' y='18' fill='{TEXT_MAIN}' font-size='12' font-family='monospace' font-weight='700'>Top-Down Person Trajectory (+X Forward Up, +Y Left)</text>",
    ]
    for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
        xv = x_min + frac * (x_max - x_min)
        sy_px = _screen_y(xv)
        parts.append(f"<line x1='{x_left:.1f}' y1='{sy_px:.1f}' x2='{x_right:.1f}' y2='{sy_px:.1f}' stroke='{GRID_LINE}'/>")
        parts.append(f"<text x='{x_left - 6:.1f}' y='{sy_px + 3:.1f}' fill='{TEXT_MUTED}' font-size='10' font-family='monospace' text-anchor='end'>{xv:.1f}m</text>")
    for yv in (-y_abs, 0.0, y_abs):
        sx_px = _screen_x(yv)
        parts.append(f"<line x1='{sx_px:.1f}' y1='{y_top:.1f}' x2='{sx_px:.1f}' y2='{y_bot:.1f}' stroke='{GRID_LINE}'/>")
        parts.append(f"<text x='{sx_px:.1f}' y='{height - 18}' fill='{TEXT_MUTED}' font-size='10' font-family='monospace' text-anchor='middle'>y={yv:+.1f}m</text>")

    parts.append(_poly(gx, gy, CLR_AMBER, 1.2, 0.45))
    parts.append(_poly(gkfx, gkfy, CLR_GREEN, 1.9, 0.90))
    parts.append(_poly(sx, sy, CLR_BLUE, 1.3, 0.45))
    parts.append(_poly(skfx, skfy, CLR_CYAN, 2.0, 0.95))

    # Drone origin marker at (0, 0)
    parts.append(f"<circle cx='{_screen_x(0.0):.1f}' cy='{_screen_y(0.0):.1f}' r='5' fill='{CLR_RED}'/>")
    parts.append(f"<text x='{_screen_x(0.0) + 8:.1f}' y='{_screen_y(0.0) + 3:.1f}' fill='{CLR_RED}' font-size='10' font-family='monospace'>Drone (0,0)</text>")

    parts.append(f"<text x='54' y='{height - 5}' fill='{CLR_AMBER}' font-size='10' font-family='monospace'>Amber: GAP8 Raw</text>")
    parts.append(f"<text x='168' y='{height - 5}' fill='{CLR_GREEN}' font-size='10' font-family='monospace'>Green: GAP8+KF</text>")
    parts.append(f"<text x='278' y='{height - 5}' fill='{CLR_BLUE}' font-size='10' font-family='monospace'>Blue: Srv Raw</text>")
    parts.append(f"<text x='382' y='{height - 5}' fill='{CLR_CYAN}' font-size='10' font-family='monospace'>Cyan: Srv+KF</text>")
    parts.append("</svg>")
    return "\n".join(parts)


def _metric_stats_row(
    channel: str,
    metric: str,
    series: Optional[pd.Series],
    unit: str = "",
    vary_hint: str = "varies",
    std_threshold: float = 0.5,
) -> dict[str, Any]:
    if series is None or series.dropna().empty:
        return {
            "channel": channel,
            "metric": metric,
            "n": 0,
            "min": "N/A",
            "p50": "N/A",
            "mean": "N/A",
            "std": "N/A",
            "p95": "N/A",
            "max": "N/A",
            "nunique": 0,
            "pill": "fail",
            "verdict": "Unavailable",
        }
    vals = series.dropna().to_numpy(dtype=np.float64)
    nunique = int(series.dropna().nunique())
    vmin, vmed, vmean, vstd, vp95, vmax = (
        float(np.min(vals)),
        float(np.median(vals)),
        float(np.mean(vals)),
        float(np.std(vals, ddof=1)) if vals.size > 1 else 0.0,
        float(np.percentile(vals, 95)),
        float(np.max(vals)),
    )
    span = vmax - vmin
    if nunique <= 1 or span <= 1e-9:
        pill, verdict = "fail", "Static (constant)"
    elif vary_hint == "delta_nonzero":
        if vmax > 0:
            pill, verdict = "pass", "Varies"
        else:
            pill, verdict = "fail", "Static (zero)"
    elif vary_hint == "rf_signal":
        # Need >=12 dBm swing / >=3.5 dBm std for good RF diversity
        if span >= 12.0 and vstd >= 3.5:
            pill, verdict = "pass", "Good variation"
        elif span >= 5.0:
            pill, verdict = "warn", f"Limited ({span:.1f} dB span)"
        else:
            pill, verdict = "fail", f"Nearly static ({span:.1f} dB)"
    elif vstd >= std_threshold or span >= std_threshold * 3.0:
        pill, verdict = "pass", "Varies"
    else:
        pill, verdict = "warn", "Mild variation"

    sfx = f" {unit}" if unit else ""
    return {
        "channel": channel,
        "metric": metric,
        "n": int(vals.size),
        "min": f"{vmin:.3f}{sfx}",
        "p50": f"{vmed:.3f}{sfx}",
        "mean": f"{vmean:.3f}{sfx}",
        "std": f"{vstd:.3f}{sfx}",
        "p95": f"{vp95:.3f}{sfx}",
        "max": f"{vmax:.3f}{sfx}",
        "nunique": nunique,
        "pill": pill,
        "verdict": verdict,
    }


def _select_sample_thumbnails(
    session_dir: Path,
    df_frames: pd.DataFrame,
    df_full: Optional[pd.DataFrame],
    df_crop: Optional[pd.DataFrame],
    max_thumbs: int = 6,
) -> list[dict[str, Any]]:
    """Select representative 160x160 brightened PNG frames encoded as base64 data URIs."""
    if df_frames.empty or "frame_file" not in df_frames.columns:
        return []
    n = len(df_frames)
    picked_indices: list[tuple[int, str]] = [(0, "Start")]

    if df_full is not None and not df_full.empty and len(df_full) == n:
        det_f = df_full["srv_detected"].to_numpy(dtype=bool)
        if "srv_phi" in df_full.columns:
            sphi_deg = np.degrees(df_full["srv_phi"].to_numpy(dtype=np.float64))
            back_idx = np.where(det_f & np.isfinite(sphi_deg) & (np.abs(sphi_deg) > 110.0))[0]
            if back_idx.size > 0:
                scores = df_full["score"].to_numpy(dtype=np.float64)[back_idx] if "score" in df_full.columns else np.ones(back_idx.size)
                best_b = int(back_idx[int(np.argmax(scores))])
                picked_indices.append((best_b, "Back-Facing"))
        miss_idx = np.where(~det_f)[0]
        if miss_idx.size > 0:
            picked_indices.append((int(miss_idx[0]), "Srv Miss"))
        dx = df_full["srv_x"].to_numpy(dtype=np.float64) - df_full["gap8_x"].to_numpy(dtype=np.float64)
        dy = df_full["srv_y"].to_numpy(dtype=np.float64) - df_full["gap8_y"].to_numpy(dtype=np.float64)
        dxy = np.where(det_f, np.hypot(dx, dy), -1.0)
        if np.max(dxy) > 0:
            picked_indices.append((int(np.argmax(dxy)), "Peak |Srv-GAP8|"))
        valid_sx = np.where(det_f, df_full["srv_x"].to_numpy(dtype=np.float64), -1.0)
        if np.max(valid_sx) > 0:
            picked_indices.append((int(np.argmax(valid_sx)), "Max Range"))

    picked_indices.extend([(n // 3, "Early-Mid"), ((2 * n) // 3, "Late-Mid"), (n - 1, "End")])

    seen: set[int] = set()
    final_picks: list[tuple[int, str]] = []
    for idx, tag in picked_indices:
        idx = max(0, min(n - 1, idx))
        if idx not in seen:
            seen.add(idx)
            final_picks.append((idx, tag))
        if len(final_picks) >= max_thumbs:
            break

    import cv2

    t0 = float(df_frames["host_rx_ts_s"].iloc[0]) if "host_rx_ts_s" in df_frames.columns else 0.0
    cards: list[dict[str, Any]] = []
    for idx, tag in final_picks:
        row = df_frames.iloc[idx]
        rel = str(row["frame_file"])
        name = Path(rel).name
        enh_path = session_dir / "frames_enhanced" / name
        raw_path = session_dir / rel
        b64 = ""
        if enh_path.exists():
            b64 = base64.b64encode(enh_path.read_bytes()).decode("ascii")
        elif raw_path.exists():
            b64 = base64.b64encode(raw_path.read_bytes()).decode("ascii")
        if not b64:
            continue

        t_rel = float(row["host_rx_ts_s"]) - t0 if "host_rx_ts_s" in df_frames.columns else 0.0
        g_phi = f", {math.degrees(float(row['gap8_phi'])):+.0f}d" if ("gap8_phi" in row and pd.notna(row["gap8_phi"])) else ""
        g_str = f"({row['gap8_x']:.2f}, {row['gap8_y']:+.2f}{g_phi})" if "gap8_x" in row else "N/A"
        f_str = "N/A"
        if df_full is not None and idx < len(df_full):
            rf = df_full.iloc[idx]
            if int(rf["srv_detected"]) == 1:
                fp = f", {math.degrees(float(rf['srv_phi'])):+.0f}d" if pd.notna(rf.get("srv_phi")) else ""
                f_str = f"({rf['srv_x']:.2f}, {rf['srv_y']:+.2f}{fp})"
            else:
                f_str = "MISS"
        c_str = "N/A"
        if df_crop is not None and idx < len(df_crop):
            rc = df_crop.iloc[idx]
            if int(rc["srv_detected"]) == 1:
                cp = f", {math.degrees(float(rc['srv_phi'])):+.0f}d" if pd.notna(rc.get("srv_phi")) else ""
                c_str = f"({rc['srv_x']:.2f}, {rc['srv_y']:+.2f}{cp})"
            else:
                c_str = "MISS"
        cards.append(
            {
                "tag": tag,
                "seq": int(row.get("seq", idx)),
                "t_rel": t_rel,
                "gap8": g_str,
                "full": f_str,
                "crop": c_str,
                "data_uri": f"data:image/png;base64,{b64}",
            }
        )
    return cards


def build_html_report(
    session_dir: Path,
    results_dir: Optional[Path] = None,
    title: Optional[str] = None,
) -> tuple[str, dict[str, Any]]:
    """Build complete dark-theme HTML report string and return structured summary."""
    sdir = discover_session_dir(session_dir)
    manifest = _load_manifest(sdir)

    frames_csv = sdir / "frames.csv"
    df_frames = pd.read_csv(frames_csv) if frames_csv.exists() else pd.DataFrame()
    full_csv = sdir / "unified_full_160x160.csv"
    crop_csv = sdir / "unified_crop_160x96.csv"
    df_full = _ensure_kf_columns(pd.read_csv(full_csv)) if full_csv.exists() else None
    df_crop = _ensure_kf_columns(pd.read_csv(crop_csv)) if crop_csv.exists() else None

    if df_frames.empty and df_full is None and df_crop is None:
        raise FileNotFoundError(f"No frames.csv or unified_*.csv data found in {sdir}")

    base_df = df_full if df_full is not None else (df_crop if df_crop is not None else df_frames)
    n_frames = len(base_df)
    ts = base_df["host_rx_ts_s"].to_numpy(dtype=np.float64)
    t0 = float(ts[0]) if n_frames > 0 else 0.0
    t_rel = ts - t0
    duration_s = float(t_rel[-1]) if n_frames > 1 else 0.0
    avg_fps = (n_frames - 1) / duration_s if duration_s > 0 else 0.0

    # Wi-Fi / Radio auxiliary CSVs
    dfp = pd.read_csv(sdir / "wifi_ping.csv") if (sdir / "wifi_ping.csv").exists() else pd.DataFrame()
    dfs = pd.read_csv(sdir / "wifi_station.csv") if (sdir / "wifi_station.csv").exists() else pd.DataFrame()
    dft = pd.read_csv(sdir / "wifi_tcp.csv") if (sdir / "wifi_tcp.csv").exists() else pd.DataFrame()
    dfn = pd.read_csv(sdir / "wifi_netdev.csv") if (sdir / "wifi_netdev.csv").exists() else pd.DataFrame()
    dfr = pd.read_csv(sdir / "radio_link.csv") if (sdir / "radio_link.csv").exists() else pd.DataFrame()

    # Load precomputed metrics.json if available, else compute on the fly
    comp_full: Optional[dict[str, Any]] = None
    glitch_full: Optional[dict[str, Any]] = None
    comp_crop: Optional[dict[str, Any]] = None
    glitch_crop: Optional[dict[str, Any]] = None

    if results_dir is not None:
        for var, holder_name in (("full", "full"), ("crop", "crop")):
            mpath = results_dir / f"compare_{var}" / "metrics.json"
            if mpath.exists():
                mjson = json.loads(mpath.read_text(encoding="utf-8"))
                dc = mjson.get("direct_overall")
                og = mjson.get("overall_glitch")
                if holder_name == "full":
                    comp_full, glitch_full = dc, og
                else:
                    comp_crop, glitch_crop = dc, og

    if comp_full is None and df_full is not None:
        comp_full = compute_direct_comparison(df_full)
        glitch_full = compute_glitch_stats(df_full)
    if comp_crop is None and df_crop is not None:
        comp_crop = compute_direct_comparison(df_crop)
        glitch_crop = compute_glitch_stats(df_crop)

    # Gap8 KF fallback if no unified CSVs
    kf_base = _ensure_kf_columns(base_df)
    g_stats_x = _series_axis_stats(kf_base["gap8_x"].to_numpy(dtype=np.float64), kf_base["gap8_kf_x"].to_numpy(dtype=np.float64))
    g_stats_y = _series_axis_stats(kf_base["gap8_y"].to_numpy(dtype=np.float64), kf_base["gap8_kf_y"].to_numpy(dtype=np.float64))
    g_stats_phi = _series_axis_stats(kf_base["gap8_phi"].to_numpy(dtype=np.float64), kf_base["gap8_kf_phi"].to_numpy(dtype=np.float64), is_angle=True)
    g_stats_z = _series_axis_stats(kf_base["gap8_z"].to_numpy(dtype=np.float64) if "gap8_z" in kf_base.columns else np.full(n_frames, np.nan))

    # Dropped frames & stream dt metrics
    if not df_frames.empty and "host_dt_ms" in df_frames.columns:
        dt_ms = df_frames["host_dt_ms"].to_numpy(dtype=np.float64)
        dt_pos = dt_ms[dt_ms > 0]
        dt_med = float(np.median(dt_pos)) if dt_pos.size else float("nan")
        dt_p95 = float(np.percentile(dt_pos, 95)) if dt_pos.size else float("nan")
        dt_max = float(np.max(dt_pos)) if dt_pos.size else float("nan")
        gt50 = int(np.sum(dt_pos > 50.0)) if dt_pos.size else 0
    else:
        diffs_ms = np.diff(ts) * 1000.0
        dt_med = float(np.median(diffs_ms)) if diffs_ms.size else float("nan")
        dt_p95 = float(np.percentile(diffs_ms, 95)) if diffs_ms.size else float("nan")
        dt_max = float(np.max(diffs_ms)) if diffs_ms.size else float("nan")
        gt50 = int(np.sum(diffs_ms > 50.0)) if diffs_ms.size else 0

    dropped_total = int(df_frames["dropped_since_prev"].fillna(0).sum()) if ("dropped_since_prev" in df_frames.columns) else int(manifest.get("dropped_frame_ids", 0))
    drop_events = int((df_frames["dropped_since_prev"].fillna(0) > 0).sum()) if ("dropped_since_prev" in df_frames.columns) else int(manifest.get("drop_events", 0))

    # Wi-Fi / Radio checklist evaluation
    rssi_vals = dfs["signal_dbm"].dropna().to_numpy(dtype=np.float64) if ("signal_dbm" in dfs.columns) else np.empty(0)
    rssi_min = float(np.min(rssi_vals)) if rssi_vals.size else float("nan")
    rssi_max = float(np.max(rssi_vals)) if rssi_vals.size else float("nan")
    rssi_med = float(np.median(rssi_vals)) if rssi_vals.size else float("nan")
    rssi_std = float(np.std(rssi_vals, ddof=1)) if rssi_vals.size > 1 else 0.0
    rssi_span = rssi_max - rssi_min if rssi_vals.size else 0.0

    tx_retries_delta = int(dfs["tx_retries_delta"].dropna().sum()) if ("tx_retries_delta" in dfs.columns) else 0
    rx_mcs_nuniq = int(dfs["rx_mcs"].dropna().nunique()) if ("rx_mcs" in dfs.columns) else 0
    tx_mcs_nuniq = int(dfs["tx_mcs"].dropna().nunique()) if ("tx_mcs" in dfs.columns) else 0

    if rssi_span >= 12.0 and rssi_std >= 3.5 and (tx_retries_delta > 0 or rx_mcs_nuniq > 1):
        rf_pill = "pass"
    elif rssi_span >= 6.0:
        rf_pill = "warn"
    else:
        rf_pill = "warn" if rssi_span >= 3.0 else "fail"

    ping_vals = dfp.loc[dfp["ok"] == 1, "ping_ms"].dropna().to_numpy(dtype=np.float64) if ("ping_ms" in dfp.columns and "ok" in dfp.columns) else np.empty(0)
    ping_loss_pct = float((1.0 - np.mean(dfp["ok"])) * 100.0) if ("ok" in dfp.columns and not dfp.empty) else float("nan")
    ping_med = float(np.median(ping_vals)) if ping_vals.size else float("nan")
    ping_p95 = float(np.percentile(ping_vals, 95)) if ping_vals.size else float("nan")
    ping_max = float(np.max(ping_vals)) if ping_vals.size else float("nan")

    tcp_rtt_nuniq = int(dft["tcp_rtt_ms"].dropna().nunique()) if ("tcp_rtt_ms" in dft.columns) else 0
    recv_q_max = float(dft["recv_q_bytes"].max()) if ("recv_q_bytes" in dft.columns and not dft.empty) else float("nan")
    lastrcv_max = float(dft["lastrcv_ms"].max()) if ("lastrcv_ms" in dft.columns and not dft.empty) else float("nan")

    radio_samples = len(dfr) if not dfr.empty else int(manifest.get("radio_summary", {}).get("samples", 0))
    radio_conn = int((dfr["connected"] == 1).sum()) if ("connected" in dfr.columns and not dfr.empty) else 0

    # Checklist rows
    checklist: list[tuple[str, str, str]] = [
        (
            "pass" if avg_fps >= 28.0 else ("warn" if avg_fps >= 20.0 else "fail"),
            "30 Hz Stream Throughput & Frame Period",
            f"{avg_fps:.2f} Hz ({n_frames} frames over {duration_s:.2f} s; dt med={_fmt(dt_med, '.2f')} ms, "
            f"P95={_fmt(dt_p95, '.2f')} ms, max={_fmt(dt_max, '.1f')} ms; {gt50} intervals >50 ms; {dropped_total} dropped IDs in {drop_events} events)",
        )
    ]
    if comp_full:
        f_det = comp_full["srv_det_rate_pct"]
        checklist.append(
            (
                "pass" if f_det >= 95.0 else ("warn" if f_det >= 85.0 else "fail"),
                "Server Model Detection & Latency (Full 160x160)",
                f"det={f_det:.1f}% ({comp_full['n_both_valid']}/{comp_full['n_frames']}) | "
                f"T_infer med={comp_full['srv_infer_median_ms']:.1f} ms, P95={comp_full['srv_infer_p95_ms']:.1f} ms | "
                f"Srv-GAP8 XY MAE={comp_full['diff_xy_mae_m']:.3f} m (corr X={_fmt(comp_full['corr_x'], '.2f')}, Y={_fmt(comp_full['corr_y'], '.2f')})",
            )
        )
    if comp_crop:
        c_det = comp_crop["srv_det_rate_pct"]
        checklist.append(
            (
                "pass" if c_det >= 95.0 else ("warn" if c_det >= 80.0 else "fail"),
                "Server Model Detection & Latency (Crop 160x96, GAP8-Matched FoV)",
                f"det={c_det:.1f}% ({comp_crop['n_both_valid']}/{comp_crop['n_frames']}) | "
                f"T_infer med={comp_crop['srv_infer_median_ms']:.1f} ms, P95={comp_crop['srv_infer_p95_ms']:.1f} ms | "
                f"Srv-GAP8 XY MAE={comp_crop['diff_xy_mae_m']:.3f} m (corr X={_fmt(comp_crop['corr_x'], '.2f')}, Y={_fmt(comp_crop['corr_y'], '.2f')})",
            )
        )
    if df_full is not None and not df_full.empty and "srv_phi" in df_full.columns:
        det_f_mask = df_full["srv_detected"].to_numpy(dtype=bool)
        sphi_deg_all = np.degrees(df_full["srv_phi"].to_numpy(dtype=np.float64))
        sphi_det = sphi_deg_all[det_f_mask & np.isfinite(sphi_deg_all)]
        gphi_deg = np.degrees(kf_base["gap8_phi"].dropna().to_numpy(dtype=np.float64))
        back_n = int(np.sum(np.abs(sphi_det) > 110.0)) if sphi_det.size else 0
        sphi_rng = f"[{float(np.min(sphi_det)):+.1f}d, {float(np.max(sphi_det)):+.1f}d]" if sphi_det.size else "N/A"
        gphi_rng = f"[{float(np.min(gphi_deg)):+.1f}d, {float(np.max(gphi_deg)):+.1f}d]" if gphi_deg.size else "N/A"
        checklist.append(
            (
                "pass" if back_n > 0 else "warn",
                "Back-Facing Subject Detection (|srv_phi| > 110 deg)",
                f"Server detected {back_n} back-facing frames (srv_phi range {sphi_rng}) vs GAP8 front-only range {gphi_rng}",
            )
        )
    checklist.append(
        (
            "pass" if (g_stats_x["jitter_red_pct"] > 50.0 and g_stats_y["jitter_red_pct"] > 50.0) else "warn",
            "Kalman Filter Smoothness (GAP8 Frontnet)",
            f"Jitter RMS reduction — X: {_fmt(g_stats_x['jitter_red_pct'], '+.1f')}% "
            f"(TV {_fmt(g_stats_x['tv_red_pct'], '+.1f')}%), "
            f"Y: {_fmt(g_stats_y['jitter_red_pct'], '+.1f')}%, Phi: {_fmt(g_stats_phi['jitter_red_pct'], '+.1f')}%",
        )
    )
    if glitch_full:
        g_gl = glitch_full["gap8"]["glitch_rate_pct"]
        gk_gl = glitch_full["gap8_kf"]["glitch_rate_pct"]
        s_gl = glitch_full["server"]["glitch_rate_pct"]
        sk_gl = glitch_full["server_kf"]["glitch_rate_pct"]
        checklist.append(
            (
                "pass" if (s_gl <= g_gl * 0.5 or s_gl < 1.0) else "warn",
                "Instability / Glitch Rate (>0.25 m/frame)",
                f"GAP8 Raw={g_gl:.2f}% (max {glitch_full['gap8']['max_jump_m']:.2f} m) -> GAP8+KF={gk_gl:.2f}% | "
                f"Srv 160x160 Raw={s_gl:.2f}% (max {glitch_full['server']['max_jump_m']:.2f} m) -> Srv+KF={sk_gl:.2f}%",
            )
        )
    checklist.append(
        (
            rf_pill,
            "Wi-Fi RF Signal, MCS & TX Retry Variation (Variable-Link Sufficiency)",
            f"RSSI med={_fmt(rssi_med, '.1f')} dBm (range {_fmt(rssi_min, '.0f')}..{_fmt(rssi_max, '.0f')} dBm, "
            f"std={rssi_std:.2f} dB) | rx_mcs uniq={rx_mcs_nuniq}, tx_mcs uniq={tx_mcs_nuniq}, TX retries delta={tx_retries_delta} "
            f"({'LOW RF diversity: stationary drone at close range' if rf_pill != 'pass' else 'diverse RF states'})",
        )
    )
    checklist.append(
        (
            "pass" if (ping_vals.size > 0 and ping_max >= 20.0) else "warn",
            "Wi-Fi Ping RTT, Jitter & TCP Burst Stalls",
            f"Ping med={_fmt(ping_med, '.2f')} ms, P95={_fmt(ping_p95, '.1f')} ms, max={_fmt(ping_max, '.1f')} ms "
            f"(loss={_fmt(ping_loss_pct, '.2f')}%) | TCP recv_q max={_fmt(recv_q_max, '.0f')} B, "
            f"lastrcv max={_fmt(lastrcv_max, '.0f')} ms, tcp_rtt_ms uniq={tcp_rtt_nuniq}",
        )
    )
    checklist.append(
        (
            "pass" if radio_conn > 0 else "fail",
            "Crazyradio PA Telemetry (radio_link.csv)",
            f"samples={radio_samples}, connected_rows={radio_conn} "
            f"({'active' if radio_conn > 0 else 'NOT connected during capture — Crazyradio link telemetry missing'})",
        )
    )

    # Model rows for Section 2
    model_rows: list[dict[str, Any]] = []

    def _add_model_block(
        label: str,
        df_src: pd.DataFrame,
        prefix: str,
        det_pct: float,
        infer_str: str,
        glitch_dict: Optional[dict[str, Any]],
        glitch_key: str,
    ) -> None:
        is_srv = prefix == "srv"
        det_mask = df_src["srv_detected"].to_numpy(dtype=bool) if (is_srv and "srv_detected" in df_src.columns) else np.ones(len(df_src), dtype=bool)
        g_rate = glitch_dict[glitch_key]["glitch_rate_pct"] if glitch_dict else float("nan")
        g_max = glitch_dict[glitch_key]["max_jump_m"] if glitch_dict else float("nan")

        for axis, is_ang in (("x", False), ("y", False), ("phi", True), ("z", False)):
            raw_col = f"{prefix}_{axis}"
            kf_col = f"{prefix}_kf_{axis}"
            raw_arr = df_src[raw_col].to_numpy(dtype=np.float64) if raw_col in df_src.columns else np.full(len(df_src), np.nan)
            if is_srv:
                raw_arr = np.where(det_mask, raw_arr, np.nan)
            kf_arr = df_src[kf_col].to_numpy(dtype=np.float64) if kf_col in df_src.columns else None
            st = _series_axis_stats(raw_arr, kf_arr, is_angle=is_ang)
            model_rows.append(
                {
                    "model": label,
                    "axis": axis,
                    "det_pct": det_pct,
                    "raw_mean": st["raw_mean"],
                    "raw_std": st["raw_std"],
                    "filt_std": st["filt_std"],
                    "raw_jrms": st["raw_jitter_rms"],
                    "filt_jrms": st["filt_jitter_rms"],
                    "j_red": st["jitter_red_pct"],
                    "tv_red": st["tv_red_pct"],
                    "allan": st["allan_sigma"],
                    "glitch_pct": g_rate if axis == "x" else float("nan"),
                    "max_jump": g_max if axis == "x" else float("nan"),
                    "infer_str": infer_str if axis == "x" else "",
                }
            )

    _add_model_block(
        "GAP8 Frontnet (160x96)",
        kf_base,
        "gap8",
        100.0,
        "onboard ~22 ms",
        glitch_full or glitch_crop,
        "gap8",
    )
    if df_full is not None and comp_full:
        _add_model_block(
            "Server MeTRAbs (160x160 full)",
            df_full,
            "srv",
            comp_full["srv_det_rate_pct"],
            f"{comp_full['srv_infer_median_ms']:.1f} / {comp_full['srv_infer_p95_ms']:.1f}",
            glitch_full,
            "server",
        )
    if df_crop is not None and comp_crop:
        _add_model_block(
            "Server MeTRAbs (160x96 crop)",
            df_crop,
            "srv",
            comp_crop["srv_det_rate_pct"],
            f"{comp_crop['srv_infer_median_ms']:.1f} / {comp_crop['srv_infer_p95_ms']:.1f}",
            glitch_crop,
            "server",
        )

    # Full vs Crop direct comparison summary
    full_vs_crop: Optional[dict[str, float]] = None
    if df_full is not None and df_crop is not None and len(df_full) == len(df_crop):
        det_fc = df_full["srv_detected"].to_numpy(dtype=bool) & df_crop["srv_detected"].to_numpy(dtype=bool)
        if np.any(det_fc):
            dx_fc = df_full["srv_x"].to_numpy(dtype=np.float64)[det_fc] - df_crop["srv_x"].to_numpy(dtype=np.float64)[det_fc]
            dy_fc = df_full["srv_y"].to_numpy(dtype=np.float64)[det_fc] - df_crop["srv_y"].to_numpy(dtype=np.float64)[det_fc]
            full_vs_crop = {
                "both_det_n": int(np.sum(det_fc)),
                "both_det_pct": float(np.mean(det_fc) * 100.0),
                "only_full_n": int(np.sum(df_full["srv_detected"].to_numpy(dtype=bool) & (~df_crop["srv_detected"].to_numpy(dtype=bool)))),
                "only_crop_n": int(np.sum((~df_full["srv_detected"].to_numpy(dtype=bool)) & df_crop["srv_detected"].to_numpy(dtype=bool))),
                "mae_xy_m": float(np.mean(np.hypot(dx_fc, dy_fc))),
                "mean_dx_m": float(np.mean(dx_fc)),
                "corr_x": float(np.corrcoef(df_full["srv_x"].to_numpy(dtype=np.float64)[det_fc], df_crop["srv_x"].to_numpy(dtype=np.float64)[det_fc])[0, 1]) if np.sum(det_fc) > 2 else float("nan"),
                "corr_y": float(np.corrcoef(df_full["srv_y"].to_numpy(dtype=np.float64)[det_fc], df_crop["srv_y"].to_numpy(dtype=np.float64)[det_fc])[0, 1]) if np.sum(det_fc) > 2 else float("nan"),
            }

    # Wi-Fi / Stream Variation Table Rows
    wifi_rows = [
        _metric_stats_row("Stream", "host_dt_ms", df_frames.get("host_dt_ms"), "ms", std_threshold=3.0),
        _metric_stats_row("Stream", "frame_jitter_ms", df_frames.get("frame_jitter_ms"), "ms", std_threshold=3.0),
        _metric_stats_row("Stream", "stream_fps_1s", df_frames.get("stream_fps_1s"), "Hz", std_threshold=0.5),
        _metric_stats_row("Stream", "stream_rx_mbps_1s", df_frames.get("stream_rx_mbps_1s"), "Mbps", std_threshold=0.15),
        _metric_stats_row("Stream", "drop_rate_win30_pct", df_frames.get("drop_rate_win30_pct"), "%", vary_hint="delta_nonzero"),
        _metric_stats_row("ICMP Ping", "ping_ms", dfp.loc[dfp["ok"] == 1, "ping_ms"] if ("ping_ms" in dfp.columns and "ok" in dfp.columns) else None, "ms", std_threshold=2.0),
        _metric_stats_row("ICMP Ping", "ping_jitter_ms", dfp.get("ping_jitter_ms"), "ms", std_threshold=2.0),
        _metric_stats_row("ICMP Ping", "ping_loss_win20_pct", dfp.get("ping_loss_win20_pct"), "%", vary_hint="delta_nonzero"),
        _metric_stats_row("Wi-Fi PHY", "signal_dbm", dfs.get("signal_dbm"), "dBm", vary_hint="rf_signal"),
        _metric_stats_row("Wi-Fi PHY", "rx_bitrate_mbps", dfs.get("rx_bitrate_mbps"), "Mbps", std_threshold=5.0),
        _metric_stats_row("Wi-Fi PHY", "tx_bitrate_mbps", dfs.get("tx_bitrate_mbps"), "Mbps", std_threshold=5.0),
        _metric_stats_row("Wi-Fi PHY", "tx_retries_delta", dfs.get("tx_retries_delta"), "pkts", vary_hint="delta_nonzero"),
        _metric_stats_row("Wi-Fi PHY", "rx_mbps (station)", dfs.get("rx_mbps"), "Mbps", std_threshold=0.25),
        _metric_stats_row("Wi-Fi PHY", "inactive_ms", dfs.get("inactive_ms"), "ms", std_threshold=10.0),
        _metric_stats_row("TCP Socket", "tcp_rtt_ms", dft.get("tcp_rtt_ms"), "ms", std_threshold=1.0),
        _metric_stats_row("TCP Socket", "cwnd", dft.get("cwnd"), "segs", std_threshold=1.0),
        _metric_stats_row("TCP Socket", "recv_q_bytes", dft.get("recv_q_bytes"), "B", vary_hint="delta_nonzero"),
        _metric_stats_row("TCP Socket", "lastrcv_ms", dft.get("lastrcv_ms"), "ms", std_threshold=5.0),
        _metric_stats_row("TCP Socket", "tcp_rx_mbps", dft.get("tcp_rx_mbps"), "Mbps", std_threshold=0.25),
        _metric_stats_row("Netdev", "netdev_rx_mbps", dfn.get("netdev_rx_mbps"), "Mbps", std_threshold=0.25),
        _metric_stats_row("Netdev", "netdev_rx_dropped_delta", dfn.get("netdev_rx_dropped_delta"), "pkts", vary_hint="delta_nonzero"),
        _metric_stats_row("Crazyradio", "radio_link_quality_pct", dfr.get("radio_link_quality_pct"), "%", std_threshold=1.0),
    ]

    # Build inline SVG charts
    gx = kf_base["gap8_x"].to_numpy(dtype=np.float64)
    gy = kf_base["gap8_y"].to_numpy(dtype=np.float64)
    gz = kf_base["gap8_z"].to_numpy(dtype=np.float64) if "gap8_z" in kf_base.columns else np.full(n_frames, np.nan)
    gphi = kf_base["gap8_phi"].to_numpy(dtype=np.float64)
    gkfx = kf_base["gap8_kf_x"].to_numpy(dtype=np.float64)
    gkfy = kf_base["gap8_kf_y"].to_numpy(dtype=np.float64)
    gkfphi = kf_base["gap8_kf_phi"].to_numpy(dtype=np.float64)

    sx_f = np.where(df_full["srv_detected"].to_numpy(dtype=bool), df_full["srv_x"].to_numpy(dtype=np.float64), np.nan) if df_full is not None else None
    sy_f = np.where(df_full["srv_detected"].to_numpy(dtype=bool), df_full["srv_y"].to_numpy(dtype=np.float64), np.nan) if df_full is not None else None
    sphi_f = np.where(df_full["srv_detected"].to_numpy(dtype=bool), df_full["srv_phi"].to_numpy(dtype=np.float64), np.nan) if df_full is not None else None
    skfx_f = df_full["srv_kf_x"].to_numpy(dtype=np.float64) if df_full is not None else None
    skfy_f = df_full["srv_kf_y"].to_numpy(dtype=np.float64) if df_full is not None else None
    skfphi_f = df_full["srv_kf_phi"].to_numpy(dtype=np.float64) if df_full is not None else None

    sx_c = np.where(df_crop["srv_detected"].to_numpy(dtype=bool), df_crop["srv_x"].to_numpy(dtype=np.float64), np.nan) if df_crop is not None else None
    sy_c = np.where(df_crop["srv_detected"].to_numpy(dtype=bool), df_crop["srv_y"].to_numpy(dtype=np.float64), np.nan) if df_crop is not None else None

    svgs: list[str] = []
    # Plot 1: Forward Range X(t)
    x_series = [
        {"label": "GAP8 Raw", "y": gx, "color": CLR_AMBER, "width": 1.2, "opacity": 0.65},
        {"label": "GAP8+KF", "y": gkfx, "color": CLR_GREEN, "width": 1.6},
    ]
    if sx_f is not None:
        x_series.append({"label": "Srv 160x160", "y": sx_f, "color": CLR_BLUE, "width": 1.4})
    if sx_c is not None:
        x_series.append({"label": "Srv 160x96", "y": sx_c, "color": CLR_PURPLE, "width": 1.2, "dash": "3,2"})
    svgs.append(_render_svg_timeseries("Forward Range X(t): GAP8 vs Server Variants", "meters", t_rel, x_series))

    # Plot 2: Lateral Y(t)
    y_series = [
        {"label": "GAP8 Raw", "y": gy, "color": CLR_AMBER, "width": 1.2, "opacity": 0.65},
        {"label": "GAP8+KF", "y": gkfy, "color": CLR_GREEN, "width": 1.6},
    ]
    if sy_f is not None:
        y_series.append({"label": "Srv 160x160", "y": sy_f, "color": CLR_BLUE, "width": 1.4})
    if sy_c is not None:
        y_series.append({"label": "Srv 160x96", "y": sy_c, "color": CLR_PURPLE, "width": 1.2, "dash": "3,2"})
    svgs.append(_render_svg_timeseries("Lateral Position Y(t): GAP8 vs Server Variants", "meters", t_rel, y_series))

    # Plot 3: Heading Phi(t)
    phi_series = [
        {"label": "GAP8 Raw", "y": gphi, "color": CLR_AMBER, "width": 1.2, "opacity": 0.65},
        {"label": "GAP8+KF", "y": gkfphi, "color": CLR_GREEN, "width": 1.6},
    ]
    if sphi_f is not None:
        phi_series.append({"label": "Srv 160x160", "y": sphi_f, "color": CLR_BLUE, "width": 1.3})
    if skfphi_f is not None:
        phi_series.append({"label": "Srv+KF", "y": skfphi_f, "color": CLR_CYAN, "width": 1.5})
    svgs.append(_render_svg_timeseries("Subject Facing Angle Phi(t)", "rad", t_rel, phi_series))

    # Plot 4: Disagreement |Srv - GAP8| XY & Server Infer Latency
    if sx_f is not None and df_full is not None:
        dxy_f = np.hypot(sx_f - gx, sy_f - gy)
        diff_series: list[dict[str, Any]] = [
            {"label": "|Srv 160x160 - GAP8| XY [m]", "y": dxy_f, "color": CLR_BLUE, "width": 1.5},
        ]
        if sx_c is not None:
            dxy_c = np.hypot(sx_c - gx, sy_c - gy)
            diff_series.append({"label": "|Srv 160x96 - GAP8| XY [m]", "y": dxy_c, "color": CLR_PURPLE, "width": 1.2, "opacity": 0.8})
        svgs.append(
            _render_svg_timeseries(
                "Cross-Model Disagreement |Server - GAP8| XY",
                "meters",
                t_rel,
                diff_series,
                ref_lines=((0.35, CLR_RED, "0.35m divergence"),),
            )
        )

    # Plot 5: Frame Inter-Arrival dt & Drops
    if not df_frames.empty and "host_dt_ms" in df_frames.columns:
        ft = df_frames["host_rx_ts_s"].to_numpy(dtype=np.float64) - t0
        fdt = df_frames["host_dt_ms"].to_numpy(dtype=np.float64)
        drop_mask = (df_frames["dropped_since_prev"].fillna(0).to_numpy(dtype=np.float64) > 0) if "dropped_since_prev" in df_frames.columns else np.zeros(len(df_frames), dtype=bool)
        svgs.append(
            _render_svg_timeseries(
                "30 Hz Stream Frame Period (Target ~33.3 ms)",
                "ms",
                ft,
                [{"label": "Host dt [ms]", "y": fdt, "color": CLR_BLUE, "width": 1.3}],
                ref_lines=((33.33, TEXT_MUTED, "33.3ms"),),
                markers=(ft[drop_mask], fdt[drop_mask], CLR_RED, "Dropped ID") if np.any(drop_mask) else None,
            )
        )

    # Plot 6: Wi-Fi RSSI & Throughput
    if not dfs.empty:
        st_t = dfs["host_ts_s"].to_numpy(dtype=np.float64) - t0
        sig_series = []
        if "signal_dbm" in dfs.columns:
            sig_series.append({"label": "RSSI [dBm]", "y": dfs["signal_dbm"].to_numpy(dtype=np.float64), "color": CLR_AMBER, "width": 1.6})
        if "signal_ant0_dbm" in dfs.columns:
            sig_series.append({"label": "Ant0 [dBm]", "y": dfs["signal_ant0_dbm"].to_numpy(dtype=np.float64), "color": CLR_PURPLE, "width": 1.1, "opacity": 0.6})
        if "signal_ant1_dbm" in dfs.columns:
            sig_series.append({"label": "Ant1 [dBm]", "y": dfs["signal_ant1_dbm"].to_numpy(dtype=np.float64), "color": CLR_CYAN, "width": 1.1, "opacity": 0.6})
        if sig_series:
            svgs.append(_render_svg_timeseries("Wi-Fi Signal Strength (RSSI & Antennas)", "dBm", st_t, sig_series))

    # Plot 7: Wi-Fi Ping RTT, Jitter & TCP lastrcv stall
    lat_series: list[dict[str, Any]] = []
    if not dfp.empty and "ok" in dfp.columns:
        okp = dfp[dfp["ok"] == 1]
        if not okp.empty:
            lat_series.append({"label": "ICMP Ping [ms]", "t": okp["host_ts_s"].to_numpy(dtype=np.float64) - t0, "y": okp["ping_ms"].to_numpy(dtype=np.float64), "color": CLR_BLUE, "width": 1.4})
        if "ping_jitter_ms" in dfp.columns:
            lat_series.append({"label": "Ping Jitter [ms]", "t": dfp["host_ts_s"].to_numpy(dtype=np.float64) - t0, "y": dfp["ping_jitter_ms"].to_numpy(dtype=np.float64), "color": CLR_AMBER, "width": 1.2, "opacity": 0.75})
    if not dft.empty and "lastrcv_ms" in dft.columns:
        lat_series.append({"label": "TCP lastrcv [ms]", "t": dft["host_ts_s"].to_numpy(dtype=np.float64) - t0, "y": dft["lastrcv_ms"].to_numpy(dtype=np.float64), "color": CLR_RED, "width": 1.2, "opacity": 0.75})
    if lat_series:
        svgs.append(_render_svg_timeseries("Wi-Fi ICMP Ping, Jitter & TCP Rx Stall", "ms", t_rel, lat_series))

    # Plot 8: Top-Down XY Trajectory
    svgs.append(_render_svg_topdown(gx, gy, gkfx, gkfy, sx_f, sy_f, skfx_f, skfy_f))

    # Brightened sample thumbnails
    thumbs = _select_sample_thumbnails(sdir, df_frames if not df_frames.empty else kf_base, df_full, df_crop, max_thumbs=6)

    page_title = title or f"Frontnet vs. Server & Wi-Fi Link Verification Report ({sdir.name})"
    ch_freq = manifest.get("wifi_summary", {}).get("channel_freq_mhz") or (int(dfn["channel_freq_mhz"].iloc[0]) if "channel_freq_mhz" in dfn.columns and not dfn.empty else "N/A")
    ch_w = manifest.get("wifi_summary", {}).get("channel_width_mhz") or (int(dfn["channel_width_mhz"].iloc[0]) if "channel_width_mhz" in dfn.columns and not dfn.empty else "N/A")

    # Assemble HTML
    chk_html = "\n".join(
        f"<tr><td><span class='pill {pill}'>{pill.upper()}</span></td><td>{_esc(chk)}</td><td>{_esc(res)}</td></tr>"
        for pill, chk, res in checklist
    )

    model_rows_html_parts: list[str] = []
    for r in model_rows:
        model_rows_html_parts.append(
            "<tr>"
            f"<td><b>{_esc(r['model'])}</b></td>"
            f"<td>{_esc(r['axis'])}</td>"
            f"<td>{r['det_pct']:.1f}%</td>"
            f"<td>{_fmt(r['raw_mean'], '+.4f')}</td>"
            f"<td>{_fmt(r['raw_std'], '.4f')}</td>"
            f"<td>{_fmt(r['filt_std'], '.4f')}</td>"
            f"<td>{_fmt(r['raw_jrms'], '.4f')}</td>"
            f"<td>{_fmt(r['filt_jrms'], '.4f')}</td>"
            f"<td><b>{_fmt(r['j_red'], '+.1f', suffix='%')}</b></td>"
            f"<td><b>{_fmt(r['tv_red'], '+.1f', suffix='%')}</b></td>"
            f"<td>{_fmt(r['allan'], '.4f')}</td>"
            f"<td>{_fmt(r['glitch_pct'], '.2f', suffix='%')}</td>"
            f"<td>{_fmt(r['max_jump'], '.3f', suffix=' m')}</td>"
            f"<td>{_esc(r['infer_str'])}</td>"
            "</tr>"
        )
    model_rows_html = "\n".join(model_rows_html_parts)

    agr_rows_html_parts: list[str] = []
    if comp_full:
        agr_rows_html_parts.append(
            f"<tr><td><b>Server 160x160 vs GAP8</b></td><td>{comp_full['n_both_valid']}</td>"
            f"<td>{comp_full['srv_det_rate_pct']:.1f}%</td><td>{_fmt(comp_full['diff_x_mean_m'], '+.3f', suffix=' m')}</td>"
            f"<td>{_fmt(comp_full['diff_y_mean_m'], '+.3f', suffix=' m')}</td>"
            f"<td>{_fmt(comp_full['diff_xy_mae_m'], '.3f', suffix=' m')}</td><td>{_fmt(comp_full['diff_xy_max_m'], '.3f', suffix=' m')}</td>"
            f"<td>{_fmt(comp_full['diff_phi_mae_deg'], '.1f', suffix=' deg')}</td>"
            f"<td>{_fmt(comp_full['corr_x'], '.3f')}</td><td>{_fmt(comp_full['corr_y'], '.3f')}</td></tr>"
        )
    if comp_crop:
        agr_rows_html_parts.append(
            f"<tr><td><b>Server 160x96 vs GAP8</b></td><td>{comp_crop['n_both_valid']}</td>"
            f"<td>{comp_crop['srv_det_rate_pct']:.1f}%</td><td>{_fmt(comp_crop['diff_x_mean_m'], '+.3f', suffix=' m')}</td>"
            f"<td>{_fmt(comp_crop['diff_y_mean_m'], '+.3f', suffix=' m')}</td>"
            f"<td>{_fmt(comp_crop['diff_xy_mae_m'], '.3f', suffix=' m')}</td><td>{_fmt(comp_crop['diff_xy_max_m'], '.3f', suffix=' m')}</td>"
            f"<td>{_fmt(comp_crop['diff_phi_mae_deg'], '.1f', suffix=' deg')}</td>"
            f"<td>{_fmt(comp_crop['corr_x'], '.3f')}</td><td>{_fmt(comp_crop['corr_y'], '.3f')}</td></tr>"
        )
    if full_vs_crop:
        agr_rows_html_parts.append(
            f"<tr><td><b>Server 160x160 vs Server 160x96</b></td><td>{full_vs_crop['both_det_n']}</td>"
            f"<td>{full_vs_crop['both_det_pct']:.1f}% (only full={full_vs_crop['only_full_n']}, only crop={full_vs_crop['only_crop_n']})</td>"
            f"<td>{_fmt(full_vs_crop['mean_dx_m'], '+.3f', suffix=' m')}</td><td>-</td>"
            f"<td>{_fmt(full_vs_crop['mae_xy_m'], '.3f', suffix=' m')}</td><td>-</td><td>-</td>"
            f"<td>{_fmt(full_vs_crop['corr_x'], '.3f')}</td><td>{_fmt(full_vs_crop['corr_y'], '.3f')}</td></tr>"
        )
    agr_rows_html = "\n".join(agr_rows_html_parts)

    wifi_rows_html = "\n".join(
        f"<tr><td>{_esc(r['channel'])}</td><td><b>{_esc(r['metric'])}</b></td><td>{r['n']}</td>"
        f"<td>{_esc(r['min'])}</td><td>{_esc(r['p50'])}</td><td>{_esc(r['mean'])}</td>"
        f"<td>{_esc(r['std'])}</td><td>{_esc(r['p95'])}</td><td>{_esc(r['max'])}</td>"
        f"<td>{r['nunique']}</td><td><span class='pill {r['pill']}'>{_esc(r['verdict'])}</span></td></tr>"
        for r in wifi_rows
    )

    thumbs_html = ""
    if thumbs:
        cards_str = "\n".join(
            "<div class='thumb-card'>"
            f"<div class='thumb-hdr'><b>{_esc(c['tag'])}</b> <span>seq={c['seq']} ({c['t_rel']:.1f}s)</span></div>"
            f"<img src='{c['data_uri']}' alt='seq {c['seq']}'/>"
            f"<div class='thumb-meta'>GAP8: {_esc(c['gap8'])}<br/>Full: {_esc(c['full'])}<br/>Crop: {_esc(c['crop'])}</div>"
            "</div>"
            for c in thumbs
        )
        thumbs_html = f"<h2>160x160 Himax Stream Keyframes</h2>\n<div class='thumbs'>\n{cards_str}\n</div>"

    enh_dir = sdir / "frames_enhanced"
    has_enhanced = enh_dir.is_dir() and any(enh_dir.iterdir())
    pipeline_label = (
        "Enhanced Himax Frames &amp; YOLOv8-Pose + MeTRAbs 3D"
        if has_enhanced
        else "Raw Unmodified Himax Frames (NanoCockpit) &amp; YOLOv8-Pose + MeTRAbs 3D"
    )

    plots_html = "\n".join(f"    {s}" for s in svgs)

    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>{_esc(page_title)}</title>
<style>
  body {{ margin: 0; padding: 20px; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, monospace; background: {BG_PAGE}; color: {TEXT_MAIN}; }}
  h1 {{ font-size: 20px; margin: 0 0 8px 0; }}
  h2 {{ font-size: 14px; color: {TEXT_MUTED}; text-transform: uppercase; letter-spacing: 0.8px; margin: 22px 0 8px 0; }}
  .sub {{ color: {TEXT_MUTED}; font-size: 13px; margin-bottom: 16px; line-height: 1.5; }}
  .callout {{ background: {BG_CARD}; border: 1px solid {BORDER}; border-left: 3px solid {CLR_AMBER}; padding: 10px 14px; font-size: 13px; border-radius: 6px; margin: 10px 0 18px 0; line-height: 1.5; }}
  .plots {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(520px, 1fr)); gap: 14px; }}
  svg {{ width: 100%; height: auto; }}
  table {{ width: 100%; border-collapse: collapse; background: {BG_CARD}; border: 1px solid {BORDER}; font-size: 13px; margin-bottom: 14px; }}
  th, td {{ padding: 8px 10px; border-bottom: 1px solid {GRID_LINE}; text-align: left; font-variant-numeric: tabular-nums; }}
  th {{ color: {TEXT_MUTED}; background: #1c2128; }}
  .pill {{ display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 11px; font-weight: 700; }}
  .pill.pass {{ background: rgba(46,160,67,0.2); color: {CLR_GREEN}; border: 1px solid #2ea043; }}
  .pill.warn {{ background: rgba(210,153,34,0.2); color: #e3b341; border: 1px solid {CLR_AMBER}; }}
  .pill.fail {{ background: rgba(248,81,73,0.2); color: {CLR_RED}; border: 1px solid #f85149; }}
  .thumbs {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(175px, 1fr)); gap: 10px; margin-top: 8px; }}
  .thumb-card {{ background: {BG_CARD}; border: 1px solid {BORDER}; border-radius: 8px; padding: 8px; font-size: 11px; }}
  .thumb-hdr {{ display: flex; justify-content: space-between; margin-bottom: 6px; color: {TEXT_MAIN}; }}
  .thumb-hdr span {{ color: {TEXT_MUTED}; }}
  .thumb-card img {{ width: 100%; border-radius: 4px; border: 1px solid {BORDER}; }}
  .thumb-meta {{ margin-top: 6px; color: {TEXT_LEGEND}; line-height: 1.4; }}
</style>
</head>
<body>
  <h1>{_esc(page_title)}</h1>
  <div class="sub">
    Source: {_esc(sdir)} &nbsp;|&nbsp; Samples: {n_frames} &nbsp;|&nbsp; Duration: {duration_s:.2f} s &nbsp;|&nbsp;
    Avg FPS: {avg_fps:.2f} Hz &nbsp;|&nbsp; Wi-Fi Ch: {_esc(ch_freq)} MHz ({_esc(ch_w)} MHz) &nbsp;|&nbsp;
    Intrinsics: HM01B0-MNA Datasheet (fx=fy=91.67 px, cx=cy=79.5, k1=-0.088) &nbsp;|&nbsp;
    Pipeline: {pipeline_label} &nbsp;|&nbsp;
    Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
  </div>

  <h2>End-to-End Verification &amp; Link-Variation Checklist</h2>
  <table>
    <thead><tr><th>Status</th><th>Check</th><th>Observed Result</th></tr></thead>
    <tbody>
      {chk_html}
    </tbody>
  </table>

  <div class="callout">
    <b>Variable-Link Dataset Verdict:</b> Timing jitter (ping up to {_fmt(ping_max, '.1f')} ms, stream pauses up to {_fmt(dt_max, '.1f')} ms,
    {dropped_total} dropped frame IDs, TCP recv-Q bursts to {_fmt(recv_q_max, '.0f')} B) <b>does vary</b> and is valid for latency/stall checks and visual Full-vs-Crop model comparison.
    However, because the drone remained close to the laptop ({_fmt(rssi_med, '.0f')} dBm median RSSI, TX retries = {tx_retries_delta}, Crazyradio = {radio_conn} rows),
    <b>RF degradation / MCS drops / packet retries are under-represented</b> for training or validating a channel-aware offloading RL policy.
    To capture genuine channel variation, keep the drone powered with Crazyradio plugged in and walk it 5–15 m away, behind a wall/corner, and optionally run background AP load (e.g. <code>iperf3</code>).
  </div>

  <h2>GAP8 Frontnet vs. Server Models &amp; Kalman Filter Statistics</h2>
  <table>
    <thead>
      <tr>
        <th>Model</th><th>Axis</th><th>Det %</th><th>Raw Mean</th><th>Raw Std</th><th>Filt Std</th>
        <th>Raw Jitter RMS</th><th>Filt Jitter RMS</th><th>Jitter Red</th><th>TV Red</th>
        <th>Allan White &sigma;</th><th>Glitch (&gt;0.25m)</th><th>Max Jump</th><th>Infer med/p95 (ms)</th>
      </tr>
    </thead>
    <tbody>
      {model_rows_html}
    </tbody>
  </table>

  {f'''<h2>Cross-Model &amp; Crop Agreement (GT-Free Frames)</h2>
  <table>
    <thead><tr><th>Comparison</th><th>N</th><th>Coverage</th><th>Mean dX</th><th>Mean dY</th><th>MAE XY</th><th>Max Diff XY</th><th>MAE Phi</th><th>Corr X</th><th>Corr Y</th></tr></thead>
    <tbody>{agr_rows_html}</tbody>
  </table>''' if agr_rows_html else ''}

  <h2>Wi-Fi, TCP, Netdev &amp; Stream Link Variation Breakdown</h2>
  <table>
    <thead><tr><th>Layer</th><th>Metric</th><th>Samples</th><th>Min</th><th>p50</th><th>Mean</th><th>Std</th><th>p95</th><th>Max</th><th>Unique</th><th>Variation</th></tr></thead>
    <tbody>
      {wifi_rows_html}
    </tbody>
  </table>

  {thumbs_html}

  <h2>Time-Series, Link Telemetry &amp; Trajectory Plots</h2>
  <div class="plots">
{plots_html}
  </div>
</body>
</html>
"""
    summary = {
        "session_dir": str(sdir),
        "n_frames": n_frames,
        "duration_s": duration_s,
        "avg_fps": avg_fps,
        "comp_full": comp_full,
        "comp_crop": comp_crop,
        "full_vs_crop": full_vs_crop,
    }
    return doc, summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session-dir", required=True, help="Captured session directory (or root folder containing it)")
    parser.add_argument("--results-dir", default=None, help="Optional results root containing compare_full/ and compare_crop/")
    parser.add_argument("--out", default=None, help="Output HTML file path")
    parser.add_argument("--title", default=None, help="Optional report title")
    args = parser.parse_args()

    sdir = discover_session_dir(Path(args.session_dir))
    rdir = Path(args.results_dir) if args.results_dir else None
    out_path = Path(args.out) if args.out else ((rdir / "report.html") if rdir else (sdir / "report.html"))
    out_path.parent.mkdir(parents=True, exist_ok=True)

    html_text, summary = build_html_report(sdir, results_dir=rdir, title=args.title)
    out_path.write_text(html_text, encoding="utf-8")
    print(f"[html] Wrote {out_path} ({summary['n_frames']} frames, {summary['duration_s']:.2f}s)")


if __name__ == "__main__":
    main()
