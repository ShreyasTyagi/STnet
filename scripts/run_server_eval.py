#!/usr/bin/env python3
"""Run offline server pose model (MeTRAbs / NLF / ResNet-18) on saved 160x160 & 160x96 Himax clips."""

from __future__ import annotations

import argparse
import gc
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Any, Optional

import cv2
import numpy as np
import pandas as pd

from offload.geometry import (
    TemporalFrameFilter,
    crop_top_96,
    default_himax_calibration,
    enhance_grayscale,
    load_calibration,
    undistort_frame,
)
from offload.kalman import run_kf_on_series
from offload.models.base import PoseEstimator, PosePrediction
from offload.models.metrabs_ov_runner import MetrabsOvRunner
from offload.models.metrabs_runner import MetrabsRunner


UNIFIED_COLUMNS = [
    "seq",
    "gap8_ts_us",
    "host_rx_ts_s",
    "gt_x",
    "gt_y",
    "gap8_x",
    "gap8_y",
    "gap8_phi",
    "srv_x",
    "srv_y",
    "srv_phi",
    "srv_detected",
    "srv_infer_ms",
    "gt_phi",
    "gap8_z",
    "srv_z",
    "gap8_kf_x",
    "gap8_kf_y",
    "gap8_kf_phi",
    "srv_kf_x",
    "srv_kf_y",
    "srv_kf_phi",
    "num_detections",
    "score",
    "spot_label",
    "variant",
    "wifi_ping_ms",
    "wifi_signal_dbm",
]

RAW_LABEL_COLUMNS = [
    "seq",
    "frame_file",
    "gap8_ts_us",
    "ts_s",
    "wifi_ping_ms",
    "wifi_rx_bitrate_mbps",
    "frame_bytes",
    "srv_detected",
    "srv_x",
    "srv_y",
    "srv_z",
    "srv_phi",
    "score",
    "num_detections",
    "srv_infer_ms",
]


def _compute_ts_s_u32_wrap(ts_us_arr: np.ndarray) -> np.ndarray:
    """Convert uint32 microsecond timestamps to monotonic seconds handling wrap-around."""
    n = len(ts_us_arr)
    ts_s = np.zeros(n, dtype=np.float64)
    for i in range(1, n):
        delta_us = (int(ts_us_arr[i]) - int(ts_us_arr[i - 1])) & 0xFFFFFFFF
        ts_s[i] = ts_s[i - 1] + delta_us * 1e-6
    return ts_s


def evaluate_session_raw_only(
    session_dir: Path,
    sessions_root: Path,
    out_root: Path,
    estimator: PoseEstimator,
    rebuild_estimator_fn,
    K: np.ndarray,
    dist: Optional[np.ndarray],
    undistort: bool = True,
    limit: int = 0,
    npu_retries: int = 3,
) -> tuple[Path, PoseEstimator]:
    """Run raw MeTRAbs inference on full 160x160 frames and write unmodified raw_metrabs_labels.csv."""
    csv_in = session_dir / "frames_with_gt.csv"
    if not csv_in.exists():
        csv_in = session_dir / "frames.csv"
    if not csv_in.exists():
        raise FileNotFoundError(f"Neither frames_with_gt.csv nor frames.csv found in {session_dir}")

    df = pd.read_csv(csv_in)
    if limit > 0:
        df = df.iloc[:limit].copy()

    rel = session_dir.resolve().relative_to(sessions_root.resolve())
    out_path = out_root / rel / "raw_metrabs_labels.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    ts_us_arr = df["gap8_ts_us"].to_numpy(dtype=np.int64)
    ts_s_arr = _compute_ts_s_u32_wrap(ts_us_arr)

    if hasattr(estimator, "reset_tracking"):
        estimator.reset_tracking()
    prev_xy: Optional[tuple[float, float]] = None
    miss_streak = 0
    dist_arg = dist if (undistort and dist is not None) else None

    out_rows: list[dict[str, Any]] = []
    n_total = len(df)
    for row_idx, (_, row) in enumerate(df.iterrows()):
        frame_file = str(row["frame_file"])
        img_path = session_dir / frame_file
        gray = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
        seq = int(row["seq"])
        has_fb = "frame_bytes" in row and pd.notna(row["frame_bytes"])

        if gray is None:
            pred = PosePrediction.empty(infer_ms=float("nan"))
            frame_bytes = int(row["frame_bytes"]) if has_fb else 0
        else:
            frame_bytes = int(row["frame_bytes"]) if has_fb else int(gray.size)
            pred = None
            for attempt in range(1, max(1, int(npu_retries)) + 1):
                try:
                    if isinstance(estimator, (MetrabsRunner, MetrabsOvRunner)):
                        pred = estimator.predict(gray, K, prev_xy=prev_xy, dist=dist_arg)
                    else:
                        frame_in, K_in = (undistort_frame(gray, K, dist) if dist_arg is not None else (gray, K))
                        pred = estimator.predict(frame_in, K_in, prev_xy=prev_xy)
                    break
                except RuntimeError as exc:
                    print(
                        f"[WARN] NPU error on {rel} seq={seq} (attempt {attempt}/{npu_retries}): {exc}",
                        flush=True,
                    )
                    if attempt >= max(1, int(npu_retries)):
                        raise
                    del estimator
                    gc.collect()
                    estimator = rebuild_estimator_fn()
                    if hasattr(estimator, "reset_tracking"):
                        estimator.reset_tracking()
            assert pred is not None
            if pred.detected:
                prev_xy = (pred.x, pred.y)
                miss_streak = 0
            else:
                miss_streak += 1
                if miss_streak > 15:
                    prev_xy = None

        out_rows.append(
            {
                "seq": seq,
                "frame_file": frame_file,
                "gap8_ts_us": int(ts_us_arr[row_idx]),
                "ts_s": float(ts_s_arr[row_idx]),
                "wifi_ping_ms": float(row["wifi_ping_ms"])
                if "wifi_ping_ms" in row and pd.notna(row["wifi_ping_ms"])
                else float("nan"),
                "wifi_rx_bitrate_mbps": float(row["wifi_rx_bitrate_mbps"])
                if "wifi_rx_bitrate_mbps" in row and pd.notna(row["wifi_rx_bitrate_mbps"])
                else float("nan"),
                "frame_bytes": frame_bytes,
                "srv_detected": int(pred.detected),
                "srv_x": pred.x if pred.detected else float("nan"),
                "srv_y": pred.y if pred.detected else float("nan"),
                "srv_z": pred.z if pred.detected else float("nan"),
                "srv_phi": pred.phi if pred.detected else float("nan"),
                "score": pred.score,
                "num_detections": pred.num_detections,
                "srv_infer_ms": pred.infer_ms,
            }
        )
        if (row_idx + 1) % 1000 == 0 or (row_idx + 1) == n_total:
            det_so_far = sum(r["srv_detected"] for r in out_rows)
            print(
                f"  [raw] {rel}: {row_idx + 1}/{n_total} frames (det={det_so_far}/{row_idx + 1} = {100.0 * det_so_far / (row_idx + 1):.1f}%)",
                flush=True,
            )

    out_df = pd.DataFrame(out_rows, columns=RAW_LABEL_COLUMNS)
    tmp_path = out_path.with_suffix(".csv.tmp")
    out_df.to_csv(tmp_path, index=False)
    os.replace(tmp_path, out_path)

    det_cnt = int((out_df["srv_detected"] == 1).sum())
    det_pct = 100.0 * det_cnt / max(1, len(out_df))
    infer_valid = out_df["srv_infer_ms"].dropna()
    med_ms = float(infer_valid.median()) if len(infer_valid) else float("nan")
    p95_ms = float(infer_valid.quantile(0.95)) if len(infer_valid) else float("nan")
    print(
        f"[raw-done] {str(rel):<48} | n={len(out_df):>5} | det={det_cnt:>5} ({det_pct:5.1f}%) | "
        f"infer med={med_ms:5.1f}ms p95={p95_ms:5.1f}ms -> {out_path}",
        flush=True,
    )
    return out_path, estimator


def build_estimator(args: argparse.Namespace) -> PoseEstimator:
    if args.backend == "metrabs":
        from offload.models.metrabs_runner import MetrabsRunner

        return MetrabsRunner(
            model_path=args.model_path,
            skeleton=args.skeleton,
            joint=args.joint,
            detector_threshold=args.detector_threshold,
            num_aug=args.num_aug,
            upscale=args.upscale,
            threads=args.threads,
            warmup=True,
            proposal_backend=getattr(args, "proposal", "auto"),
        )
    if args.backend == "metrabs_ov":
        return MetrabsOvRunner(
            model_path=args.model_path,
            skeleton=args.skeleton,
            joint=args.joint,
            detector_threshold=args.detector_threshold,
            device=getattr(args, "ov_device", "NPU"),
            warmup=True,
        )
    if args.backend == "nlf":
        from offload.models.nlf_runner import NlfRunner

        return NlfRunner(
            model_path=args.model_path,
            joint=args.joint,
            detector_threshold=args.detector_threshold,
            num_aug=args.num_aug,
            upscale=args.upscale,
            threads=args.threads,
            warmup=True,
        )
    if args.backend == "resnet18":
        from offload.models.resnet18_runner import ResNet18Runner

        return ResNet18Runner(
            model_path=args.model_path,
            threads=args.threads,
            warmup=True,
        )
    if args.backend == "gap8_backbone":
        from offload.models.stnet_backbone import STnetBackboneRunner

        return STnetBackboneRunner(
            model_path=args.model_path,
            threads=args.threads,
            warmup=True,
        )
    raise ValueError(f"Unsupported backend: {args.backend}")


def _session_has_rows(session_dir: Path) -> bool:
    for name in ("frames_with_gt.csv", "frames.csv"):
        csv_path = session_dir / name
        if csv_path.exists():
            try:
                if not pd.read_csv(csv_path, nrows=1).empty:
                    return True
            except Exception:
                continue
    return False


def discover_sessions(session_dir: Optional[Path], sessions_root: Optional[Path]) -> list[Path]:
    if session_dir is not None:
        return [session_dir] if _session_has_rows(session_dir) else []
    root = sessions_root if sessions_root is not None else Path("data")
    if (root / "frames_with_gt.csv").exists() or (root / "frames.csv").exists():
        return [root] if _session_has_rows(root) else []
    candidates = sorted(
        {
            p.parent
            for pat in ("*/frames_with_gt.csv", "*/frames.csv", "**/frames_with_gt.csv", "**/frames.csv")
            for p in root.glob(pat)
        }
    )
    return [d for d in candidates if _session_has_rows(d)]


def _write_smooth_preview_mp4(
    frames: list[np.ndarray],
    mp4_path: Path,
    fps: float = 30.0,
    size: tuple[int, int] = (360, 360),
) -> bool:
    """Write anti-aliased bilinear preview MP4 using ffmpeg (x264 crf=15) or OpenCV fallback."""
    if not frames:
        return False
    w_out, h_out = int(size[0]), int(size[1])
    resized: list[np.ndarray] = []
    for f in frames:
        g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) if f.ndim == 3 else np.asarray(f, dtype=np.uint8)
        resized.append(cv2.resize(g, (w_out, h_out), interpolation=cv2.INTER_LINEAR))

    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin:
        cmd = [
            ffmpeg_bin,
            "-y",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "gray",
            "-s",
            f"{w_out}x{h_out}",
            "-r",
            f"{fps:g}",
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-crf",
            "15",
            "-preset",
            "fast",
            "-pix_fmt",
            "yuv420p",
            str(mp4_path),
        ]
        try:
            proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
            assert proc.stdin is not None
            for r in resized:
                proc.stdin.write(r.tobytes())
            proc.stdin.close()
            if proc.wait() == 0 and mp4_path.exists():
                return True
        except Exception:
            pass

    try:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        vw = cv2.VideoWriter(str(mp4_path), fourcc, fps, (w_out, h_out))
        if not vw.isOpened():
            vw.release()
            return False
        for r in resized:
            vw.write(cv2.cvtColor(r, cv2.COLOR_GRAY2BGR))
        vw.release()
        return mp4_path.exists()
    except Exception:
        return False


def evaluate_session_variant(
    session_dir: Path,
    estimator: PoseEstimator,
    variant: str,
    K: np.ndarray,
    dist: Optional[np.ndarray],
    undistort: bool = True,
    limit: int = 0,
    srv_r_xx: float = 0.0025,
    enhance: str = "none",
    save_enhanced: bool = False,
    temporal_ema: bool = False,
    write_preview_video: bool = True,
) -> Path:
    """Evaluate one variant ('full' -> 160x160 or 'crop' -> 160x96) on a single session."""
    csv_in = session_dir / "frames_with_gt.csv"
    if not csv_in.exists():
        csv_in = session_dir / "frames.csv"
    if not csv_in.exists():
        raise FileNotFoundError(f"Neither frames_with_gt.csv nor frames.csv found in {session_dir}")

    df = pd.read_csv(csv_in)
    if limit > 0:
        df = df.iloc[:limit].copy()

    variant_tag = "full_160x160" if variant == "full" else "crop_160x96"
    out_rows: list[dict[str, Any]] = []
    prev_xy: Optional[tuple[float, float]] = None
    miss_streak = 0
    if hasattr(estimator, "reset_tracking"):
        estimator.reset_tracking()

    enh_mode = enhance.lower().strip()
    use_enhance = enh_mode not in ("none", "raw", "nanocockpit")
    temp_filter = TemporalFrameFilter(enabled=bool(use_enhance and temporal_ema))

    enh_dir = session_dir / "frames_enhanced"
    raw_mp4_path = session_dir / "preview.mp4"
    enh_mp4_path = session_dir / "enhanced_preview.mp4"
    write_enh_pngs = bool(use_enhance and save_enhanced)
    want_enh_mp4 = bool(use_enhance and save_enhanced and (variant == "full" or not enh_mp4_path.exists()))
    want_raw_mp4 = bool((not use_enhance) and write_preview_video and (variant == "full" or not raw_mp4_path.exists()))
    if write_enh_pngs:
        enh_dir.mkdir(parents=True, exist_ok=True)
    video_frames: list[np.ndarray] = []

    for _, row in df.iterrows():
        img_path = session_dir / str(row["frame_file"])
        gray = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            pred = PosePrediction.empty(infer_ms=float("nan"))
        else:
            if use_enhance:
                filt_f = temp_filter.apply_float(gray)
                frame_in = enhance_grayscale(filt_f, mode=enhance)
                if write_enh_pngs:
                    enh_file = enh_dir / img_path.name
                    if variant == "full" or not enh_file.exists():
                        cv2.imwrite(str(enh_file), frame_in)
                if want_enh_mp4:
                    video_frames.append(frame_in)
            else:
                frame_in = gray
                if want_raw_mp4:
                    video_frames.append(gray)

            K_in = K
            if isinstance(estimator, (MetrabsRunner, MetrabsOvRunner)):
                if variant == "crop":
                    frame_in = crop_top_96(frame_in)
                dist_arg = dist if (undistort and dist is not None) else None
                pred = estimator.predict(frame_in, K_in, prev_xy=prev_xy, dist=dist_arg)
            else:
                if undistort and dist is not None:
                    frame_in, K_in = undistort_frame(frame_in, K_in, dist)
                if variant == "crop":
                    frame_in = crop_top_96(frame_in)
                pred = estimator.predict(frame_in, K_in, prev_xy=prev_xy)
            if pred.detected:
                prev_xy = (pred.x, pred.y)
                miss_streak = 0
            else:
                miss_streak += 1
                if miss_streak > 15:
                    prev_xy = None

        out_rows.append(
                {
                    "seq": int(row["seq"]),
                    "gap8_ts_us": int(row["gap8_ts_us"]),
                    "host_rx_ts_s": float(row["host_rx_ts_s"]),
                    "gt_x": float(row["gt_x"]) if "gt_x" in row and pd.notna(row["gt_x"]) else float("nan"),
                    "gt_y": float(row["gt_y"]) if "gt_y" in row and pd.notna(row["gt_y"]) else float("nan"),
                    "gap8_x": float(row["gap8_x"]) if "gap8_x" in row and pd.notna(row["gap8_x"]) else float("nan"),
                    "gap8_y": float(row["gap8_y"]) if "gap8_y" in row and pd.notna(row["gap8_y"]) else float("nan"),
                    "gap8_phi": float(row["gap8_phi"]) if "gap8_phi" in row and pd.notna(row["gap8_phi"]) else float("nan"),
                    "srv_x": pred.x,
                    "srv_y": pred.y,
                    "srv_phi": pred.phi,
                    "srv_detected": int(pred.detected),
                    "srv_infer_ms": pred.infer_ms,
                    "gt_phi": float(row["gt_phi"]) if "gt_phi" in row and pd.notna(row["gt_phi"]) else float("nan"),
                    "gap8_z": float(row["gap8_z"]) if "gap8_z" in row and pd.notna(row["gap8_z"]) else float("nan"),
                    "srv_z": pred.z,
                    "num_detections": pred.num_detections,
                    "score": pred.score,
                    "spot_label": session_dir.name,
                    "variant": variant_tag,
                "wifi_ping_ms": float(row["wifi_ping_ms"]) if "wifi_ping_ms" in row and pd.notna(row["wifi_ping_ms"]) else float("nan"),
                "wifi_signal_dbm": float(row["wifi_signal_dbm"]) if "wifi_signal_dbm" in row and pd.notna(row["wifi_signal_dbm"]) else float("nan"),
            }
        )

    if want_enh_mp4 and video_frames:
        _write_smooth_preview_mp4(video_frames, enh_mp4_path)
    elif want_raw_mp4 and video_frames:
        _write_smooth_preview_mp4(video_frames, raw_mp4_path)

    out_df = pd.DataFrame(out_rows)
    if not out_df.empty:
        ts_arr = out_df["host_rx_ts_s"].to_numpy(dtype=np.float64)
        if all(c in df.columns for c in ("gap8_kf_x", "gap8_kf_y", "gap8_kf_phi")):
            out_df["gap8_kf_x"] = df["gap8_kf_x"].to_numpy(dtype=np.float64)
            out_df["gap8_kf_y"] = df["gap8_kf_y"].to_numpy(dtype=np.float64)
            out_df["gap8_kf_phi"] = df["gap8_kf_phi"].to_numpy(dtype=np.float64)
        else:
            gkf = run_kf_on_series(
                ts_arr,
                out_df["gap8_x"].to_numpy(dtype=np.float64),
                out_df["gap8_y"].to_numpy(dtype=np.float64),
                zs=out_df["gap8_z"].to_numpy(dtype=np.float64),
                phis=out_df["gap8_phi"].to_numpy(dtype=np.float64),
            )
            out_df["gap8_kf_x"] = gkf["x"]
            out_df["gap8_kf_y"] = gkf["y"]
            out_df["gap8_kf_phi"] = gkf["phi"]

        skf = run_kf_on_series(
            ts_arr,
            out_df["srv_x"].to_numpy(dtype=np.float64),
            out_df["srv_y"].to_numpy(dtype=np.float64),
            zs=out_df["srv_z"].to_numpy(dtype=np.float64),
            phis=out_df["srv_phi"].to_numpy(dtype=np.float64),
            valid=out_df["srv_detected"].to_numpy(dtype=bool),
            r_xx_xy=srv_r_xx,
        )
        out_df["srv_kf_x"] = skf["x"]
        out_df["srv_kf_y"] = skf["y"]
        out_df["srv_kf_phi"] = skf["phi"]

    out_df = pd.DataFrame(out_df, columns=UNIFIED_COLUMNS)
    out_path = session_dir / f"unified_{variant_tag}.csv"
    out_df.to_csv(out_path, index=False)

    det_rate = float(out_df["srv_detected"].mean() * 100.0) if len(out_df) else 0.0
    med_ms = float(out_df["srv_infer_ms"].median()) if len(out_df) else float("nan")
    print(
        f"[eval] {session_dir.name:<22} | {variant_tag:<12} | n={len(out_df):>4} | "
        f"det={det_rate:5.1f}% | med_infer={med_ms:5.1f} ms -> {out_path.name}"
    )
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session-dir", default=None, help="Single capture session directory")
    parser.add_argument("--sessions-root", default=None, help="Root folder containing multiple session directories")
    parser.add_argument("--backend", choices=["metrabs", "metrabs_ov", "nlf", "resnet18", "gap8_backbone"], default="metrabs")
    parser.add_argument("--ov-device", default="NPU", help="OpenVINO device for metrabs_ov (NPU, GPU, CPU)")
    parser.add_argument("--model-path", default="models/metrabs_mob3l_y4t", help="Path to model directory/checkpoint")
    parser.add_argument("--calib", default=None, help="Optional calibration YAML/JSON (defaults to official HM01B0-MNA datasheet)")
    parser.add_argument("--variants", nargs="+", choices=["full", "crop"], default=["full", "crop"],
                        help="Evaluate full 160x160 and/or top-cropped 160x96")
    parser.add_argument("--no-undistort", action="store_false", dest="undistort", default=True,
                        help="Disable factory/calibration radial undistortion")
    parser.add_argument(
        "--enhance",
        choices=["none", "nanocockpit", "raw", "auto", "steady", "bright", "histeq", "clahe", "stretch"],
        default="none",
        help="Optional tone-mapping (default: none — exact unmodified NanoCockpit raw frames)",
    )
    parser.add_argument(
        "--proposal",
        choices=["auto", "yolov8s-pose", "yolov8n-pose", "metrabs"],
        default="auto",
        help="Stage-1 person proposal detector (default: auto -> yolov8s-pose + MeTRAbs fallback)",
    )
    parser.add_argument(
        "--temporal-ema",
        action="store_true",
        default=False,
        help="Enable causal 3-frame temporal EMA denoising when using custom --enhance",
    )
    parser.add_argument(
        "--no-temporal-ema",
        action="store_false",
        dest="temporal_ema",
        help=argparse.SUPPRESS,
    )
    parser.add_argument("--no-save-enhanced", action="store_true",
                        help="Skip saving frames_enhanced/*.png and preview MP4")
    parser.add_argument("--no-preview-video", action="store_true",
                        help="Skip writing smooth preview.mp4")
    parser.add_argument("--skeleton", default="smpl+head_30", help="MeTRAbs skeleton name")
    parser.add_argument("--joint", default="head", help="Target joint (head or neck)")
    parser.add_argument("--detector-threshold", type=float, default=0.15, help="Person detector confidence threshold")
    parser.add_argument("--num-aug", type=int, default=1, help="Test-time augmentations (1 for fast CPU)")
    parser.add_argument("--upscale", type=float, default=1.0, help="Upscale factor before detection (default: 1.0)")
    parser.add_argument("--threads", type=int, default=8, help="CPU inference thread count")
    parser.add_argument("--limit", type=int, default=0, help="Limit frames per session (0 = all)")
    parser.add_argument("--srv-r-xx", type=float, default=0.0025, help="Server KF measurement variance r_xx [m^2] for x,y")
    parser.add_argument("--raw-only", action="store_true", help="Write unmodified raw_metrabs_labels.csv under --out-root (no KF/filtering)")
    parser.add_argument("--out-root", default="results/raw_labels", help="Output root for --raw-only CSVs")
    parser.add_argument("--npu-retries", type=int, default=3, help="Max NPU re-init retries per frame on RuntimeError")
    args = parser.parse_args()

    if args.calib:
        cal = load_calibration(args.calib)
        K, dist = cal.K, cal.dist
        print(f"[intrinsics] Loaded {args.calib}: fx={K[0,0]:.2f}, fy={K[1,1]:.2f}, cx={K[0,2]:.2f}, cy={K[1,2]:.2f}")
    else:
        cal = default_himax_calibration(160, 160)
        K, dist = cal.K, cal.dist
        print(
            f"[intrinsics] Official HM01B0-MNA datasheet (EFL=0.66mm, pitch=7.2um, HFOV=87deg, DFOV=115deg -> "
            f"fx={K[0,0]:.2f}, fy={K[1,1]:.2f}, cx={K[0,2]:.2f}, cy={K[1,2]:.2f}, k1={dist[0]:.3f})"
        )

    sessions_root = Path(args.sessions_root) if args.sessions_root else Path("data")
    sessions = discover_sessions(
        Path(args.session_dir) if args.session_dir else None,
        sessions_root,
    )
    if not sessions:
        raise SystemExit("No non-empty sessions with frames.csv found.")

    estimator = build_estimator(args)
    if args.raw_only:
        out_root = Path(args.out_root)
        print(f"[raw-only] Labeling {len(sessions)} clip(s) -> {out_root}", flush=True)
        for sdir in sessions:
            _, estimator = evaluate_session_raw_only(
                session_dir=sdir,
                sessions_root=sessions_root,
                out_root=out_root,
                estimator=estimator,
                rebuild_estimator_fn=lambda: build_estimator(args),
                K=K,
                dist=dist,
                undistort=args.undistort,
                limit=args.limit,
                npu_retries=args.npu_retries,
            )
        return

    use_enhance = args.enhance.lower().strip() not in ("none", "raw", "nanocockpit")
    for sdir in sessions:
        for var in args.variants:
            evaluate_session_variant(
                session_dir=sdir,
                estimator=estimator,
                variant=var,
                K=K,
                dist=dist,
                undistort=args.undistort,
                limit=args.limit,
                srv_r_xx=args.srv_r_xx,
                enhance=args.enhance,
                save_enhanced=bool(use_enhance and not args.no_save_enhanced),
                temporal_ema=args.temporal_ema,
                write_preview_video=not (args.no_preview_video or args.no_save_enhanced),
            )


if __name__ == "__main__":
    main()
