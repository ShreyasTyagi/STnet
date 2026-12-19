#!/usr/bin/env python3
"""One-command GAP8 Frontnet vs. Server model comparison (zero calibration required)."""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import sys

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from analyze_experiment import run_analysis  # noqa: E402
from generate_html_report import build_html_report  # noqa: E402
from offload.geometry import default_himax_calibration, load_calibration  # noqa: E402
from run_server_eval import build_estimator, discover_sessions, evaluate_session_variant  # noqa: E402


def _fmt_num(val: float, fmt_s: str, scale: float = 1.0) -> str:
    return "N/A" if (val is None or not math.isfinite(val)) else format(val * scale, fmt_s)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", default="data", help="Root folder containing captured sessions (default: data)")
    parser.add_argument("--backend", choices=["metrabs", "nlf", "resnet18", "gap8_frontnet"], default="metrabs")
    parser.add_argument("--model-path", default="models/metrabs_mob3l_y4t", help="Server model path")
    parser.add_argument("--variants", nargs="+", choices=["full", "crop"], default=["full", "crop"],
                        help="Evaluate full 160x160 and/or top-cropped 160x96")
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
    parser.add_argument("--upscale", type=float, default=1.0, help="Upscale factor before server detection (default: 1.0)")
    parser.add_argument("--detector-threshold", type=float, default=0.15, help="Person detector threshold (default: 0.15)")
    parser.add_argument("--threads", type=int, default=8, help="CPU inference threads (default: 8)")
    parser.add_argument("--out-dir", default="results", help="Output root directory (default: results)")
    parser.add_argument("--calib", default=None, help="Optional calibration YAML/JSON (defaults to official HM01B0-MNA datasheet)")
    parser.add_argument("--no-undistort", action="store_false", dest="undistort", default=True,
                        help="Disable factory/calibration radial undistortion")
    parser.add_argument("--skeleton", default="smpl+head_30", help="MeTRAbs skeleton name")
    parser.add_argument("--joint", default="head", help="Target joint (head or neck)")
    parser.add_argument("--num-aug", type=int, default=1, help="Test-time augmentations (default: 1)")
    parser.add_argument("--limit", type=int, default=0, help="Optional frame limit per session (0 = all)")
    args = parser.parse_args()

    data_dir = Path(args.dir)
    out_root = Path(args.out_dir)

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

    sessions = discover_sessions(session_dir=None, sessions_root=data_dir)
    if not sessions:
        raise SystemExit(f"No non-empty captured sessions found under {data_dir}")

    print(f"[compare] Discovered {len(sessions)} session(s): {[s.name for s in sessions]}")

    # Build shared args namespace for build_estimator
    est_args = argparse.Namespace(
        backend=args.backend,
        model_path=args.model_path,
        skeleton=args.skeleton,
        joint=args.joint,
        detector_threshold=args.detector_threshold,
        num_aug=args.num_aug,
        upscale=args.upscale,
        threads=args.threads,
        proposal=args.proposal,
    )
    estimator = build_estimator(est_args)
    use_enhance = args.enhance.lower().strip() not in ("none", "raw", "nanocockpit")

    for sdir in sessions:
        for var in args.variants:
            evaluate_session_variant(
                session_dir=sdir,
                estimator=estimator,
                variant=var,
                K=K,
                dist=dist,
                undistort=bool(args.undistort and dist is not None),
                limit=args.limit,
                enhance=args.enhance,
                save_enhanced=bool(use_enhance and not args.no_save_enhanced),
                temporal_ema=args.temporal_ema,
                write_preview_video=not (args.no_preview_video or args.no_save_enhanced),
            )

    if use_enhance and not args.no_save_enhanced:
        print("\n=== Brightened Model-Input Frames ===")
        for sdir in sessions:
            print(f"[bright] {sdir / 'frames_enhanced'} | {sdir / 'enhanced_preview.mp4'}")
    elif not (args.no_preview_video or args.no_save_enhanced):
        print("\n=== Preview Videos ===")
        for sdir in sessions:
            print(f"[preview] {sdir / 'preview.mp4'} (unmodified raw frames)")

    print("\n=== Summary ===")
    for var in args.variants:
        rep_dir = out_root / f"compare_{var}"
        metrics = run_analysis(
            part_a_dir=None,
            part_b_dir=None,
            out_dir=rep_dir,
            variant=var,
            data_dir=data_dir,
        )
        dc = metrics.get("direct_overall") or {}
        og = metrics.get("overall_glitch") or {}
        g_gl = og.get("gap8", {}).get("glitch_rate_pct", float("nan"))
        s_gl = og.get("server", {}).get("glitch_rate_pct", float("nan"))
        print(
            f"[{var:4s}] det={_fmt_num(dc.get('srv_det_rate_pct', float('nan')), '.1f')}% | "
            f"infer={_fmt_num(dc.get('srv_infer_median_ms', float('nan')), '.1f')}/"
            f"{_fmt_num(dc.get('srv_infer_p95_ms', float('nan')), '.1f')} ms | "
            f"jitter_x: GAP8={_fmt_num(dc.get('gap8_allan_std_x_m', float('nan')), '.2f', 100.0)} cm vs "
            f"Srv={_fmt_num(dc.get('srv_allan_std_x_m', float('nan')), '.2f', 100.0)} cm | "
            f"glitch: GAP8={_fmt_num(g_gl, '.2f')}% vs Srv={_fmt_num(s_gl, '.2f')}% | "
            f"diff_xy={_fmt_num(dc.get('diff_xy_mae_m', float('nan')), '.3f')} m -> {rep_dir / 'report.md'}"
        )

    for sdir in sessions:
        html_name = "report.html" if len(sessions) == 1 else f"report_{sdir.name}.html"
        html_path = out_root / html_name
        html_text, _ = build_html_report(sdir, results_dir=out_root)
        html_path.write_text(html_text, encoding="utf-8")
        print(f"[html] {sdir.name} -> {html_path}")


if __name__ == "__main__":
    main()
