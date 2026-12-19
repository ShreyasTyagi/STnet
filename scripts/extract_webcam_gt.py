#!/usr/bin/env python3
"""Part B Ground Truth: external webcam floor homography + YOLOv8-Pose ankle midpoint tracking."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np
import pandas as pd


def _parse_points(text: str) -> np.ndarray:
    pts = []
    for item in text.strip().split(";"):
        item = item.strip()
        if not item:
            continue
        x_s, y_s = item.split(",")
        pts.append([float(x_s), float(y_s)])
    arr = np.asarray(pts, dtype=np.float64)
    if arr.shape[0] < 4 or arr.shape[1] != 2:
        raise ValueError(f"Expected >=4 'x,y;...' points, got {arr.shape}")
    return arr


def compute_homography_from_points(
    pixel_points: np.ndarray,
    world_points: np.ndarray,
    out_path: Path,
    ref_image: Optional[np.ndarray] = None,
    verify_img_path: Optional[Path] = None,
) -> dict[str, Any]:
    """Compute pixel -> world floor homography H and optional floor-grid verification overlay."""
    pix = np.asarray(pixel_points, dtype=np.float64)
    wld = np.asarray(world_points, dtype=np.float64)
    if pix.shape != wld.shape or pix.shape[0] < 4:
        raise ValueError("pixel_points and world_points must have identical shape (N>=4, 2)")

    method = 0 if len(pix) == 4 else cv2.RANSAC
    H, _ = cv2.findHomography(pix, wld, method=method)
    if H is None:
        raise RuntimeError("cv2.findHomography failed to solve")

    proj_wld = cv2.perspectiveTransform(pix.reshape(-1, 1, 2), H).reshape(-1, 2)
    errs = np.linalg.norm(proj_wld - wld, axis=1)

    payload = {
        "H_pix_to_world": H.tolist(),
        "pixel_points": pix.tolist(),
        "world_points": wld.tolist(),
        "corner_reproj_err_m": [float(e) for e in errs],
        "mean_corner_err_m": float(np.mean(errs)),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    if ref_image is not None and verify_img_path is not None:
        vis = ref_image.copy()
        H_inv = np.linalg.inv(H)
        # Draw world grid lines x in [0.5, 3.5], y in [-1.5, 1.5] at 0.5 m spacing
        for xg in np.arange(0.5, 3.51, 0.5):
            seg = np.array([[[xg, -1.5]], [[xg, 1.5]]], dtype=np.float64)
            p_uv = cv2.perspectiveTransform(seg, H_inv).reshape(-1, 2).astype(int)
            cv2.line(vis, tuple(p_uv[0]), tuple(p_uv[1]), (0, 255, 255), 1)
        for yg in np.arange(-1.5, 1.51, 0.5):
            seg = np.array([[[0.5, yg]], [[3.5, yg]]], dtype=np.float64)
            p_uv = cv2.perspectiveTransform(seg, H_inv).reshape(-1, 2).astype(int)
            cv2.line(vis, tuple(p_uv[0]), tuple(p_uv[1]), (0, 255, 255), 1)
        for idx, (pt_pix, pt_wld) in enumerate(zip(pix, wld)):
            c = (int(round(pt_pix[0])), int(round(pt_pix[1])))
            cv2.circle(vis, c, 6, (0, 0, 255), -1)
            cv2.putText(vis, f"C{idx}({pt_wld[0]:.1f},{pt_wld[1]:.1f})", (c[0] + 6, c[1] - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)
        verify_img_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(verify_img_path), vis)

    print(f"[homography] Mean corner fit error = {np.mean(errs) * 100:.3f} cm -> {out_path}")
    return payload


def _interactive_click_corners(image: np.ndarray, n_points: int = 4) -> np.ndarray:
    clicks: list[list[float]] = []
    disp = image.copy()

    def _on_mouse(event, x, y, _flags, _param) -> None:
        if event == cv2.EVENT_LBUTTONDOWN and len(clicks) < n_points:
            clicks.append([float(x), float(y)])
            cv2.circle(disp, (x, y), 6, (0, 0, 255), -1)
            cv2.putText(disp, f"{len(clicks)}", (x + 6, y - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    win = "Click 4 taped floor corners in order (r=reset, ENTER/SPACE=done, q=abort)"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(win, _on_mouse)
    while True:
        cv2.imshow(win, disp)
        key = cv2.waitKey(20) & 0xFF
        if key == ord("r"):
            clicks.clear()
            disp = image.copy()
        elif key in (13, 32) and len(clicks) >= n_points:
            break
        elif key == ord("q"):
            cv2.destroyAllWindows()
            raise RuntimeError("Aborted by user")
    cv2.destroyAllWindows()
    return np.asarray(clicks, dtype=np.float64)


def _detect_first_flash_time(times: np.ndarray, lumas: np.ndarray, z_thresh: float = 3.5) -> Optional[float]:
    if len(times) < 10:
        return None
    diff = np.diff(lumas)
    med = float(np.median(diff))
    mad = float(np.median(np.abs(diff - med))) + 1e-6
    z = (diff - med) / (1.4826 * mad)
    spikes = np.where(z > z_thresh)[0]
    if spikes.size == 0:
        return None
    return float(times[spikes[0] + 1])


def sync_and_extract_gt(
    session_dir: Path,
    homography_path: Path,
    video_path: Optional[Path] = None,
    yolo_model: str = "yolov8n-pose.pt",
    kpt_conf: float = 0.25,
    track_gate_m: float = 1.2,
    init_xy: Optional[tuple[float, float]] = None,
    offset_ms: float = 0.0,
    auto_flash_sync: bool = False,
    max_interp_gap_s: float = 0.35,
    save_debug_video: bool = False,
) -> Path:
    """Run YOLOv8-Pose + homography on webcam video and interpolate GT onto frames.csv."""
    from ultralytics import YOLO

    h_data = json.loads(homography_path.read_text(encoding="utf-8"))
    H = np.asarray(h_data["H_pix_to_world"], dtype=np.float64)

    frames_csv = session_dir / "frames.csv"
    df_himax = pd.read_csv(frames_csv)
    vid = video_path if video_path is not None else (session_dir / "webcam.mp4")
    if not vid.exists():
        raise FileNotFoundError(f"Webcam video not found: {vid}")

    ts_csv = session_dir / "webcam_timestamps.csv"
    ts_map: Optional[np.ndarray] = None
    luma_map: Optional[np.ndarray] = None
    if ts_csv.exists():
        df_wts = pd.read_csv(ts_csv)
        ts_map = df_wts["host_ts_s"].to_numpy(dtype=np.float64)
        if "mean_luma" in df_wts.columns:
            luma_map = df_wts["mean_luma"].to_numpy(dtype=np.float64)

    cap = cv2.VideoCapture(str(vid))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video {vid}")
    fps = float(cap.get(cv2.CAP_PROP_FPS)) or 30.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    dbg_writer = None
    if save_debug_video:
        dbg_writer = cv2.VideoWriter(
            str(session_dir / "webcam_gt_debug.mp4"),
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,
            (w, h),
        )

    yolo = YOLO(yolo_model)
    base_t = float(df_himax["host_rx_ts_s"].iloc[0])

    raw_records: list[dict[str, Any]] = []
    prev_xy = init_xy
    frame_idx = 0

    while True:
        ok, frame = cap.read()
        if not ok or frame is None:
            break

        t_frame = float(ts_map[frame_idx]) if (ts_map is not None and frame_idx < len(ts_map)) else (base_t + frame_idx / fps)
        luma = float(luma_map[frame_idx]) if (luma_map is not None and frame_idx < len(luma_map)) else float(np.mean(frame[::8, ::8]))

        res = yolo.predict(frame, verbose=False)[0]
        candidates: list[tuple[float, float, float, tuple[float, float], str]] = []
        if res.keypoints is not None and res.keypoints.xy is not None and len(res.keypoints.xy) > 0:
            kxy = res.keypoints.xy.cpu().numpy()
            kcf = res.keypoints.conf.cpu().numpy() if res.keypoints.conf is not None else np.ones(kxy.shape[:2])
            bcf = res.boxes.conf.cpu().numpy() if (res.boxes is not None and res.boxes.conf is not None) else np.ones(len(kxy))
            boxes_xyxy = res.boxes.xyxy.cpu().numpy() if (res.boxes is not None and res.boxes.xyxy is not None) else None

            for p_idx in range(len(kxy)):
                pts = kxy[p_idx]
                confs = kcf[p_idx]
                src = "ankle"
                if confs[15] >= kpt_conf and confs[16] >= kpt_conf:
                    uv = 0.5 * (pts[15] + pts[16])
                elif confs[13] >= kpt_conf and confs[14] >= kpt_conf:
                    uv = 0.5 * (pts[13] + pts[14])
                    src = "knee"
                elif boxes_xyxy is not None:
                    bx = boxes_xyxy[p_idx]
                    uv = np.array([0.5 * (bx[0] + bx[2]), bx[3]], dtype=np.float64)
                    src = "bbox_foot"
                else:
                    continue

                wpt = cv2.perspectiveTransform(uv.reshape(1, 1, 2).astype(np.float64), H).reshape(2)
                xw, yw = float(wpt[0]), float(wpt[1])
                if not (-1.0 <= xw <= 6.0 and -4.0 <= yw <= 4.0):
                    continue
                candidates.append((xw, yw, float(bcf[p_idx]), (float(uv[0]), float(uv[1])), src))

        chosen = None
        if candidates:
            if prev_xy is not None:
                in_gate = [
                    (math.hypot(c[0] - prev_xy[0], c[1] - prev_xy[1]), -c[2], c)
                    for c in candidates
                    if math.hypot(c[0] - prev_xy[0], c[1] - prev_xy[1]) <= track_gate_m
                ]
                if in_gate:
                    in_gate.sort(key=lambda item: (item[0], item[1]))
                    chosen = in_gate[0][2]
            if chosen is None and prev_xy is None:
                candidates.sort(key=lambda c: (-c[2], abs(c[1])))
                chosen = candidates[0]

        if chosen is not None:
            prev_xy = (chosen[0], chosen[1])
            raw_records.append(
                {
                    "webcam_idx": frame_idx,
                    "webcam_ts_s": t_frame,
                    "mean_luma": luma,
                    "gt_x": chosen[0],
                    "gt_y": chosen[1],
                    "score": chosen[2],
                    "u": chosen[3][0],
                    "v": chosen[3][1],
                    "source": chosen[4],
                }
            )
            if dbg_writer is not None:
                cv2.circle(frame, (int(chosen[3][0]), int(chosen[3][1])), 7, (0, 255, 0), -1)
                cv2.putText(
                    frame,
                    f"GT ({chosen[0]:.2f}, {chosen[1]:+.2f}) [{chosen[4]}]",
                    (int(chosen[3][0]) + 8, int(chosen[3][1]) - 8),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 0),
                    2,
                )
        else:
            raw_records.append(
                {
                    "webcam_idx": frame_idx,
                    "webcam_ts_s": t_frame,
                    "mean_luma": luma,
                    "gt_x": float("nan"),
                    "gt_y": float("nan"),
                    "score": 0.0,
                    "u": float("nan"),
                    "v": float("nan"),
                    "source": "none",
                }
            )

        if dbg_writer is not None:
            dbg_writer.write(frame)
        frame_idx += 1

    cap.release()
    if dbg_writer is not None:
        dbg_writer.release()

    df_raw = pd.DataFrame(raw_records)
    raw_out = session_dir / "webcam_gt_raw.csv"
    df_raw.to_csv(raw_out, index=False)

    shift_s = offset_ms / 1000.0
    if auto_flash_sync and not df_raw.empty and not df_himax.empty:
        t_web_flash = _detect_first_flash_time(
            df_raw["webcam_ts_s"].to_numpy(dtype=np.float64),
            df_raw["mean_luma"].to_numpy(dtype=np.float64),
        )
        himax_lumas = []
        for rel in df_himax["frame_file"]:
            im = cv2.imread(str(session_dir / str(rel)), cv2.IMREAD_GRAYSCALE)
            himax_lumas.append(float(np.mean(im)) if im is not None else float("nan"))
        t_himax_flash = _detect_first_flash_time(
            df_himax["host_rx_ts_s"].to_numpy(dtype=np.float64),
            np.asarray(himax_lumas, dtype=np.float64),
        )
        if t_web_flash is not None and t_himax_flash is not None:
            flash_shift = t_himax_flash - t_web_flash
            shift_s += flash_shift
            print(f"[sync] Auto flash sync applied extra shift = {flash_shift * 1000:+.1f} ms")

    t_web = df_raw["webcam_ts_s"].to_numpy(dtype=np.float64) + shift_s
    gx_web = df_raw["gt_x"].to_numpy(dtype=np.float64)
    gy_web = df_raw["gt_y"].to_numpy(dtype=np.float64)
    valid_web = np.isfinite(t_web) & np.isfinite(gx_web) & np.isfinite(gy_web)

    t_himax = df_himax["host_rx_ts_s"].to_numpy(dtype=np.float64)
    gt_x_interp = np.full(len(df_himax), np.nan, dtype=np.float64)
    gt_y_interp = np.full(len(df_himax), np.nan, dtype=np.float64)

    if np.sum(valid_web) >= 2:
        tv = t_web[valid_web]
        xv = gx_web[valid_web]
        yv = gy_web[valid_web]
        gt_x_interp = np.interp(t_himax, tv, xv, left=np.nan, right=np.nan)
        gt_y_interp = np.interp(t_himax, tv, yv, left=np.nan, right=np.nan)
        # Mask out timestamps sitting inside large webcam occlusion gaps
        idx_hi = np.searchsorted(tv, t_himax, side="right")
        for i in range(len(t_himax)):
            hi = int(idx_hi[i])
            if 0 < hi < len(tv):
                if (tv[hi] - tv[hi - 1]) > max_interp_gap_s:
                    gt_x_interp[i] = np.nan
                    gt_y_interp[i] = np.nan

    df_himax["gt_x"] = gt_x_interp
    df_himax["gt_y"] = gt_y_interp
    out_csv = session_dir / "frames_with_gt.csv"
    df_himax.to_csv(out_csv, index=False)

    valid_rate = float(np.mean(np.isfinite(gt_x_interp)) * 100.0) if len(gt_x_interp) else 0.0
    print(f"[gt] Interpolated GT onto {len(df_himax)} Himax frames ({valid_rate:.1f}% valid) -> {out_csv}")
    return out_csv


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_hom = sub.add_parser("homography", help="Compute 4-corner floor homography H")
    p_hom.add_argument("--video", default=None, help="Webcam video (takes frame 0 for clicking/verify)")
    p_hom.add_argument("--image", default=None, help="Webcam image path (alternative to --video)")
    p_hom.add_argument("--pixel-points", default=None, help="Optional 'u1,v1;u2,v2;u3,v3;u4,v4'")
    p_hom.add_argument("--world-points", required=True, help="Floor coords 'x1,y1;x2,y2;x3,y3;x4,y4' [m]")
    p_hom.add_argument("--out", default="calibration/homography.json", help="Output homography JSON")
    p_hom.add_argument("--verify-img", default="calibration/homography_verify.png", help="Grid overlay image")

    p_ext = sub.add_parser("extract", help="Extract YOLOv8-Pose GT and sync onto frames.csv")
    p_ext.add_argument("--session-dir", required=True, help="Part B session directory containing frames.csv")
    p_ext.add_argument("--homography", required=True, help="Path to homography.json")
    p_ext.add_argument("--video", default=None, help="Optional webcam video path (default: <session-dir>/webcam.mp4)")
    p_ext.add_argument("--yolo-model", default="yolov8n-pose.pt", help="YOLOv8-Pose weights")
    p_ext.add_argument("--kpt-conf", type=float, default=0.25, help="Minimum ankle/knee keypoint confidence")
    p_ext.add_argument("--track-gate", type=float, default=1.2, help="Nearest-neighbor multi-person gate [m]")
    p_ext.add_argument("--init-xy", default=None, help="Optional initial person location 'x,y' [m]")
    p_ext.add_argument("--offset-ms", type=float, default=0.0, help="Manual timestamp offset added to webcam time [ms]")
    p_ext.add_argument("--auto-flash-sync", action="store_true", help="Cross-sync using initial phone flash / brightness spike")
    p_ext.add_argument("--save-debug-video", action="store_true", help="Write webcam_gt_debug.mp4 overlay")

    args = parser.parse_args()
    if args.cmd == "homography":
        ref_img = None
        if args.image:
            ref_img = cv2.imread(args.image)
        elif args.video:
            cap = cv2.VideoCapture(args.video)
            ok, ref_img = cap.read()
            cap.release()
            if not ok:
                ref_img = None

        wld_pts = _parse_points(args.world_points)
        if args.pixel_points:
            pix_pts = _parse_points(args.pixel_points)
        else:
            if ref_img is None:
                raise RuntimeError("Need either --pixel-points or a readable --video/--image for interactive clicking")
            pix_pts = _interactive_click_corners(ref_img, n_points=len(wld_pts))

        compute_homography_from_points(
            pixel_points=pix_pts,
            world_points=wld_pts,
            out_path=Path(args.out),
            ref_image=ref_img,
            verify_img_path=Path(args.verify_img) if args.verify_img else None,
        )
    elif args.cmd == "extract":
        init_xy = None
        if args.init_xy:
            ix, iy = args.init_xy.split(",")
            init_xy = (float(ix), float(iy))
        sync_and_extract_gt(
            session_dir=Path(args.session_dir),
            homography_path=Path(args.homography),
            video_path=Path(args.video) if args.video else None,
            yolo_model=args.yolo_model,
            kpt_conf=args.kpt_conf,
            track_gate_m=args.track_gate,
            init_xy=init_xy,
            offset_ms=args.offset_ms,
            auto_flash_sync=args.auto_flash_sync,
            save_debug_video=args.save_debug_video,
        )


if __name__ == "__main__":
    main()
