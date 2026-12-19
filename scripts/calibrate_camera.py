#!/usr/bin/env python3
"""Step 0: Calibrate Himax HM01B0 160x160 camera intrinsics K and distortion coefficients."""

from __future__ import annotations

import argparse
import glob
import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from offload.geometry import CameraCalibration, save_calibration


def detect_checkerboard(
    gray: np.ndarray,
    cols: int,
    rows: int,
) -> tuple[bool, np.ndarray | None]:
    """Detect checkerboard corners robustly on low-res 160x160 8-bit grayscale images."""
    pattern_size = (cols, rows)
    flags_sb = cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY
    ok, corners = cv2.findChessboardCornersSB(gray, pattern_size, flags=flags_sb)
    if ok and corners is not None:
        return True, corners.astype(np.float32)

    flags_std = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE
    ok, corners = cv2.findChessboardCorners(gray, pattern_size, flags=flags_std)
    if ok and corners is not None:
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 0.001)
        refined = cv2.cornerSubPix(gray, corners, (3, 3), (-1, -1), criteria)
        return True, refined.astype(np.float32)

    return False, None


def calibrate_from_images(
    image_paths: list[Path],
    cols: int,
    rows: int,
    square_mm: float,
    out_path: Path,
    debug_dir: Path | None = None,
) -> CameraCalibration:
    """Run cv2.calibrateCamera over detected checkerboards and save calibration YAML."""
    if not image_paths:
        raise ValueError("No calibration images provided")

    objp = np.zeros((rows * cols, 3), np.float32)
    objp[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * float(square_mm)

    objpoints: list[np.ndarray] = []
    imgpoints: list[np.ndarray] = []
    used_paths: list[Path] = []
    img_size: tuple[int, int] | None = None

    if debug_dir is not None:
        debug_dir.mkdir(parents=True, exist_ok=True)

    for p in image_paths:
        img = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        h, w = img.shape[:2]
        if img_size is None:
            img_size = (w, h)
        elif img_size != (w, h):
            raise ValueError(f"Mixed image sizes in calibration folder: {p} is {w}x{h}, expected {img_size}")

        ok, corners = detect_checkerboard(img, cols=cols, rows=rows)
        if ok and corners is not None:
            objpoints.append(objp)
            imgpoints.append(corners)
            used_paths.append(p)
            if debug_dir is not None:
                vis = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
                cv2.drawChessboardCorners(vis, (cols, rows), corners, ok)
                vis_big = cv2.resize(vis, (w * 3, h * 3), interpolation=cv2.INTER_LINEAR)
                cv2.imwrite(str(debug_dir / f"corners_{p.name}"), vis_big)

    if len(objpoints) < 5 or img_size is None:
        raise RuntimeError(
            f"Only {len(objpoints)}/{len(image_paths)} images had detectable {cols}x{rows} checkerboards "
            "(need at least 5; recommend 20-30 at varied angles/distances)."
        )

    rms, K, dist, rvecs, tvecs = cv2.calibrateCamera(objpoints, imgpoints, img_size, None, None)

    per_img_err: list[float] = []
    for i in range(len(objpoints)):
        proj, _ = cv2.projectPoints(objpoints[i], rvecs[i], tvecs[i], K, dist)
        err = cv2.norm(imgpoints[i], proj, cv2.NORM_L2) / math.sqrt(len(proj))
        per_img_err.append(float(err))

    w, h = img_size
    fx, fy = float(K[0, 0]), float(K[1, 1])
    fov_x = math.degrees(2.0 * math.atan(w / (2.0 * fx)))
    fov_y = math.degrees(2.0 * math.atan(h / (2.0 * fy)))

    calib = CameraCalibration(
        K=K.astype(np.float32),
        dist=dist.astype(np.float32).reshape(-1),
        width=w,
        height=h,
        reprojection_error_px=float(rms),
        fov_x_deg=fov_x,
        fov_y_deg=fov_y,
        board_cols=cols,
        board_rows=rows,
        square_mm=float(square_mm),
        num_images=len(objpoints),
    )
    save_calibration(calib, out_path)

    if debug_dir is not None and used_paths:
        sample = cv2.imread(str(used_paths[0]), cv2.IMREAD_GRAYSCALE)
        if sample is not None:
            und = cv2.undistort(sample, calib.K, calib.dist, None, calib.K)
            pair = np.hstack([sample, und])
            cv2.imwrite(str(debug_dir / "undistort_compare.png"), pair)

    print(
        f"[calib] Detected {len(objpoints)}/{len(image_paths)} frames | RMS={rms:.4f} px "
        f"(mean={np.mean(per_img_err):.4f}, max={np.max(per_img_err):.4f})"
    )
    print(f"[calib] fx={fx:.2f}, fy={fy:.2f}, cx={K[0,2]:.2f}, cy={K[1,2]:.2f} | FOV={fov_x:.1f}x{fov_y:.1f} deg")
    print(f"[calib] Saved -> {out_path}")
    return calib


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", required=True, help="Directory of checkerboard PNGs (e.g. data/calib_.../frames_raw)")
    parser.add_argument("--cols", type=int, default=9, help="Inner checkerboard corners horizontally")
    parser.add_argument("--rows", type=int, default=6, help="Inner checkerboard corners vertically")
    parser.add_argument("--square-mm", type=float, required=True, help="Measured square side length in mm")
    parser.add_argument("--out", default="calibration/himax_160x160.yaml", help="Output calibration YAML/JSON")
    parser.add_argument("--debug-dir", default="calibration/debug", help="Directory for corner/undistort previews")
    args = parser.parse_args()

    img_dir = Path(args.images)
    paths = sorted(Path(p) for p in glob.glob(str(img_dir / "*.png")))
    if not paths:
        paths = sorted(Path(p) for p in glob.glob(str(img_dir / "*.jpg")))
    calibrate_from_images(
        image_paths=paths,
        cols=args.cols,
        rows=args.rows,
        square_mm=args.square_mm,
        out_path=Path(args.out),
        debug_dir=Path(args.debug_dir) if args.debug_dir else None,
    )


if __name__ == "__main__":
    main()
