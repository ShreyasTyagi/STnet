"""Tests for Step 0 Himax checkerboard calibration and Part B floor homography."""

from __future__ import annotations

import json
import math
from pathlib import Path

import cv2
import numpy as np

from offload.geometry import load_calibration

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from calibrate_camera import calibrate_from_images  # noqa: E402
from extract_webcam_gt import compute_homography_from_points  # noqa: E402


def _render_synthetic_checkerboard(
    cols: int,
    rows: int,
    square_mm: float,
    K: np.ndarray,
    rvec: np.ndarray,
    tvec: np.ndarray,
    w: int = 160,
    h: int = 160,
) -> np.ndarray:
    """Render a crisp synthetic 160x160 checkerboard view by inverse homography warping."""
    # Board outer pattern has (cols + 1) x (rows + 1) squares; inner corners start at (1, 1) square
    sq_px = 40
    board_w = (cols + 1) * sq_px
    board_h = (rows + 1) * sq_px
    board = np.full((board_h, board_w), 220, dtype=np.uint8)
    for r in range(rows + 1):
        for c in range(cols + 1):
            if (r + c) % 2 == 0:
                board[r * sq_px : (r + 1) * sq_px, c * sq_px : (c + 1) * sq_px] = 35

    # Map board pixels (u_b, v_b) -> 3D object coords ((u_b/sq_px - 1)*square_mm, (v_b/sq_px - 1)*square_mm, 0)
    R, _ = cv2.Rodrigues(rvec)
    H_plane = np.column_stack([R[:, 0], R[:, 1], tvec.reshape(3)])
    H_world_to_img = K @ H_plane

    M_board_to_world = np.array(
        [
            [square_mm / sq_px, 0.0, -square_mm],
            [0.0, square_mm / sq_px, -square_mm],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    H_board_to_img = H_world_to_img @ M_board_to_world
    warped = cv2.warpPerspective(board, H_board_to_img, (w, h), flags=cv2.INTER_LINEAR, borderValue=180)
    return warped


def test_step0_checkerboard_calibration_recovers_intrinsics(tmp_path: Path) -> None:
    cols, rows, square_mm = 7, 5, 30.0
    K_true = np.array(
        [
            [115.0, 0.0, 80.5],
            [0.0, 115.0, 79.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )

    poses = [
        (np.array([0.0, 0.0, 0.0]), np.array([-90.0, -60.0, 260.0])),
        (np.array([0.25, -0.15, 0.05]), np.array([-85.0, -55.0, 280.0])),
        (np.array([-0.25, 0.20, -0.05]), np.array([-95.0, -65.0, 270.0])),
        (np.array([0.15, 0.28, 0.12]), np.array([-100.0, -50.0, 300.0])),
        (np.array([-0.22, -0.25, -0.10]), np.array([-80.0, -70.0, 290.0])),
        (np.array([0.30, 0.05, 0.18]), np.array([-90.0, -60.0, 310.0])),
        (np.array([-0.10, -0.32, 0.08]), np.array([-75.0, -55.0, 265.0])),
        (np.array([0.10, 0.10, -0.22]), np.array([-95.0, -65.0, 275.0])),
        (np.array([0.28, -0.28, 0.0]), np.array([-85.0, -60.0, 295.0])),
        (np.array([-0.30, 0.15, 0.15]), np.array([-88.0, -62.0, 285.0])),
    ]

    img_dir = tmp_path / "calib_imgs"
    img_dir.mkdir(parents=True)
    paths = []
    for idx, (rv, tv) in enumerate(poses):
        im = _render_synthetic_checkerboard(cols, rows, square_mm, K_true, rv, tv)
        p = img_dir / f"{idx:03d}.png"
        cv2.imwrite(str(p), im)
        paths.append(p)

    out_yaml = tmp_path / "himax_160x160.yaml"
    calib = calibrate_from_images(paths, cols=cols, rows=rows, square_mm=square_mm, out_path=out_yaml)
    loaded = load_calibration(out_yaml)

    assert loaded.reprojection_error_px < 0.5
    assert abs(float(loaded.K[0, 0]) - 115.0) / 115.0 < 0.03
    assert abs(float(loaded.K[1, 1]) - 115.0) / 115.0 < 0.03
    assert abs(float(loaded.K[0, 2]) - 80.5) < 2.5
    assert abs(float(loaded.K[1, 2]) - 79.0) < 2.5


def test_part_b_homography_accuracy(tmp_path: Path) -> None:
    world_corners = np.array(
        [
            [1.0, -0.8],
            [3.2, -0.8],
            [3.2, 0.8],
            [1.0, 0.8],
        ],
        dtype=np.float64,
    )
    # Simulated perspective camera projective matrix world -> pixel
    H_true_w2p = np.array(
        [
            [420.0, -60.0, 350.0],
            [40.0, 380.0, 500.0],
            [0.08, -0.02, 1.0],
        ],
        dtype=np.float64,
    )
    pix_corners = cv2.perspectiveTransform(world_corners.reshape(-1, 1, 2), H_true_w2p).reshape(-1, 2)

    out_json = tmp_path / "homography.json"
    ref_img = np.zeros((1080, 1920, 3), dtype=np.uint8)
    payload = compute_homography_from_points(
        pix_corners,
        world_corners,
        out_path=out_json,
        ref_image=ref_img,
        verify_img_path=tmp_path / "verify.png",
    )
    assert payload["mean_corner_err_m"] < 1e-4
    assert (tmp_path / "verify.png").exists()

    H_est = np.asarray(json.loads(out_json.read_text())["H_pix_to_world"], dtype=np.float64)
    test_world = np.array([[[2.15, 0.35]], [[2.80, -0.45]]], dtype=np.float64)
    test_pix = cv2.perspectiveTransform(test_world, H_true_w2p)
    recovered = cv2.perspectiveTransform(test_pix, H_est)
    assert np.allclose(recovered, test_world, atol=1e-3)
