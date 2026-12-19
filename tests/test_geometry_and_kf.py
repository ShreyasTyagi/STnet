"""Tests for coordinate mapping, intrinsics scaling/cropping, and Frontnet KF parity."""

from __future__ import annotations

import math
import numpy as np

from offload.geometry import (
    HIMAX_DIST_K1,
    HIMAX_EFL_MM,
    HIMAX_PIXEL_PITCH_MM,
    TemporalFrameFilter,
    camera_mm_to_crazyflie_m,
    crop_top_96,
    default_himax_calibration,
    default_himax_intrinsics,
    enhance_grayscale,
    scale_intrinsics,
    shoulders_to_facing_phi,
    undistort_frame,
    wrap_angle_rad,
)
from offload.models.base import PoseCandidate, select_target_person
from offload.kalman import (
    Attitude,
    Point,
    Pose,
    allan_first_diff_variance,
    compute_subject_pose_in_odom_frame,
    frontnet_kf_default_config,
    frontnet_kf_update,
    pack_filtered_pose,
    quat_xyzw_to_yaw,
    quatdecompress,
    simulate_naive_delay,
)


def test_camera_mm_to_crazyflie_m() -> None:
    # Camera: Xc=+500 mm (right), Yc=-200 mm (up), Zc=2500 mm (forward)
    # Expected CF: x=+2.5 m (forward), y=-0.5 m (right -> negative left), z=+0.2 m (up)
    cf = camera_mm_to_crazyflie_m((500.0, -200.0, 2500.0))
    assert np.allclose(cf, [2.5, -0.5, 0.2], atol=1e-9)


def test_shoulders_to_facing_phi_angles() -> None:
    # Person at x=2.0 facing drone: person's left shoulder is to drone's right (y < 0),
    # right shoulder is to drone's left (y > 0)
    angles_deg = [0.0, 45.0, -45.0, 90.0, -90.0, 180.0]
    for deg in angles_deg:
        phi_true = math.radians(deg)
        # Normal vector (cos(phi), sin(phi)) = (-sy, sx) -> s = (sin(phi), -cos(phi)) * half_w
        hw = 0.20
        cx, cy = 2.0, 0.0
        sx = hw * math.sin(phi_true)
        sy = -hw * math.cos(phi_true)
        lsho = (cx + sx, cy + sy, 0.0)
        rsho = (cx - sx, cy - sy, 0.0)
        phi_est = shoulders_to_facing_phi(lsho, rsho)
        err = abs(wrap_angle_rad(phi_est - phi_true))
        assert err < 1e-6, f"deg={deg}: est={math.degrees(phi_est)}, err={err}"


def test_crop_top_96_preserves_top_rows_and_intrinsics() -> None:
    img = np.arange(160 * 160, dtype=np.uint8).reshape(160, 160)
    cropped = crop_top_96(img)
    assert cropped.shape == (96, 160)
    assert np.array_equal(cropped, img[:96, :])

    K = np.array([[105.0, 0.0, 79.5], [0.0, 106.0, 80.2], [0.0, 0.0, 1.0]], dtype=np.float32)
    K_scaled = scale_intrinsics(K, 2.0)
    assert np.allclose(K_scaled, [[210.0, 0.0, 159.0], [0.0, 212.0, 160.4], [0.0, 0.0, 1.0]])


def test_frontnet_kf_step0_and_convergence() -> None:
    kf = frontnet_kf_default_config()
    p0 = Pose(position=Point(timestamp=1.0, x=2.0, y=-0.5, z=0.1), attitude=Attitude(timestamp=1.0, yaw=0.2))
    o0 = frontnet_kf_update(kf, p0)
    # With p_xx=100, r_xx=0.012, step 0 snaps closely to measurement
    assert abs(o0.pose.position.x - 2.0) < 1e-3
    assert abs(o0.pose.position.y + 0.5) < 1e-3

    # Constant velocity ramp: x = 2.0 + 0.5 * t
    dt = 1.0 / 30.0
    for k in range(1, 60):
        t = 1.0 + k * dt
        x_true = 2.0 + 0.5 * (t - 1.0)
        pk = Pose(position=Point(timestamp=t, x=x_true, y=-0.5, z=0.1), attitude=Attitude(timestamp=t, yaw=0.2))
        ok = frontnet_kf_update(kf, pk)
    assert abs(ok.pose.position.x - (2.0 + 0.5 * (59 * dt))) < 0.02
    assert abs(ok.twist.linear.x - 0.5) < 0.05


def test_allan_and_naive_delay() -> None:
    rng = np.random.default_rng(7)
    sigma = 0.04
    noise = rng.normal(0.0, sigma, size=2000)
    var_est = allan_first_diff_variance(noise)
    assert abs(var_est - sigma**2) < 0.0005

    ts = np.arange(0.0, 1.0, 0.05)
    vals = ts * 2.0
    delayed = simulate_naive_delay(ts, vals, delay_s=0.100)
    assert np.isnan(delayed[0]) and np.isnan(delayed[1])
    assert abs(delayed[4] - 0.2) < 1e-6


def _compress_quat_xyzw(qx: float, qy: float, qz: float, qw: float) -> int:
    q = [qx, qy, qz, qw]
    i_largest = max(range(4), key=lambda i: abs(q[i]))
    if q[i_largest] < 0:
        q = [-v for v in q]
    comp = i_largest
    mask = (1 << 9) - 1
    for i in range(4):
        if i != i_largest:
            negbit = 1 if q[i] < 0 else 0
            mag = int(round((abs(q[i]) / math.sqrt(0.5)) * mask)) & mask
            comp = (comp << 10) | (negbit << 9) | mag
    return comp


def test_quat_world_transform_and_pack() -> None:
    # Identity quaternion -> yaw == 0
    comp_id = _compress_quat_xyzw(0.0, 0.0, 0.0, 1.0)
    qx, qy, qz, qw = quatdecompress(comp_id)
    assert abs(quat_xyzw_to_yaw(qx, qy, qz, qw)) < 1e-3

    # +90 deg and -90 deg yaw
    for yaw_deg in (90.0, -90.0):
        half = math.radians(yaw_deg) / 2.0
        comp = _compress_quat_xyzw(0.0, 0.0, math.sin(half), math.cos(half))
        dx, dy, dz, dw = quatdecompress(comp)
        assert abs(wrap_angle_rad(quat_xyzw_to_yaw(dx, dy, dz, dw) - math.radians(yaw_deg))) < 1e-2

    # Drone at (1, 2, 0.8) facing +90 deg (+y), person in body frame at (1.5, -0.5, 0.1)
    # World frame: x = 1 + cos(90)*1.5 - sin(90)*(-0.5) = 1.5, y = 2 + sin(90)*1.5 + cos(90)*(-0.5) = 3.5
    pose = compute_subject_pose_in_odom_frame(1.0, 2.0, 0.8, math.pi / 2.0, 1.5, -0.5, 0.1, 0.25, 12.5)
    assert abs(pose.position.x - 1.5) < 1e-9
    assert abs(pose.position.y - 3.5) < 1e-9
    assert abs(pose.position.z - 0.9) < 1e-9
    assert abs(pose.attitude.yaw - (math.pi / 2.0 + 0.25 + math.pi)) < 1e-9

    kf = frontnet_kf_default_config()
    odom = frontnet_kf_update(kf, pose)
    b16 = pack_filtered_pose(odom)
    b20 = pack_filtered_pose(odom, stm32_ts_ms=4242)
    assert len(b16) == 16
    assert len(b20) == 20


def test_default_himax_dfov_intrinsics_and_enhance_grayscale() -> None:
    K160 = default_himax_intrinsics(160, 160)
    expected_f160 = (HIMAX_EFL_MM / (HIMAX_PIXEL_PITCH_MM * 2.0))
    assert abs(float(K160[0, 0]) - expected_f160) < 1e-4
    assert abs(float(K160[1, 1]) - expected_f160) < 1e-4
    assert abs(float(K160[0, 2]) - 79.5) < 1e-4
    assert abs(float(K160[1, 2]) - 79.5) < 1e-4

    K320 = default_himax_intrinsics(320, 320)
    expected_f320 = HIMAX_EFL_MM / HIMAX_PIXEL_PITCH_MM
    assert abs(float(K320[0, 0]) - expected_f320) < 1e-4

    cal = default_himax_calibration(160, 160)
    assert abs(float(cal.dist[0]) - HIMAX_DIST_K1) < 1e-6
    und, K_out = undistort_frame(np.full((160, 160), 100, dtype=np.uint8), cal.K, cal.dist)
    assert und.shape == (160, 160)
    assert int(und.min()) == 100
    assert np.allclose(K_out, cal.K)

    dark = np.tile(np.linspace(2, 20, 160, dtype=np.uint8), (160, 1))
    assert np.array_equal(enhance_grayscale(dark, mode="none"), dark)
    assert np.array_equal(enhance_grayscale(dark, mode="nanocockpit"), dark)
    auto_dark = enhance_grayscale(dark, mode="auto")
    assert auto_dark.shape == (160, 160)
    assert auto_dark.dtype == np.uint8
    assert float(np.median(auto_dark)) > 80.0
    assert float(np.percentile(auto_dark, 95)) > 160.0
    assert np.array_equal(auto_dark, enhance_grayscale(dark, mode="steady"))
    assert np.array_equal(auto_dark, enhance_grayscale(dark, mode="reinhard"))
    assert float(np.median(enhance_grayscale(dark, mode="bright"))) > 80.0
    assert float(np.median(enhance_grayscale(dark, mode="histeq"))) > 80.0
    assert float(np.percentile(enhance_grayscale(dark, mode="stretch"), 95)) > 200.0
    assert float(np.percentile(enhance_grayscale(dark, mode="clahe"), 95)) > 150.0

    # Verify steady Reinhard + causal TemporalFrameFilter suppresses frame-to-frame flicker (>75% vs bright)
    rng = np.random.default_rng(123)
    base = np.full((160, 160), 2.0, dtype=np.float32)
    base[40:120, 60:100] = 6.0
    t_filt = TemporalFrameFilter(enabled=True)
    seq_bright = []
    seq_steady = []
    for _ in range(20):
        noisy = np.clip(rng.poisson(base) + rng.normal(0.0, 0.7, size=base.shape), 0.0, 255.0).astype(np.uint8)
        seq_bright.append(enhance_grayscale(noisy, mode="bright").astype(np.float32))
        seq_steady.append(enhance_grayscale(t_filt.apply_float(noisy), mode="steady").astype(np.float32))
    jitter_bright = float(np.mean(np.std(np.stack(seq_bright), axis=0)))
    jitter_steady = float(np.mean(np.std(np.stack(seq_steady[2:]), axis=0)))
    assert jitter_steady < jitter_bright * 0.25

    flat = np.full((160, 160), 20, dtype=np.uint8)
    assert np.array_equal(enhance_grayscale(flat, mode="auto"), flat)

    bright = np.tile(np.linspace(40, 220, 160, dtype=np.uint8), (160, 1))
    assert np.array_equal(enhance_grayscale(bright, mode="auto"), bright)


def test_select_target_person_range_gate() -> None:
    phantom = PoseCandidate(
        x=11.3, y=0.82, z=0.4, phi=0.0, score=0.36,
        head_mm=(0.0, 0.0, 11300.0), lsho_mm=(0.0, 0.0, 0.0), rsho_mm=(0.0, 0.0, 0.0),
    )
    assert select_target_person([phantom]) is None

    real_person = PoseCandidate(
        x=1.8, y=0.1, z=0.5, phi=0.0, score=0.28,
        head_mm=(0.0, 0.0, 1800.0), lsho_mm=(0.0, 0.0, 0.0), rsho_mm=(0.0, 0.0, 0.0),
    )
    chosen = select_target_person([phantom, real_person])
    assert chosen is not None
    assert abs(chosen.x - 1.8) < 1e-6
