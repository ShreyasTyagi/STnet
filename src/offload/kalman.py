"""1:1 port of NanoCockpit / kalman 2 Frontnet Kalman filter plus delay/Allan helpers."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import struct
from typing import Optional, Sequence

import numpy as np

FILTERED_POSE_STRUCT = struct.Struct("<ffff")
FILTERED_POSE_STAMPED_STRUCT = struct.Struct("<ffffI")


@dataclass
class Point:
    timestamp: float = 0.0
    x: float = 0.0
    y: float = 0.0
    z: float = 0.0


@dataclass
class Velocity:
    timestamp: float = 0.0
    x: float = 0.0
    y: float = 0.0
    z: float = 0.0


@dataclass
class Attitude:
    timestamp: float = 0.0
    roll: float = 0.0
    pitch: float = 0.0
    yaw: float = 0.0


@dataclass
class Pose:
    position: Point = field(default_factory=Point)
    attitude: Attitude = field(default_factory=Attitude)


@dataclass
class Twist:
    linear: Velocity = field(default_factory=Velocity)
    angular: Attitude = field(default_factory=Attitude)


@dataclass
class Odometry:
    pose: Pose = field(default_factory=Pose)
    twist: Twist = field(default_factory=Twist)


def normalize_angle(alpha: float) -> float:
    """Wrap angle to [-pi, pi] matching NanoCockpit frontnet_kf.c."""
    alpha = math.fmod(alpha, 2.0 * math.pi)
    if alpha > math.pi:
        alpha -= 2.0 * math.pi
    elif alpha < -math.pi:
        alpha += 2.0 * math.pi
    return alpha


def set_odom_from_pose(pose: Pose) -> Odometry:
    return Odometry(
        pose=Pose(
            position=Point(
                timestamp=pose.position.timestamp,
                x=pose.position.x,
                y=pose.position.y,
                z=pose.position.z,
            ),
            attitude=Attitude(
                timestamp=pose.attitude.timestamp,
                roll=pose.attitude.roll,
                pitch=pose.attitude.pitch,
                yaw=pose.attitude.yaw,
            ),
        ),
        twist=Twist(
            linear=Velocity(timestamp=0.0, x=0.0, y=0.0, z=0.0),
            angular=Attitude(timestamp=0.0, roll=0.0, pitch=0.0, yaw=0.0),
        ),
    )


@dataclass
class KfD1State:
    x: float = 0.0
    v: float = 0.0
    p_xx: float = 0.0
    p_vv: float = 0.0
    p_xv: float = 0.0


@dataclass
class KfD1:
    angle: bool
    r_xx: float
    q_vv: float
    state: KfD1State = field(default_factory=KfD1State)


@dataclass
class FrontnetKf:
    x: KfD1
    y: KfD1
    z: KfD1
    phi: KfD1
    bypass_filter: bool = False
    last_update: Optional[float] = None


def frontnet_kf_default_config(
    r_xx_xy: float = 0.012,
    r_xx_z: float = 0.024,
    r_xx_phi: float = 0.080,
    q_vv_xy: float = 16.0,
    q_vv_z: float = 6.0,
    q_vv_phi: float = 16.0,
) -> FrontnetKf:
    """Exact NanoCockpit / Attempt-3 Frontnet KF defaults (configurable R/Q)."""
    return FrontnetKf(
        bypass_filter=False,
        x=KfD1(
            angle=False,
            r_xx=r_xx_xy,
            q_vv=q_vv_xy,
            state=KfD1State(p_xx=100.0, p_xv=0.0, p_vv=10.0),
        ),
        y=KfD1(
            angle=False,
            r_xx=r_xx_xy,
            q_vv=q_vv_xy,
            state=KfD1State(p_xx=100.0, p_xv=0.0, p_vv=10.0),
        ),
        z=KfD1(
            angle=False,
            r_xx=r_xx_z,
            q_vv=q_vv_z,
            state=KfD1State(p_xx=100.0, p_xv=0.0, p_vv=10.0),
        ),
        phi=KfD1(
            angle=True,
            r_xx=r_xx_phi,
            q_vv=q_vv_phi,
            state=KfD1State(p_xx=10.0, p_xv=0.0, p_vv=10.0),
        ),
        last_update=None,
    )


def _kf_d1_update(kf: KfD1, x_new: float, dt: float) -> None:
    q_vv = kf.q_vv * (dt * dt)

    x_ = kf.state.x + kf.state.v * dt
    v_ = kf.state.v
    p_xx_ = kf.state.p_xx + 2.0 * kf.state.p_xv * dt + kf.state.p_vv * (dt * dt)
    p_xv_ = kf.state.p_xv + kf.state.p_vv * dt
    p_vv_ = kf.state.p_vv + q_vv

    y = x_new - x_
    s = kf.r_xx + p_xx_

    if kf.angle:
        y = normalize_angle(y)

    kf.state.x = x_ + y * p_xx_ / s
    kf.state.v = v_ + y * p_xv_ / s
    kf.state.p_xx = p_xx_ - p_xx_ * p_xx_ / s
    kf.state.p_xv = p_xv_ - p_xx_ * p_xv_ / s
    kf.state.p_vv = p_vv_ - p_xv_ * p_xv_ / s


def frontnet_kf_update(kf: FrontnetKf, subject_pose: Pose) -> Odometry:
    if kf.bypass_filter:
        return set_odom_from_pose(subject_pose)

    timestamp = subject_pose.position.timestamp
    dt = 0.0
    if kf.last_update is not None:
        dt = max(0.0, timestamp - kf.last_update)

    _kf_d1_update(kf.x, subject_pose.position.x, dt)
    _kf_d1_update(kf.y, subject_pose.position.y, dt)
    _kf_d1_update(kf.z, subject_pose.position.z, dt)
    _kf_d1_update(kf.phi, subject_pose.attitude.yaw, dt)

    kf.last_update = timestamp

    return Odometry(
        pose=Pose(
            position=Point(
                timestamp=timestamp,
                x=kf.x.state.x,
                y=kf.y.state.x,
                z=kf.z.state.x,
            ),
            attitude=Attitude(
                timestamp=timestamp,
                roll=0.0,
                pitch=0.0,
                yaw=kf.phi.state.x,
            ),
        ),
        twist=Twist(
            linear=Velocity(
                timestamp=timestamp,
                x=kf.x.state.v,
                y=kf.y.state.v,
                z=kf.z.state.v,
            ),
            angular=Attitude(
                timestamp=timestamp,
                roll=0.0,
                pitch=0.0,
                yaw=kf.phi.state.v,
            ),
        ),
    )


def run_kf_on_series(
    timestamps_s: Sequence[float],
    xs: Sequence[float],
    ys: Sequence[float],
    zs: Optional[Sequence[float]] = None,
    phis: Optional[Sequence[float]] = None,
    valid: Optional[Sequence[bool]] = None,
    r_xx_xy: float = 0.012,
    r_xx_z: float = 0.024,
    r_xx_phi: float = 0.080,
) -> dict[str, np.ndarray]:
    """Run the 4-axis Frontnet KF over a time series, propagating prediction on invalid frames."""
    n = len(timestamps_s)
    kf = frontnet_kf_default_config(r_xx_xy=r_xx_xy, r_xx_z=r_xx_z, r_xx_phi=r_xx_phi)
    fx = np.full(n, np.nan, dtype=np.float64)
    fy = np.full(n, np.nan, dtype=np.float64)
    fz = np.full(n, np.nan, dtype=np.float64)
    fphi = np.full(n, np.nan, dtype=np.float64)
    vx = np.full(n, np.nan, dtype=np.float64)
    vy = np.full(n, np.nan, dtype=np.float64)

    for i in range(n):
        t = float(timestamps_s[i])
        is_ok = True if valid is None else bool(valid[i])
        xv = float(xs[i])
        yv = float(ys[i])
        zv = 0.0 if zs is None else float(zs[i])
        phiv = 0.0 if phis is None else float(phis[i])
        if not is_ok or not (math.isfinite(xv) and math.isfinite(yv)):
            if kf.last_update is not None:
                dt = max(0.0, t - kf.last_update)
                fx[i] = kf.x.state.x + kf.x.state.v * dt
                fy[i] = kf.y.state.x + kf.y.state.v * dt
                fz[i] = kf.z.state.x + kf.z.state.v * dt
                fphi[i] = normalize_angle(kf.phi.state.x + kf.phi.state.v * dt)
                vx[i] = kf.x.state.v
                vy[i] = kf.y.state.v
            continue
        if not math.isfinite(zv):
            zv = kf.z.state.x if kf.last_update is not None else 0.0
        if not math.isfinite(phiv):
            phiv = kf.phi.state.x if kf.last_update is not None else 0.0

        pose = Pose(
            position=Point(timestamp=t, x=xv, y=yv, z=zv),
            attitude=Attitude(timestamp=t, yaw=phiv),
        )
        odom = frontnet_kf_update(kf, pose)
        fx[i] = odom.pose.position.x
        fy[i] = odom.pose.position.y
        fz[i] = odom.pose.position.z
        fphi[i] = odom.pose.attitude.yaw
        vx[i] = odom.twist.linear.x
        vy[i] = odom.twist.linear.y

    return {"x": fx, "y": fy, "z": fz, "phi": fphi, "vx": vx, "vy": vy}


def allan_first_diff_variance(series: Sequence[float]) -> float:
    """Estimate white measurement noise variance as 0.5 * var(diff(x)) on finite consecutive pairs."""
    arr = np.asarray(series, dtype=np.float64)
    if arr.size < 3:
        return float("nan")
    diffs = np.diff(arr)
    diffs = diffs[np.isfinite(diffs)]
    if diffs.size < 2:
        return float("nan")
    return float(0.5 * np.var(diffs, ddof=1))


def simulate_naive_delay(
    timestamps_s: Sequence[float],
    values: Sequence[float],
    delay_s: float = 0.100,
) -> np.ndarray:
    """Zero-order-hold delayed signal: value seen at time t is latest measurement with t_meas <= t - delay_s."""
    t_arr = np.asarray(timestamps_s, dtype=np.float64)
    v_arr = np.asarray(values, dtype=np.float64)
    out = np.full(t_arr.shape, np.nan, dtype=np.float64)
    valid_mask = np.isfinite(t_arr) & np.isfinite(v_arr)
    if not np.any(valid_mask):
        return out
    tv = t_arr[valid_mask]
    vv = v_arr[valid_mask]
    for i, t_now in enumerate(t_arr):
        idx = int(np.searchsorted(tv, t_now - delay_s, side="right")) - 1
        if idx >= 0:
            out[i] = vv[idx]
    return out


def quatdecompress(comp: int) -> tuple[float, float, float, float]:
    """Decompress 32-bit Crazyflie quaternion to (qx, qy, qz, qw) (quatcompress.h)."""
    comp &= 0xFFFFFFFF
    q = [0.0, 0.0, 0.0, 0.0]
    mask = (1 << 9) - 1
    i_largest = (comp >> 30) & 0x3
    sum_squares = 0.0

    for i in (3, 2, 1, 0):
        if i != i_largest:
            mag = comp & mask
            negbit = (comp >> 9) & 0x1
            comp >>= 10
            val = math.sqrt(0.5) * (mag / mask)
            if negbit == 1:
                val = -val
            q[i] = val
            sum_squares += val * val

    q[i_largest] = math.sqrt(max(0.0, 1.0 - sum_squares))
    return q[0], q[1], q[2], q[3]


def quat_xyzw_to_yaw(qx: float, qy: float, qz: float, qw: float) -> float:
    """Extract yaw [rad] matching Crazyflie math3d.h :: quat2rpy()."""
    return math.atan2(
        2.0 * (qw * qz + qx * qy),
        1.0 - 2.0 * (qy * qy + qz * qz),
    )


def compute_subject_pose_in_odom_frame(
    drone_x: float,
    drone_y: float,
    drone_z: float,
    drone_yaw: float,
    inf_x: float,
    inf_y: float,
    inf_z: float,
    inf_phi: float,
    timestamp_s: float,
) -> Pose:
    """Exact port of NanoCockpit frontnet_main.c :: computeSubjectPoseInOdomFrame()."""
    cos_y = math.cos(drone_yaw)
    sin_y = math.sin(drone_yaw)
    return Pose(
        position=Point(
            timestamp=timestamp_s,
            x=drone_x + cos_y * inf_x - sin_y * inf_y,
            y=drone_y + sin_y * inf_x + cos_y * inf_y,
            z=drone_z + inf_z,
        ),
        attitude=Attitude(
            timestamp=timestamp_s,
            roll=0.0,
            pitch=0.0,
            yaw=drone_yaw + inf_phi + math.pi,
        ),
    )


def pack_filtered_pose(odom: Odometry, stm32_ts_ms: Optional[int] = None) -> bytes:
    """Pack 16 B filtered world pose or 20 B stamped pose (x, y, z, phi, src_ts_ms) for AppChannel."""
    if stm32_ts_ms is not None:
        return FILTERED_POSE_STAMPED_STRUCT.pack(
            odom.pose.position.x,
            odom.pose.position.y,
            odom.pose.position.z,
            odom.pose.attitude.yaw,
            stm32_ts_ms & 0xFFFFFFFF,
        )
    return FILTERED_POSE_STRUCT.pack(
        odom.pose.position.x,
        odom.pose.position.y,
        odom.pose.position.z,
        odom.pose.attitude.yaw,
    )
