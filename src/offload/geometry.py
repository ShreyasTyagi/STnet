"""Camera intrinsics, cropping, and Crazyflie body-frame coordinate remapping."""

from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml


# Official Bitcraze AI-deck HM01B0-MNA optical datasheet specs:
# Active area: 324x324 (320x320 effective), pixel pitch: 3.6 um native (7.2 um in 2x2 binned 160x160 HALF mode)
# Lens: EFL = 0.66 mm (+/-5%), F/2.4, HFOV = 87 deg, VFOV = 87 deg, DFOV = 115 deg, TV distortion < 4.3%
HIMAX_NATIVE_WIDTH = 320
HIMAX_PIXEL_PITCH_MM = 0.0036
HIMAX_EFL_MM = 0.66
HIMAX_HFOV_DEG = 87.0
HIMAX_VFOV_DEG = 87.0
HIMAX_DFOV_DEG = 115.0
HIMAX_DIST_K1 = -0.088


@dataclass(frozen=True)
class CameraCalibration:
    """Pinhole + Brown-Conrady calibration for the Himax HM01B0 camera."""

    K: np.ndarray
    dist: np.ndarray
    width: int
    height: int
    reprojection_error_px: float
    fov_x_deg: float
    fov_y_deg: float
    board_cols: int = 9
    board_rows: int = 6
    square_mm: float = 0.0
    num_images: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "width": int(self.width),
            "height": int(self.height),
            "camera_matrix": self.K.astype(float).tolist(),
            "dist_coeffs": self.dist.astype(float).reshape(-1).tolist(),
            "reprojection_error_px": float(self.reprojection_error_px),
            "fov_x_deg": float(self.fov_x_deg),
            "fov_y_deg": float(self.fov_y_deg),
            "board_cols": int(self.board_cols),
            "board_rows": int(self.board_rows),
            "square_mm": float(self.square_mm),
            "num_images": int(self.num_images),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CameraCalibration":
        K = np.asarray(data["camera_matrix"], dtype=np.float32).reshape(3, 3)
        dist = np.asarray(data["dist_coeffs"], dtype=np.float32).reshape(-1)
        w = int(data["width"])
        h = int(data["height"])
        fx = float(K[0, 0])
        fy = float(K[1, 1])
        fov_x = float(data.get("fov_x_deg", math.degrees(2.0 * math.atan(w / (2.0 * fx)))))
        fov_y = float(data.get("fov_y_deg", math.degrees(2.0 * math.atan(h / (2.0 * fy)))))
        return cls(
            K=K,
            dist=dist,
            width=w,
            height=h,
            reprojection_error_px=float(data.get("reprojection_error_px", 0.0)),
            fov_x_deg=fov_x,
            fov_y_deg=fov_y,
            board_cols=int(data.get("board_cols", 9)),
            board_rows=int(data.get("board_rows", 6)),
            square_mm=float(data.get("square_mm", 0.0)),
            num_images=int(data.get("num_images", 0)),
        )


def save_calibration(calib: CameraCalibration, path: str | Path) -> Path:
    """Save camera calibration to YAML (or JSON if .json suffix)."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = calib.to_dict()
    if out_path.suffix.lower() == ".json":
        out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    else:
        out_path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return out_path


def load_calibration(path: str | Path) -> CameraCalibration:
    """Load camera calibration from YAML or JSON."""
    in_path = Path(path)
    text = in_path.read_text(encoding="utf-8")
    if in_path.suffix.lower() == ".json":
        data = json.loads(text)
    else:
        data = yaml.safe_load(text)
    return CameraCalibration.from_dict(data)


def default_himax_intrinsics(
    width: int = 160,
    height: int = 160,
    efl_mm: float = HIMAX_EFL_MM,
    native_pitch_mm: float = HIMAX_PIXEL_PITCH_MM,
) -> np.ndarray:
    """Official Bitcraze AI-deck HM01B0-MNA datasheet intrinsics from EFL=0.66 mm and 3.6 um pitch."""
    f_full = float(efl_mm) / float(native_pitch_mm)
    f = f_full * (float(width) / float(HIMAX_NATIVE_WIDTH))
    return np.array(
        [
            [f, 0.0, (width - 1) / 2.0],
            [0.0, f, (height - 1) / 2.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )


def default_himax_calibration(width: int = 160, height: int = 160) -> CameraCalibration:
    """Full Bitcraze AI-deck HM01B0-MNA datasheet calibration (intrinsics + radial distortion k1)."""
    return CameraCalibration(
        K=default_himax_intrinsics(width=width, height=height),
        dist=np.array([HIMAX_DIST_K1, 0.0, 0.0, 0.0, 0.0], dtype=np.float32),
        width=int(width),
        height=int(height),
        reprojection_error_px=0.0,
        fov_x_deg=HIMAX_HFOV_DEG,
        fov_y_deg=HIMAX_VFOV_DEG,
        board_cols=0,
        board_rows=0,
        square_mm=0.0,
        num_images=0,
    )


def wrap_angle_rad(alpha: float) -> float:
    """Wrap angle to [-pi, pi]."""
    wrapped = math.fmod(alpha, 2.0 * math.pi)
    if wrapped > math.pi:
        wrapped -= 2.0 * math.pi
    elif wrapped < -math.pi:
        wrapped += 2.0 * math.pi
    return wrapped


def camera_mm_to_crazyflie_m(xyz_mm: np.ndarray | tuple[float, float, float]) -> np.ndarray:
    """Convert OpenCV camera coords [mm] (Xc right, Yc down, Zc fwd) to Crazyflie frame [m] (x fwd, y left, z up)."""
    arr = np.asarray(xyz_mm, dtype=np.float64)
    if arr.shape[-1] != 3:
        raise ValueError(f"Expected (..., 3) array, got shape {arr.shape}")
    out = np.empty_like(arr, dtype=np.float64)
    out[..., 0] = arr[..., 2] / 1000.0
    out[..., 1] = -arr[..., 0] / 1000.0
    out[..., 2] = -arr[..., 1] / 1000.0
    return out


def shoulders_to_facing_phi(
    left_sh_cf: np.ndarray | tuple[float, float, float],
    right_sh_cf: np.ndarray | tuple[float, float, float],
) -> float:
    """Compute person facing angle phi [rad] in Crazyflie frame from 3D left/right shoulder positions.

    Convention: phi = 0 when person faces the drone (-x direction), positive CCW (+y is left).
    s = (x_L - x_R, y_L - y_R), horizontal normal n = (-s_y, s_x), phi = atan2(n_y, n_x).
    """
    sx = float(left_sh_cf[0]) - float(right_sh_cf[0])
    sy = float(left_sh_cf[1]) - float(right_sh_cf[1])
    nx = -sy
    ny = sx
    if abs(nx) < 1e-9 and abs(ny) < 1e-9:
        return 0.0
    return wrap_angle_rad(math.atan2(ny, nx))


def scale_intrinsics(
    K: np.ndarray,
    scale_x: float,
    scale_y: float | None = None,
) -> np.ndarray:
    """Scale intrinsics matrix K for image resizing by (scale_x, scale_y)."""
    sy = float(scale_x if scale_y is None else scale_y)
    sx = float(scale_x)
    out = np.array(K, dtype=np.float32, copy=True)
    out[0, 0] *= sx
    out[0, 2] *= sx
    out[1, 1] *= sy
    out[1, 2] *= sy
    return out


def crop_top_96(frame: np.ndarray) -> np.ndarray:
    """Crop a 160x160 Himax frame to the top 96 rows seen by GAP8 STnet.

    Note: K is unchanged because row 0 does not shift.
    """
    if frame.ndim < 2:
        raise ValueError(f"Expected >=2D image, got shape {frame.shape}")
    h, w = frame.shape[:2]
    if w != 160 or h < 96:
        raise ValueError(f"Expected width=160 and height>=96, got {w}x{h}")
    return frame[:96, ...]


def undistort_frame(
    frame: np.ndarray,
    K: np.ndarray,
    dist: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Undistort image keeping K unchanged (newCameraMatrix=K) so top-crop row 0 remains aligned."""
    K_f = np.asarray(K, dtype=np.float32)
    dist_f = np.asarray(dist, dtype=np.float32)
    undist = cv2.undistort(frame, K_f, dist_f, None, K_f)
    return undist, K_f.copy()


def enhance_grayscale(gray: np.ndarray, mode: str = "auto") -> np.ndarray:
    """Enhance underexposed 8-bit Himax grayscale frames while keeping GAP8 raw inputs untouched.

    Modes:
    - 'none' / 'raw' / 'nanocockpit': exact linear uint8 copy (no per-frame warp, matching NanoCockpit plt_viewer)
    - 'steady' / 'reinhard': deterministic time-invariant Reinhard tone curve after mild 3x3 Gaussian denoise
    - 'auto': apply 'steady' when the frame is dark (p95 < 80), else return unchanged
    - 'bright': 75% equalizeHist + 25% [p1, p98] stretch + mild bilateral denoise
    - 'histeq': equalizeHist + mild bilateral denoise
    - 'stretch': percentile linear stretch [p1, p99.5] -> [0, 255]
    - 'clahe': percentile stretch followed by local CLAHE contrast enhancement
    """
    arr = np.asarray(gray)
    if arr.ndim == 3:
        arr = cv2.cvtColor(arr, cv2.COLOR_BGR2GRAY)
    elif arr.ndim != 2:
        raise ValueError(f"Expected 2D grayscale image, got shape {arr.shape}")

    arr_f = arr.astype(np.float32, copy=False)
    arr_u8 = np.clip(np.rint(arr_f), 0.0, 255.0).astype(np.uint8) if arr.dtype != np.uint8 else arr

    m = mode.lower().strip()
    if m in ("none", "raw", "nanocockpit"):
        return arr_u8.copy()
    if m == "auto":
        if float(np.percentile(arr_f, 95)) >= 80.0 or float(arr_f.max()) == float(arr_f.min()):
            return arr_u8.copy()
        m = "steady"
    if m in ("steady", "reinhard"):
        if float(arr_f.max()) == float(arr_f.min()):
            return arr_u8.copy()
        g_f = cv2.GaussianBlur(arr_f, (3, 3), 0.6)
        k = 5.0
        x = (g_f * (255.0 + k)) / (255.0 * (g_f + k))
        return np.clip(np.power(np.clip(x, 0.0, 1.0), 0.82) * 255.0, 0.0, 255.0).astype(np.uint8)
    if m not in ("bright", "histeq", "stretch", "clahe"):
        raise ValueError(f"Unsupported enhance mode: {mode}")

    if int(arr_u8.max()) == int(arr_u8.min()):
        return arr_u8.copy()

    if m == "histeq":
        return cv2.bilateralFilter(cv2.equalizeHist(arr_u8), d=5, sigmaColor=25, sigmaSpace=25)

    if m == "bright":
        eq = cv2.equalizeHist(arr_u8).astype(np.float32)
        lo = float(np.percentile(arr_u8, 1))
        hi = float(np.percentile(arr_u8, 98))
        st = np.clip((arr_u8.astype(np.float32) - lo) * (255.0 / max(1.0, hi - lo)), 0.0, 255.0)
        mix = np.clip(0.75 * eq + 0.25 * st, 0.0, 255.0).astype(np.uint8)
        return cv2.bilateralFilter(mix, d=5, sigmaColor=20, sigmaSpace=20)

    lo = float(np.percentile(arr_u8, 1))
    hi = float(np.percentile(arr_u8, 99.5))
    scale = 255.0 / max(1.0, hi - lo)
    stretched = np.clip((arr_u8.astype(np.float32) - lo) * scale, 0.0, 255.0).astype(np.uint8)
    if m == "stretch":
        return stretched
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(4, 4))
    return clahe.apply(stretched)


class TemporalFrameFilter:
    """Causal 3-frame EMA raw-frame denoiser (preserves float32 precision prior to tone-mapping)."""

    _WEIGHTS = {
        1: (1.0,),
        2: (0.35, 0.65),
        3: (0.20, 0.30, 0.50),
    }

    def __init__(self, enabled: bool = True) -> None:
        self.enabled = bool(enabled)
        self._buf: deque[np.ndarray] = deque(maxlen=3)
        self._shape: tuple[int, ...] | None = None

    def reset(self) -> None:
        self._buf.clear()
        self._shape = None

    def apply_float(self, gray: np.ndarray) -> np.ndarray:
        arr = np.asarray(gray)
        if arr.ndim == 3:
            arr = cv2.cvtColor(arr, cv2.COLOR_BGR2GRAY)
        elif arr.ndim != 2:
            raise ValueError(f"Expected 2D grayscale image, got shape {arr.shape}")
        f = arr.astype(np.float32, copy=True)
        if not self.enabled:
            return f
        if self._shape != f.shape:
            self._buf.clear()
            self._shape = f.shape
        self._buf.append(f)
        weights = self._WEIGHTS[len(self._buf)]
        acc = np.zeros_like(f, dtype=np.float32)
        for w, frame in zip(weights, self._buf):
            acc += w * frame
        return acc

    def apply(self, gray: np.ndarray) -> np.ndarray:
        return np.clip(np.rint(self.apply_float(gray)), 0.0, 255.0).astype(np.uint8)


def to_rgb_uint8(frame: np.ndarray) -> np.ndarray:
    """Convert 8-bit grayscale (H, W) or (H, W, 1) to replicated 3-channel RGB uint8 (H, W, 3)."""
    arr = np.asarray(frame)
    if arr.ndim == 2:
        return np.repeat(arr[:, :, None], 3, axis=2).astype(np.uint8, copy=False)
    if arr.ndim == 3 and arr.shape[2] == 1:
        return np.repeat(arr, 3, axis=2).astype(np.uint8, copy=False)
    if arr.ndim == 3 and arr.shape[2] == 3:
        return arr.astype(np.uint8, copy=False)
    raise ValueError(f"Unsupported frame shape {arr.shape}")


def project_cf_to_pixel(
    K: np.ndarray,
    x_fwd: float,
    y_left: float,
    z_up: float,
    dist: np.ndarray | None = None,
    width: int = 160,
    height: int = 160,
) -> tuple[float, float, bool] | None:
    """Project Crazyflie body-frame point [m] (x fwd, y left, z up) to pixel (u, v, in_frame)."""
    xf, yl, zu = float(x_fwd), float(y_left), float(z_up)
    if not (math.isfinite(xf) and math.isfinite(yl) and math.isfinite(zu)) or xf <= 0.15:
        return None
    xn = -yl / xf
    yn = -zu / xf
    if dist is not None and len(dist) > 0:
        d_arr = np.asarray(dist, dtype=np.float64).reshape(-1)
        # Clamp r^2 <= 2.5 to prevent radial polynomial foldback for k1 < 0 on extreme off-FOV poses.
        r2 = min(xn * xn + yn * yn, 2.5)
        k1 = float(d_arr[0])
        k2 = float(d_arr[1]) if len(d_arr) > 1 else 0.0
        radial = 1.0 + k1 * r2 + k2 * r2 * r2
        xd = xn * radial
        yd = yn * radial
    else:
        xd, yd = xn, yn
    u = float(K[0, 0]) * xd + float(K[0, 2])
    v = float(K[1, 1]) * yd + float(K[1, 2])
    in_frame = (0.0 <= u < float(width)) and (0.0 <= v < float(height))
    return u, v, in_frame


def compute_frame_markers(
    K: np.ndarray,
    dist: np.ndarray | None,
    gap8_xy: tuple[float, float],
    gap8_z: float,
    srv_detected: bool,
    srv_xyz: tuple[float, float, float],
    width: int = 160,
    height: int = 160,
) -> dict[str, Any]:
    """Compute camera-frame pixel markers for Server (NPU MeTRAbs) and Online (GAP8 STnet) poses."""
    w_i, h_i = int(width), int(height)
    srv: dict[str, Any] | None = None
    if srv_detected:
        proj = project_cf_to_pixel(K, srv_xyz[0], srv_xyz[1], srv_xyz[2], dist=dist, width=w_i, height=h_i)
        if proj is not None:
            srv = {"u": round(proj[0], 2), "v": round(proj[1], 2), "in_frame": bool(proj[2])}

    online: dict[str, Any] | None = None
    gx, gy = float(gap8_xy[0]), float(gap8_xy[1])
    gz = float(gap8_z)
    has_z = math.isfinite(gz) and abs(gz) > 1e-4
    if has_z:
        proj = project_cf_to_pixel(K, gx, gy, gz, dist=dist, width=w_i, height=h_i)
        if proj is not None:
            online = {
                "u": round(proj[0], 2),
                "v": round(proj[1], 2),
                "in_frame": bool(proj[2]),
                "bearing_only": False,
            }
    else:
        v_anchor = float(srv["v"]) if (srv is not None and srv["in_frame"]) else min(48.0, 0.5 * float(h_i))
        yn_ref = (v_anchor - float(K[1, 2])) / float(K[1, 1])
        proj = project_cf_to_pixel(K, gx, gy, -yn_ref * gx, dist=dist, width=w_i, height=h_i)
        if proj is not None:
            u_onb = proj[0]
            online = {
                "u": round(u_onb, 2),
                "v": round(v_anchor, 2),
                "in_frame": bool(0.0 <= u_onb < float(w_i)),
                "bearing_only": True,
            }

    return {"frame_w": w_i, "frame_h": h_i, "srv": srv, "online": online}
