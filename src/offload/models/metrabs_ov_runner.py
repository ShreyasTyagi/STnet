"""OpenVINO (NPU / GPU / CPU) MeTRAbs 3D pose estimation backend for 8-bit grayscale Himax frames."""

from __future__ import annotations

import json
import math
from pathlib import Path
import time
from typing import Optional

import cv2
import numpy as np

from offload.geometry import (
    camera_mm_to_crazyflie_m,
    shoulders_to_facing_phi,
    to_rgb_uint8,
)
from offload.models.base import PoseCandidate, PosePrediction, select_target_person
from offload.models.metrabs_runner import (
    _expand_clamp_box_xywh,
    _nms_top_xywh,
    _resolve_joint_indices,
)


def _letterbox_rgb(rgb: np.ndarray, target_sz: int) -> tuple[np.ndarray, float, float, float]:
    """Resize and pad RGB image to (target_sz, target_sz) matching Ultralytics letterbox."""
    h, w = rgb.shape[:2]
    scale = min(float(target_sz) / float(w), float(target_sz) / float(h))
    nw, nh = int(round(w * scale)), int(round(h * scale))
    resized = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_LINEAR) if (nw != w or nh != h) else rgb
    pad_w = (target_sz - nw) * 0.5
    pad_h = (target_sz - nh) * 0.5
    top, bottom = int(round(pad_h - 0.1)), int(round(pad_h + 0.1))
    left, right = int(round(pad_w - 0.1)), int(round(pad_w + 0.1))
    canvas = cv2.copyMakeBorder(
        resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114)
    )
    if canvas.shape[0] != target_sz or canvas.shape[1] != target_sz:
        canvas = cv2.resize(canvas, (target_sz, target_sz), interpolation=cv2.INTER_LINEAR)
    return canvas, scale, float(left), float(top)


class MetrabsOvRunner:
    """OpenVINO-accelerated MeTRAbs + YOLOv8-Pose runner (zero TensorFlow runtime dependency)."""

    def __init__(
        self,
        model_path: str | Path = "models/metrabs_mob3l_y4t_ov",
        skeleton: str = "smpl+head_30",
        joint: str = "head",
        detector_threshold: float = 0.15,
        device: str = "NPU",
        suppress_unknown: bool = True,
        warmup: bool = True,
        yolo_192_path: Optional[str | Path] = None,
        yolo_288_path: Optional[str | Path] = None,
        distortion_coeffs: Optional[np.ndarray] = None,
        temporal_roi_max_misses: int = 8,
        crop_scale: float = 0.78,
    ) -> None:
        import openvino as ov

        self.device = str(device).upper().strip()
        self.model_path = self._resolve_ov_dir(Path(model_path))
        self.head_joint = joint
        self.detector_threshold = float(detector_threshold)
        self.suppress_unknown = bool(suppress_unknown)
        self.default_dist = (
            np.asarray(distortion_coeffs, dtype=np.float32)
            if distortion_coeffs is not None
            else None
        )
        self.temporal_roi_max_misses = int(temporal_roi_max_misses)
        self.crop_scale = float(crop_scale)
        self._last_confirmed_box: Optional[np.ndarray] = None
        self._roi_miss_streak: int = 0
        self._undist_cache: dict[tuple[int, int, bytes, bytes], tuple[np.ndarray, np.ndarray]] = {}

        # Load MeTRAbs OpenVINO weights & skeleton metadata
        self._W_32_122 = np.load(self.model_path / "W_32_122.npy").astype(np.float64)
        skel_npz = np.load(self.model_path / "skeleton_indices.npz")
        skel_names = json.loads((self.model_path / "skeleton_joint_names.json").read_text())

        available = list(skel_npz.files)
        if skeleton in available:
            self.skeleton = skeleton
        elif "smpl+head_30" in available:
            self.skeleton = "smpl+head_30"
        elif "smpl_24" in available:
            self.skeleton = "smpl_24"
        else:
            self.skeleton = available[0]

        self.skel_indices = skel_npz[self.skeleton].astype(np.int64)
        self.joint_names = list(skel_names[self.skeleton])
        h_idx, l_idx, r_idx = _resolve_joint_indices(self.joint_names, self.head_joint)
        self.head_idx122 = int(self.skel_indices[h_idx])
        self.lsho_idx122 = int(self.skel_indices[l_idx])
        self.rsho_idx122 = int(self.skel_indices[r_idx])

        core = ov.Core()
        if self.device not in core.available_devices and "AUTO" not in self.device:
            raise RuntimeError(
                f"Requested OpenVINO device {self.device!r} not in available_devices={core.available_devices}"
            )

        self._metrabs_cm = core.compile_model(str(self.model_path / "metrabs_cnn.xml"), self.device)
        self._yolo_192_xml = self._resolve_yolo_xml(yolo_192_path, 192)
        self._yolo_288_xml = self._resolve_yolo_xml(yolo_288_path, 288)
        self._yolo_192_cm = core.compile_model(str(self._yolo_192_xml), self.device)
        self._yolo_288_cm = (
            core.compile_model(str(self._yolo_288_xml), self.device)
            if self._yolo_288_xml is not None
            else None
        )
        self.name = f"metrabs_ov:{self.device}+{self._yolo_192_xml.parent.name}"

        if warmup:
            self.warmup()

    @staticmethod
    def _resolve_ov_dir(p: Path) -> Path:
        if (p / "metrabs_cnn.xml").exists():
            return p
        cand = p.parent / f"{p.name}_ov"
        if (cand / "metrabs_cnn.xml").exists():
            return cand
        cand2 = Path("models/metrabs_mob3l_y4t_ov")
        if (cand2 / "metrabs_cnn.xml").exists():
            return cand2
        raise FileNotFoundError(f"OpenVINO MeTRAbs directory not found at {p} or {cand}")

    def _resolve_yolo_xml(self, explicit: Optional[str | Path], sz: int) -> Optional[Path]:
        if explicit is not None:
            ep = Path(explicit)
            return ep / f"yolov8s-pose.xml" if ep.is_dir() else ep
        candidates = [
            self.model_path.parent / f"yolov8s-pose_{sz}_openvino_model" / "yolov8s-pose.xml",
            Path(f"models/yolov8s-pose_{sz}_openvino_model/yolov8s-pose.xml"),
            Path(__file__).resolve().parents[3] / "models" / f"yolov8s-pose_{sz}_openvino_model" / "yolov8s-pose.xml",
        ]
        for c in candidates:
            if c.exists():
                return c
        if sz == 192:
            raise FileNotFoundError(f"YOLOv8s-pose {sz} OpenVINO XML not found in {candidates}")
        return None

    def reset_tracking(self) -> None:
        self._last_confirmed_box = None
        self._roi_miss_streak = 0

    def warmup(self) -> None:
        dummy_k = np.array([[100.0, 0.0, 80.0], [0.0, 100.0, 80.0], [0.0, 0.0, 1.0]], dtype=np.float32)
        for h, w in ((160, 160), (96, 160)):
            z = np.zeros((h, w), dtype=np.uint8)
            _ = self.predict(z, dummy_k)
        if self._yolo_288_cm is not None:
            _ = self._yolo_288_cm(np.zeros((1, 3, 288, 288), dtype=np.float32))
        self.reset_tracking()

    def _run_yolo_single(self, rgb: np.ndarray, cm, sz: int, conf_thresh: float) -> list[list[float]]:
        h, w = rgb.shape[:2]
        canvas, scale, pad_l, pad_t = _letterbox_rgb(rgb, sz)
        inp = (canvas.transpose(2, 0, 1).astype(np.float32) / 255.0)[None]
        pred = cm(inp)[0][0]  # (56, N)
        confs = pred[4, :]
        mask = confs >= conf_thresh
        if not np.any(mask):
            return []
        idxs = np.nonzero(mask)[0]
        boxes: list[list[float]] = []
        for idx in idxs:
            cx, cy, bw, bh = pred[:4, idx]
            x1 = (float(cx) - 0.5 * float(bw) - pad_l) / scale
            y1 = (float(cy) - 0.5 * float(bh) - pad_t) / scale
            bw_o = float(bw) / scale
            bh_o = float(bh) / scale
            boxes.append(_expand_clamp_box_xywh(x1, y1, bw_o, bh_o, float(confs[idx]), w, h, expand=0.06))
        return boxes

    def _propose_boxes_yolo(self, rgb: np.ndarray) -> np.ndarray:
        """Stage 1A: Fast 1-pass YOLOv8s-Pose @192, with multiscale (192, 288) flip-TTA fallback."""
        h, w = rgb.shape[:2]
        fast_conf = max(0.045, min(self.detector_threshold, 0.15))
        boxes1 = self._run_yolo_single(rgb, self._yolo_192_cm, 192, fast_conf)
        if boxes1 and max(b[4] for b in boxes1) >= 0.22:
            return _nms_top_xywh(boxes1, iou_thresh=0.55, limit=3)

        rgb_flip = np.fliplr(rgb)
        specs = [(self._yolo_192_cm, 192)]
        if self._yolo_288_cm is not None:
            specs.append((self._yolo_288_cm, 288))
        for cm, sz in specs:
            boxes: list[list[float]] = []
            boxes.extend(self._run_yolo_single(rgb, cm, sz, 0.045))
            for bx, by, bw, bh, c in self._run_yolo_single(rgb_flip, cm, sz, 0.045):
                fx1 = float(w) - (bx + bw)
                boxes.append([max(0.0, fx1), by, bw, bh, c])
            if boxes:
                return _nms_top_xywh(boxes, iou_thresh=0.55, limit=3)
        return np.empty((0, 5), dtype=np.float32)

    def _undistort_rgb(self, rgb: np.ndarray, K: np.ndarray, dist: Optional[np.ndarray]) -> np.ndarray:
        if dist is None or np.allclose(dist, 0.0):
            return rgb
        h, w = rgb.shape[:2]
        d_arr = np.asarray(dist, dtype=np.float64).reshape(-1)
        key = (h, w, K.astype(np.float64).tobytes(), d_arr.tobytes())
        maps = self._undist_cache.get(key)
        if maps is None:
            maps = cv2.initUndistortRectifyMap(K, d_arr, None, K, (w, h), cv2.CV_32FC1)
            self._undist_cache[key] = maps
        return cv2.remap(rgb, maps[0], maps[1], cv2.INTER_LINEAR)

    def _reconstruct_abs(self, c2d: np.ndarray, c3d: np.ndarray, K_crop: np.ndarray) -> np.ndarray:
        K_c_inv = np.linalg.inv(K_crop)
        uv = (np.concatenate([c2d, np.ones((len(c2d), 1))], axis=1) @ K_c_inv.T)[:, :2]
        is_fov = np.all((c2d >= 24.0) & (c2d <= 232.0), axis=-1)
        uv_rms = np.sqrt(np.mean(uv ** 2))
        rhs = uv * c3d[:, 2:3] - c3d[:, :2]
        rhs_rms = np.sqrt(np.mean(rhs ** 2))
        w = is_fov.astype(np.float64) + 1e-4
        n = len(c2d)
        A = np.zeros((2 * n, 3), dtype=np.float64)
        b = np.zeros((2 * n,), dtype=np.float64)
        A[0::2, 0] = w
        A[0::2, 2] = -w * uv[:, 0] / uv_rms
        b[0::2] = w * rhs[:, 0] / rhs_rms
        A[1::2, 1] = w
        A[1::2, 2] = -w * uv[:, 1] / uv_rms
        b[1::2] = w * rhs[:, 1] / rhs_rms
        t = np.linalg.solve(A.T @ A + 0.01 * np.eye(3), A.T @ b)
        t = np.array([t[0] * rhs_rms, t[1] * rhs_rms, (t[2] / uv_rms) * rhs_rms])
        p32 = c3d + t[None, :]
        z_abs = c3d[:, 2:3] + t[2]
        p32 = np.where(is_fov[:, None], np.concatenate([uv * z_abs, z_abs], axis=-1), p32)
        return self._W_32_122.T @ p32

    def _estimate_from_boxes(
        self,
        rgb_u: np.ndarray,
        boxes_xywh_conf: np.ndarray,
        K: np.ndarray,
        require_strict_anatomy: bool = False,
    ) -> list[tuple[PoseCandidate, np.ndarray]]:
        if boxes_xywh_conf.shape[0] == 0:
            return []
        K_inv = np.linalg.inv(K)
        out: list[tuple[PoseCandidate, np.ndarray]] = []
        for idx in range(boxes_xywh_conf.shape[0]):
            bx, by, bw, bh = boxes_xywh_conf[idx, :4]
            x1, y1, x2, y2 = float(bx), float(by), float(bx + bw), float(by + bh)
            cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
            new_z = K_inv @ np.array([cx, cy, 1.0])
            new_z /= np.linalg.norm(new_z)
            new_x = np.cross(np.array([0.0, 1.0, 0.0]), new_z)
            new_x /= np.linalg.norm(new_x)
            R = np.stack([new_x, np.cross(new_z, new_x), new_z], axis=0)
            corners = np.array([[x1, y1, 1.0], [x2, y1, 1.0], [x2, y2, 1.0], [x1, y2, 1.0]])
            vc = (R @ K_inv @ corners.T).T
            vc_xy = vc[:, :2] / vc[:, 2:3]
            span = max(vc_xy[:, 0].max() - vc_xy[:, 0].min(), vc_xy[:, 1].max() - vc_xy[:, 1].min())
            f_crop = 256.0 / (max(span, 1e-4) * self.crop_scale)
            K_crop = np.array([[f_crop, 0.0, 128.0], [0.0, f_crop, 128.0], [0.0, 0.0, 1.0]])
            crop = cv2.warpPerspective(rgb_u, K_crop @ R @ K_inv, (256, 256), flags=cv2.INTER_LINEAR)
            crop_f16 = (crop.astype(np.float32) / 255.0).astype(np.float16)[None]

            ov_out = self._metrabs_cm(crop_f16)
            c2d = ov_out[0][0].astype(np.float64)
            c3d = ov_out[1][0].astype(np.float64)
            joints_mm = self._reconstruct_abs(c2d, c3d, K_crop) @ R

            head_mm = joints_mm[self.head_idx122]
            lsho_mm = joints_mm[self.lsho_idx122]
            rsho_mm = joints_mm[self.rsho_idx122]
            if not (np.all(np.isfinite(head_mm)) and np.all(np.isfinite(lsho_mm)) and np.all(np.isfinite(rsho_mm))):
                continue

            head_cf = camera_mm_to_crazyflie_m(head_mm)
            lsho_cf = camera_mm_to_crazyflie_m(lsho_mm)
            rsho_cf = camera_mm_to_crazyflie_m(rsho_mm)
            sh_w = float(np.linalg.norm(lsho_cf - rsho_cf))
            if require_strict_anatomy:
                if not (0.17 <= sh_w <= 0.58):
                    continue
                if float(head_cf[2]) <= min(float(lsho_cf[2]), float(rsho_cf[2])) + 0.06:
                    continue
            elif not (0.12 <= sh_w <= 0.72):
                continue

            phi = shoulders_to_facing_phi(lsho_cf, rsho_cf)
            score = float(boxes_xywh_conf[idx, 4]) if boxes_xywh_conf.shape[1] >= 5 else 1.0
            cand = PoseCandidate(
                x=float(head_cf[0]),
                y=float(head_cf[1]),
                z=float(head_cf[2]),
                phi=float(phi),
                score=score,
                head_mm=(float(head_mm[0]), float(head_mm[1]), float(head_mm[2])),
                lsho_mm=(float(lsho_mm[0]), float(lsho_mm[1]), float(lsho_mm[2])),
                rsho_mm=(float(rsho_mm[0]), float(rsho_mm[1]), float(rsho_mm[2])),
            )
            out.append((cand, boxes_xywh_conf[idx]))
        return out

    @staticmethod
    def _to_prediction(chosen: PoseCandidate, n_cands: int, infer_ms: float) -> PosePrediction:
        return PosePrediction(
            detected=True,
            x=chosen.x,
            y=chosen.y,
            z=chosen.z,
            phi=chosen.phi,
            infer_ms=infer_ms,
            num_detections=n_cands,
            score=chosen.score,
            raw_head_mm=chosen.head_mm,
            raw_lsho_mm=chosen.lsho_mm,
            raw_rsho_mm=chosen.rsho_mm,
        )

    def predict(
        self,
        frame_gray: np.ndarray,
        K: np.ndarray,
        prev_xy: Optional[tuple[float, float]] = None,
        dist: Optional[np.ndarray] = None,
    ) -> PosePrediction:
        t0 = time.perf_counter()
        H_in, W_in = frame_gray.shape[:2]
        rgb = to_rgb_uint8(frame_gray)
        K_f64 = np.asarray(K, dtype=np.float64)
        eff_dist = dist if dist is not None else self.default_dist
        rgb_u = self._undistort_rgb(rgb, K_f64, eff_dist)

        # Stage 1A: YOLOv8s-Pose on NPU (192 fast pass + 192/288 flip-TTA)
        boxes_1a = self._propose_boxes_yolo(rgb)
        pairs = self._estimate_from_boxes(rgb_u, boxes_1a, K_f64, require_strict_anatomy=False)
        if pairs:
            cands = [c for c, _ in pairs]
            chosen = select_target_person(cands, prev_xy=prev_xy)
            if chosen is not None:
                infer_ms = (time.perf_counter() - t0) * 1000.0
                chosen_box = next(b for c, b in pairs if c is chosen)
                if chosen.score >= 0.16:
                    self._last_confirmed_box = np.asarray(chosen_box, dtype=np.float32).copy()
                    self._roi_miss_streak = 0
                return self._to_prediction(chosen, len(cands), infer_ms)

        # Stage 1C: Short-horizon causal temporal ROI bridge
        if (
            self._last_confirmed_box is not None
            and self._roi_miss_streak < self.temporal_roi_max_misses
            and prev_xy is not None
            and math.isfinite(prev_xy[0])
            and math.isfinite(prev_xy[1])
        ):
            self._roi_miss_streak += 1
            lb = self._last_confirmed_box
            roi_box = np.asarray(
                [
                    _expand_clamp_box_xywh(
                        float(lb[0]), float(lb[1]), float(lb[2]), float(lb[3]), 0.10, W_in, H_in, expand=0.12
                    )
                ],
                dtype=np.float32,
            )
            roi_pairs = self._estimate_from_boxes(rgb_u, roi_box, K_f64, require_strict_anatomy=True)
            if roi_pairs:
                cands = [c for c, _ in roi_pairs]
                chosen = select_target_person(cands, prev_xy=prev_xy, gate_m=0.65)
                if chosen is not None and math.hypot(chosen.x - prev_xy[0], chosen.y - prev_xy[1]) <= 0.65:
                    infer_ms = (time.perf_counter() - t0) * 1000.0
                    return self._to_prediction(chosen, len(cands), infer_ms)

        infer_ms = (time.perf_counter() - t0) * 1000.0
        return PosePrediction.empty(infer_ms=infer_ms)
