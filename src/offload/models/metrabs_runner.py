"""MeTRAbs (TF SavedModel) 3D pose estimation backend for 8-bit grayscale Himax frames."""

from __future__ import annotations

from pathlib import Path
import math
import time
from typing import Optional

import cv2
import numpy as np

from offload.geometry import (
    camera_mm_to_crazyflie_m,
    scale_intrinsics,
    shoulders_to_facing_phi,
    to_rgb_uint8,
)
from offload.models.base import PoseCandidate, PosePrediction, select_target_person


def _box_iou_xywh(a: np.ndarray, b: np.ndarray) -> float:
    ax1, ay1, aw, ah = float(a[0]), float(a[1]), float(a[2]), float(a[3])
    bx1, by1, bw, bh = float(b[0]), float(b[1]), float(b[2]), float(b[3])
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax1 + aw, bx1 + bw), min(ay1 + ah, by1 + bh)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    union = aw * ah + bw * bh - inter
    return inter / max(1e-6, union)


def _expand_clamp_box_xywh(
    x: float,
    y: float,
    w: float,
    h: float,
    conf: float,
    img_w: int,
    img_h: int,
    expand: float = 0.06,
) -> list[float]:
    cx = x + 0.5 * w
    cy = y + 0.5 * h
    nw = w * (1.0 + expand)
    nh = h * (1.0 + expand)
    nx1 = max(0.0, cx - 0.5 * nw)
    ny1 = max(0.0, cy - 0.5 * nh)
    nx2 = min(float(img_w), cx + 0.5 * nw)
    ny2 = min(float(img_h), cy + 0.5 * nh)
    return [nx1, ny1, max(1.0, nx2 - nx1), max(1.0, ny2 - ny1), float(conf)]


def _nms_top_xywh(boxes: list[list[float]], iou_thresh: float = 0.55, limit: int = 3) -> np.ndarray:
    if not boxes:
        return np.empty((0, 5), dtype=np.float32)
    ranked = sorted(boxes, key=lambda b: -b[4])
    kept: list[list[float]] = []
    for cand in ranked:
        c_arr = np.asarray(cand[:4], dtype=np.float32)
        if any(_box_iou_xywh(c_arr, np.asarray(k[:4], dtype=np.float32)) > iou_thresh for k in kept):
            continue
        kept.append(cand)
        if len(kept) >= limit:
            break
    return np.asarray(kept, dtype=np.float32)


def _resolve_joint_indices(
    joint_names: list[str],
    head_joint: str,
) -> tuple[int, int, int]:
    """Find indices for (head/neck, left_shoulder, right_shoulder) from skeleton joint names."""
    norm = {name.strip().lower(): idx for idx, name in enumerate(joint_names)}

    head_candidates = [head_joint.strip().lower(), "head", "neck", "head_top", "htop"]
    lsho_candidates = ["lsho", "left_shoulder", "l_shoulder", "shoulder_left"]
    rsho_candidates = ["rsho", "right_shoulder", "r_shoulder", "shoulder_right"]

    def _pick(cands: list[str], label: str) -> int:
        for c in cands:
            if c in norm:
                return norm[c]
        # Substring fallback
        for c in cands:
            for k, idx in norm.items():
                if c in k:
                    return idx
        raise KeyError(f"Could not find {label} joint among skeleton joints: {joint_names}")

    return (
        _pick(head_candidates, f"target joint '{head_joint}'"),
        _pick(lsho_candidates, "left shoulder"),
        _pick(rsho_candidates, "right shoulder"),
    )


class MetrabsRunner:
    """Offline MeTRAbs TensorFlow SavedModel runner with clothing-invariant YOLO-Pose proposals."""

    def __init__(
        self,
        model_path: str | Path,
        skeleton: str = "smpl+head_30",
        joint: str = "head",
        detector_threshold: float = 0.15,
        num_aug: int = 1,
        upscale: float = 1.0,
        threads: Optional[int] = None,
        suppress_unknown: bool = True,
        warmup: bool = True,
        proposal_backend: str = "auto",
        yolo_model_path: Optional[str | Path] = None,
        distortion_coeffs: Optional[np.ndarray] = None,
        temporal_roi_max_misses: int = 8,
    ) -> None:
        import tensorflow as tf

        self._tf = tf
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(f"MeTRAbs model directory not found: {self.model_path}")

        if threads is not None and threads > 0:
            try:
                tf.config.threading.set_intra_op_parallelism_threads(int(threads))
                tf.config.threading.set_inter_op_parallelism_threads(max(1, int(threads) // 4))
            except RuntimeError:
                pass

        self.proposal_backend_requested = str(proposal_backend).lower().strip()
        self._yolo = None
        self._yolo_tag = "metrabs_y4t"
        yolo_resolved = self._resolve_yolo_path(self.proposal_backend_requested, yolo_model_path)
        if yolo_resolved is not None:
            from ultralytics import YOLO

            self._yolo = YOLO(str(yolo_resolved))
            self._yolo_tag = yolo_resolved.stem

        self.name = (
            f"metrabs:{self.model_path.name}+{self._yolo_tag}"
            if self._yolo is not None
            else f"metrabs:{self.model_path.name}"
        )
        self.model = tf.saved_model.load(str(self.model_path))
        self.head_joint = joint
        self.detector_threshold = float(detector_threshold)
        self.num_aug = int(num_aug)
        self.upscale = float(upscale)
        self.suppress_unknown = bool(suppress_unknown)
        self.default_dist = (
            np.asarray(distortion_coeffs, dtype=np.float32)
            if distortion_coeffs is not None
            else None
        )
        self.temporal_roi_max_misses = int(temporal_roi_max_misses)
        self._last_confirmed_box: Optional[np.ndarray] = None
        self._roi_miss_streak: int = 0

        available = list(self.model.per_skeleton_joint_names.keys())
        if skeleton in available:
            self.skeleton = skeleton
        elif "smpl+head_30" in available:
            self.skeleton = "smpl+head_30"
        elif "smpl_24" in available:
            self.skeleton = "smpl_24"
        else:
            self.skeleton = available[0]

        raw_names = self.model.per_skeleton_joint_names[self.skeleton].numpy()
        self.joint_names = [
            n.decode("utf-8") if isinstance(n, (bytes, bytearray)) else str(n)
            for n in raw_names
        ]
        self.head_idx, self.lsho_idx, self.rsho_idx = _resolve_joint_indices(
            self.joint_names, self.head_joint
        )

        if warmup:
            self.warmup()

    def _resolve_yolo_path(
        self,
        backend: str,
        explicit_path: Optional[str | Path],
    ) -> Optional[Path]:
        if backend == "metrabs":
            return None
        if explicit_path is not None:
            ep = Path(explicit_path)
            if ep.exists():
                return ep
            raise FileNotFoundError(f"YOLO-Pose model not found: {ep}")

        search_dirs = [
            self.model_path.parent,
            Path("models"),
            Path(__file__).resolve().parents[3] / "models",
        ]
        if backend == "yolov8n-pose":
            names = ("yolov8n-pose.pt",)
        elif backend == "yolov8s-pose":
            names = ("yolov8s-pose.pt", "yolov8n-pose.pt")
        else:
            names = ("yolov8s-pose.pt", "yolov8n-pose.pt")

        for name in names:
            for d in search_dirs:
                cand = d / name
                if cand.exists():
                    return cand
        return None

    def reset_tracking(self) -> None:
        """Reset short-horizon causal ROI memory between clips/variants."""
        self._last_confirmed_box = None
        self._roi_miss_streak = 0

    def warmup(self) -> None:
        dummy_k = self._tf.constant(
            [[100.0, 0.0, 80.0], [0.0, 100.0, 80.0], [0.0, 0.0, 1.0]],
            dtype=self._tf.float32,
        )
        eff_up = 1.0 if self._yolo is not None else self.upscale
        for h, w in ((160, 160), (96, 160)):
            uh = max(16, int(round(h * eff_up)))
            uw = max(16, int(round(w * eff_up)))
            img_np = np.zeros((uh, uw, 3), dtype=np.uint8)
            img = self._tf.zeros((uh, uw, 3), dtype=self._tf.uint8)
            if self._yolo is not None and hasattr(self.model, "estimate_poses"):
                _ = self._yolo.predict(img_np, imgsz=192, conf=0.1, classes=[0], verbose=False)
                _ = self.model.estimate_poses(
                    img,
                    self._tf.constant([[10.0, 10.0, 40.0, 60.0]], dtype=self._tf.float32),
                    intrinsic_matrix=dummy_k,
                    skeleton=self.skeleton,
                    num_aug=self.num_aug,
                )
            else:
                _ = self._call_detect(img, dummy_k)

    def _call_detect(self, image_tf, K_tf, dist_tf=None):
        kwargs = {
            "intrinsic_matrix": K_tf,
            "skeleton": self.skeleton,
            "detector_threshold": self.detector_threshold,
            "num_aug": self.num_aug,
            "suppress_implausible_poses": self.suppress_unknown,
        }
        if dist_tf is not None:
            kwargs["distortion_coeffs"] = dist_tf
        return self.model.detect_poses(image_tf, **kwargs)

    def _propose_boxes_yolo(self, rgb: np.ndarray) -> np.ndarray:
        """Fast 1-pass YOLOv8-Pose @192, with multiscale (192, 288) horizontal-flip TTA fallback."""
        assert self._yolo is not None
        H, W = rgb.shape[:2]
        fast_conf = max(0.045, min(self.detector_threshold, 0.15))

        res1 = self._yolo.predict(rgb, imgsz=192, conf=fast_conf, classes=[0], verbose=False)[0]
        if len(res1.boxes) > 0:
            xyxy = res1.boxes.xyxy.cpu().numpy()
            confs = res1.boxes.conf.cpu().numpy()
            if float(np.max(confs)) >= 0.22:
                boxes = [
                    _expand_clamp_box_xywh(
                        float(b[0]), float(b[1]), float(b[2] - b[0]), float(b[3] - b[1]), float(c), W, H, expand=0.06
                    )
                    for b, c in zip(xyxy, confs)
                ]
                return _nms_top_xywh(boxes, iou_thresh=0.55, limit=3)

        rgb_flip = np.fliplr(rgb)
        for sz in (192, 288):
            res_batch = self._yolo.predict([rgb, rgb_flip], imgsz=sz, conf=0.045, classes=[0], verbose=False)
            boxes = []
            for flip_idx, r in enumerate(res_batch):
                if len(r.boxes) == 0:
                    continue
                xyxy = r.boxes.xyxy.cpu().numpy()
                confs = r.boxes.conf.cpu().numpy()
                for (x1, y1, x2, y2), c in zip(xyxy, confs):
                    fx1, fx2 = (W - float(x2), W - float(x1)) if flip_idx == 1 else (float(x1), float(x2))
                    boxes.append(
                        _expand_clamp_box_xywh(fx1, float(y1), fx2 - fx1, float(y2 - y1), float(c), W, H, expand=0.06)
                    )
            if boxes:
                return _nms_top_xywh(boxes, iou_thresh=0.55, limit=3)
        return np.empty((0, 5), dtype=np.float32)

    def _propose_boxes_metrabs_detector(self, img_tf) -> np.ndarray:
        if not hasattr(self.model, "detector") or not hasattr(self.model.detector, "predict_single_image"):
            return np.empty((0, 5), dtype=np.float32)
        raw = self.model.detector.predict_single_image(
            img_tf,
            threshold=self._tf.constant(0.08, dtype=self._tf.float32),
            nms_iou_threshold=self._tf.constant(0.5, dtype=self._tf.float32),
            flip_aug=self._tf.constant(True),
            bothflip_aug=self._tf.constant(False),
        ).numpy()
        if raw.size == 0:
            return np.empty((0, 5), dtype=np.float32)
        return np.asarray(raw[:3], dtype=np.float32)

    def _estimate_from_boxes(
        self,
        img_tf,
        boxes_xywh_conf: np.ndarray,
        K_tf,
        dist_tf,
        require_strict_anatomy: bool = False,
    ) -> list[tuple[PoseCandidate, np.ndarray]]:
        if boxes_xywh_conf.shape[0] == 0:
            return []
        boxes_tf = self._tf.constant(boxes_xywh_conf[:, :4].astype(np.float32), dtype=self._tf.float32)
        kwargs = {
            "intrinsic_matrix": K_tf,
            "skeleton": self.skeleton,
            "num_aug": self.num_aug,
        }
        if dist_tf is not None:
            kwargs["distortion_coeffs"] = dist_tf
        pred = self.model.estimate_poses(img_tf, boxes_tf, **kwargs)
        poses3d = pred["poses3d"].numpy()
        out: list[tuple[PoseCandidate, np.ndarray]] = []
        n_boxes = min(int(poses3d.shape[0]), int(boxes_xywh_conf.shape[0]))
        for idx in range(n_boxes):
            joints_mm = poses3d[idx]
            head_mm = joints_mm[self.head_idx]
            lsho_mm = joints_mm[self.lsho_idx]
            rsho_mm = joints_mm[self.rsho_idx]
            if not (
                np.all(np.isfinite(head_mm))
                and np.all(np.isfinite(lsho_mm))
                and np.all(np.isfinite(rsho_mm))
            ):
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

    def _to_prediction(
        self,
        chosen: PoseCandidate,
        n_cands: int,
        infer_ms: float,
    ) -> PosePrediction:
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

        img_in = frame_gray
        K_eff = np.asarray(K, dtype=np.float32)
        eff_upscale = 1.0 if self._yolo is not None else self.upscale
        if abs(eff_upscale - 1.0) > 1e-6:
            new_w = max(16, int(round(img_in.shape[1] * eff_upscale)))
            new_h = max(16, int(round(img_in.shape[0] * eff_upscale)))
            img_in = cv2.resize(img_in, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
            K_eff = scale_intrinsics(K_eff, new_w / frame_gray.shape[1], new_h / frame_gray.shape[0])

        H_in, W_in = img_in.shape[:2]
        rgb = to_rgb_uint8(img_in)
        img_tf = self._tf.convert_to_tensor(rgb, dtype=self._tf.uint8)
        K_tf = self._tf.convert_to_tensor(K_eff, dtype=self._tf.float32)
        eff_dist = dist if dist is not None else self.default_dist
        dist_tf = (
            self._tf.convert_to_tensor(np.asarray(eff_dist, dtype=np.float32).reshape(5,), dtype=self._tf.float32)
            if eff_dist is not None
            else None
        )

        # Fallback path for legacy detect_poses-only SavedModels
        if not hasattr(self.model, "estimate_poses"):
            pred = self._call_detect(img_tf, K_tf, dist_tf=dist_tf)
            poses3d = pred["poses3d"].numpy()
            boxes = pred["boxes"].numpy() if "boxes" in pred else None
            infer_ms = (time.perf_counter() - t0) * 1000.0
            if poses3d.shape[0] == 0:
                return PosePrediction.empty(infer_ms=infer_ms)
            candidates: list[PoseCandidate] = []
            for idx in range(poses3d.shape[0]):
                joints_mm = poses3d[idx]
                head_mm, lsho_mm, rsho_mm = joints_mm[self.head_idx], joints_mm[self.lsho_idx], joints_mm[self.rsho_idx]
                if not (np.all(np.isfinite(head_mm)) and np.all(np.isfinite(lsho_mm)) and np.all(np.isfinite(rsho_mm))):
                    continue
                head_cf = camera_mm_to_crazyflie_m(head_mm)
                lsho_cf = camera_mm_to_crazyflie_m(lsho_mm)
                rsho_cf = camera_mm_to_crazyflie_m(rsho_mm)
                phi = shoulders_to_facing_phi(lsho_cf, rsho_cf)
                score = float(boxes[idx, 4]) if (boxes is not None and boxes.shape[1] >= 5) else 1.0
                candidates.append(
                    PoseCandidate(
                        x=float(head_cf[0]), y=float(head_cf[1]), z=float(head_cf[2]), phi=float(phi), score=score,
                        head_mm=(float(head_mm[0]), float(head_mm[1]), float(head_mm[2])),
                        lsho_mm=(float(lsho_mm[0]), float(lsho_mm[1]), float(lsho_mm[2])),
                        rsho_mm=(float(rsho_mm[0]), float(rsho_mm[1]), float(rsho_mm[2])),
                    )
                )
            chosen = select_target_person(candidates, prev_xy=prev_xy)
            if chosen is None:
                return PosePrediction.empty(infer_ms=infer_ms)
            return self._to_prediction(chosen, len(candidates), infer_ms)

        # Stage 1A: Pose-keypoint detector (YOLOv8s/n-Pose with multiscale + flip TTA)
        pairs: list[tuple[PoseCandidate, np.ndarray]] = []
        if self._yolo is not None:
            boxes_1a = self._propose_boxes_yolo(rgb)
            if boxes_1a.shape[0] > 0:
                pairs = self._estimate_from_boxes(img_tf, boxes_1a, K_tf, dist_tf, require_strict_anatomy=False)

        # Stage 1B: MeTRAbs built-in detector fallback
        if not pairs:
            boxes_1b = self._propose_boxes_metrabs_detector(img_tf)
            if boxes_1b.shape[0] > 0:
                pairs = self._estimate_from_boxes(img_tf, boxes_1b, K_tf, dist_tf, require_strict_anatomy=False)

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

        # Stage 1C: Short-horizon causal temporal ROI bridge for camouflaged clothing frames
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
            roi_pairs = self._estimate_from_boxes(img_tf, roi_box, K_tf, dist_tf, require_strict_anatomy=True)
            if roi_pairs:
                cands = [c for c, _ in roi_pairs]
                chosen = select_target_person(cands, prev_xy=prev_xy, gate_m=0.65)
                if chosen is not None and math.hypot(chosen.x - prev_xy[0], chosen.y - prev_xy[1]) <= 0.65:
                    infer_ms = (time.perf_counter() - t0) * 1000.0
                    return self._to_prediction(chosen, len(cands), infer_ms)

        infer_ms = (time.perf_counter() - t0) * 1000.0
        return PosePrediction.empty(infer_ms=infer_ms)
