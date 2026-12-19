"""Neural Localizer Fields (NLF TorchScript) 3D pose backend for Himax grayscale frames."""

from __future__ import annotations

from pathlib import Path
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

# Standard SMPL-24 joint indices (neck=12, head=15, left_shoulder=16, right_shoulder=17)
SMPL24_JOINTS = {
    "neck": 12,
    "head": 15,
    "left_shoulder": 16,
    "right_shoulder": 17,
}


class NlfRunner:
    """Offline PyTorch TorchScript NLF runner."""

    def __init__(
        self,
        model_path: str | Path,
        joint: str = "head",
        detector_threshold: float = 0.25,
        num_aug: int = 1,
        upscale: float = 1.0,
        threads: Optional[int] = None,
        device: str = "cpu",
        warmup: bool = True,
    ) -> None:
        import torch
        import torchvision  # noqa: F401 - required by TorchScript graph ops

        self._torch = torch
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(f"NLF TorchScript model not found: {self.model_path}")

        if threads is not None and threads > 0:
            torch.set_num_threads(int(threads))

        self.device = torch.device(device)
        self.name = f"nlf:{self.model_path.name}"
        self.model = torch.jit.load(str(self.model_path), map_location=self.device).eval()

        jkey = joint.strip().lower()
        self.head_idx = SMPL24_JOINTS.get(jkey, SMPL24_JOINTS["head"])
        self.lsho_idx = SMPL24_JOINTS["left_shoulder"]
        self.rsho_idx = SMPL24_JOINTS["right_shoulder"]
        self.detector_threshold = float(detector_threshold)
        self.num_aug = int(num_aug)
        self.upscale = float(upscale)

        # Inspect signature of detect_smpl_batched to match intrinsic_matrix vs intrinsics
        self._call_mode = self._probe_signature()
        if warmup:
            self.warmup()

    def _probe_signature(self) -> str:
        schema = str(self.model.detect_smpl_batched.schema)
        if "intrinsic_matrix" in schema:
            return "intrinsic_matrix"
        if "intrinsics" in schema:
            return "intrinsics"
        return "bare"

    def warmup(self) -> None:
        dummy_k = np.array([[100.0, 0.0, 80.0], [0.0, 100.0, 80.0], [0.0, 0.0, 1.0]], dtype=np.float32)
        for h, w in ((160, 160), (96, 160)):
            uh = max(16, int(round(h * self.upscale)))
            uw = max(16, int(round(w * self.upscale)))
            dummy = np.zeros((uh, uw, 3), dtype=np.uint8)
            _ = self._infer_tensor(dummy, dummy_k)

    def _infer_tensor(self, rgb: np.ndarray, K: np.ndarray):
        torch = self._torch
        frame_batch = (
            torch.from_numpy(np.ascontiguousarray(rgb))
            .permute(2, 0, 1)
            .unsqueeze(0)
            .to(self.device)
        )
        K_batch = torch.from_numpy(K[None, :, :].astype(np.float32)).to(self.device)
        with torch.inference_mode():
            if self._call_mode == "intrinsic_matrix":
                try:
                    return self.model.detect_smpl_batched(
                        frame_batch,
                        intrinsic_matrix=K_batch,
                        detector_threshold=self.detector_threshold,
                        num_aug=self.num_aug,
                    )
                except RuntimeError:
                    return self.model.detect_smpl_batched(frame_batch, intrinsic_matrix=K_batch)
            if self._call_mode == "intrinsics":
                return self.model.detect_smpl_batched(frame_batch, intrinsics=K_batch)
            return self.model.detect_smpl_batched(frame_batch)

    def predict(
        self,
        frame_gray: np.ndarray,
        K: np.ndarray,
        prev_xy: Optional[tuple[float, float]] = None,
    ) -> PosePrediction:
        t0 = time.perf_counter()

        img_in = frame_gray
        K_eff = np.asarray(K, dtype=np.float32)
        if abs(self.upscale - 1.0) > 1e-6:
            new_w = max(16, int(round(img_in.shape[1] * self.upscale)))
            new_h = max(16, int(round(img_in.shape[0] * self.upscale)))
            img_in = cv2.resize(img_in, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
            K_eff = scale_intrinsics(K_eff, new_w / frame_gray.shape[1], new_h / frame_gray.shape[0])

        rgb = to_rgb_uint8(img_in)
        pred = self._infer_tensor(rgb, K_eff)
        infer_ms = (time.perf_counter() - t0) * 1000.0

        joints_list = pred.get("joints3d") if isinstance(pred, dict) else None
        if joints_list is None or len(joints_list) == 0:
            return PosePrediction.empty(infer_ms=infer_ms)

        joints = joints_list[0].detach().cpu().numpy()
        if joints.ndim == 2:
            joints = joints[None, ...]
        if joints.shape[0] == 0:
            return PosePrediction.empty(infer_ms=infer_ms)

        boxes = None
        if isinstance(pred, dict) and "boxes" in pred and len(pred["boxes"]) > 0:
            boxes = pred["boxes"][0].detach().cpu().numpy()

        # NLF outputs in meters or millimeters depending on model export; normalize to mm.
        median_z = float(np.nanmedian(np.abs(joints[:, :, 2])))
        scale_to_mm = 1000.0 if median_z < 50.0 else 1.0

        candidates: list[PoseCandidate] = []
        for idx in range(joints.shape[0]):
            j_mm = joints[idx] * scale_to_mm
            head_mm = j_mm[self.head_idx]
            lsho_mm = j_mm[self.lsho_idx]
            rsho_mm = j_mm[self.rsho_idx]
            if not (
                np.all(np.isfinite(head_mm))
                and np.all(np.isfinite(lsho_mm))
                and np.all(np.isfinite(rsho_mm))
            ):
                continue

            head_cf = camera_mm_to_crazyflie_m(head_mm)
            lsho_cf = camera_mm_to_crazyflie_m(lsho_mm)
            rsho_cf = camera_mm_to_crazyflie_m(rsho_mm)
            phi = shoulders_to_facing_phi(lsho_cf, rsho_cf)
            score = float(boxes[idx, 4]) if (boxes is not None and boxes.shape[1] >= 5) else 1.0

            candidates.append(
                PoseCandidate(
                    x=float(head_cf[0]),
                    y=float(head_cf[1]),
                    z=float(head_cf[2]),
                    phi=float(phi),
                    score=score,
                    head_mm=(float(head_mm[0]), float(head_mm[1]), float(head_mm[2])),
                    lsho_mm=(float(lsho_mm[0]), float(lsho_mm[1]), float(lsho_mm[2])),
                    rsho_mm=(float(rsho_mm[0]), float(rsho_mm[1]), float(rsho_mm[2])),
                )
            )

        chosen = select_target_person(candidates, prev_xy=prev_xy)
        if chosen is None:
            return PosePrediction.empty(infer_ms=infer_ms)

        return PosePrediction(
            detected=True,
            x=chosen.x,
            y=chosen.y,
            z=chosen.z,
            phi=chosen.phi,
            infer_ms=infer_ms,
            num_detections=len(candidates),
            score=chosen.score,
            raw_head_mm=chosen.head_mm,
            raw_lsho_mm=chosen.lsho_mm,
            raw_rsho_mm=chosen.rsho_mm,
        )
