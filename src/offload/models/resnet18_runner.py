"""Yellow-light fallback server model: ResNet-18 regressor on Himax grayscale frames."""

from __future__ import annotations

from pathlib import Path
import time
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
from torchvision.models import resnet18

from offload.models.base import PosePrediction


class ResNet18Frontnet(nn.Module):
    """1-channel Himax grayscale -> (x, y, z, sin_phi, cos_phi) regressor."""

    def __init__(self, pretrained: bool = False) -> None:
        super().__init__()
        weights = "DEFAULT" if pretrained else None
        try:
            backbone = resnet18(weights=weights)
        except Exception:
            backbone = resnet18(weights=None)
        old_conv = backbone.conv1
        new_conv = nn.Conv2d(
            1,
            old_conv.out_channels,
            kernel_size=old_conv.kernel_size,
            stride=old_conv.stride,
            padding=old_conv.padding,
            bias=False,
        )
        with torch.no_grad():
            new_conv.weight.copy_(old_conv.weight.mean(dim=1, keepdim=True))
        backbone.conv1 = new_conv
        in_features = backbone.fc.in_features
        backbone.fc = nn.Linear(in_features, 5)
        self.backbone = backbone

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)


class ResNet18Runner:
    """Offline inference wrapper for ResNet18Frontnet checkpoints."""

    def __init__(
        self,
        model_path: str | Path,
        threads: Optional[int] = None,
        device: str = "cpu",
        warmup: bool = True,
    ) -> None:
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(f"ResNet-18 checkpoint not found: {self.model_path}")

        if threads is not None and threads > 0:
            torch.set_num_threads(int(threads))

        self.device = torch.device(device)
        self.name = f"resnet18:{self.model_path.name}"
        ckpt = torch.load(str(self.model_path), map_location=self.device, weights_only=False)
        self.model = ResNet18Frontnet(pretrained=False).to(self.device)
        state = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
        self.model.load_state_dict(state)
        self.model.eval()
        self.norm_div = float(ckpt.get("norm_div", 255.0)) if isinstance(ckpt, dict) else 255.0

        if warmup:
            with torch.inference_mode():
                _ = self.model(torch.zeros((1, 1, 160, 160), device=self.device))

    def predict(
        self,
        frame_gray: np.ndarray,
        K: np.ndarray,
        prev_xy: Optional[tuple[float, float]] = None,
    ) -> PosePrediction:
        del K, prev_xy
        t0 = time.perf_counter()
        arr = np.asarray(frame_gray, dtype=np.float32)
        if arr.ndim == 3:
            arr = arr[:, :, 0]
        tensor = torch.from_numpy(arr / self.norm_div).unsqueeze(0).unsqueeze(0).to(self.device)
        with torch.inference_mode():
            out = self.model(tensor)[0].detach().cpu().numpy()
        infer_ms = (time.perf_counter() - t0) * 1000.0

        x, y, z, sin_p, cos_p = (float(out[0]), float(out[1]), float(out[2]), float(out[3]), float(out[4]))
        phi = float(np.arctan2(sin_p, cos_p))
        nan3 = (float("nan"), float("nan"), float("nan"))
        return PosePrediction(
            detected=True,
            x=x,
            y=y,
            z=z,
            phi=phi,
            infer_ms=infer_ms,
            num_detections=1,
            score=1.0,
            raw_head_mm=nan3,
            raw_lsho_mm=nan3,
            raw_rsho_mm=nan3,
        )
