"""GAP8-compatible (PULP-Frontnet / NEMO / DORY) CNN pose estimator and INT8 QAT helpers."""

from __future__ import annotations

import math
from pathlib import Path
import time
from typing import Any, Iterable, Optional, overload

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from offload.geometry import crop_top_96, wrap_angle_rad
from offload.models.base import PosePrediction


HEAD_MODES = ("unorm", "unorm_sincos", "direct")

FRONTNET_CONFIGS: dict[str, dict[str, Any]] = {
    "160x32": {"h": 96, "w": 160, "c": 32, "layer3_stride": (2, 2)},
    "160x16": {"h": 96, "w": 160, "c": 16, "layer3_stride": (2, 2)},
    "80x32": {"h": 48, "w": 80, "c": 32, "layer3_stride": (2, 2)},
    "160x16_w10": {"h": 96, "w": 160, "c": 16, "layer3_stride": (2, 1)},
    "160x160x16": {"h": 160, "w": 160, "c": 16, "layer3_stride": (2, 2)},
}

RELU_ACT_KEYS: tuple[str, ...] = (
    "relu1",
    "layer1.relu1",
    "layer1.relu2",
    "layer2.relu1",
    "layer2.relu2",
    "layer3.relu1",
    "layer3.relu2",
)


class ConvBlock(nn.Module):
    """PULP-Frontnet pre-BN residual-free 3x3 conv block (exact NEMO/DORY module names)."""

    def __init__(
        self,
        in_planes: int,
        planes: int,
        stride: int | tuple[int, int] = 1,
    ) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.relu1 = nn.ReLU()
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.relu2 = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.relu1(self.bn1(self.conv1(x)))
        out = self.relu2(self.bn2(self.conv2(out)))
        return out


class Gap8Frontnet(nn.Module):
    """GAP8 PULP-Frontnet CNN taking raw [0, 255] grayscale frames (B, 1, H, W)."""

    def __init__(
        self,
        h: int = 96,
        w: int = 160,
        c: int = 32,
        layer3_stride: int | tuple[int, int] = (2, 2),
        head_mode: str = "unorm",
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        if head_mode not in HEAD_MODES:
            raise ValueError(f"Unsupported head_mode '{head_mode}', expected one of {HEAD_MODES}")

        self.name = "Frontnet"
        self.h = int(h)
        self.w = int(w)
        self.c = int(c)
        self.layer3_stride = (
            (int(layer3_stride), int(layer3_stride))
            if isinstance(layer3_stride, int)
            else (int(layer3_stride[0]), int(layer3_stride[1]))
        )
        self.head_mode = str(head_mode)
        self.out_dim = 5 if self.head_mode == "unorm_sincos" else 4

        self.conv = nn.Conv2d(1, self.c, kernel_size=5, stride=2, padding=2, bias=False)
        self.bn = nn.BatchNorm2d(self.c)
        self.relu1 = nn.ReLU()
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2, padding=0)

        self.layer1 = ConvBlock(self.c, self.c, stride=2)
        self.layer2 = ConvBlock(self.c, self.c * 2, stride=2)
        self.layer3 = ConvBlock(self.c * 2, self.c * 4, stride=self.layer3_stride)

        self.dropout = nn.Dropout(p=float(dropout))
        with torch.no_grad():
            dummy = torch.zeros((1, 1, self.h, self.w), dtype=torch.float32)
            feat = self._forward_trunk(dummy)
            self.fc_nodes = int(feat.flatten(1).shape[1])
        self.fc = nn.Linear(self.fc_nodes, self.out_dim, bias=True)

    @classmethod
    def from_config(
        cls,
        config_name: str = "160x32",
        head_mode: str = "unorm",
        dropout: float = 0.2,
    ) -> "Gap8Frontnet":
        if config_name not in FRONTNET_CONFIGS:
            raise KeyError(f"Unknown config '{config_name}', choices: {list(FRONTNET_CONFIGS)}")
        cfg = FRONTNET_CONFIGS[config_name]
        return cls(
            h=cfg["h"],
            w=cfg["w"],
            c=cfg["c"],
            layer3_stride=cfg["layer3_stride"],
            head_mode=head_mode,
            dropout=dropout,
        )

    def _forward_trunk(self, x: torch.Tensor) -> torch.Tensor:
        out = self.relu1(self.bn(self.conv(x)))
        out = self.maxpool(out)
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        return out

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self._forward_trunk(x)
        out = self.dropout(out.flatten(1))
        return self.fc(out)


@overload
def decode_frontnet_outputs(
    raw: torch.Tensor,
    head_mode: str = "unorm",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]: ...


@overload
def decode_frontnet_outputs(
    raw: np.ndarray,
    head_mode: str = "unorm",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]: ...


def decode_frontnet_outputs(
    raw: torch.Tensor | np.ndarray,
    head_mode: str = "unorm",
) -> tuple[torch.Tensor | np.ndarray, torch.Tensor | np.ndarray, torch.Tensor | np.ndarray, torch.Tensor | np.ndarray]:
    """Decode raw Frontnet head predictions into metric (x, y, z, phi)."""
    if head_mode not in HEAD_MODES:
        raise ValueError(f"Unsupported head_mode '{head_mode}', expected one of {HEAD_MODES}")

    if isinstance(raw, torch.Tensor):
        x = raw[..., 0]
        if head_mode == "direct":
            y = raw[..., 1]
            z = raw[..., 2]
            phi = raw[..., 3]
        elif head_mode == "unorm":
            u_norm = raw[..., 1]
            y = -u_norm * x
            z = raw[..., 2]
            phi = raw[..., 3]
        else:
            u_norm = raw[..., 1]
            y = -u_norm * x
            z = raw[..., 2]
            phi = torch.atan2(raw[..., 3], raw[..., 4])
        return x, y, z, phi

    arr = np.asarray(raw, dtype=np.float32)
    x = arr[..., 0]
    if head_mode == "direct":
        y = arr[..., 1]
        z = arr[..., 2]
        phi = arr[..., 3]
    elif head_mode == "unorm":
        u_norm = arr[..., 1]
        y = -u_norm * x
        z = arr[..., 2]
        phi = arr[..., 3]
    else:
        u_norm = arr[..., 1]
        y = -u_norm * x
        z = arr[..., 2]
        phi = np.arctan2(arr[..., 3], arr[..., 4])
    return x, y, z, phi


def _extract_state_dict(ckpt: Any) -> dict[str, torch.Tensor]:
    if isinstance(ckpt, dict):
        for key in ("model_state_dict", "model", "state_dict"):
            if key in ckpt and isinstance(ckpt[key], dict):
                return ckpt[key]
    if isinstance(ckpt, dict):
        return ckpt
    raise ValueError("Unsupported checkpoint format; expected dict or state_dict.")


def load_pulp_frontnet_backbone(
    model: Gap8Frontnet,
    ckpt_path: str | Path,
    load_fc_if_matching: bool = False,
) -> tuple[list[str], list[str]]:
    """Warm-start matching tensors from a PULP-Frontnet or offload checkpoint."""
    path = Path(ckpt_path)
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    ckpt = torch.load(str(path), map_location="cpu", weights_only=False)
    src_sd = _extract_state_dict(ckpt)
    dst_sd = model.state_dict()

    loaded: list[str] = []
    skipped: list[str] = []
    for k, dst_val in dst_sd.items():
        if k.startswith("fc.") and not load_fc_if_matching:
            skipped.append(k)
            continue
        src_val = src_sd.get(k)
        if src_val is not None and tuple(src_val.shape) == tuple(dst_val.shape):
            dst_sd[k] = src_val.to(dtype=dst_val.dtype).clone()
            loaded.append(k)
        else:
            skipped.append(k)

    model.load_state_dict(dst_sd)
    return loaded, skipped


def export_pulp_frontnet_checkpoint(
    model: Gap8Frontnet,
    epoch: int,
    out_path: str | Path,
) -> Path:
    """Save checkpoint in exact PULP-Frontnet ModelManager.Write format for NEMO QTraining/QExport."""
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "epoch": int(epoch)}, path)
    return path


def generate_gap8_postprocess_header(head_mode: str, out_path: str | Path) -> Path:
    """Generate a GAP8 C header snippet for decoding network_dequantize_output into (x, y, z, phi)."""
    if head_mode not in HEAD_MODES:
        raise ValueError(f"Unsupported head_mode '{head_mode}', expected one of {HEAD_MODES}")

    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    if head_mode == "direct":
        body = (
            "    *x = net_out[0];\n"
            "    *y = net_out[1];\n"
            "    *z = net_out[2];\n"
            "    *phi = net_out[3];\n"
        )
    elif head_mode == "unorm":
        body = (
            "    *x = net_out[0];\n"
            "    *y = -net_out[1] * net_out[0];\n"
            "    *z = net_out[2];\n"
            "    *phi = net_out[3];\n"
        )
    else:
        body = (
            "    *x = net_out[0];\n"
            "    *y = -net_out[1] * net_out[0];\n"
            "    *z = net_out[2];\n"
            "    *phi = atan2f(net_out[3], net_out[4]);\n"
        )

    content = (
        f"/* Auto-generated GAP8 post-processing for head_mode={head_mode} */\n"
        "#ifndef __GAP8_FRONTNET_POSTPROCESS_H__\n"
        "#define __GAP8_FRONTNET_POSTPROCESS_H__\n\n"
        "#include <math.h>\n\n"
        "static inline void gap8_frontnet_postprocess_pose(\n"
        "    const float *net_out,\n"
        "    float *x,\n"
        "    float *y,\n"
        "    float *z,\n"
        "    float *phi\n"
        ") {\n"
        f"{body}"
        "}\n\n"
        "#endif /* __GAP8_FRONTNET_POSTPROCESS_H__ */\n"
    )
    path.write_text(content, encoding="utf-8")
    return path


def _ste_round(x: torch.Tensor) -> torch.Tensor:
    return x + (torch.round(x) - x).detach()


def fake_quant_sym(tensor: torch.Tensor, bits: int = 8) -> torch.Tensor:
    """Symmetric signed STE fake quantization [-qmax, qmax] matching DORY INT8 weights."""
    qmax = float((1 << (int(bits) - 1)) - 1)
    max_abs = tensor.detach().abs().max().clamp(min=1e-8)
    scale = max_abs / qmax
    q = torch.clamp(_ste_round(tensor / scale), -qmax, qmax)
    return q * scale


def fake_quant_uint(tensor: torch.Tensor, alpha: float, bits: int = 8) -> torch.Tensor:
    """Unsigned PACT STE fake quantization [0, alpha] matching DORY uint8 activations."""
    qmax = float((1 << int(bits)) - 1)
    alpha_f = max(float(alpha), 1e-6)
    scale = alpha_f / qmax
    clamped = torch.clamp(tensor, 0.0, alpha_f)
    q = torch.clamp(_ste_round(clamped / scale), 0.0, qmax)
    return q * scale


def fold_conv_bn_weights(
    conv: nn.Conv2d,
    bn: nn.BatchNorm2d,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Differentiably fold BatchNorm2d running stats & affine params into Conv2d weight/bias."""
    assert bn.running_mean is not None and bn.running_var is not None
    gamma = bn.weight if bn.weight is not None else torch.ones_like(bn.running_var)
    beta = bn.bias if bn.bias is not None else torch.zeros_like(bn.running_mean)
    inv_std = torch.rsqrt(bn.running_var.detach() + float(bn.eps))
    scale = gamma * inv_std
    w_fold = conv.weight * scale.view(-1, 1, 1, 1)
    b_fold = beta - bn.running_mean.detach() * scale
    if conv.bias is not None:
        b_fold = b_fold + conv.bias * scale
    return w_fold, b_fold


def calibrate_act_alphas(
    model: Gap8Frontnet,
    loader: Iterable[Any],
    device: torch.device | str,
    percentile: float = 99.9,
) -> dict[str, float]:
    """Collect per-ReLU activation clip bounds (alphas) without mutating model layers."""
    dev = torch.device(device)
    was_training = model.training
    model.eval()
    model.to(dev)

    relu_modules: dict[str, nn.Module] = {
        "relu1": model.relu1,
        "layer1.relu1": model.layer1.relu1,
        "layer1.relu2": model.layer1.relu2,
        "layer2.relu1": model.layer2.relu1,
        "layer2.relu2": model.layer2.relu2,
        "layer3.relu1": model.layer3.relu1,
        "layer3.relu2": model.layer3.relu2,
    }
    alphas: dict[str, float] = {k: 1e-3 for k in RELU_ACT_KEYS}
    hooks = []

    def _make_hook(key: str):
        def _hook(_mod: nn.Module, _inp: Any, out: torch.Tensor) -> None:
            flat = out.detach().float().reshape(-1)
            if flat.numel() == 0:
                return
            if flat.numel() > 262144:
                step = max(1, flat.numel() // 262144)
                flat = flat[::step]
            val = float(np.percentile(flat.cpu().numpy(), percentile))
            if math.isfinite(val):
                alphas[key] = max(alphas[key], val)

        return _hook

    for key, mod in relu_modules.items():
        hooks.append(mod.register_forward_hook(_make_hook(key)))

    try:
        with torch.inference_mode():
            for batch in loader:
                bx = batch[0] if isinstance(batch, (tuple, list)) else batch
                bx = bx.to(dev, dtype=torch.float32)
                _ = model(bx)
    finally:
        for h in hooks:
            h.remove()
        model.train(was_training)

    return alphas


def _conv_bn_relu_q(
    inp: torch.Tensor,
    conv: nn.Conv2d,
    bn: nn.BatchNorm2d,
    alpha: float,
    w_bits: int,
    a_bits: int,
) -> torch.Tensor:
    w_fold, b_fold = fold_conv_bn_weights(conv, bn)
    w_q = fake_quant_sym(w_fold, bits=w_bits)
    out = F.conv2d(inp, w_q, b_fold, stride=conv.stride, padding=conv.padding)
    out = F.relu(out)
    return fake_quant_uint(out, alpha=alpha, bits=a_bits)


def forward_int8_sim(
    model: Gap8Frontnet,
    x: torch.Tensor,
    act_alphas: dict[str, float],
    w_bits: int = 8,
    a_bits: int = 8,
) -> torch.Tensor:
    """Run GAP8-matched INT8 fake-quantized forward pass with differentiable BN folding."""
    x_q = torch.clamp(_ste_round(x), 0.0, 255.0)
    out = _conv_bn_relu_q(x_q, model.conv, model.bn, act_alphas["relu1"], w_bits, a_bits)
    out = model.maxpool(out)

    for block_name in ("layer1", "layer2", "layer3"):
        block: ConvBlock = getattr(model, block_name)
        out = _conv_bn_relu_q(out, block.conv1, block.bn1, act_alphas[f"{block_name}.relu1"], w_bits, a_bits)
        out = _conv_bn_relu_q(out, block.conv2, block.bn2, act_alphas[f"{block_name}.relu2"], w_bits, a_bits)

    flat = model.dropout(out.flatten(1))
    w_fc_q = fake_quant_sym(model.fc.weight, bits=w_bits)
    return F.linear(flat, w_fc_q, model.fc.bias)


def preprocess_frame_for_gap8(
    frame_gray: np.ndarray,
    target_h: int = 96,
    target_w: int = 160,
) -> np.ndarray:
    """Crop/resize an 8-bit Himax frame to (target_h, target_w) preserving raw [0, 255] intensity scale."""
    arr = np.asarray(frame_gray)
    if arr.ndim == 3:
        arr = cv2.cvtColor(arr, cv2.COLOR_BGR2GRAY)
    elif arr.ndim != 2:
        raise ValueError(f"Expected 2D grayscale frame, got shape {arr.shape}")

    h, w = arr.shape
    if target_h == 96 and target_w == 160:
        if h == 96 and w == 160:
            return arr.astype(np.float32, copy=False)
        if h >= 96 and w == 160:
            return crop_top_96(arr).astype(np.float32, copy=False)
    elif target_h == 48 and target_w == 80:
        work = crop_top_96(arr) if (w == 160 and h > 96) else arr
        if work.shape != (48, 80):
            work = cv2.resize(work, (80, 48), interpolation=cv2.INTER_AREA)
        return work.astype(np.float32, copy=False)
    elif h == target_h and w == target_w:
        return arr.astype(np.float32, copy=False)

    interp = cv2.INTER_AREA if (target_h < h or target_w < w) else cv2.INTER_LINEAR
    resized = cv2.resize(arr, (int(target_w), int(target_h)), interpolation=interp)
    return resized.astype(np.float32, copy=False)


def _infer_config_from_state_dict(sd: dict[str, torch.Tensor]) -> str:
    conv_w = sd.get("conv.weight")
    fc_w = sd.get("fc.weight")
    if conv_w is None or fc_w is None:
        return "160x32"
    c = int(conv_w.shape[0])
    fc_nodes = int(fc_w.shape[1])
    if c == 32 and fc_nodes == 1920:
        return "160x32"
    if c == 16 and fc_nodes == 960:
        return "160x16"
    if c == 32 and fc_nodes == 768:
        return "80x32"
    if c == 16 and fc_nodes == 1920:
        return "160x16_w10"
    if c == 16 and fc_nodes == 1600:
        return "160x160x16"
    return "160x32"


class Gap8FrontnetRunner:
    """Offline PoseEstimator wrapper for GAP8-trained Frontnet checkpoints (FP32 or INT8 sim)."""

    def __init__(
        self,
        model_path: str | Path,
        threads: Optional[int] = None,
        device: str = "cpu",
        warmup: bool = True,
        use_int8_sim: bool = False,
    ) -> None:
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(f"Gap8Frontnet checkpoint not found: {self.model_path}")

        if threads is not None and threads > 0:
            torch.set_num_threads(int(threads))

        self.device = torch.device(device)
        ckpt = torch.load(str(self.model_path), map_location=self.device, weights_only=False)
        sd = _extract_state_dict(ckpt)

        meta = ckpt if isinstance(ckpt, dict) else {}
        self.config_name = str(meta.get("config_name") or _infer_config_from_state_dict(sd))
        self.head_mode = str(meta.get("head_mode") or "direct")
        self.act_alphas: Optional[dict[str, float]] = meta.get("act_alphas")
        self.w_bits = int(meta.get("w_bits", 8))
        self.a_bits = int(meta.get("a_bits", 8))
        self.use_int8_sim = bool(use_int8_sim)

        self.model = Gap8Frontnet.from_config(self.config_name, head_mode=self.head_mode, dropout=0.0).to(
            self.device
        )
        self.model.load_state_dict(sd, strict=True)
        self.model.eval()
        self.name = f"gap8_frontnet:{self.model_path.name}"

        if warmup:
            with torch.inference_mode():
                _ = self.model(torch.zeros((1, 1, self.model.h, self.model.w), device=self.device))

    def predict(
        self,
        frame_gray: np.ndarray,
        K: np.ndarray,
        prev_xy: Optional[tuple[float, float]] = None,
    ) -> PosePrediction:
        del K, prev_xy
        t0 = time.perf_counter()
        arr = preprocess_frame_for_gap8(frame_gray, target_h=self.model.h, target_w=self.model.w)
        tensor = torch.from_numpy(np.ascontiguousarray(arr, dtype=np.float32)).unsqueeze(0).unsqueeze(0).to(
            self.device
        )
        with torch.inference_mode():
            if self.use_int8_sim and self.act_alphas is not None:
                raw_out = forward_int8_sim(
                    self.model, tensor, self.act_alphas, w_bits=self.w_bits, a_bits=self.a_bits
                )[0].cpu().numpy()
            else:
                raw_out = self.model(tensor)[0].cpu().numpy()
        infer_ms = (time.perf_counter() - t0) * 1000.0

        x_val, y_val, z_val, phi_val = decode_frontnet_outputs(raw_out, self.head_mode)
        nan3 = (float("nan"), float("nan"), float("nan"))
        return PosePrediction(
            detected=True,
            x=float(x_val),
            y=float(y_val),
            z=float(z_val),
            phi=wrap_angle_rad(float(phi_val)),
            infer_ms=infer_ms,
            num_detections=1,
            score=1.0,
            raw_head_mm=nan3,
            raw_lsho_mm=nan3,
            raw_rsho_mm=nan3,
        )
