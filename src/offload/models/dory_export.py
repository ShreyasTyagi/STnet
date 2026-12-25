"""Pure-Python DORY C/.hex exporter and bit-exact integer emulator for 160x32 GAP8 STnet."""

from __future__ import annotations

import json
import math
from pathlib import Path
import re
import shutil
import tempfile
from typing import Any

import numpy as np
import torch

from offload.geometry import wrap_angle_rad
from offload.models.stnet_backbone import STnetBackbone, decode_pose_outputs


DEFAULT_DORY_TEMPLATE_DIR = (
    Path(__file__).resolve().parents[3]
    / "firmware/gap8_streamer/networks/stnet_gap8"
)
FLASH_WEIGHTS_SIZE_160X32 = 311088

# (dory_layer_idx, hex_filename, conv_attr_path, bn_attr_path, act_key, cin, cout, ksize, stride, pad, out_shift)
DORY_CONV_SPECS: tuple[tuple[int, str, str, str, str, int, int, int, int, int, int], ...] = (
    (0, "layer0_BNReluConvolution_weights.hex", "conv", "bn", "relu1", 1, 32, 5, 2, 2, 24),
    (2, "layer2_BNReluConvolution_weights.hex", "layer1.conv1", "layer1.bn1", "layer1.relu1", 32, 32, 3, 2, 1, 24),
    (3, "layer3_BNReluConvolution_weights.hex", "layer1.conv2", "layer1.bn2", "layer1.relu2", 32, 32, 3, 1, 1, 24),
    (4, "layer4_BNReluConvolution_weights.hex", "layer2.conv1", "layer2.bn1", "layer2.relu1", 32, 64, 3, 2, 1, 24),
    (5, "layer5_BNReluConvolution_weights.hex", "layer2.conv2", "layer2.bn2", "layer2.relu2", 64, 64, 3, 1, 1, 24),
    (6, "layer6_BNReluConvolution_weights.hex", "layer3.conv1", "layer3.bn1", "layer3.relu1", 64, 128, 3, 2, 1, 24),
    (7, "layer7_BNReluConvolution_weights.hex", "layer3.conv2", "layer3.bn2", "layer3.relu2", 128, 128, 3, 1, 1, 24),
)


def _get_attr_path(obj: Any, path: str) -> Any:
    cur = obj
    for part in path.split("."):
        cur = getattr(cur, part)
    return cur


def _u8_checksum(arr: np.ndarray | bytes | bytearray) -> int:
    buf = np.frombuffer(arr if isinstance(arr, (bytes, bytearray)) else np.ascontiguousarray(arr).tobytes(), dtype=np.uint8)
    return int(buf.sum())


def parse_network_c_metadata(network_c_path: str | Path) -> tuple[np.ndarray, str]:
    """Parse network_out_eps[4] and head_mode ('unorm' or 'direct') from generated src/network.c."""
    text = Path(network_c_path).read_text(encoding="utf-8")
    m = re.search(r"static float network_out_eps\[NETWORK_OUTPUT_COUNT\]\s*=\s*\{([^}]*)\};", text)
    if m is None:
        raise ValueError(f"Could not find network_out_eps in {network_c_path}")
    vals = []
    for tok in m.group(1).split(","):
        cleaned = tok.strip().rstrip("fF")
        if cleaned:
            vals.append(float(cleaned))
    if len(vals) != 4:
        raise ValueError(f"Expected 4 entries in network_out_eps, got {len(vals)}")
    head_mode = "unorm" if "GAP8_STNET_HEAD_UNORM" in text else "direct"
    return np.asarray(vals, dtype=np.float64), head_mode


def parse_network_h_checksums(network_h_path: str | Path) -> dict[str, list[int]]:
    """Parse weights_checksum, activations_checksum, and activations_out_checksum from inc/network.h."""
    text = Path(network_h_path).read_text(encoding="utf-8")
    out: dict[str, list[int]] = {}
    patterns = {
        "weights_checksum": r"static int weights_checksum\[9\]\s*=\s*\{([^}]*)\};",
        "activations_checksum": r"static int activations_checksum\[9\]\[1\]\s*=\s*\{(.*?)\};",
        "activations_out_checksum": r"static int activations_out_checksum\[9\]\[1\]\s*=\s*\{(.*?)\};",
    }
    for key, pat in patterns.items():
        m = re.search(pat, text, flags=re.DOTALL)
        if m is None:
            raise ValueError(f"Could not find {key} in {network_h_path}")
        nums = [int(x) for x in re.findall(r"-?\d+", m.group(1))]
        if len(nums) != 9:
            raise ValueError(f"Expected 9 values for {key}, got {len(nums)}")
        out[key] = nums
    return out


def _load_hex_layers(dory_dir: Path) -> tuple[list[dict[str, Any]], np.ndarray, np.ndarray]:
    hex_dir = dory_dir / "hex"
    conv_layers: list[dict[str, Any]] = []
    for dory_idx, fname, _, _, _, cin, cout, ksize, stride, pad, out_shift in DORY_CONV_SPECS:
        raw = (hex_dir / fname).read_bytes()
        w_bytes = cout * ksize * ksize * cin
        expected_len = w_bytes + cout * 16
        if len(raw) != expected_len:
            raise ValueError(f"{fname}: expected {expected_len} bytes, got {len(raw)}")
        w_q = np.frombuffer(raw[:w_bytes], dtype=np.int8).reshape(cout, ksize, ksize, cin)
        k_arr = np.frombuffer(raw[w_bytes : w_bytes + cout * 8], dtype="<i8")
        lam_arr = np.frombuffer(raw[w_bytes + cout * 8 :], dtype="<i8")
        conv_layers.append(
            {
                "dory_idx": dory_idx,
                "raw": raw,
                "w_i32": w_q.astype(np.int32).reshape(cout, ksize * ksize * cin),
                "k_i64": k_arr.astype(np.int64),
                "lam_i64": lam_arr.astype(np.int64),
                "cin": cin,
                "cout": cout,
                "ksize": ksize,
                "stride": stride,
                "pad": pad,
                "out_shift": out_shift,
            }
        )

    raw8 = (hex_dir / "layer8_FullyConnected_weights.hex").read_bytes()
    if len(raw8) != 7696:
        raise ValueError(f"layer8_FullyConnected_weights.hex: expected 7696 bytes, got {len(raw8)}")
    w8 = np.frombuffer(raw8[: 4 * 1920], dtype=np.int8).reshape(4, 1920).astype(np.int32)
    b8 = np.frombuffer(raw8[4 * 1920 :], dtype="<i4").astype(np.int32)
    return conv_layers, w8, b8


def _conv_bn_relu_batch(
    x_bhwc: np.ndarray,
    layer: dict[str, Any],
) -> np.ndarray:
    bs, h, w, cin = x_bhwc.shape
    ksize = layer["ksize"]
    stride = layer["stride"]
    pad = layer["pad"]
    cout = layer["cout"]
    xp = np.pad(x_bhwc, ((0, 0), (pad, pad), (pad, pad), (0, 0)), mode="constant", constant_values=0)
    ho = (h + 2 * pad - ksize) // stride + 1
    wo = (w + 2 * pad - ksize) // stride + 1

    cols = np.empty((bs, ho, wo, ksize, ksize, cin), dtype=np.int32)
    for ky in range(ksize):
        y_end = ky + ho * stride
        for kx in range(ksize):
            x_end = kx + wo * stride
            cols[:, :, :, ky, kx, :] = xp[:, ky:y_end:stride, kx:x_end:stride, :]

    cols_2d = cols.reshape(bs * ho * wo, ksize * ksize * cin)
    phi = (cols_2d @ layer["w_i32"].T).astype(np.int64)
    shifted = (phi * layer["k_i64"][None, :] + layer["lam_i64"][None, :]) >> int(layer["out_shift"])
    return np.clip(shifted, 0, 255).astype(np.uint8).reshape(bs, ho, wo, cout)


def _maxpool2x2_batch(x_bhwc: np.ndarray) -> np.ndarray:
    bs, h, w, c = x_bhwc.shape
    return x_bhwc.reshape(bs, h // 2, 2, w // 2, 2, c).max(axis=(2, 4))


def run_dory_hex_emulator(
    dory_dir: str | Path,
    input_u8: np.ndarray | None = None,
    head_mode: str | None = None,
) -> dict[str, Any]:
    """Run bit-exact integer DORY forward pass from .hex weights and return outputs + 27 checksums."""
    ddir = Path(dory_dir)
    eps, parsed_mode = parse_network_c_metadata(ddir / "src/network.c")
    eff_mode = parsed_mode if head_mode is None else str(head_mode)

    if input_u8 is None:
        raw_in = (ddir / "hex/inputs.hex").read_bytes()
        if len(raw_in) != 96 * 160:
            raise ValueError(f"inputs.hex: expected {96 * 160} bytes, got {len(raw_in)}")
        x = np.frombuffer(raw_in, dtype=np.uint8).reshape(1, 96, 160, 1)
    else:
        arr = np.asarray(input_u8, dtype=np.uint8)
        if arr.shape == (96, 160):
            x = arr.reshape(1, 96, 160, 1)
        elif arr.shape == (96, 160, 1):
            x = arr.reshape(1, 96, 160, 1)
        else:
            raise ValueError(f"Expected (96, 160) or (96, 160, 1) uint8 input, got {arr.shape}")

    conv_layers, w8, b8 = _load_hex_layers(ddir)
    raw8 = (ddir / "hex/layer8_FullyConnected_weights.hex").read_bytes()

    weights_cs = [0] * 9
    act_in_cs = [0] * 9
    act_out_cs = [0] * 9

    # Layer 0 conv
    l0 = conv_layers[0]
    weights_cs[0] = _u8_checksum(l0["raw"])
    act_in_cs[0] = _u8_checksum(x)
    x = _conv_bn_relu_batch(x, l0)
    act_out_cs[0] = _u8_checksum(x)

    # Layer 1 maxpool
    weights_cs[1] = 0
    act_in_cs[1] = _u8_checksum(x)
    x = _maxpool2x2_batch(x)
    act_out_cs[1] = _u8_checksum(x)

    # Layers 2..7 conv
    for layer in conv_layers[1:]:
        idx = layer["dory_idx"]
        weights_cs[idx] = _u8_checksum(layer["raw"])
        act_in_cs[idx] = _u8_checksum(x)
        x = _conv_bn_relu_batch(x, layer)
        act_out_cs[idx] = _u8_checksum(x)

    # Layer 8 FC
    weights_cs[8] = _u8_checksum(raw8)
    act_in_cs[8] = _u8_checksum(x)
    in_flat = x.reshape(1920).astype(np.int32)
    out_i32 = (w8 @ in_flat + b8).astype(np.int32)
    act_out_cs[8] = _u8_checksum(out_i32.astype("<i4"))

    raw_f32 = (out_i32.astype(np.float64) * eps).astype(np.float32)
    decoded = raw_f32.copy()
    if eff_mode == "unorm":
        decoded[1] = np.float32(-decoded[1] * decoded[0])
    elif eff_mode != "direct":
        raise ValueError(f"DORY 160x32 exporter supports head_mode 'unorm' or 'direct', got '{eff_mode}'")

    return {
        "out_i32": out_i32,
        "raw_f32": raw_f32,
        "decoded_pose": tuple(float(v) for v in decoded),
        "head_mode": eff_mode,
        "network_out_eps": eps,
        "weights_checksum": weights_cs,
        "activations_checksum": act_in_cs,
        "activations_out_checksum": act_out_cs,
    }


def run_dory_xy_batch(
    dory_dir: str | Path,
    frames_u8: np.ndarray,
    batch_size: int = 256,
    return_l7_sum: bool = False,
) -> tuple[np.ndarray, np.ndarray] | tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run bit-exact INT8 DORY emulator over (N, 96, 160) uint8 frames.

    When return_l7_sum is True, also returns (N, 128) spatial-summed Layer 7
    uint8 activations matching `stnet_capture_layer7` in `stnet_runtime.h`.
    """
    ddir = Path(dory_dir)
    eps, eff_mode = parse_network_c_metadata(ddir / "src/network.c")
    conv_layers, w8, b8 = _load_hex_layers(ddir)
    n = len(frames_u8)
    px = np.empty(n, dtype=np.float64)
    py = np.empty(n, dtype=np.float64)
    l7_sum = np.empty((n, 128), dtype=np.float32) if return_l7_sum else None
    for start in range(0, n, batch_size):
        end = min(n, start + batch_size)
        x = frames_u8[start:end].reshape(end - start, 96, 160, 1)
        x = _conv_bn_relu_batch(x, conv_layers[0])
        x = _maxpool2x2_batch(x)
        for layer in conv_layers[1:]:
            x = _conv_bn_relu_batch(x, layer)
        if l7_sum is not None:
            l7_sum[start:end] = x.reshape(end - start, 15, 128).sum(axis=1, dtype=np.float32)
        in_flat = x.reshape(end - start, 1920).astype(np.int32)
        out_i32 = (in_flat @ w8.T + b8[None, :]).astype(np.int32)
        raw = out_i32.astype(np.float64) * eps[None, :]
        px[start:end] = raw[:, 0]
        py[start:end] = -raw[:, 1] * raw[:, 0] if eff_mode == "unorm" else raw[:, 1]
    if l7_sum is not None:
        return px, py, l7_sum
    return px, py


def load_stnet_c_weights(header_path: str | Path) -> dict[str, Any]:
    """Parse deployed C weights from `stnet_weights.h` for bit-accurate policy emulation."""
    text = Path(header_path).read_text(encoding="utf-8")

    def _def_float(name: str) -> float:
        m = re.search(rf"#define\s+{name}\s+\(([^)]+)f\)", text)
        if not m:
            raise ValueError(f"Missing {name} in {header_path}")
        return float(m.group(1))

    def _def_int(name: str) -> int:
        m = re.search(rf"#define\s+{name}\s+\(?(\d+)\)?", text)
        if not m:
            raise ValueError(f"Missing {name} in {header_path}")
        return int(m.group(1))

    def _arr_f32(name: str) -> np.ndarray:
        m = re.search(rf"static const float {name}\[\d+\]\s*=\s*\{{([^}}]+)\}};", text, re.S)
        if not m:
            raise ValueError(f"Missing array {name} in {header_path}")
        vals = [float(tok.rstrip("f")) for tok in re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?f", m.group(1))]
        return np.asarray(vals, dtype=np.float32)

    vis_dim = _def_int("STNET_VIS_DIM")
    state_dim = _def_int("STNET_STATE_DIM")
    in_dim = _def_int("STNET_POL_IN_DIM")
    h1_dim = _def_int("STNET_POL_H1_DIM")
    h2_dim = _def_int("STNET_POL_H2_DIM")
    out_dim = _def_int("STNET_POL_OUT_DIM")

    out: dict[str, Any] = {
        "act7_scale": np.float32(_def_float("STNET_ACT7_SCALE")),
        "state_dim": state_dim,
        "vis_dim": vis_dim,
        "w0": _arr_f32("stnet_pol_w0").reshape(h1_dim, in_dim),
        "b0": _arr_f32("stnet_pol_b0"),
        "w1": _arr_f32("stnet_pol_w1").reshape(h2_dim, h1_dim),
        "b1": _arr_f32("stnet_pol_b1"),
        "w2": _arr_f32("stnet_pol_w2").reshape(out_dim, h2_dim),
        "b2": _arr_f32("stnet_pol_b2"),
    }
    if vis_dim > 0:
        vis_in = _def_int("STNET_VIS_IN_DIM")
        out["vp_w"] = _arr_f32("stnet_vp_w").reshape(vis_dim, vis_in)
        out["vp_b"] = _arr_f32("stnet_vp_b")
    return out


def compute_stnet_c_vis_feats(c_weights: dict[str, Any], l7_sum: np.ndarray) -> np.ndarray | None:
    """Compute quantized GAP-fusion visual features matching `stnet_compute_vis_feat`."""
    if c_weights["vis_dim"] <= 0:
        return None
    scale = np.float32(c_weights["act7_scale"] / np.float32(15.0))
    scaled = l7_sum.astype(np.float32) * scale
    vis = scaled @ c_weights["vp_w"].T + c_weights["vp_b"][None, :]
    return np.maximum(vis, np.float32(0.0))


def eval_stnet_c_policy(c_weights: dict[str, Any], state9: np.ndarray, vis_feat: np.ndarray | None) -> int:
    """Evaluate deployed `stnet_eval_policy` MLP on a single state9 + vis_feat vector."""
    s = state9.astype(np.float32)
    in_vec = np.concatenate([s, vis_feat.astype(np.float32)], axis=0) if vis_feat is not None else s
    h1 = np.maximum(c_weights["w0"] @ in_vec + c_weights["b0"], np.float32(0.0))
    h2 = np.maximum(c_weights["w1"] @ h1 + c_weights["b1"], np.float32(0.0))
    q = c_weights["w2"] @ h2 + c_weights["b2"]
    return 1 if float(q[1]) > float(q[0]) else 0



def _safe_corr(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 2 or float(np.std(a)) < 1e-9 or float(np.std(b)) < 1e-9:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def evaluate_dory_hex_dataset(
    dory_dir: str | Path,
    images_u8: np.ndarray,
    targets_4: np.ndarray,
    head_mode: str | None = None,
    batch_size: int = 64,
) -> dict[str, float]:
    """Evaluate exact DORY integer inference over (N, 96, 160) uint8 frames."""
    ddir = Path(dory_dir)
    eps, parsed_mode = parse_network_c_metadata(ddir / "src/network.c")
    eff_mode = parsed_mode if head_mode is None else str(head_mode)
    conv_layers, w8, b8 = _load_hex_layers(ddir)

    imgs = np.asarray(images_u8, dtype=np.uint8)
    tgts = np.asarray(targets_4, dtype=np.float32)
    n = len(imgs)
    if n == 0:
        return {k: float("nan") for k in ("mae_x", "mae_y", "mae_xy", "mae_z", "mae_phi_deg", "edge_mae_y", "far_mae_x", "corr_x", "corr_y", "n")}

    preds = np.empty((n, 4), dtype=np.float32)
    for start in range(0, n, batch_size):
        end = min(n, start + batch_size)
        x = imgs[start:end].reshape(end - start, 96, 160, 1)
        x = _conv_bn_relu_batch(x, conv_layers[0])
        x = _maxpool2x2_batch(x)
        for layer in conv_layers[1:]:
            x = _conv_bn_relu_batch(x, layer)
        in_flat = x.reshape(end - start, 1920).astype(np.int32)
        out_i32 = (in_flat @ w8.T + b8[None, :]).astype(np.int32)
        raw_f32 = (out_i32.astype(np.float64) * eps[None, :]).astype(np.float32)
        if eff_mode == "unorm":
            raw_f32[:, 1] = -raw_f32[:, 1] * raw_f32[:, 0]
        elif eff_mode != "direct":
            raise ValueError(f"Unsupported head_mode '{eff_mode}'")
        preds[start:end] = raw_f32

    px, py, pz, pphi = preds[:, 0], preds[:, 1], preds[:, 2], preds[:, 3]
    gx, gy, gz, gphi = tgts[:, 0], tgts[:, 1], tgts[:, 2], tgts[:, 3]

    err_x = np.abs(px - gx)
    err_y = np.abs(py - gy)
    err_xy = np.hypot(px - gx, py - gy)
    err_phi = np.abs(np.arctan2(np.sin(pphi - gphi), np.cos(pphi - gphi))) * (180.0 / math.pi)
    edge_mask = np.abs(gy) >= 0.4
    far_mask = gx >= 1.8

    return {
        "n": float(n),
        "mae_x": float(np.mean(err_x)),
        "mae_y": float(np.mean(err_y)),
        "mae_xy": float(np.mean(err_xy)),
        "mae_z": float(np.mean(np.abs(pz - gz))),
        "mae_phi_deg": float(np.mean(err_phi)),
        "edge_mae_y": float(np.mean(err_y[edge_mask])) if np.any(edge_mask) else float("nan"),
        "far_mae_x": float(np.mean(err_x[far_mask])) if np.any(far_mask) else float("nan"),
        "corr_x": _safe_corr(px, gx),
        "corr_y": _safe_corr(py, gy),
    }


def quantize_backbone_to_dory_160x32(
    model: STnetBackbone,
    act_alphas: dict[str, float],
    out_shift: int = 24,
) -> dict[str, Any]:
    """Quantize a STnetBackbone(160x32) model into exact DORY .hex buffers + network_out_eps."""
    if (model.h, model.w, model.c, model.layer3_stride, model.out_dim) != (96, 160, 32, (2, 2), 4):
        raise ValueError(
            "Pure-Python DORY exporter supports 160x32 4-output models (h=96, w=160, c=32, stride=(2,2)); "
            f"got h={model.h}, w={model.w}, c={model.c}, stride={model.layer3_stride}, out_dim={model.out_dim}."
        )
    if model.head_mode not in ("unorm", "direct"):
        raise ValueError(f"Unsupported head_mode '{model.head_mode}' for 4-output DORY export")

    eps_in = 1.0  # Raw uint8 Himax input pixels [0, 255]
    hex_blobs: dict[str, bytes] = {}
    scale_shift = float(1 << int(out_shift))
    round_bias = float(1 << (int(out_shift) - 1))

    with torch.no_grad():
        for _, fname, conv_path, bn_path, act_key, cin, cout, ksize, _, _, layer_shift in DORY_CONV_SPECS:
            if layer_shift != out_shift:
                raise ValueError(f"Expected out_shift={out_shift} for {fname}, got {layer_shift}")
            conv = _get_attr_path(model, conv_path)
            bn = _get_attr_path(model, bn_path)

            w_nchw = conv.weight.detach().cpu().numpy().astype(np.float64)
            if w_nchw.shape != (cout, cin, ksize, ksize):
                raise ValueError(f"{conv_path} weight shape mismatch: {w_nchw.shape}")

            # Per-output-channel symmetric int8 weights
            max_abs = np.max(np.abs(w_nchw), axis=(1, 2, 3))
            s_w = np.maximum(max_abs / 127.0, 1e-8)
            w_q_nchw = np.clip(np.rint(w_nchw / s_w[:, None, None, None]), -127.0, 127.0).astype(np.int8)
            w_q_nhwc = np.ascontiguousarray(w_q_nchw.transpose(0, 2, 3, 1))  # (Cout, kH, kW, Cin)

            gamma = bn.weight.detach().cpu().numpy().astype(np.float64) if bn.weight is not None else np.ones(cout)
            beta = bn.bias.detach().cpu().numpy().astype(np.float64) if bn.bias is not None else np.zeros(cout)
            r_mean = bn.running_mean.detach().cpu().numpy().astype(np.float64)
            r_var = bn.running_var.detach().cpu().numpy().astype(np.float64)
            bn_scale = gamma / np.sqrt(np.maximum(r_var, 0.0) + float(bn.eps))

            a_coef = bn_scale * eps_in * s_w
            b_coef = beta - bn_scale * r_mean
            eps_out = max(float(act_alphas[act_key]), 1e-6) / 255.0

            k_i64 = np.rint((a_coef / eps_out) * scale_shift).astype(np.int64)
            lam_i64 = np.rint((b_coef / eps_out) * scale_shift + round_bias).astype(np.int64)
            if not (np.all(np.abs(k_i64) < (1 << 50)) and np.all(np.abs(lam_i64) < (1 << 58))):
                raise OverflowError(f"BN requantization parameter overflow in {fname}")

            blob = w_q_nhwc.tobytes() + k_i64.astype("<i8").tobytes() + lam_i64.astype("<i8").tobytes()
            hex_blobs[fname] = blob
            eps_in = eps_out

        # Layer 8 FC: convert NCHW flatten (4, 128, 3, 5) -> DORY HWC flatten (4, 3, 5, 128)
        w_fc_nchw = model.fc.weight.detach().cpu().numpy().astype(np.float64).reshape(4, 128, 3, 5)
        w_fc_hwc = np.ascontiguousarray(w_fc_nchw.transpose(0, 2, 3, 1)).reshape(4, 1920)
        b_fc = (
            model.fc.bias.detach().cpu().numpy().astype(np.float64)
            if model.fc.bias is not None
            else np.zeros(4, dtype=np.float64)
        )

        w_fc_max = np.max(np.abs(w_fc_hwc), axis=1)
        s_fc = np.maximum.reduce([w_fc_max / 127.0, np.abs(b_fc) / (eps_in * 1e9), np.full(4, 1e-8)])
        w_fc_q = np.clip(np.rint(w_fc_hwc / s_fc[:, None]), -127.0, 127.0).astype(np.int8)
        network_out_eps = (eps_in * s_fc).astype(np.float64)
        b_fc_q = np.rint(b_fc / network_out_eps).astype("<i4")
        hex_blobs["layer8_FullyConnected_weights.hex"] = np.ascontiguousarray(w_fc_q).tobytes() + b_fc_q.tobytes()

    total_bytes = sum(len(v) for v in hex_blobs.values())
    if total_bytes != FLASH_WEIGHTS_SIZE_160X32:
        raise AssertionError(f"Expected {FLASH_WEIGHTS_SIZE_160X32} weight bytes, got {total_bytes}")

    return {
        "hex_blobs": hex_blobs,
        "network_out_eps": network_out_eps,
        "head_mode": model.head_mode,
        "total_weight_bytes": total_bytes,
    }


def _patch_network_c(network_c_path: Path, network_out_eps: np.ndarray, head_mode: str) -> None:
    text = network_c_path.read_text(encoding="utf-8")
    eps_block = (
        "static float network_out_eps[NETWORK_OUTPUT_COUNT] = {\n  "
        + ", ".join(f"{float(v):.16e}f" for v in network_out_eps)
        + "\n};"
    )
    text, n_eps = re.subn(
        r"static float network_out_eps\[NETWORK_OUTPUT_COUNT\]\s*=\s*\{[^}]*\};",
        eps_block,
        text,
    )
    if n_eps != 1:
        raise RuntimeError(f"Failed to patch network_out_eps in {network_c_path} (matches={n_eps})")

    if head_mode == "unorm":
        dequant_block = (
            "#define GAP8_STNET_HEAD_UNORM 1\n"
            "void network_dequantize_output(const NETWORK_OUTPUT_TYPE *l2_output, float *l2_output_f32) {\n"
            "  for (int i = 0; i < NETWORK_OUTPUT_COUNT; i++) {\n"
            "    l2_output_f32[i] = l2_output[i] * network_out_eps[i];\n"
            "  }\n"
            "  l2_output_f32[1] = -l2_output_f32[1] * l2_output_f32[0];\n"
            "}"
        )
    else:
        dequant_block = (
            "void network_dequantize_output(const NETWORK_OUTPUT_TYPE *l2_output, float *l2_output_f32) {\n"
            "  for (int i = 0; i < NETWORK_OUTPUT_COUNT; i++) {\n"
            "    l2_output_f32[i] = l2_output[i] * network_out_eps[i];\n"
            "  }\n"
            "}"
        )

    # Strip any prior #define GAP8_STNET_HEAD_UNORM before replacing function
    text = re.sub(r"#define GAP8_STNET_HEAD_UNORM[^\n]*\n", "", text)
    text, n_deq = re.subn(
        r"void network_dequantize_output\([^)]*\)\s*\{(?:[^{}]|\{[^{}]*\})*\}",
        dequant_block,
        text,
    )
    if n_deq != 1:
        raise RuntimeError(f"Failed to patch network_dequantize_output in {network_c_path} (matches={n_deq})")

    network_c_path.write_text(text, encoding="utf-8")


def _patch_network_h(
    network_h_path: Path,
    weights_cs: list[int],
    act_in_cs: list[int],
    act_out_cs: list[int],
) -> None:
    text = network_h_path.read_text(encoding="utf-8")

    w_str = "static int weights_checksum[9] = {" + ", ".join(str(int(v)) for v in weights_cs) + "};"
    text, n_w = re.subn(r"static int weights_checksum\[9\]\s*=\s*\{[^}]*\};", w_str, text)
    if n_w != 1:
        raise RuntimeError(f"Failed to patch weights_checksum in {network_h_path} (matches={n_w})")

    ain_lines = "\n".join(f"  {{  {int(v)}  }}" + ("," if i < 8 else "") for i, v in enumerate(act_in_cs))
    ain_str = f"static int activations_checksum[9][1] = {{\n{ain_lines}\n}};"
    text, n_ain = re.subn(
        r"static int activations_checksum\[9\]\[1\]\s*=\s*\{.*?\};",
        ain_str,
        text,
        flags=re.DOTALL,
    )
    if n_ain != 1:
        raise RuntimeError(f"Failed to patch activations_checksum in {network_h_path} (matches={n_ain})")

    aout_lines = "\n".join(f"  {{  {int(v)}  }}" + ("," if i < 8 else "") for i, v in enumerate(act_out_cs))
    aout_str = f"static int activations_out_checksum[9][1] = {{\n{aout_lines}\n}};"
    text, n_aout = re.subn(
        r"static int activations_out_checksum\[9\]\[1\]\s*=\s*\{.*?\};",
        aout_str,
        text,
        flags=re.DOTALL,
    )
    if n_aout != 1:
        raise RuntimeError(f"Failed to patch activations_out_checksum in {network_h_path} (matches={n_aout})")

    network_h_path.write_text(text, encoding="utf-8")


def export_gap8_dory_160x32(
    model: STnetBackbone,
    act_alphas: dict[str, float],
    out_dir: str | Path,
    golden_input_u8: np.ndarray | None = None,
    template_dir: str | Path | None = None,
    out_shift: int = 24,
) -> dict[str, Any]:
    """Export a complete flashable DORY C + .hex network folder for firmware/gap8_streamer."""
    tmpl = Path(template_dir) if template_dir is not None else DEFAULT_DORY_TEMPLATE_DIR
    if not tmpl.exists():
        raise FileNotFoundError(f"DORY template network not found: {tmpl}")

    dest = Path(out_dir)
    quant = quantize_backbone_to_dory_160x32(model, act_alphas, out_shift=out_shift)

    in_place = dest.resolve() == tmpl.resolve()
    with tempfile.TemporaryDirectory() as tmp_str:
        src_tmpl = tmpl
        if in_place:
            staged = Path(tmp_str) / "template"
            for sub in ("inc", "src", "example"):
                if (tmpl / sub).exists():
                    shutil.copytree(tmpl / sub, staged / sub)
            shutil.copy2(tmpl / "network.mk", staged / "network.mk")
            if (tmpl / "hex/inputs.hex").exists():
                (staged / "hex").mkdir(parents=True, exist_ok=True)
                shutil.copy2(tmpl / "hex/inputs.hex", staged / "hex/inputs.hex")
            src_tmpl = staged

        if dest.exists():
            shutil.rmtree(dest)
        dest.mkdir(parents=True, exist_ok=True)

        for sub in ("inc", "src", "example"):
            if (src_tmpl / sub).exists():
                shutil.copytree(src_tmpl / sub, dest / sub)
        shutil.copy2(src_tmpl / "network.mk", dest / "network.mk")

        hex_dest = dest / "hex"
        hex_dest.mkdir(parents=True, exist_ok=True)
        for fname, blob in quant["hex_blobs"].items():
            (hex_dest / fname).write_bytes(blob)

        if golden_input_u8 is not None:
            arr = np.asarray(golden_input_u8, dtype=np.uint8)
            if arr.shape != (96, 160):
                raise ValueError(f"golden_input_u8 must have shape (96, 160), got {arr.shape}")
            (hex_dest / "inputs.hex").write_bytes(np.ascontiguousarray(arr).tobytes())
        else:
            shutil.copy2(src_tmpl / "hex/inputs.hex", hex_dest / "inputs.hex")

    _patch_network_c(dest / "src/network.c", quant["network_out_eps"], model.head_mode)

    emu = run_dory_hex_emulator(dest)
    _patch_network_h(
        dest / "inc/network.h",
        weights_cs=emu["weights_checksum"],
        act_in_cs=emu["activations_checksum"],
        act_out_cs=emu["activations_out_checksum"],
    )

    # Compare golden input against PyTorch FP32
    golden_u8 = np.frombuffer((hex_dest / "inputs.hex").read_bytes(), dtype=np.uint8).reshape(96, 160)
    was_training = model.training
    model.eval()
    try:
        with torch.inference_mode():
            dev = next(model.parameters()).device
            t_in = torch.from_numpy(golden_u8.astype(np.float32)).unsqueeze(0).unsqueeze(0).to(dev)
            fp32_raw = model(t_in)[0].cpu().numpy()
    finally:
        model.train(was_training)

    fx, fy, fz, fphi = decode_pose_outputs(fp32_raw, head_mode=model.head_mode)
    fp32_pose = (float(fx), float(fy), float(fz), wrap_angle_rad(float(fphi)))
    dory_pose = tuple(float(v) for v in emu["decoded_pose"])
    dory_pose_wrapped = (dory_pose[0], dory_pose[1], dory_pose[2], wrap_angle_rad(dory_pose[3]))
    max_abs_diff = float(
        max(
            abs(fp32_pose[0] - dory_pose_wrapped[0]),
            abs(fp32_pose[1] - dory_pose_wrapped[1]),
            abs(fp32_pose[2] - dory_pose_wrapped[2]),
            abs(wrap_angle_rad(fp32_pose[3] - dory_pose_wrapped[3])),
        )
    )

    summary = {
        "out_dir": str(dest),
        "head_mode": model.head_mode,
        "total_weight_bytes": int(quant["total_weight_bytes"]),
        "network_out_eps": [float(v) for v in quant["network_out_eps"]],
        "fp32_golden_pose": list(fp32_pose),
        "dory_golden_pose": list(dory_pose),
        "max_abs_diff_vs_fp32": max_abs_diff,
        "weights_checksum": emu["weights_checksum"],
        "activations_checksum": emu["activations_checksum"],
        "activations_out_checksum": emu["activations_out_checksum"],
    }
    (dest / "export_meta.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary
