"""Tests for pure-Python DORY C/.hex exporter and bit-exact integer emulator."""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from export_gap8_dory import main as export_dory_main  # noqa: E402
from offload.models.dory_export import (
    DEFAULT_DORY_TEMPLATE_DIR,
    DORY_CONV_SPECS,
    FLASH_WEIGHTS_SIZE_160X32,
    export_gap8_dory_160x32,
    parse_network_h_checksums,
    run_dory_hex_emulator,
)
from offload.models.stnet_backbone import (
    STnetBackbone,
    calibrate_act_alphas,
    decode_pose_outputs,
    load_backbone_weights,
)
from train_stnet_backbone import main as train_main  # noqa: E402


PRETRAINED_BACKBONE_160X32 = Path("models/stnet_backbone.pt")


def test_dory_emulator_matches_stnet_bit_exact() -> None:
    emu = run_dory_hex_emulator(DEFAULT_DORY_TEMPLATE_DIR)
    hdr = parse_network_h_checksums(DEFAULT_DORY_TEMPLATE_DIR / "inc/network.h")
    meta = json.loads((DEFAULT_DORY_TEMPLATE_DIR / "export_meta.json").read_text(encoding="utf-8"))

    assert emu["weights_checksum"] == hdr["weights_checksum"]
    assert emu["activations_checksum"] == hdr["activations_checksum"]
    assert emu["activations_out_checksum"] == hdr["activations_out_checksum"]
    assert np.allclose(emu["decoded_pose"], meta["dory_golden_pose"], atol=1e-6)


def _make_calibrated_160x32(head_mode: str) -> tuple[STnetBackbone, dict[str, float], np.ndarray]:
    torch.manual_seed(11)
    model = STnetBackbone.from_config("160x32", head_mode=head_mode, dropout=0.0)
    if PRETRAINED_BACKBONE_160X32.exists():
        load_backbone_weights(model, PRETRAINED_BACKBONE_160X32, load_fc_if_matching=False)
    with torch.no_grad():
        model.fc.weight.normal_(0.0, 0.01)
        model.fc.bias.copy_(torch.tensor([1.6, 0.12, 0.35, -0.15], dtype=torch.float32))
    model.eval()

    rng = np.random.default_rng(17)
    imgs_u8 = rng.integers(15, 220, size=(16, 96, 160), dtype=np.uint8)
    tensor = torch.from_numpy(imgs_u8.astype(np.float32)).unsqueeze(1)
    alphas = calibrate_act_alphas(model, DataLoader(TensorDataset(tensor), batch_size=8), device="cpu")
    return model, alphas, imgs_u8


def test_export_gap8_dory_160x32_unorm_parity_and_checksums(tmp_path: Path) -> None:
    model, alphas, imgs_u8 = _make_calibrated_160x32(head_mode="unorm")
    out_dir = tmp_path / "net_unorm"
    summary = export_gap8_dory_160x32(model, alphas, out_dir, golden_input_u8=imgs_u8[0])

    hex_dir = out_dir / "hex"
    total_w = sum((hex_dir / spec[1]).stat().st_size for spec in DORY_CONV_SPECS) + (
        hex_dir / "layer8_FullyConnected_weights.hex"
    ).stat().st_size
    assert total_w == FLASH_WEIGHTS_SIZE_160X32
    assert (hex_dir / "inputs.hex").stat().st_size == 96 * 160

    emu = run_dory_hex_emulator(out_dir)
    hdr = parse_network_h_checksums(out_dir / "inc/network.h")
    assert emu["weights_checksum"] == hdr["weights_checksum"]
    assert emu["activations_checksum"] == hdr["activations_checksum"]
    assert emu["activations_out_checksum"] == hdr["activations_out_checksum"]

    net_c = (out_dir / "src/network.c").read_text(encoding="utf-8")
    assert net_c.count("{") == net_c.count("}")
    assert "GAP8_STNET_HEAD_UNORM" in net_c
    assert "l2_output_f32[1] = -l2_output_f32[1] * l2_output_f32[0];" in net_c
    assert summary["max_abs_diff_vs_fp32"] < 0.08

    with torch.inference_mode():
        fp_raw = model(torch.from_numpy(imgs_u8.astype(np.float32)).unsqueeze(1)).numpy()
    fx, fy, fz, fphi = decode_pose_outputs(fp_raw, head_mode="unorm")

    max_diff = 0.0
    for idx in range(len(imgs_u8)):
        dx, dy, dz, dphi = run_dory_hex_emulator(out_dir, input_u8=imgs_u8[idx])["decoded_pose"]
        max_diff = max(
            max_diff,
            abs(dx - float(fx[idx])),
            abs(dy - float(fy[idx])),
            abs(dz - float(fz[idx])),
            abs(dphi - float(fphi[idx])),
        )
    assert max_diff < 0.08


def test_export_gap8_dory_160x32_direct_mode(tmp_path: Path) -> None:
    model, alphas, imgs_u8 = _make_calibrated_160x32(head_mode="direct")
    out_dir = tmp_path / "net_direct"
    summary = export_gap8_dory_160x32(model, alphas, out_dir, golden_input_u8=imgs_u8[0])

    net_c = (out_dir / "src/network.c").read_text(encoding="utf-8")
    assert "GAP8_STNET_HEAD_UNORM" not in net_c
    assert summary["head_mode"] == "direct"
    assert summary["max_abs_diff_vs_fp32"] < 0.08


def test_train_cli_with_export_dory_dir_and_standalone_exporter(tmp_path: Path) -> None:
    sdir = tmp_path / "sess" / "clip1"
    raw_dir = sdir / "frames_raw"
    raw_dir.mkdir(parents=True)

    rows = []
    for seq in range(30):
        img = np.full((160, 160), 70 + (seq % 15), dtype=np.uint8)
        u_px = 45 + (seq * 2) % 70
        img[20:70, max(0, u_px - 6) : min(160, u_px + 6)] = 190
        Image.fromarray(img, mode="L").save(raw_dir / f"{seq:05d}.png")
        x_m = 1.1 + 0.03 * seq
        y_m = -((u_px - 79.5) / 91.67) * x_m
        rows.append(
            {
                "seq": seq,
                "srv_detected": 1,
                "score": 0.90,
                "srv_x": x_m,
                "srv_y": y_m,
                "srv_z": 0.35,
                "srv_phi": 0.05,
            }
        )
    pd.DataFrame(rows).to_csv(sdir / "unified_full_160x160.csv", index=False)

    out_ckpt = tmp_path / "model.pt"
    dory_train_dir = tmp_path / "dory_from_train"
    argv = [
        "--session-dir",
        str(sdir),
        "--config",
        "160x32",
        "--head-mode",
        "unorm",
        "--epochs",
        "2",
        "--qat-epochs",
        "1",
        "--batch-size",
        "16",
        "--threads",
        "2",
        "--out",
        str(out_ckpt),
        "--export-dory-dir",
        str(dory_train_dir),
    ]
    if PRETRAINED_BACKBONE_160X32.exists():
        argv.extend(["--init-from", str(PRETRAINED_BACKBONE_160X32)])
    train_main(argv)

    metrics = json.loads(out_ckpt.with_name("model_metrics.json").read_text(encoding="utf-8"))
    assert metrics["dory_metrics"] is not None
    assert math.isfinite(metrics["dory_metrics"]["mae_xy"])

    dory_cli_dir = tmp_path / "dory_from_cli"
    export_dory_main(
        [
            "--model-path",
            str(out_ckpt),
            "--out-dir",
            str(dory_cli_dir),
            "--golden-image",
            str(raw_dir / "00029.png"),
        ]
    )

    for ddir in (dory_train_dir, dory_cli_dir):
        meta = json.loads((ddir / "export_meta.json").read_text(encoding="utf-8"))
        assert meta["total_weight_bytes"] == FLASH_WEIGHTS_SIZE_160X32
        emu = run_dory_hex_emulator(ddir)
        hdr = parse_network_h_checksums(ddir / "inc/network.h")
        assert emu["weights_checksum"] == hdr["weights_checksum"]
        assert emu["activations_checksum"] == hdr["activations_checksum"]
        assert emu["activations_out_checksum"] == hdr["activations_out_checksum"]
