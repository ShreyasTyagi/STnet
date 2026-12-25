#!/usr/bin/env python3
"""Export a trained STnetBackbone (160x32) checkpoint to flashable DORY C + .hex files."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from offload.models.dory_export import export_gap8_dory_160x32
from offload.models.stnet_backbone import (
    STnetBackbone,
    _extract_state_dict,
    _infer_config_from_state_dict,
    calibrate_act_alphas,
    preprocess_frame_for_gap8,
)


def _calibrate_from_session_or_synthetic(
    model: STnetBackbone,
    calib_session: str | None,
) -> tuple[dict[str, float], np.ndarray | None]:
    imgs: list[np.ndarray] = []
    if calib_session:
        root = Path(calib_session)
        pngs = sorted(root.glob("frames_raw/*.png"))
        if not pngs:
            pngs = sorted(root.glob("**/frames_raw/*.png"))
        for p in pngs[:256]:
            im = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
            if im is None:
                continue
            proc = preprocess_frame_for_gap8(im, target_h=96, target_w=160)
            imgs.append(np.clip(np.rint(proc), 0.0, 255.0).astype(np.uint8))

    if not imgs:
        print("[WARN] Checkpoint lacks act_alphas and no --calib-session frames found; using synthetic calibration.")
        rng = np.random.default_rng(42)
        arr = rng.uniform(0.0, 220.0, size=(32, 96, 160)).astype(np.float32)
        golden = None
    else:
        arr = np.stack(imgs).astype(np.float32)
        golden = imgs[0]

    tensor = torch.from_numpy(arr).unsqueeze(1)
    loader = DataLoader(TensorDataset(tensor), batch_size=32, shuffle=False)
    alphas = calibrate_act_alphas(model, loader, device="cpu")
    return alphas, golden


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", required=True, help="Trained STnetBackbone checkpoint (.pt)")
    parser.add_argument(
        "--out-dir",
        required=True,
        help="Destination DORY network dir (e.g. firmware/gap8_streamer/networks/gap8_backbone_ae1)",
    )
    parser.add_argument(
        "--calib-session",
        default=None,
        help="Optional session directory with frames_raw/*.png if checkpoint lacks act_alphas",
    )
    parser.add_argument(
        "--head-mode",
        choices=["unorm", "direct"],
        default=None,
        help="Optional head_mode override (defaults to checkpoint metadata or 'direct')",
    )
    parser.add_argument(
        "--golden-image",
        default=None,
        help="Optional grayscale image path to write into hex/inputs.hex for verification",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    ckpt_path = Path(args.model_path)
    if not ckpt_path.exists():
        raise SystemExit(f"Checkpoint not found: {ckpt_path}")

    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    sd = _extract_state_dict(ckpt)
    meta = ckpt if isinstance(ckpt, dict) else {}

    config_name = str(meta.get("config_name") or _infer_config_from_state_dict(sd))
    if config_name != "160x32":
        raise SystemExit(f"DORY C/.hex exporter requires config 160x32, got {config_name}")

    head_mode = str(args.head_mode or meta.get("head_mode") or "direct")
    model = STnetBackbone.from_config("160x32", head_mode=head_mode, dropout=0.0)
    model.load_state_dict(sd, strict=True)
    model.eval()

    act_alphas = meta.get("act_alphas")
    golden_u8: np.ndarray | None = None
    if not isinstance(act_alphas, dict):
        act_alphas, golden_u8 = _calibrate_from_session_or_synthetic(model, args.calib_session)

    if args.golden_image:
        im = cv2.imread(str(args.golden_image), cv2.IMREAD_GRAYSCALE)
        if im is None:
            raise SystemExit(f"Could not read --golden-image: {args.golden_image}")
        proc = preprocess_frame_for_gap8(im, target_h=96, target_w=160)
        golden_u8 = np.clip(np.rint(proc), 0.0, 255.0).astype(np.uint8)

    out_dir = Path(args.out_dir)
    summary = export_gap8_dory_160x32(
        model=model,
        act_alphas=act_alphas,
        out_dir=out_dir,
        golden_input_u8=golden_u8,
    )

    fp32_pose = [round(v, 4) for v in summary["fp32_golden_pose"]]
    dory_pose = [round(v, 4) for v in summary["dory_golden_pose"]]
    print(f"[dory] Exported {summary['total_weight_bytes']} bytes -> {out_dir}")
    print(f"[dory] head_mode={summary['head_mode']} | golden max_abs_diff_vs_fp32={summary['max_abs_diff_vs_fp32']:.5f}")
    print(f"[dory] FP32 golden pose:     {fp32_pose}")
    print(f"[dory] DORY-HEX golden pose: {dory_pose}")
    print(f"\nBuild & flash with:\n  NETWORK_NAME={out_dir.name} HIMAX_AE=1 ./scripts/build_flash_gap8_streamer.sh build")


if __name__ == "__main__":
    main()
