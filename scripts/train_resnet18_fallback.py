#!/usr/bin/env python3
"""Yellow-light fallback trainer: ResNet-18 on IDSIA Himax grayscale dataset + static calibration clips."""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import pickle
from typing import Any

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, random_split

from offload.geometry import crop_top_96, enhance_grayscale
from offload.models.resnet18_runner import ResNet18Frontnet


def apply_clothing_invariant_augment(
    img: np.ndarray,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Apply clothing-invariant pattern, polarity, cutout, and low-light Reinhard augmentations."""
    if rng is None:
        rng = np.random.default_rng()
    out = np.asarray(img, dtype=np.float32).copy()
    if out.ndim != 2:
        raise ValueError(f"Expected 2D grayscale image, got shape {out.shape}")
    h, w = out.shape

    # 1. Synthetic striped / patterned clothing patches (simulates disruptive camo shirts)
    if rng.random() < 0.70:
        ph = int(rng.integers(max(12, h // 4), max(16, int(0.65 * h))))
        pw = int(rng.integers(max(10, w // 6), max(14, int(0.38 * w))))
        y0 = int(rng.integers(0, max(1, h - ph + 1)))
        x0 = int(rng.integers(0, max(1, w - pw + 1)))
        patch = out[y0 : y0 + ph, x0 : x0 + pw]
        n_stripes = int(rng.integers(2, 7))
        orient = int(rng.integers(0, 3))  # 0=horizontal, 1=vertical, 2=diagonal
        yy, xx = np.mgrid[0:ph, 0:pw]
        if orient == 0:
            coord = yy / max(1.0, float(ph))
        elif orient == 1:
            coord = xx / max(1.0, float(pw))
        else:
            coord = 0.6 * (yy / max(1.0, float(ph))) + 0.4 * (xx / max(1.0, float(pw)))
        bands = (np.floor(coord * n_stripes * 2.0) % 2) * 2.0 - 1.0
        amp = float(rng.uniform(35.0, 90.0))
        patch[:] = np.clip(patch + bands * amp, 0.0, 255.0)

    # 2. Local torso/patch contrast or polarity inversion
    if rng.random() < 0.35:
        ph = int(rng.integers(max(10, h // 5), max(14, int(0.45 * h))))
        pw = int(rng.integers(max(10, w // 6), max(14, int(0.32 * w))))
        y0 = int(rng.integers(0, max(1, h - ph + 1)))
        x0 = int(rng.integers(0, max(1, w - pw + 1)))
        patch = out[y0 : y0 + ph, x0 : x0 + pw]
        patch[:] = np.clip(255.0 - patch, 0.0, 255.0)

    # 3. Random rectangular cutout / occlusion
    if rng.random() < 0.35:
        ch = int(rng.integers(max(6, h // 10), max(8, h // 3)))
        cw = int(rng.integers(max(6, w // 10), max(8, w // 4)))
        y0 = int(rng.integers(0, max(1, h - ch + 1)))
        x0 = int(rng.integers(0, max(1, w - cw + 1)))
        fill = float(rng.uniform(10.0, 200.0))
        out[y0 : y0 + ch, x0 : x0 + cw] = fill

    # 4. Simulated Himax low-light shot/read noise + steady Reinhard curve
    if rng.random() < 0.50:
        scale_down = float(rng.uniform(0.05, 0.16))
        dark = np.clip(out * scale_down, 0.0, 40.0)
        noisy = rng.poisson(np.maximum(0.2, dark)).astype(np.float32) + rng.normal(0.0, 0.7, size=out.shape)
        out = enhance_grayscale(np.clip(noisy, 0.0, 255.0), mode="steady").astype(np.float32)

    return np.clip(out, 0.0, 255.0)


class HimaxPoseDataset(Dataset):
    def __init__(self, images: np.ndarray, targets: np.ndarray, augment: bool = False) -> None:
        # images: (N, H, W) uint8/float32, targets: (N, 4) -> (x, y, z, phi)
        self.images = images
        self.targets = targets.astype(np.float32)
        self.augment = augment
        self._rng = np.random.default_rng()

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        img = self.images[idx].astype(np.float32)
        x, y, z, phi = self.targets[idx]

        if self.augment:
            if self._rng.random() < 0.5:
                img = np.fliplr(img).copy()
                y = -y
                phi = -phi
            img = apply_clothing_invariant_augment(img, rng=self._rng)
            gain = float(self._rng.uniform(0.85, 1.15))
            bias = float(self._rng.uniform(-12.0, 12.0))
            img = np.clip(img * gain + bias, 0.0, 255.0)

        tensor = torch.from_numpy(img / 255.0).unsqueeze(0)
        tgt = torch.tensor([x, y, z, math.sin(phi), math.cos(phi)], dtype=torch.float32)
        return tensor, tgt


def _load_idsia_pickle(pickle_path: Path) -> tuple[np.ndarray, np.ndarray]:
    with pickle_path.open("rb") as fh:
        data: Any = pickle.load(fh)
    if isinstance(data, dict):
        imgs = np.asarray(data.get("x") if "x" in data else data.get("images"))
        ys = np.asarray(data.get("y") if "y" in data else data.get("targets"))
    elif isinstance(data, (tuple, list)) and len(data) >= 2:
        imgs = np.asarray(data[0])
        ys = np.asarray(data[1])
    else:
        raise ValueError(f"Unrecognized IDSIA pickle layout in {pickle_path}")
    if imgs.ndim == 4 and imgs.shape[1] == 1:
        imgs = imgs[:, 0]
    elif imgs.ndim == 4 and imgs.shape[-1] == 1:
        imgs = imgs[:, :, :, 0]
    return imgs, ys[:, :4]


def _load_static_sessions(static_root: Path, crop_top: bool = True) -> tuple[np.ndarray, np.ndarray]:
    imgs: list[np.ndarray] = []
    tgts: list[list[float]] = []
    for csv_path in sorted(static_root.glob("**/frames.csv")):
        sdir = csv_path.parent
        df = pd.read_csv(csv_path)
        for _, row in df.iterrows():
            if pd.isna(row.get("gt_x")) or pd.isna(row.get("gt_y")):
                continue
            im = cv2.imread(str(sdir / str(row["frame_file"])), cv2.IMREAD_GRAYSCALE)
            if im is None:
                continue
            if crop_top and im.shape[0] > 96:
                im = im[:96, :]
            phi = float(row["gt_phi"]) if pd.notna(row.get("gt_phi")) else 0.0
            imgs.append(im)
            tgts.append([float(row["gt_x"]), float(row["gt_y"]), 0.0, phi])
    if not imgs:
        return np.empty((0, 96, 160), dtype=np.uint8), np.empty((0, 4), dtype=np.float32)
    return np.stack(imgs), np.asarray(tgts, dtype=np.float32)


def _load_pseudo_labeled_sessions(
    pseudo_root: Path,
    min_score: float = 0.30,
    crop_top: bool = True,
    enhance_mode: str = "steady",
) -> tuple[np.ndarray, np.ndarray]:
    """Load high-confidence hybrid server detections (unified_full_160x160.csv) for distillation."""
    csvs = sorted(pseudo_root.glob("**/unified_full_160x160.csv"))
    if not csvs:
        csvs = sorted(pseudo_root.glob("**/unified_crop_160x96.csv"))

    imgs: list[np.ndarray] = []
    tgts: list[list[float]] = []
    for ucsv in csvs:
        sdir = ucsv.parent
        df = pd.read_csv(ucsv)
        file_map: dict[int, str] = {}
        fcsv = sdir / "frames.csv"
        if fcsv.exists():
            fdf = pd.read_csv(fcsv)
            if "seq" in fdf.columns and "frame_file" in fdf.columns:
                file_map = {int(r["seq"]): str(r["frame_file"]) for _, r in fdf.iterrows()}

        for _, row in df.iterrows():
            if int(row.get("srv_detected", 0)) != 1:
                continue
            sc = float(row.get("score", 0.0))
            if not math.isfinite(sc) or sc < min_score:
                continue
            sx = float(row.get("srv_x", float("nan")))
            sy = float(row.get("srv_y", float("nan")))
            sz = float(row.get("srv_z", 0.0)) if pd.notna(row.get("srv_z")) else 0.0
            sphi = float(row.get("srv_phi", 0.0)) if pd.notna(row.get("srv_phi")) else 0.0
            if not (math.isfinite(sx) and math.isfinite(sy) and 0.2 <= sx <= 6.0 and abs(sy) <= 4.0):
                continue

            seq = int(row["seq"])
            rel = file_map.get(seq, f"frames_raw/{seq:05d}.png")
            im = cv2.imread(str(sdir / rel), cv2.IMREAD_GRAYSCALE)
            if im is None:
                continue
            if enhance_mode and enhance_mode.lower() not in ("none", "raw", "nanocockpit"):
                im = enhance_grayscale(im, mode=enhance_mode)
            if crop_top and im.shape[0] > 96:
                im = crop_top_96(im)
            imgs.append(im)
            tgts.append([sx, sy, sz, sphi])

    if not imgs:
        h = 96 if crop_top else 160
        return np.empty((0, h, 160), dtype=np.uint8), np.empty((0, 4), dtype=np.float32)
    return np.stack(imgs), np.asarray(tgts, dtype=np.float32)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pickle", default=None, help="Path to IDSIA 160x96OthersTrainsetAug.pickle")
    parser.add_argument("--static-dir", default=None, help="Optional Part A static sessions folder to include")
    parser.add_argument(
        "--pseudo-session-dir",
        default=None,
        help="Optional session folder containing unified_*.csv hybrid server pseudo-labels for distillation",
    )
    parser.add_argument("--pseudo-min-score", type=float, default=0.30, help="Min server confidence for pseudo-labels")
    parser.add_argument("--full-frame", action="store_true", help="Keep full 160x160 on static/pseudo clips instead of top-96 crop")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--out", default="models/resnet18_fallback.pt")
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    img_parts: list[np.ndarray] = []
    tgt_parts: list[np.ndarray] = []

    if args.pickle:
        imgs_p, ys_p = _load_idsia_pickle(Path(args.pickle))
        img_parts.append(imgs_p)
        tgt_parts.append(ys_p)
        print(f"[data] Loaded {len(imgs_p)} frames from {args.pickle}")

    if args.static_dir:
        imgs_s, ys_s = _load_static_sessions(Path(args.static_dir), crop_top=not args.full_frame)
        if len(imgs_s) > 0:
            img_parts.append(imgs_s)
            tgt_parts.append(ys_s)
            print(f"[data] Loaded {len(imgs_s)} static frames from {args.static_dir}")

    if args.pseudo_session_dir:
        imgs_ps, ys_ps = _load_pseudo_labeled_sessions(
            Path(args.pseudo_session_dir),
            min_score=args.pseudo_min_score,
            crop_top=not args.full_frame,
        )
        if len(imgs_ps) > 0:
            img_parts.append(imgs_ps)
            tgt_parts.append(ys_ps)
            print(f"[data] Loaded {len(imgs_ps)} hybrid pseudo-labeled frames from {args.pseudo_session_dir}")

    if not img_parts:
        raise SystemExit("Provide --pickle, --static-dir, and/or --pseudo-session-dir with labeled frames.")

    images = np.concatenate(img_parts, axis=0)
    targets = np.concatenate(tgt_parts, axis=0)
    full_ds = HimaxPoseDataset(images, targets, augment=False)
    n_val = max(1, int(0.1 * len(full_ds)))
    n_train = len(full_ds) - n_val
    train_idx, val_idx = random_split(range(len(full_ds)), [n_train, n_val])

    train_ds = HimaxPoseDataset(images[list(train_idx)], targets[list(train_idx)], augment=True)
    val_ds = HimaxPoseDataset(images[list(val_idx)], targets[list(val_idx)], augment=False)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=2)

    model = ResNet18Frontnet(pretrained=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    loss_fn = nn.SmoothL1Loss()

    best_val = float("inf")
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        model.train()
        tr_loss = 0.0
        for bx, by in train_loader:
            opt.zero_grad()
            pred = model(bx)
            loss = loss_fn(pred, by)
            loss.backward()
            opt.step()
            tr_loss += float(loss.item()) * len(bx)
        tr_loss /= max(1, len(train_ds))

        model.eval()
        val_loss = 0.0
        with torch.inference_mode():
            for bx, by in val_loader:
                val_loss += float(loss_fn(model(bx), by).item()) * len(bx)
        val_loss /= max(1, len(val_ds))
        print(f"[epoch {epoch:02d}/{args.epochs}] train={tr_loss:.4f} val={val_loss:.4f}")

        if val_loss < best_val:
            best_val = val_loss
            torch.save({"model_state_dict": model.state_dict(), "norm_div": 255.0, "best_val": best_val}, out_path)

    print(f"[done] Best val loss {best_val:.4f} saved -> {out_path}")


if __name__ == "__main__":
    main()
