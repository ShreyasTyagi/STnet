"""Tests for clothing-invariant augmentations and hybrid pseudo-label distillation loader."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from train_resnet18_fallback import (  # noqa: E402
    _load_pseudo_labeled_sessions,
    apply_clothing_invariant_augment,
)


def test_apply_clothing_invariant_augment_shape_and_bounds() -> None:
    rng = np.random.default_rng(7)
    img = np.full((96, 160), 80.0, dtype=np.float32)
    for _ in range(10):
        out = apply_clothing_invariant_augment(img, rng=rng)
        assert out.shape == (96, 160)
        assert float(out.min()) >= 0.0
        assert float(out.max()) <= 255.0


def test_load_pseudo_labeled_sessions_filters_confidence_and_range(tmp_path: Path) -> None:
    sdir = tmp_path / "sess" / "clip"
    raw_dir = sdir / "frames_raw"
    raw_dir.mkdir(parents=True)

    rows = []
    for seq, (det, score, sx, sy) in enumerate(
        [
            (1, 0.80, 1.5, 0.1),   # keep
            (1, 0.15, 1.6, 0.0),   # drop: low score < 0.30
            (0, 0.90, 1.7, 0.0),   # drop: not detected
            (1, 0.85, 8.5, 0.0),   # drop: out of indoor range
            (1, 0.65, 2.2, -0.3),  # keep
        ]
    ):
        Image.fromarray(np.full((160, 160), 5 + seq, dtype=np.uint8), mode="L").save(raw_dir / f"{seq:05d}.png")
        rows.append(
            {
                "seq": seq,
                "srv_detected": det,
                "score": score,
                "srv_x": sx,
                "srv_y": sy,
                "srv_z": 0.4,
                "srv_phi": 0.2,
            }
        )
    pd.DataFrame(rows).to_csv(sdir / "unified_full_160x160.csv", index=False)

    imgs_crop, tgts_crop = _load_pseudo_labeled_sessions(tmp_path, min_score=0.30, crop_top=True)
    assert imgs_crop.shape == (2, 96, 160)
    assert tgts_crop.shape == (2, 4)
    assert np.allclose(tgts_crop[:, 0], [1.5, 2.2])

    imgs_full, _ = _load_pseudo_labeled_sessions(tmp_path, min_score=0.30, crop_top=False)
    assert imgs_full.shape == (2, 160, 160)
