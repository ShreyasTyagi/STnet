"""Tests for GAP8-compatible PULP-Frontnet architecture, geometry-coupled y, QAT, and trainer."""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from PIL import Image
import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from offload.geometry import default_himax_intrinsics, wrap_angle_rad
from offload.models.gap8_frontnet import (
    FRONTNET_CONFIGS,
    RELU_ACT_KEYS,
    Gap8Frontnet,
    Gap8FrontnetRunner,
    calibrate_act_alphas,
    decode_frontnet_outputs,
    export_pulp_frontnet_checkpoint,
    forward_int8_sim,
    load_pulp_frontnet_backbone,
)
from train_gap8_frontnet import (  # noqa: E402
    ClipData,
    PairedClothingDataset,
    apply_clothing_invariant_v2,
    apply_horizontal_shift,
    apply_pinhole_zoom,
    compute_frontnet_loss,
    compute_xy_only_loss,
    load_distillation_sessions,
    load_idsia_pickle_clip,
    main as train_main,
    split_clips_chronologically,
    split_clips_train_val_test,
)


PRETRAINED_FRONTNET_160X32 = Path("/home/shreyastyagi/pulp-frontnet/PyTorch/Models/Frontnet160x32.pt")


def test_frontnet_configs_shapes_and_pulp_compatibility(tmp_path: Path) -> None:
    expected_fc_nodes = {
        "160x32": 1920,
        "160x16": 960,
        "80x32": 768,
        "160x16_w10": 1920,
        "160x160x16": 1600,
    }
    for cfg_name, cfg in FRONTNET_CONFIGS.items():
        for head_mode, out_dim in (("unorm", 4), ("unorm_sincos", 5), ("direct", 4)):
            model = Gap8Frontnet.from_config(cfg_name, head_mode=head_mode, dropout=0.0)
            assert model.fc_nodes == expected_fc_nodes[cfg_name]
            x = torch.zeros((2, 1, cfg["h"], cfg["w"]), dtype=torch.float32)
            out = model(x)
            assert out.shape == (2, out_dim)

    model_160 = Gap8Frontnet.from_config("160x32", head_mode="unorm")
    assert len(model_160.state_dict()) == 44

    pulp_ckpt = tmp_path / "exported.pulp_frontnet.pt"
    export_pulp_frontnet_checkpoint(model_160, epoch=7, out_path=pulp_ckpt)
    saved = torch.load(pulp_ckpt, map_location="cpu", weights_only=False)
    assert set(saved.keys()) == {"model", "epoch"}
    assert saved["epoch"] == 7
    assert set(saved["model"].keys()) == set(model_160.state_dict().keys())

    if PRETRAINED_FRONTNET_160X32.exists():
        loaded, skipped = load_pulp_frontnet_backbone(model_160, PRETRAINED_FRONTNET_160X32, load_fc_if_matching=False)
        assert len(loaded) == 42
        assert set(skipped) == {"fc.weight", "fc.bias"}
        src = torch.load(PRETRAINED_FRONTNET_160X32, map_location="cpu", weights_only=False)["model"]
        assert torch.allclose(model_160.conv.weight, src["conv.weight"])


def test_decode_frontnet_outputs_modes_torch_and_numpy() -> None:
    # unorm: [x=2.0, u_norm=0.25, z=0.4, phi=0.5] -> y = -u_norm * x = -0.5
    raw_u = np.array([[2.0, 0.25, 0.4, 0.5]], dtype=np.float32)
    x_np, y_np, z_np, phi_np = decode_frontnet_outputs(raw_u, head_mode="unorm")
    assert np.allclose(x_np, [2.0])
    assert np.allclose(y_np, [-0.5])
    assert np.allclose(z_np, [0.4])
    assert np.allclose(phi_np, [0.5])

    raw_u_t = torch.tensor(raw_u)
    xt, yt, zt, pt = decode_frontnet_outputs(raw_u_t, head_mode="unorm")
    assert torch.allclose(yt, torch.tensor([-0.5]))
    assert torch.allclose(xt, torch.tensor([2.0]))
    assert torch.allclose(zt, torch.tensor([0.4]))
    assert torch.allclose(pt, torch.tensor([0.5]))

    # unorm_sincos: sin=0.0, cos=-1.0 -> atan2(0, -1) = pi
    raw_sc = np.array([[1.5, -0.2, 0.3, 0.0, -1.0]], dtype=np.float32)
    x_sc, y_sc, _, phi_sc = decode_frontnet_outputs(raw_sc, head_mode="unorm_sincos")
    assert np.allclose(y_sc, [0.3])
    assert np.allclose(np.abs(phi_sc), [math.pi], atol=1e-5)
    x_sct, y_sct, _, phi_sct = decode_frontnet_outputs(torch.tensor(raw_sc), head_mode="unorm_sincos")
    assert torch.allclose(y_sct, torch.tensor([0.3]))
    assert torch.allclose(phi_sct.abs(), torch.tensor([math.pi]), atol=1e-5)

    # direct
    raw_d = np.array([[1.8, 0.7, 0.2, -0.4]], dtype=np.float32)
    xd, yd, zd, phid = decode_frontnet_outputs(raw_d, head_mode="direct")
    assert np.allclose([xd[0], yd[0], zd[0], phid[0]], [1.8, 0.7, 0.2, -0.4])


def test_apply_horizontal_shift_pinhole_geometry() -> None:
    fx = 91.67
    img = np.tile(np.arange(160, dtype=np.float32)[None, :], (96, 1))
    x0, y0, phi0 = 2.0, 0.0, 0.1

    class _FixedRng:
        def __init__(self, du_val: int) -> None:
            self._du = du_val
            self._inner = np.random.default_rng(123)

        def integers(self, lo: int, hi: int) -> int:
            assert lo <= self._du < hi
            return self._du

        def normal(self, loc: float, scale: float, size: tuple[int, int]) -> np.ndarray:
            return self._inner.normal(loc, scale, size=size)

    # Shift right (du > 0): u_norm increases, y becomes negative
    out_r, y_r, u_r, phi_r = apply_horizontal_shift(
        img, x=x0, y=y0, phi=phi0, fx_eff=fx, max_shift_px=28, max_abs_unorm=0.85, rng=_FixedRng(20)  # type: ignore[arg-type]
    )
    assert out_r.shape == (96, 160)
    assert float(out_r.min()) >= 0.0 and float(out_r.max()) <= 255.0
    assert u_r > 0.0
    assert y_r < 0.0
    assert math.isclose(y_r, -u_r * x0, rel_tol=1e-6, abs_tol=1e-6)
    assert math.isclose(phi_r, wrap_angle_rad(phi0 - math.atan(20.0 / fx)), abs_tol=1e-6)

    # Shift left (du < 0): u_norm decreases, y becomes positive
    out_l, y_l, u_l, phi_l = apply_horizontal_shift(
        img, x=x0, y=y0, phi=phi0, fx_eff=fx, max_shift_px=28, max_abs_unorm=0.85, rng=_FixedRng(-20)  # type: ignore[arg-type]
    )
    assert out_l.shape == (96, 160)
    assert u_l < 0.0
    assert y_l > 0.0
    assert math.isclose(y_l, -u_l * x0, rel_tol=1e-6, abs_tol=1e-6)
    assert math.isclose(phi_l, wrap_angle_rad(phi0 - math.atan(-20.0 / fx)), abs_tol=1e-6)


def test_load_distillation_sessions_filtering_and_raw_scale(tmp_path: Path) -> None:
    sdir = tmp_path / "clip_a"
    raw_dir = sdir / "frames_raw"
    raw_dir.mkdir(parents=True)

    # seq 0..5:
    #   0: valid (x=1.5, y=0.1)
    #   1: valid (x=1.55, y=0.12)
    #   2: single-frame spatial spike (x=3.2, y=0.0) -> drop (>0.35m)
    #   3: low score (0.10) -> drop
    #   4: not detected (0) -> drop
    #   5: out of range (x=5.2) -> drop
    #   6: valid continuation (x=1.60, y=0.14) -> keep (within max_jump_m from seq 1? Wait: seq 6 - seq 1 = 5 > 3 so gap resets cleanly too)
    #   7: single-frame valid right next to 6 (x=1.65, y=0.15)
    rows = [
        (0, 1, 0.80, 1.50, 0.10, 42),
        (1, 1, 0.80, 1.55, 0.12, 43),
        (2, 1, 0.80, 3.20, 0.00, 44),
        (3, 1, 0.10, 1.58, 0.12, 45),
        (4, 0, 0.90, 1.59, 0.12, 46),
        (5, 1, 0.90, 5.20, 0.00, 47),
        (6, 1, 0.85, 1.60, 0.14, 48),
        (7, 1, 0.85, 1.65, 0.15, 49),
    ]
    df_rows = []
    for seq, det, sc, sx, sy, px_val in rows:
        Image.fromarray(np.full((160, 160), px_val, dtype=np.uint8), mode="L").save(raw_dir / f"{seq:05d}.png")
        df_rows.append(
            {
                "seq": seq,
                "srv_detected": det,
                "score": sc,
                "srv_x": sx,
                "srv_y": sy,
                "srv_z": 0.5,
                "srv_phi": 0.1,
            }
        )
    pd.DataFrame(df_rows).to_csv(sdir / "unified_full_160x160.csv", index=False)

    clips = load_distillation_sessions(tmp_path, target_h=96, target_w=160, min_score=0.25, max_jump_m=0.35, enhance_mode="none")
    assert len(clips) == 1
    clip = clips[0]
    assert list(clip.seqs) == [0, 1, 6, 7]
    assert clip.images.shape == (4, 96, 160)
    assert clip.images.dtype == np.uint8
    # Raw pixel intensities preserved exactly (no /255 or tone curve)
    assert int(clip.images[0, 0, 0]) == 42
    assert int(clip.images[3, 0, 0]) == 49


def test_split_clips_chronologically_no_leakage() -> None:
    n = 100
    clip = ClipData(
        name="c",
        images=np.zeros((n, 96, 160), dtype=np.uint8),
        targets=np.column_stack([np.arange(n, dtype=np.float32), np.zeros((n, 3), dtype=np.float32)]),
        seqs=np.arange(n, dtype=np.int64),
        scores=np.ones(n, dtype=np.float32),
    )
    (tr_x, tr_y), (va_x, va_y) = split_clips_chronologically([clip], val_frac=0.15, guard_frames=15)
    tr_seqs = set(tr_y[:, 0].astype(int).tolist())
    va_seqs = set(va_y[:, 0].astype(int).tolist())
    assert tr_seqs.isdisjoint(va_seqs)
    assert len(tr_x) == 70
    assert len(va_x) == 15
    assert min(va_seqs) - max(tr_seqs) == 16


def test_compute_frontnet_loss_circular_wrap_and_gradients() -> None:
    model_u = Gap8Frontnet.from_config("160x32", head_mode="unorm", dropout=0.0)
    inp = torch.full((4, 1, 96, 160), 100.0, dtype=torch.float32)
    raw_u = model_u(inp)
    tgt = torch.tensor([[1.5, -0.3, 0.2, 0.1, 0.2]] * 4, dtype=torch.float32)
    loss_u, _ = compute_frontnet_loss(raw_u, tgt, head_mode="unorm")
    loss_u.backward()
    assert model_u.fc.weight.grad is not None
    assert float(model_u.fc.weight.grad.abs().sum()) > 0.0

    # Circular continuity check at +-pi
    pred_wrap = torch.tensor([[1.5, 0.0, 0.2, -math.pi + 0.05]], dtype=torch.float32)
    pred_far = torch.tensor([[1.5, 0.0, 0.2, 0.0]], dtype=torch.float32)
    tgt_wrap = torch.tensor([[1.5, 0.0, 0.2, math.pi - 0.05, 0.0]], dtype=torch.float32)
    loss_near, stats_near = compute_frontnet_loss(pred_wrap, tgt_wrap, head_mode="unorm")
    loss_far, stats_far = compute_frontnet_loss(pred_far, tgt_wrap, head_mode="unorm")
    assert stats_near["loss_phi"] < 0.05
    assert float(loss_near) < float(loss_far)
    assert stats_far["loss_phi"] > stats_near["loss_phi"]

    model_sc = Gap8Frontnet.from_config("160x32", head_mode="unorm_sincos", dropout=0.0)
    raw_sc = model_sc(inp)
    loss_sc, _ = compute_frontnet_loss(raw_sc, tgt, head_mode="unorm_sincos")
    loss_sc.backward()
    assert model_sc.fc.weight.grad is not None
    assert float(model_sc.fc.weight.grad.abs().sum()) > 0.0


def test_calibrate_act_alphas_and_int8_sim_qat_flow() -> None:
    model = Gap8Frontnet.from_config("160x16", head_mode="unorm", dropout=0.0)
    rng = np.random.default_rng(5)
    bx = torch.from_numpy(rng.uniform(0.0, 220.0, size=(8, 1, 96, 160)).astype(np.float32))
    loader = DataLoader(TensorDataset(bx), batch_size=4)

    alphas = calibrate_act_alphas(model, loader, device="cpu")
    assert set(alphas.keys()) == set(RELU_ACT_KEYS)
    assert all(math.isfinite(v) and v > 0.0 for v in alphas.values())

    bn_types_before = [type(m) for m in (model.bn, model.layer1.bn1, model.layer3.bn2)]
    model.train()
    raw_q = forward_int8_sim(model, bx, alphas, w_bits=8, a_bits=8)
    assert raw_q.shape == (8, 4)
    assert torch.isfinite(raw_q).all()

    tgt = torch.tensor([[1.5, -0.2, 0.3, 0.0, 0.2 / 1.5]] * 8, dtype=torch.float32)
    loss, _ = compute_frontnet_loss(raw_q, tgt, head_mode="unorm")
    loss.backward()

    assert model.conv.weight.grad is not None and torch.isfinite(model.conv.weight.grad).all()
    assert model.bn.weight.grad is not None and torch.isfinite(model.bn.weight.grad).all()
    assert model.fc.weight.grad is not None and float(model.fc.weight.grad.abs().sum()) > 0.0
    bn_types_after = [type(m) for m in (model.bn, model.layer1.bn1, model.layer3.bn2)]
    assert bn_types_before == bn_types_after == [nn.BatchNorm2d] * 3


def test_train_gap8_frontnet_cli_smoke_and_runner(tmp_path: Path) -> None:
    sdir = tmp_path / "sess" / "clip1"
    raw_dir = sdir / "frames_raw"
    raw_dir.mkdir(parents=True)

    rows = []
    for seq in range(40):
        img = np.full((160, 160), 60 + (seq % 20), dtype=np.uint8)
        u_px = 40 + (seq * 2) % 80
        img[20:70, max(0, u_px - 8) : min(160, u_px + 8)] = 180
        Image.fromarray(img, mode="L").save(raw_dir / f"{seq:05d}.png")
        x_m = 1.0 + 0.04 * seq
        y_m = -((u_px - 79.5) / 91.67) * x_m
        rows.append(
            {
                "seq": seq,
                "srv_detected": 1,
                "score": 0.85,
                "srv_x": x_m,
                "srv_y": y_m,
                "srv_z": 0.4,
                "srv_phi": 0.1,
            }
        )
    pd.DataFrame(rows).to_csv(sdir / "unified_full_160x160.csv", index=False)

    out_ckpt = tmp_path / "out" / "gap8_frontnet.pt"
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
    ]
    if PRETRAINED_FRONTNET_160X32.exists():
        argv.extend(["--init-from", str(PRETRAINED_FRONTNET_160X32)])

    train_main(argv)

    pulp_path = out_ckpt.with_name("gap8_frontnet.pulp_frontnet.pt")
    header_path = out_ckpt.with_name("gap8_frontnet_gap8_postprocess.h")
    metrics_path = out_ckpt.with_name("gap8_frontnet_metrics.json")
    assert out_ckpt.exists()
    assert pulp_path.exists()
    assert header_path.exists()
    assert metrics_path.exists()

    header_txt = header_path.read_text(encoding="utf-8")
    assert "*y = -net_out[1] * net_out[0];" in header_txt
    metrics_data = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert metrics_data["n_train"] > 0 and metrics_data["n_val"] > 0

    K = default_himax_intrinsics(160, 160)
    for use_int8 in (False, True):
        runner = Gap8FrontnetRunner(out_ckpt, threads=2, warmup=True, use_int8_sim=use_int8)
        pred_full = runner.predict(np.full((160, 160), 110, dtype=np.uint8), K)
        pred_crop = runner.predict(np.full((96, 160), 110, dtype=np.uint8), K)
        for p in (pred_full, pred_crop):
            assert p.detected is True
            assert math.isfinite(p.x) and math.isfinite(p.y) and math.isfinite(p.z) and math.isfinite(p.phi)
            assert -math.pi - 1e-6 <= p.phi <= math.pi + 1e-6


def test_apply_pinhole_zoom_preserves_lateral_y_and_scales_depth() -> None:
    rng = np.random.default_rng(7)
    img = rng.uniform(20.0, 200.0, size=(96, 160)).astype(np.float32)
    out, x_new, y_new = apply_pinhole_zoom(img, x=2.0, y=-0.4, fx_eff=91.67, scale_range=(1.10, 1.10), rng=rng)
    assert out.shape == (96, 160)
    assert float(out.min()) >= 0.0 and float(out.max()) <= 255.0
    assert y_new == pytest.approx(-0.4, abs=1e-6)
    assert x_new == pytest.approx(2.0 / 1.10, abs=1e-3)


def test_split_clips_train_val_test_and_idsia_outlier_filter(tmp_path: Path) -> None:
    import pickle

    clip_a = ClipData(
        name="clip_a",
        images=np.arange(200, dtype=np.uint8)[:, None, None] * np.ones((1, 96, 160), dtype=np.uint8),
        targets=np.column_stack(
            [
                np.linspace(1.0, 3.0, 200, dtype=np.float32),
                np.linspace(-0.5, 0.5, 200, dtype=np.float32),
                np.zeros(200, dtype=np.float32),
                np.zeros(200, dtype=np.float32),
            ]
        ),
        seqs=np.arange(200, dtype=np.int64),
        scores=np.ones(200, dtype=np.float32),
    )
    split = split_clips_train_val_test([clip_a], val_frac=0.10, test_frac=0.20, n_blocks=2, guard_frames=5)
    tr_x, _, _ = split["train"]
    va_x, _, _ = split["val"]
    te_x, _, _ = split["test"]
    assert len(tr_x) > 100 and len(va_x) > 10 and len(te_x) > 20
    # Verify exact chronological disjointness via encoded gray levels = seqs
    tr_ids = set(int(v) for v in tr_x[:, 0, 0])
    va_ids = set(int(v) for v in va_x[:, 0, 0])
    te_ids = set(int(v) for v in te_x[:, 0, 0])
    assert tr_ids.isdisjoint(va_ids)
    assert tr_ids.isdisjoint(te_ids)
    assert va_ids.isdisjoint(te_ids)

    # Check IDSIA outlier filtering
    pkl_path = tmp_path / "idsia_outlier.pickle"
    imgs = np.full((4, 96, 160), 100, dtype=np.uint8)
    ys = np.array(
        [
            [1.5, 0.2, 0.0, 0.0],
            [-0.4, 0.1, 0.0, 0.0],  # outlier x <= 0
            [0.2, 0.0, 0.0, 0.0],   # outlier x < 0.30
            [1.0, 2.0, 0.0, 0.0],   # outlier |y/x| = 2.0 > 1.25
        ],
        dtype=np.float32,
    )
    with pkl_path.open("wb") as fh:
        pickle.dump((imgs, ys), fh)
    filtered = load_idsia_pickle_clip(pkl_path, min_x_m=0.30, max_abs_unorm=1.25)
    assert len(filtered.images) == 1
    assert filtered.targets[0, 0] == pytest.approx(1.5, abs=1e-5)


def test_xy_only_loss_and_paired_clothing_dataset() -> None:
    rng = np.random.default_rng(11)
    imgs = rng.integers(30, 190, size=(8, 96, 160), dtype=np.uint8)
    tgts = np.column_stack(
        [
            np.full(8, 2.0, dtype=np.float32),
            np.full(8, -0.4, dtype=np.float32),
            np.zeros(8, dtype=np.float32),
            np.zeros(8, dtype=np.float32),
        ]
    )
    aug_img = apply_clothing_invariant_v2(imgs[0], target_xy=(2.0, -0.4), fx_eff=91.67, rng=rng)
    assert aug_img.shape == (96, 160)
    assert float(aug_img.min()) >= 0.0 and float(aug_img.max()) <= 255.0

    ds = PairedClothingDataset(imgs, tgts, augment=True, paired=True, seed=11)
    t1, t2, tgt5, sw = ds[0]
    assert t1.shape == (1, 96, 160) and t2.shape == (1, 96, 160)
    assert tgt5.shape == (5,)
    assert float(sw.item()) > 0.0
    assert not torch.allclose(t1, t2)

    raw_pred = torch.tensor([[1.8, 0.2, 0.5, 0.9], [2.2, -0.1, -0.3, 0.4]], requires_grad=True)
    raw_paired = torch.tensor([[1.9, 0.15, 0.0, 0.0]], requires_grad=True)
    loss, stats = compute_xy_only_loss(raw_pred, torch.stack([tgt5, tgt5]), pred_paired=raw_paired)
    assert loss.item() > 0.0 and stats["loss_cons"] > 0.0
    loss.backward()
    assert raw_pred.grad is not None
    # z and phi columns must receive zero gradient in xy-only mode
    assert torch.all(raw_pred.grad[:, 2:] == 0.0)
    assert torch.any(raw_pred.grad[:, :2] != 0.0)
