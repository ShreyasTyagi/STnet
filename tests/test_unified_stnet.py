"""Tests for UnifiedFrontnetSTNet (single-NN dual-input Frontnet + RL offload head)."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from offload.models.stnet import UNIFIED_ARCHS, UnifiedFrontnetSTNet


@pytest.mark.parametrize("arch", UNIFIED_ARCHS)
def test_unified_stnet_forward_and_grad(arch: str, tmp_path: Path) -> None:
    model = UnifiedFrontnetSTNet(arch=arch)
    frame = torch.randint(0, 255, (2, 1, 96, 160), dtype=torch.float32)
    prior7 = torch.randn(2, 7, dtype=torch.float32)

    raw_pose, x, y, q_vals = model.forward_train(frame, prior7)
    assert raw_pose.shape == (2, 4)
    assert x.shape == (2,)
    assert y.shape == (2,)
    assert q_vals.shape == (2, 2)

    loss = q_vals.sum() + x.sum() + y.sum()
    loss.backward()
    assert model.frontnet.conv.weight.grad is not None
    assert model.policy_head[0].weight.grad is not None

    model.eval()
    with torch.no_grad():
        x_inf, y_inf, act = model(frame, prior7)
    assert x_inf.shape == (2,)
    assert y_inf.shape == (2,)
    assert act.shape == (2,)
    assert act.dtype == torch.int64

    ckpt = tmp_path / f"{arch}.pt"
    model.save(ckpt)
    loaded = UnifiedFrontnetSTNet.load(ckpt)
    with torch.no_grad():
        lx, ly, lact = loaded(frame, prior7)
    assert torch.allclose(x_inf, lx, atol=1e-5)
    assert torch.allclose(y_inf, ly, atol=1e-5)
    assert torch.equal(act, lact)


def test_kalman2_rewind_and_replay_matches_zero_delay() -> None:
    import numpy as np
    from offload.rl.env import SimpleKF2D

    kf_zero = SimpleKF2D()
    kf_del = SimpleKF2D()
    kf_zero.reset(1.0, 0.0)
    kf_del.reset(1.0, 0.0)

    steps = [(1, 0.033, 1.05, 0.02), (2, 0.033, 1.12, 0.05), (3, 0.033, 1.20, 0.08)]
    srv_meas = (1.00, 0.01)

    # Zero-delay: server measurement fused immediately at frame 1
    kf_zero.predict(steps[0][1])
    kf_zero.update(srv_meas[0], srv_meas[1], kf_zero.r_srv)
    for fid, dt, gx, gy in steps[1:]:
        kf_zero.step_onboard(fid, dt, gx, gy)

    # Delayed: GAP8 updates at 1..2, server arrives at 3 -> rewinds to 1 and replays 2, then 3
    for fid, dt, gx, gy in steps[:2]:
        kf_del.step_onboard(fid, dt, gx, gy)
    kf_del.apply_delayed_server(1, srv_meas[0], srv_meas[1])
    kf_del.step_onboard(*steps[2])

    assert np.allclose(kf_zero.x, kf_del.x, atol=1e-12)
    assert np.allclose(kf_zero.P, kf_del.P, atol=1e-12)
