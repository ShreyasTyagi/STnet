"""Task 1: Run NPU server model + deployed GAP8 STnet on PULP-Frontnet train set.
Task 2: Compare deployed GAP8 STnet vs Stock PULP-Frontnet on labeled StrangersTestset.
"""

from __future__ import annotations

import json
from pathlib import Path
import time

import numpy as np
import pandas as pd

from offload.geometry import default_himax_intrinsics
from offload.models.dory_export import (
    DEFAULT_DORY_TEMPLATE_DIR,
    _conv_bn_relu_batch,
    _load_hex_layers,
    _maxpool2x2_batch,
    parse_network_c_metadata,
)
from offload.models.metrabs_ov_runner import MetrabsOvRunner


def load_pulp_pickle(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    df = pd.read_pickle(path)
    imgs = np.stack([np.asarray(im, dtype=np.uint8).reshape(96, 160) for im in df["x"].values])
    ys = np.vstack(df["y"].values).astype(np.float64)[:, :2]  # (x, y)
    return imgs, ys


def run_dory_xy(dory_dir: Path, frames_u8: np.ndarray, batch_size: int = 256) -> tuple[np.ndarray, np.ndarray]:
    eps, eff_mode = parse_network_c_metadata(dory_dir / "src/network.c")
    conv_layers, w8, b8 = _load_hex_layers(dory_dir)
    n = len(frames_u8)
    px = np.empty(n, dtype=np.float64)
    py = np.empty(n, dtype=np.float64)
    for start in range(0, n, batch_size):
        end = min(n, start + batch_size)
        x = frames_u8[start:end].reshape(end - start, 96, 160, 1)
        x = _conv_bn_relu_batch(x, conv_layers[0])
        x = _maxpool2x2_batch(x)
        for layer in conv_layers[1:]:
            x = _conv_bn_relu_batch(x, layer)
        in_flat = x.reshape(end - start, 1920).astype(np.int32)
        out_i32 = (in_flat @ w8.T + b8[None, :]).astype(np.int32)
        raw = (out_i32.astype(np.float64) * eps[None, :]).astype(np.float64)
        px[start:end] = raw[:, 0]
        py[start:end] = -raw[:, 1] * raw[:, 0] if eff_mode == "unorm" else raw[:, 1]
    return px, py


def metrics_xy(px: np.ndarray, py: np.ndarray, gt: np.ndarray, mask: np.ndarray | None = None) -> dict[str, float]:
    if mask is not None:
        px, py, gt = px[mask], py[mask], gt[mask]
    ex = px - gt[:, 0]
    ey = py - gt[:, 1]
    return {
        "n": int(len(ex)),
        "rmse_x": float(np.sqrt(np.mean(ex * ex))),
        "rmse_y": float(np.sqrt(np.mean(ey * ey))),
        "rmse_xy": float(np.sqrt(np.mean(ex * ex + ey * ey))),
        "mae_xy": float(np.mean(np.hypot(ex, ey))),
    }


def main() -> None:
    stnet_dory = Path("firmware/gap8_streamer/networks/stnet_gap8")
    stock_dory = Path(DEFAULT_DORY_TEMPLATE_DIR)
    xy_dory = Path("models/gap8_frontnet_xy_dory")

    # ---- TASK 2: Labeled StrangersTestset ----
    print("=== TASK 2: 160x96StrangersTestset.pickle (4,028 labeled test frames) ===", flush=True)
    te_imgs, te_gt = load_pulp_pickle("data/pulp_frontnet/160x96StrangersTestset.pickle")
    t2_results = {}
    for label, ddir in [
        ("Stock PULP-Frontnet (INT8 DORY)", stock_dory),
        ("XY-DORY Frontnet (INT8 DORY)", xy_dory),
        ("Deployed STnet (stnet_gap8 INT8 DORY)", stnet_dory),
    ]:
        px, py = run_dory_xy(ddir, te_imgs)
        m = metrics_xy(px, py, te_gt)
        t2_results[label] = m
        print(
            f"{label:38s} | RMSE_xy={m['rmse_xy']:.4f}m (x={m['rmse_x']:.4f}, y={m['rmse_y']:.4f}) | MAE={m['mae_xy']:.4f}m",
            flush=True,
        )

    # ---- TASK 1: PULP-Frontnet Train Set (160x96OthersTrainsetAug.pickle) ----
    print("\n=== TASK 1: 160x96OthersTrainsetAug.pickle (26,290 train frames) ===", flush=True)
    tr_imgs, tr_gt = load_pulp_pickle("data/pulp_frontnet/160x96OthersTrainsetAug.pickle")

    px_st, py_st = run_dory_xy(stnet_dory, tr_imgs)
    m_st = metrics_xy(px_st, py_st, tr_gt)
    print(
        f"Deployed STnet (stnet_gap8 INT8 DORY)  | RMSE_xy={m_st['rmse_xy']:.4f}m (x={m_st['rmse_x']:.4f}, y={m_st['rmse_y']:.4f}) | MAE={m_st['mae_xy']:.4f}m | n={m_st['n']}",
        flush=True,
    )

    # Server NPU model on train set (pad 96->160 bottom so K(160x160) is exact, disable temporal ROI bridge)
    K = default_himax_intrinsics(160, 160)
    dist = np.array([-0.088, 0.0, 0.0, 0.0], dtype=np.float32)
    runner = MetrabsOvRunner(
        model_path="models/metrabs_mob3l_y4t_ov",
        device="NPU",
        distortion_coeffs=dist,
        temporal_roi_max_misses=0,
        warmup=True,
    )
    n_tr = len(tr_imgs)
    srv_x = np.full(n_tr, np.nan, dtype=np.float64)
    srv_y = np.full(n_tr, np.nan, dtype=np.float64)
    srv_det = np.zeros(n_tr, dtype=bool)
    canvas = np.zeros((160, 160), dtype=np.uint8)
    t0 = time.perf_counter()
    for i in range(n_tr):
        canvas[:96, :] = tr_imgs[i]
        runner._last_confirmed_box = None
        pred = runner.predict(canvas, K, dist=dist)
        if pred.detected:
            srv_det[i] = True
            srv_x[i] = pred.x
            srv_y[i] = pred.y
        if (i + 1) % 5000 == 0 or (i + 1) == n_tr:
            dt = time.perf_counter() - t0
            print(f"  [NPU server] {i+1}/{n_tr} ({100*(i+1)/n_tr:.1f}%) | det={100*srv_det[:i+1].mean():.1f}% | {dt:.1f}s", flush=True)

    m_srv = metrics_xy(srv_x, srv_y, tr_gt, mask=srv_det)
    m_srv["det_rate"] = float(srv_det.mean())
    print(
        f"Server NPU (YOLOv8s-pose + MeTRAbs)    | RMSE_xy={m_srv['rmse_xy']:.4f}m (x={m_srv['rmse_x']:.4f}, y={m_srv['rmse_y']:.4f}) | MAE={m_srv['mae_xy']:.4f}m | det={100*m_srv['det_rate']:.1f}% ({m_srv['n']}/{n_tr})",
        flush=True,
    )

    out = {"task2_strangers_test": t2_results, "task1_train_stnet_dory": m_st, "task1_train_server_npu": m_srv}
    Path("results/pulp_eval_summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
