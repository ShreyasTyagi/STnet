"""Task 1: Run NPU server model + deployed GAP8 STnet on IDSIA Baseline train set.
Task 2: Compare deployed GAP8 STnet vs Stock Onboard Baseline on labeled StrangersTestset.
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
    compute_stnet_c_vis_feats,
    eval_stnet_c_policy,
    load_stnet_c_weights,
    run_dory_xy_batch,
)
from offload.models.metrabs_ov_runner import MetrabsOvRunner
from offload.rl.env import SimpleKF2D


def load_pulp_pickle(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    df = pd.read_pickle(path)
    imgs = np.stack([np.asarray(im, dtype=np.uint8).reshape(96, 160) for im in df["x"].values])
    ys = np.vstack(df["y"].values).astype(np.float64)[:, :2]  # (x, y)
    return imgs, ys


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


def eval_stnet_quantized_on_dataset(
    gx: np.ndarray,
    gy: np.ndarray,
    l7_sum: np.ndarray,
    srv_x: np.ndarray,
    srv_y: np.ndarray,
    srv_det: np.ndarray,
    gt: np.ndarray,
    c_weights: dict,
    dt_nom: float = 1.0 / 30.0,
    delay_s: float = 0.030,
) -> dict[str, dict[str, float]]:
    """Evaluate deployed quantized STnet (no offload vs selective offload) on a dataset."""
    vis_feats = compute_stnet_c_vis_feats(c_weights, l7_sum)
    n = len(gx)

    # 1) Without offload: raw quantized backbone + sequential Kalman 2 (no offload)
    m_raw = metrics_xy(gx, gy, gt)

    kf_no = SimpleKF2D()
    kf_no.reset(float(gx[0]), float(gy[0]))
    kf_no_x = np.empty(n, dtype=np.float64)
    kf_no_y = np.empty(n, dtype=np.float64)
    kf_no_x[0], kf_no_y[0] = float(kf_no.x[0]), float(kf_no.x[1])
    for t in range(1, n):
        kf_no.step_onboard(t, dt_nom, float(gx[t]), float(gy[t]))
        kf_no_x[t], kf_no_y[t] = float(kf_no.x[0]), float(kf_no.x[1])
    m_kf_no = metrics_xy(kf_no_x, kf_no_y, gt)

    # 2) With selective offload:
    #    (a) Per-frame selective substitution (policy uses prior state + quantized vis_feat)
    #    (b) Sequential Kalman 2 rewind & replay (30 Hz nominal, 30ms RTT)
    kf_sel = SimpleKF2D()
    kf_sel.reset(float(gx[0]), float(gy[0]))
    kf_sel_x = np.empty(n, dtype=np.float64)
    kf_sel_y = np.empty(n, dtype=np.float64)
    kf_sel_x[0], kf_sel_y[0] = float(kf_sel.x[0]), float(kf_sel.x[1])

    sub_x = gx.copy()
    sub_y = gy.copy()
    pending: tuple[int, float] | None = None
    last_offload_ts = 0.0
    last_rtt_s = delay_s
    offs_seq = 0
    offs_per_frame = 0

    for t in range(1, n):
        ts_t = t * dt_nom
        # Per-frame policy decision using current KF state & quantized vis_feat
        s9 = np.array(
            [
                gx[t],
                gy[t],
                gx[t] - gx[t - 1],
                gy[t] - gy[t - 1],
                float(kf_sel.x[0] - gx[t]),
                float(kf_sel.x[1] - gy[t]),
                min(float(ts_t - last_offload_ts), 2.0),
                1.0 if pending is not None else 0.0,
                min(float(last_rtt_s), 0.5),
            ],
            dtype=np.float32,
        )
        act = eval_stnet_c_policy(c_weights, s9, vis_feats[t] if vis_feats is not None else None)
        if act == 1:
            offs_per_frame += 1
            if srv_det[t]:
                sub_x[t] = srv_x[t]
                sub_y[t] = srv_y[t]

        if pending is not None and ts_t >= pending[1]:
            src_t = pending[0]
            pending = None
            last_rtt_s = ts_t - src_t * dt_nom
            if srv_det[src_t]:
                kf_sel.apply_delayed_server(src_t, float(srv_x[src_t]), float(srv_y[src_t]))
                last_offload_ts = ts_t

        kf_sel.step_onboard(t, dt_nom, float(gx[t]), float(gy[t]))
        if act == 1 and pending is None:
            pending = (t, ts_t + delay_s)
            offs_seq += 1

        kf_sel_x[t], kf_sel_y[t] = float(kf_sel.x[0]), float(kf_sel.x[1])

    m_sub = metrics_xy(sub_x, sub_y, gt)
    m_sub["offload_count"] = int(offs_per_frame)
    m_sub["offload_pct"] = float(100.0 * offs_per_frame / max(1, n - 1))

    m_kf_sel = metrics_xy(kf_sel_x, kf_sel_y, gt)
    m_kf_sel["offload_count"] = int(offs_seq)
    m_kf_sel["offload_pct"] = float(100.0 * offs_seq / max(1, n - 1))

    return {
        "no_offload_raw": m_raw,
        "no_offload_kf": m_kf_no,
        "selective_offload_per_frame": m_sub,
        "selective_offload_kf": m_kf_sel,
    }


def main() -> None:
    stnet_dory = Path("firmware/gap8_streamer/networks/stnet_gap8")
    stock_dory = Path(DEFAULT_DORY_TEMPLATE_DIR)
    xy_dory = Path("firmware/gap8_streamer/networks/stnet_gap8")
    c_weights = load_stnet_c_weights(stnet_dory / "inc/stnet_weights.h")

    # ---- TASK 2: Labeled StrangersTestset ----
    print("=== StrangersTestset: 160x96StrangersTestset.pickle (4,028 labeled test frames) ===", flush=True)
    te_imgs, te_gt = load_pulp_pickle("data/idsia_mocap/160x96StrangersTestset.pickle")
    t2_results = {}
    for label, ddir in [
        ("Stock Onboard Baseline (INT8 DORY)", stock_dory),
        ("XY-DORY STnet (INT8 DORY)", xy_dory),
        ("Deployed STnet (stnet_gap8 INT8 DORY)", stnet_dory),
    ]:
        px, py = run_dory_xy_batch(ddir, te_imgs)
        m = metrics_xy(px, py, te_gt)
        t2_results[label] = m
        print(
            f"{label:38s} | RMSE_xy={m['rmse_xy']:.4f}m (x={m['rmse_x']:.4f}, y={m['rmse_y']:.4f}) | MAE={m['mae_xy']:.4f}m",
            flush=True,
        )

    # ---- TASK 1: IDSIA Baseline Train Set (160x96OthersTrainsetAug.pickle) ----
    print("\n=== Train Set: 160x96OthersTrainsetAug.pickle (26,290 train frames) ===", flush=True)
    tr_imgs, tr_gt = load_pulp_pickle("data/idsia_mocap/160x96OthersTrainsetAug.pickle")

    px_stock, py_stock = run_dory_xy_batch(stock_dory, tr_imgs)
    m_stock = metrics_xy(px_stock, py_stock, tr_gt)
    print(
        f"Stock Onboard Baseline (INT8 DORY)        | RMSE_xy={m_stock['rmse_xy']:.4f}m (x={m_stock['rmse_x']:.4f}, y={m_stock['rmse_y']:.4f}) | MAE={m_stock['mae_xy']:.4f}m | n={m_stock['n']}",
        flush=True,
    )

    px_st, py_st, l7_st = run_dory_xy_batch(stnet_dory, tr_imgs, return_l7_sum=True)

    # Server NPU model on train set (use cached predictions if available)
    cache_path = Path("results/pulp_trainset_server_preds.npz")
    n_tr = len(tr_imgs)
    if cache_path.exists():
        npz = np.load(cache_path)
        srv_x = npz["srv_x"]
        srv_y = npz["srv_y"]
        srv_det = npz["srv_det"].astype(bool)
        print(f"  [NPU server] Loaded cached predictions from {cache_path}", flush=True)
    else:
        K = default_himax_intrinsics(160, 160)
        dist = np.array([-0.088, 0.0, 0.0, 0.0], dtype=np.float32)
        runner = MetrabsOvRunner(
            model_path="models/metrabs_mob3l_y4t_ov",
            device="NPU",
            distortion_coeffs=dist,
            temporal_roi_max_misses=0,
            warmup=True,
        )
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
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache_path, srv_x=srv_x, srv_y=srv_y, srv_det=srv_det)

    m_srv = metrics_xy(srv_x, srv_y, tr_gt, mask=srv_det)
    m_srv["det_rate"] = float(srv_det.mean())
    print(
        f"Server NPU (YOLOv8s-pose + MeTRAbs)    | RMSE_xy={m_srv['rmse_xy']:.4f}m (x={m_srv['rmse_x']:.4f}, y={m_srv['rmse_y']:.4f}) | MAE={m_srv['mae_xy']:.4f}m | det={100*m_srv['det_rate']:.1f}% ({m_srv['n']}/{n_tr})",
        flush=True,
    )

    st_res = eval_stnet_quantized_on_dataset(px_st, py_st, l7_st, srv_x, srv_y, srv_det, tr_gt, c_weights)
    for k, m in st_res.items():
        off_str = f" | off={m['offload_pct']:.1f}%" if "offload_pct" in m else ""
        print(
            f"Deployed STnet ({k:27s}) | RMSE_xy={m['rmse_xy']:.4f}m (x={m['rmse_x']:.4f}, y={m['rmse_y']:.4f}) | MAE={m['mae_xy']:.4f}m{off_str}",
            flush=True,
        )

    out = {
        "task2_strangers_test": t2_results,
        "task1_train_stock_pulpnet": m_stock,
        "task1_train_stnet_dory": st_res["no_offload_raw"],
        "task1_train_stnet_quantized": st_res,
        "task1_train_server_npu": m_srv,
    }
    Path("results/pulp_eval_summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
