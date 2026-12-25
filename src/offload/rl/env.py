from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass
class Data:
    name: str
    ts_s: np.ndarray
    gap8_x: np.ndarray
    gap8_y: np.ndarray
    srv_x: np.ndarray
    srv_y: np.ndarray
    srv_detected: np.ndarray
    emb: np.ndarray | None = None
    delay_samples_s: np.ndarray | None = None


def compute_real_delay_s(
    df: pd.DataFrame,
    clip_name: str = "",
) -> tuple[np.ndarray, dict[str, dict[str, float]]]:
    """Calculate per-frame real offload delay (s) = tx_s + ping_s + npu_s with zero hardcoded constants."""
    n = len(df)
    if n == 0:
        empty = np.zeros(0, dtype=np.float32)
        return empty, {}

    # 1. Wi-Fi frame transmission time: (frame_bytes * 8) / (wifi_rx_bitrate_mbps * 1e6)
    fb_raw = pd.to_numeric(df["frame_bytes"], errors="coerce").to_numpy(dtype=np.float64)
    br_raw = pd.to_numeric(df["wifi_rx_bitrate_mbps"], errors="coerce").to_numpy(dtype=np.float64)
    valid_fb = np.isfinite(fb_raw) & (fb_raw > 0.0)
    if not np.any(valid_fb):
        raise ValueError(f"[{clip_name}] No valid frame_bytes values for delay calculation")
    fb = fb_raw.copy()
    if not np.all(valid_fb):
        n_bad = int(np.sum(~valid_fb))
        fb_med = float(np.median(fb_raw[valid_fb]))
        fb[~valid_fb] = fb_med
        print(f"[delay] {clip_name}: filled {n_bad} invalid frame_bytes with clip median {fb_med:.0f}")

    valid_br = np.isfinite(br_raw) & (br_raw > 0.0)
    if not np.any(valid_br):
        raise ValueError(f"[{clip_name}] No valid wifi_rx_bitrate_mbps values for delay calculation")
    br = br_raw.copy()
    if not np.all(valid_br):
        n_bad = int(np.sum(~valid_br))
        br_med = float(np.median(br_raw[valid_br]))
        br[~valid_br] = br_med
        print(f"[delay] {clip_name}: filled {n_bad} invalid wifi_rx_bitrate_mbps with clip median {br_med:.2f} Mbps")
    tx_s = (fb * 8.0) / (br * 1e6)

    # 2. Measured Wi-Fi ping RTT: wifi_ping_ms / 1000
    ping_raw = pd.to_numeric(df["wifi_ping_ms"], errors="coerce").to_numpy(dtype=np.float64)
    valid_ping = np.isfinite(ping_raw) & (ping_raw >= 0.0)
    if not np.any(valid_ping):
        raise ValueError(f"[{clip_name}] No valid wifi_ping_ms values for delay calculation")
    ping_ms = ping_raw.copy()
    if not np.all(valid_ping):
        n_bad = int(np.sum(~valid_ping))
        p_med = float(np.median(ping_raw[valid_ping]))
        ping_ms[~valid_ping] = p_med
        print(f"[delay] {clip_name}: filled {n_bad} invalid wifi_ping_ms with clip median {p_med:.2f} ms")
    ping_s = ping_ms / 1000.0

    # 3. Measured per-frame NPU inference time: srv_infer_ms / 1000
    npu_raw = pd.to_numeric(df["srv_infer_ms"], errors="coerce").to_numpy(dtype=np.float64)
    valid_npu = np.isfinite(npu_raw) & (npu_raw >= 0.0)
    if not np.any(valid_npu):
        raise ValueError(f"[{clip_name}] No valid srv_infer_ms values for delay calculation")
    npu_ms = npu_raw.copy()
    if not np.all(valid_npu):
        n_bad = int(np.sum(~valid_npu))
        n_med = float(np.median(npu_raw[valid_npu]))
        npu_ms[~valid_npu] = n_med
        print(f"[delay] {clip_name}: filled {n_bad} invalid srv_infer_ms with clip median {n_med:.2f} ms")
    npu_s = npu_ms / 1000.0

    total_s = (tx_s + ping_s + npu_s).astype(np.float32)

    def _stats(arr_ms: np.ndarray) -> dict[str, float]:
        return {
            "min": float(np.min(arr_ms)),
            "median": float(np.median(arr_ms)),
            "p95": float(np.percentile(arr_ms, 95.0)),
            "max": float(np.max(arr_ms)),
        }

    stats = {
        "tx_ms": _stats(tx_s * 1000.0),
        "ping_ms": _stats(ping_ms),
        "npu_ms": _stats(npu_ms),
        "delay_ms": _stats(total_s.astype(np.float64) * 1000.0),
    }
    return total_s, stats


def load_wifi_delays(
    clip_dir: str | Path,
    n_frames: int,
    npu_infer_s: float = 0.0206,
    fallback_s: float = 0.075,
) -> np.ndarray:
    """Build per-frame round-trip delay (s) from real wifi_ping.csv + NPU inference."""
    ping_path = Path(clip_dir) / "wifi_ping.csv"
    if not ping_path.exists():
        return np.full(n_frames, fallback_s, dtype=np.float32)
    pdf = pd.read_csv(ping_path)
    ok = pdf[pdf["ok"] == 1]["ping_ms"].to_numpy(dtype=np.float64)
    if len(ok) == 0:
        return np.full(n_frames, fallback_s, dtype=np.float32)
    # Resample ping RTTs linearly across the clip's frame timeline + NPU latency
    rtt_s = np.clip(ok / 1000.0, 0.001, 0.500) + float(npu_infer_s)
    src_idx = np.linspace(0.0, 1.0, len(rtt_s))
    dst_idx = np.linspace(0.0, 1.0, n_frames)
    return np.interp(dst_idx, src_idx, rtt_s).astype(np.float32)


def load_data(
    name: str,
    df: pd.DataFrame,
    train: bool = True,
    train_fract: float = 0.8,
    guard: int = 15,
    emb: np.ndarray | None = None,
    delay_samples_s: np.ndarray | None = None,
    full_clip: bool = False,
) -> Data:
    """Load raw server-labeled clip data, dropping all srv_detected != 1 or non-finite rows."""
    det = (df["srv_detected"] == 1) & np.isfinite(df["srv_x"].to_numpy(dtype=np.float64)) & np.isfinite(
        df["srv_y"].to_numpy(dtype=np.float64)
    )
    mask = det.to_numpy(dtype=bool)
    df_clean = df.loc[mask].reset_index(drop=True)
    emb_clean = emb[mask] if emb is not None else None
    delay_clean = delay_samples_s[mask] if delay_samples_s is not None else None

    n = len(df_clean)
    if full_clip:
        sl = slice(0, n)
    else:
        cut = int(n * train_fract)
        sl = slice(0, cut) if train else slice(min(n, cut + guard), n)

    return Data(
        name=name,
        ts_s=df_clean["ts_s"].to_numpy(dtype=np.float64)[sl],
        gap8_x=df_clean["gap8_x"].to_numpy(dtype=np.float64)[sl],
        gap8_y=df_clean["gap8_y"].to_numpy(dtype=np.float64)[sl],
        srv_x=df_clean["srv_x"].to_numpy(dtype=np.float64)[sl],
        srv_y=df_clean["srv_y"].to_numpy(dtype=np.float64)[sl],
        srv_detected=np.ones(len(df_clean), dtype=bool)[sl],
        emb=emb_clean[sl] if emb_clean is not None else None,
        delay_samples_s=delay_clean[sl] if delay_clean is not None else None,
    )


def load_raw_clip_data(
    name: str,
    df: pd.DataFrame,
    onb_x: np.ndarray,
    onb_y: np.ndarray,
    delay_samples_s: np.ndarray,
    sl: slice | None = None,
) -> Data:
    """Build Data directly from an already filtered (srv_detected == 1) raw DataFrame and fresh onboard predictions."""
    n = len(df)
    if len(onb_x) != n or len(onb_y) != n or len(delay_samples_s) != n:
        raise ValueError(f"[{name}] Length mismatch: df={n}, onb_x={len(onb_x)}, onb_y={len(onb_y)}, delay={len(delay_samples_s)}")
    s = slice(0, n) if sl is None else sl
    sx = df["srv_x"].to_numpy(dtype=np.float64)[s]
    sy = df["srv_y"].to_numpy(dtype=np.float64)[s]
    if not (np.all(np.isfinite(sx)) and np.all(np.isfinite(sy))):
        raise ValueError(f"[{name}] Non-finite raw srv_x/srv_y encountered; drop undetected rows first")
    return Data(
        name=name,
        ts_s=df["ts_s"].to_numpy(dtype=np.float64)[s],
        gap8_x=np.asarray(onb_x, dtype=np.float64)[s],
        gap8_y=np.asarray(onb_y, dtype=np.float64)[s],
        srv_x=sx,
        srv_y=sy,
        srv_detected=np.ones(len(sx), dtype=bool),
        emb=None,
        delay_samples_s=np.asarray(delay_samples_s, dtype=np.float32)[s],
    )


def load_all_clips(
    data_root: str | Path | None = None,
    train: bool = True,
    use_emb: bool = True,
    pca_dim: int = 16,
) -> list[Data]:
    root = Path(data_root) if data_root is not None else Path(__file__).resolve().parents[3] / "data" / "ae1_session"
    names = ("qplain black", "qwhite full selves", "selves")
    raw_dfs = [pd.read_csv(root / n / "rl_data.csv") for n in names]
    raw_embs = [
        np.load(root / n / "backbone_emb128.npy").astype(np.float32)
        if (use_emb and (root / n / "backbone_emb128.npy").exists())
        else None
        for n in names
    ]

    proj_mean: np.ndarray | None = None
    proj_mat: np.ndarray | None = None
    if use_emb and all(e is not None for e in raw_embs) and pca_dim > 0:
        # Fit PCA strictly on the train slices to prevent any test leakage
        train_slices = [e[: int(len(df) * 0.8)] for df, e in zip(raw_dfs, raw_embs)]  # type: ignore[index]
        mat = np.concatenate(train_slices, axis=0)
        proj_mean = mat.mean(axis=0, keepdims=True)
        centered = mat - proj_mean
        _, s_vals, vt = np.linalg.svd(centered, full_matrices=False)
        comp = vt[:pca_dim].T
        # Whiten/scale each PC to ~unit std so MLP sees balanced scales
        stds = np.maximum(s_vals[:pca_dim] / np.sqrt(max(1, len(mat) - 1)), 1e-4)
        proj_mat = (comp / stds[None, :]).astype(np.float32)

    clips: list[Data] = []
    for clip_name, df, emb in zip(names, raw_dfs, raw_embs):
        if emb is not None and proj_mean is not None and proj_mat is not None:
            emb_use = ((emb - proj_mean) @ proj_mat).astype(np.float32)
        else:
            emb_use = emb * 20.0 if emb is not None else None
        clips.append(load_data(clip_name, df, train=train, emb=emb_use))
    return clips
class SimpleKF2D:
    """2D constant-velocity Kalman filter matching kalman 2 (NanoCockpit stnet_runtime.h / stnet_runtime.h)."""

    def __init__(self, history_len: int = 16) -> None:
        self.H = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], dtype=np.float64)
        self.r_gap8 = 0.012
        self.r_srv = 0.0025
        self.q_vv = 16.0
        self.history: deque[tuple[int, float, float, float, np.ndarray, np.ndarray]] = deque(
            maxlen=history_len
        )

    def reset(self, x0: float, y0: float) -> None:
        self.x = np.array([x0, y0, 0.0, 0.0], dtype=np.float64)
        self.P = np.diag([100.0, 100.0, 10.0, 10.0]).astype(np.float64)
        self.history.clear()

    def predict(self, dt: float) -> None:
        F = np.array(
            [
                [1.0, 0.0, dt, 0.0],
                [0.0, 1.0, 0.0, dt],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        q_dt = self.q_vv * (dt * dt)
        Q = np.diag([0.0, 0.0, q_dt, q_dt])
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + Q

    def update(self, meas_x: float, meas_y: float, r_meas: float) -> None:
        z = np.array([meas_x, meas_y], dtype=np.float64)
        R = r_meas * np.eye(2, dtype=np.float64)
        y = z - self.H @ self.x
        S = self.H @ self.P @ self.H.T + R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        self.P = (np.eye(4, dtype=np.float64) - K @ self.H) @ self.P

    def step_onboard(self, frame_id: int, dt: float, gx: float, gy: float) -> None:
        """Predict by dt, snapshot pre-update state into ring buffer, and fuse GAP8."""
        self.predict(dt)
        self.history.append((frame_id, dt, gx, gy, self.x.copy(), self.P.copy()))
        self.update(gx, gy, self.r_gap8)

    def apply_delayed_server(
        self, src_frame_id: int, srv_x: float, srv_y: float
    ) -> None:
        """Rewind to src_frame_id, fuse server measurement, and replay motion up to now.

        Matches stnet_runtime.h buffer rule: discard stale delayed replies outside the 16-frame ring buffer.
        """
        buf = list(self.history)
        idx = next((i for i, item in enumerate(buf) if item[0] == src_frame_id), None)
        if idx is None:
            return

        _, _, _, _, x_pre, P_pre = buf[idx]
        self.x = x_pre.copy()
        self.P = P_pre.copy()
        self.update(srv_x, srv_y, self.r_srv)

        for _, dt_m, gx_m, gy_m, _, _ in buf[idx + 1 :]:
            self.predict(dt_m)
            self.update(gx_m, gy_m, self.r_gap8)


class OffloadEnv:
    """Trace-driven RL environment for GAP8 vs. NPU server offloading on raw labels.

    Actions:
      0 -> keep GAP8 prediction
      1 -> offload full frame to NPU server (arrives after real per-frame delay_samples_s[t])
    """

    def __init__(
        self,
        clips: list[Data],
        lam: float = 0.10,
        delay_s: float | None = None,
        seed: int = 0,
    ) -> None:
        self.clips = clips
        self.lam = float(lam)
        self.delay_s = float(delay_s) if delay_s is not None else 0.0
        self.rng = np.random.default_rng(seed)
        self.kf = SimpleKF2D(history_len=16)

        self.clip: Data = clips[0]
        self.t: int = 1
        self.pending: tuple[int, float] | None = None
        self.last_offload_ts: float = 0.0
        self.last_rtt_s: float = 0.0

    def reset(self, clip_idx: int | None = None) -> np.ndarray:
        if clip_idx is None:
            clip_idx = int(self.rng.integers(0, len(self.clips)))
        self.clip = self.clips[clip_idx]
        self.t = 1
        self.kf.reset(self.clip.gap8_x[0], self.clip.gap8_y[0])
        self.pending = None
        self.last_offload_ts = float(self.clip.ts_s[0])
        if self.clip.delay_samples_s is not None and len(self.clip.delay_samples_s) > 0:
            self.last_rtt_s = min(float(self.clip.delay_samples_s[0]), 0.5)
        else:
            self.last_rtt_s = min(self.delay_s, 0.5)
        return self._get_state()

    def get_prior7(self) -> np.ndarray:
        """Return exact 7-dim prior matching UnifiedSTNet and stnet_runtime.h."""
        c = self.clip
        t = self.t
        age_s = max(0.0, min(float(c.ts_s[t] - self.last_offload_ts), 2.0))
        busy = 1.0 if self.pending is not None else 0.0
        return np.array(
            [
                float(c.gap8_x[t - 1]),
                float(c.gap8_y[t - 1]),
                float(self.kf.x[0]),
                float(self.kf.x[1]),
                age_s,
                busy,
                min(max(0.0, float(self.last_rtt_s)), 0.5),
            ],
            dtype=np.float32,
        )

    def _get_state(self) -> np.ndarray:
        c = self.clip
        t = self.t
        gx, gy = float(c.gap8_x[t]), float(c.gap8_y[t])
        prior7 = self.get_prior7()
        dx = gx - float(prior7[0])
        dy = gy - float(prior7[1])
        innov_x = float(prior7[2]) - gx
        innov_y = float(prior7[3]) - gy
        base = np.array(
            [gx, gy, dx, dy, innov_x, innov_y, float(prior7[4]), float(prior7[5]), float(prior7[6])],
            dtype=np.float32,
        )
        if c.emb is not None:
            return np.concatenate([base, c.emb[t]], axis=0)
        return base

    def step(self, action: int) -> tuple[np.ndarray, float, bool, dict]:
        c = self.clip
        t = self.t
        dt = max(1e-3, min(0.50, float(c.ts_s[t] - c.ts_s[t - 1])))
        gx, gy = float(c.gap8_x[t]), float(c.gap8_y[t])

        if self.pending is not None and float(c.ts_s[t]) >= self.pending[1]:
            src_t = self.pending[0]
            self.pending = None
            self.last_rtt_s = min(max(0.0, float(c.ts_s[t] - c.ts_s[src_t])), 0.5)
            if c.srv_detected[src_t]:
                self.kf.apply_delayed_server(src_t, float(c.srv_x[src_t]), float(c.srv_y[src_t]))
                self.last_offload_ts = float(c.ts_s[t])
        self.kf.step_onboard(t, dt, gx, gy)

        did_offload = action == 1 and self.pending is None
        if did_offload:
            d_s = (
                float(c.delay_samples_s[t])
                if c.delay_samples_s is not None
                else self.delay_s
            )
            self.pending = (t, float(c.ts_s[t]) + d_s)

        err = float(np.hypot(self.kf.x[0] - c.srv_x[t], self.kf.x[1] - c.srv_y[t]))
        reward = -err - self.lam * float(did_offload)

        self.t += 1
        done = self.t >= len(c.gap8_x) - 1
        return self._get_state(), reward, done, {"err": err, "offloaded": did_offload}
