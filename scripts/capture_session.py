#!/usr/bin/env python3
"""Capture 160x160 Himax frames + live GAP8 Frontnet predictions + Wi-Fi stats + optional webcam."""

from __future__ import annotations

import argparse
from collections import deque
import csv
from datetime import datetime
import json
import math
from pathlib import Path
import queue
import signal
import subprocess
import sys
import threading
import time
from typing import Any, Callable, Optional

import cv2
import numpy as np
from PIL import Image

from aideck_cpx_streamer.cpx import StreamerClient, StreamerMetadata
from aideck_cpx_streamer.plt_viewer import PltViewer
from aideck_cpx_streamer.utils import FrameSaver, InferenceSaver
from offload.geometry import TemporalFrameFilter, enhance_grayscale
from offload.kalman import (
    Attitude,
    Point,
    Pose,
    compute_subject_pose_in_odom_frame,
    frontnet_kf_default_config,
    frontnet_kf_update,
    pack_filtered_pose,
    quat_xyzw_to_yaw,
    quatdecompress,
    run_kf_on_series,
)
from offload.radio_monitor import RADIO_SNAPSHOT_KEYS, RadioLinkMonitor
from offload.wifi_monitor import WIFI_SNAPSHOT_KEYS, WifiMonitor


PART_A_SPOTS: list[tuple[str, float, float, float, float]] = [
    ("x1.0_y0.0_phi0", 1.0, 0.0, 0.0, 5.5),
    ("x1.5_y0.0_phi0", 1.5, 0.0, 0.0, 5.5),
    ("x2.0_y-0.5_phi0", 2.0, -0.5, 0.0, 5.5),
    ("x2.0_y0.0_phi0", 2.0, 0.0, 0.0, 5.5),
    ("x2.0_y+0.5_phi0", 2.0, 0.5, 0.0, 5.5),
    ("x2.5_y0.0_phi0", 2.5, 0.0, 0.0, 5.5),
    ("x3.0_y0.0_phi0", 3.0, 0.0, 0.0, 5.5),
    ("x2.0_y0.0_phi+45", 2.0, 0.0, math.radians(45.0), 5.5),
    ("x2.0_y0.0_phi-45", 2.0, 0.0, math.radians(-45.0), 5.5),
]


def _create_nanocockpit_plt_viewer(on_close: Callable[[], None]) -> PltViewer:
    """Instantiate upstream NanoCockpit PltViewer (plt_viewer.py:53-61) without CLI arg parsing."""
    import matplotlib.pyplot as plt

    viewer = PltViewer.__new__(PltViewer)
    plt.ion()
    viewer.fig, (viewer.ax, viewer.tof_ax) = plt.subplots(1, 2)
    viewer.fig.canvas.mpl_connect("close_event", lambda _ev: on_close())
    viewer.ax.axis("off")
    viewer.tof_ax.axis("off")
    viewer.im = None
    viewer.tof = None
    return viewer


def _git_head(repo_dir: Path) -> str:
    try:
        res = subprocess.run(
            ["git", "-C", str(repo_dir), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=2.0,
            check=False,
        )
        if res.returncode == 0:
            return res.stdout.strip()
    except OSError:
        pass
    return "unknown"


class AsyncPngWriter:
    """Background worker thread saving 8-bit grayscale frames without blocking CPX RX."""

    def __init__(self, out_dir: Path, maxsize: int = 512) -> None:
        self.out_dir = out_dir
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self._q: queue.Queue[Optional[tuple[Path, np.ndarray]]] = queue.Queue(maxsize=maxsize)
        self._thread = threading.Thread(target=self._worker, name="png-writer", daemon=True)
        self._written = 0
        self._dropped = 0
        self._thread.start()

    def submit(self, path: Path, frame: np.ndarray) -> bool:
        try:
            self._q.put((path, np.array(frame, copy=True)), timeout=1.0)
            return True
        except queue.Full:
            self._dropped += 1
            return False

    def _worker(self) -> None:
        while True:
            item = self._q.get()
            if item is None:
                self._q.task_done()
                break
            path, arr = item
            try:
                Image.fromarray(arr, mode="L").save(path)
                self._written += 1
            finally:
                self._q.task_done()

    def close(self) -> tuple[int, int]:
        self._q.put(None)
        self._thread.join(timeout=30.0)
        return self._written, self._dropped


class WebcamRecorder:
    """Synchronized external webcam recorder logging per-frame host timestamps and mean luma."""

    def __init__(self, device: str, out_dir: Path, width: int, height: int, fps: float) -> None:
        self.device = device
        self.out_dir = out_dir
        self.width = width
        self.height = height
        self.fps = fps
        self._stop_event = threading.Event()
        self._ready_event = threading.Event()
        self.error: Optional[str] = None
        self.frames_written = 0
        self._thread = threading.Thread(target=self._run, name="webcam-rec", daemon=True)

    def start(self) -> None:
        self._thread.start()
        self._ready_event.wait(timeout=5.0)

    def stop(self) -> None:
        self._stop_event.set()
        self._thread.join(timeout=5.0)

    def _open_cap(self) -> cv2.VideoCapture:
        dev: Any = int(self.device) if self.device.isdigit() else self.device
        cap = cv2.VideoCapture(dev, cv2.CAP_V4L2)
        if not cap.isOpened():
            cap = cv2.VideoCapture(dev)
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        cap.set(cv2.CAP_PROP_FPS, self.fps)
        return cap

    def _run(self) -> None:
        cap = self._open_cap()
        if not cap.isOpened():
            self.error = f"Failed to open webcam device {self.device}"
            self._ready_event.set()
            return

        actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or self.width
        actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or self.height
        actual_fps = float(cap.get(cv2.CAP_PROP_FPS)) or self.fps
        if actual_fps <= 1.0 or actual_fps > 120.0:
            actual_fps = self.fps

        video_path = self.out_dir / "webcam.mp4"
        ts_path = self.out_dir / "webcam_timestamps.csv"
        writer = cv2.VideoWriter(
            str(video_path),
            cv2.VideoWriter_fourcc(*"mp4v"),
            actual_fps,
            (actual_w, actual_h),
        )
        if not writer.isOpened():
            self.error = f"Failed to create VideoWriter at {video_path}"
            cap.release()
            self._ready_event.set()
            return

        self._ready_event.set()
        with ts_path.open("w", newline="", encoding="utf-8") as fh:
            cw = csv.writer(fh)
            cw.writerow(["webcam_idx", "host_ts_s", "mean_luma"])
            idx = 0
            while not self._stop_event.is_set():
                ok, frame = cap.read()
                ts_now = time.time()
                if not ok or frame is None:
                    time.sleep(0.005)
                    continue
                writer.write(frame)
                luma = float(np.mean(frame[::4, ::4]))
                cw.writerow([idx, f"{ts_now:.6f}", f"{luma:.3f}"])
                idx += 1
                self.frames_written = idx
        writer.release()
        cap.release()


def _align_gap8_predictions(rows: list[dict[str, Any]], gap8_lag: int) -> None:
    """Align GAP8 inference with the frame it was actually computed on."""
    n = len(rows)
    for i, row in enumerate(rows):
        if gap8_lag == 0:
            row["gap8_x"] = row["gap8_raw_x"]
            row["gap8_y"] = row["gap8_raw_y"]
            row["gap8_z"] = row["gap8_raw_z"]
            row["gap8_phi"] = row["gap8_raw_phi"]
            row["gap8_aligned_ok"] = 1
            continue

        j = i + gap8_lag
        if j < n and ((rows[j]["frame_id"] - row["frame_id"]) % 256) == gap8_lag:
            row["gap8_x"] = rows[j]["gap8_raw_x"]
            row["gap8_y"] = rows[j]["gap8_raw_y"]
            row["gap8_z"] = rows[j]["gap8_raw_z"]
            row["gap8_phi"] = rows[j]["gap8_raw_phi"]
            row["gap8_aligned_ok"] = 1
        else:
            row["gap8_x"] = float("nan")
            row["gap8_y"] = float("nan")
            row["gap8_z"] = float("nan")
            row["gap8_phi"] = float("nan")
            row["gap8_aligned_ok"] = 0


def _populate_aligned_kf_columns(rows: list[dict[str, Any]]) -> None:
    """Run exact 1:1 Frontnet KF over lag-aligned GAP8 predictions."""
    if not rows:
        return
    kf_out = run_kf_on_series(
        timestamps_s=[r["host_rx_ts_s"] for r in rows],
        xs=[r["gap8_x"] for r in rows],
        ys=[r["gap8_y"] for r in rows],
        zs=[r["gap8_z"] for r in rows],
        phis=[r["gap8_phi"] for r in rows],
        valid=[bool(r["gap8_aligned_ok"]) for r in rows],
    )
    for i, r in enumerate(rows):
        r["gap8_kf_x"] = float(kf_out["x"][i])
        r["gap8_kf_y"] = float(kf_out["y"][i])
        r["gap8_kf_z"] = float(kf_out["z"][i])
        r["gap8_kf_phi"] = float(kf_out["phi"][i])
        r["gap8_kf_vx"] = float(kf_out["vx"][i])
        r["gap8_kf_vy"] = float(kf_out["vy"][i])


STREAM_TRANSPORT_KEYS = (
    "gap8_dt_ms",
    "frame_jitter_ms",
    "frame_bytes",
    "stream_fps_1s",
    "stream_rx_mbps_1s",
    "drop_rate_win30_pct",
)


def _write_frames_csv(csv_path: Path, rows: list[dict[str, Any]]) -> None:
    fieldnames = [
        "seq",
        "frame_id",
        "frame_file",
        "gap8_ts_us",
        "host_rx_ts_s",
        "host_dt_ms",
        "dropped_since_prev",
        *STREAM_TRANSPORT_KEYS,
        "stm32_ts_ms",
        "gap8_rtt_ms",
        "gt_x",
        "gt_y",
        "gt_phi",
        "gap8_x",
        "gap8_y",
        "gap8_z",
        "gap8_phi",
        "gap8_aligned_ok",
        "gap8_kf_x",
        "gap8_kf_y",
        "gap8_kf_z",
        "gap8_kf_phi",
        "gap8_kf_vx",
        "gap8_kf_vy",
        "gap8_kf_ms",
        "drone_x",
        "drone_y",
        "drone_z",
        "drone_yaw",
        "world_kf_x",
        "world_kf_y",
        "world_kf_z",
        "world_kf_phi",
        "gap8_raw_x",
        "gap8_raw_y",
        "gap8_raw_z",
        "gap8_raw_phi",
        *WIFI_SNAPSHOT_KEYS,
        *RADIO_SNAPSHOT_KEYS,
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            out = {}
            for k in fieldnames:
                v = r.get(k, "")
                if isinstance(v, float):
                    out[k] = "" if math.isnan(v) else (f"{v:.6f}" if k == "host_rx_ts_s" else f"{v:.5f}")
                else:
                    out[k] = v
            writer.writerow(out)


def run_capture_session(
    mode: str,
    session_dir: Path,
    host: str = "aideck.local",
    port: int = 5000,
    udp_send: bool = True,
    send_reply: bool = False,
    duration_s: float = 0.0,
    max_frames: int = 0,
    gt_x: float = float("nan"),
    gt_y: float = float("nan"),
    gt_phi: float = float("nan"),
    gap8_lag: int = 1,
    wifi_stats: bool = True,
    wifi_iface: Optional[str] = None,
    ping_interval_s: float = 0.2,
    poll_interval_s: float = 0.2,
    webcam_dev: Optional[str] = None,
    webcam_res: str = "1920x1080",
    webcam_fps: float = 30.0,
    preview: bool = False,
    board_cols: int = 9,
    board_rows: int = 6,
    target_calib_frames: int = 30,
    calib_interval_s: float = 0.7,
    radio_uri: Optional[str] = None,
    stamped_pose: bool = False,
    send_world_kf: bool = False,
    enhance: str = "none",
    nanocockpit_dataset: bool = False,
    client_factory: Optional[Callable[[], Any]] = None,
) -> dict[str, Any]:
    """Run one live capture session and save frames, metadata CSV, Wi-Fi/radio logs, and summary."""
    session_dir.mkdir(parents=True, exist_ok=True)
    frames_dir = session_dir / "frames_raw"
    frames_dir.mkdir(parents=True, exist_ok=True)
    use_enhance = enhance.lower().strip() not in ("none", "raw", "nanocockpit")

    stop_event = threading.Event()
    png_writer = AsyncPngWriter(frames_dir)
    frames_enhanced_dir: Optional[Path] = None
    enhanced_writer: Optional[AsyncPngWriter] = None
    if use_enhance:
        frames_enhanced_dir = session_dir / "frames_enhanced"
        frames_enhanced_dir.mkdir(parents=True, exist_ok=True)
        enhanced_writer = AsyncPngWriter(frames_enhanced_dir)

    nc_frame_saver: Optional[FrameSaver] = None
    nc_inf_saver: Optional[InferenceSaver] = None
    if nanocockpit_dataset:
        nc_dir = session_dir / "nanocockpit_raw"
        nc_frame_saver = FrameSaver(str(nc_dir))
        nc_inf_saver = InferenceSaver(str(nc_dir))
        nc_frame_saver.open()
        nc_inf_saver.open()

    wifi_mon: Optional[WifiMonitor] = None
    if wifi_stats:
        wifi_mon = WifiMonitor(
            host=host,
            port=port,
            iface=wifi_iface,
            out_dir=session_dir,
            ping_interval_s=ping_interval_s,
            poll_interval_s=poll_interval_s,
        )
        wifi_mon.start()

    radio_mon: Optional[RadioLinkMonitor] = None
    if radio_uri:
        radio_mon = RadioLinkMonitor(uri=radio_uri, out_dir=session_dir, poll_interval_s=0.1)
        radio_mon.start()

    webcam_rec: Optional[WebcamRecorder] = None
    if webcam_dev:
        w_str, h_str = webcam_res.lower().split("x")
        webcam_rec = WebcamRecorder(
            device=webcam_dev,
            out_dir=session_dir,
            width=int(w_str),
            height=int(h_str),
            fps=webcam_fps,
        )
        webcam_rec.start()
        if webcam_rec.error:
            print(f"[warn] Webcam: {webcam_rec.error}", file=sys.stderr, flush=True)

    print(f"[capture] Mode={mode} | Output={session_dir} | Streamer={host}:{port}", flush=True)
    client = (
        client_factory()
        if client_factory is not None
        else StreamerClient(host=host, port=port, udp_send=udp_send)
    )

    def _shutdown_client() -> None:
        stop_event.set()
        try:
            client.shutdown()
        except Exception:
            pass
        # Wake MultiClientTransport.receive() if blocked on rx_queue.get()
        try:
            rx_q = getattr(getattr(getattr(client, "cpx", None), "transport", None), "rx_queue", None)
            if rx_q is not None:
                rx_q.put_nowait(None)
        except Exception:
            pass

    prev_sigint = signal.getsignal(signal.SIGINT)
    prev_sigterm = signal.getsignal(signal.SIGTERM)

    def _handle_sig(_signum, _frame) -> None:
        print("\n[capture] Stopping gracefully...", flush=True)
        _shutdown_client()

    signal.signal(signal.SIGINT, _handle_sig)
    signal.signal(signal.SIGTERM, _handle_sig)

    timer: Optional[threading.Timer] = None
    if duration_s > 0.0:
        timer = threading.Timer(duration_s, _shutdown_client)
        timer.daemon = True
        timer.start()

    rows: list[dict[str, Any]] = []
    seq = 0
    saved_calib = 0
    last_calib_save_t = 0.0
    prev_host_ts: Optional[float] = None
    prev_gap8_ts_us: Optional[int] = None
    prev_frame_id: Optional[int] = None
    total_dropped_ids = 0
    t_start = time.time()

    recent_frames_1s: deque[tuple[float, int]] = deque()
    recent_drops_30: deque[int] = deque(maxlen=30)
    host_dt_list: list[float] = []
    jitter_list: list[float] = []
    stream_mbps_list: list[float] = []

    body_kf = frontnet_kf_default_config()
    world_kf = frontnet_kf_default_config()
    world_kf_updates = 0
    kf_times_ms: list[float] = []
    temp_filter = TemporalFrameFilter(
        enabled=bool(use_enhance and enhance.lower().strip() in ("auto", "steady", "reinhard"))
    )
    plt_viewer_inst: Optional[PltViewer] = None

    try:
        for frame, _tof_frame, metadata in client.receive():
            if stop_event.is_set():
                break

            host_ts = time.time()
            if send_reply:
                try:
                    client.send_reply(metadata, None)
                except Exception:
                    pass

            inf_x = float(metadata.inference.x)
            inf_y = float(metadata.inference.y)
            inf_z = float(metadata.inference.z)
            inf_phi = float(metadata.inference.phi)
            stm32_state_ts = int(metadata.state.timestamp)
            drone_x = float(metadata.state.x) / 1000.0
            drone_y = float(metadata.state.y) / 1000.0
            drone_z = float(metadata.state.z) / 1000.0
            qx, qy, qz, qw = quatdecompress(int(metadata.state.quat))
            drone_yaw = quat_xyzw_to_yaw(qx, qy, qz, qw)

            t_kf0 = time.perf_counter()
            live_body_odom = frontnet_kf_update(
                body_kf,
                Pose(
                    position=Point(timestamp=host_ts, x=inf_x, y=inf_y, z=inf_z),
                    attitude=Attitude(timestamp=host_ts, yaw=inf_phi),
                ),
            )
            world_kf_x = float("nan")
            world_kf_y = float("nan")
            world_kf_z = float("nan")
            world_kf_phi = float("nan")
            if stm32_state_ts != 0:
                subj_pose = compute_subject_pose_in_odom_frame(
                    drone_x, drone_y, drone_z, drone_yaw,
                    inf_x, inf_y, inf_z, inf_phi,
                    timestamp_s=host_ts,
                )
                world_odom = frontnet_kf_update(world_kf, subj_pose)
                world_kf_x = world_odom.pose.position.x
                world_kf_y = world_odom.pose.position.y
                world_kf_z = world_odom.pose.position.z
                world_kf_phi = world_odom.pose.attitude.yaw
                world_kf_updates += 1
                if radio_mon is not None and send_world_kf:
                    radio_mon.send_appchannel(pack_filtered_pose(world_odom, stm32_state_ts if stamped_pose else None))
            gap8_kf_ms = (time.perf_counter() - t_kf0) * 1000.0
            kf_times_ms.append(gap8_kf_ms)

            frame_u8 = np.asarray(frame, dtype=np.uint8)
            frame_id = int(metadata.frame_id)
            gap8_ts_us = int(metadata.frame_timestamp)

            dropped_here = 0
            if prev_frame_id is not None:
                delta_id = (frame_id - prev_frame_id) % 256
                if delta_id > 1:
                    dropped_here = delta_id - 1
                    total_dropped_ids += dropped_here
            prev_frame_id = frame_id

            host_dt_ms = (host_ts - prev_host_ts) * 1000.0 if prev_host_ts is not None else 0.0
            if prev_gap8_ts_us is not None:
                delta_us = (gap8_ts_us - prev_gap8_ts_us) & 0xFFFFFFFF
                gap8_dt_ms = delta_us / 1000.0 if delta_us <= 5_000_000 else host_dt_ms
                frame_jitter_ms = host_dt_ms - gap8_dt_ms
            else:
                gap8_dt_ms = 0.0
                frame_jitter_ms = 0.0

            frame_bytes = int(frame_u8.nbytes)
            while recent_frames_1s and (host_ts - recent_frames_1s[0][0]) > 1.0:
                recent_frames_1s.popleft()
            recent_frames_1s.append((host_ts, frame_bytes))
            if len(recent_frames_1s) >= 2:
                win_dt = max(1e-3, host_ts - recent_frames_1s[0][0])
                stream_fps_1s = (len(recent_frames_1s) - 1) / win_dt
                stream_rx_mbps_1s = sum(b for _, b in recent_frames_1s) * 8.0 / 1e6 / win_dt
            else:
                stream_fps_1s = float("nan")
                stream_rx_mbps_1s = float("nan")

            recent_drops_30.append(dropped_here)
            drop_rate_win30_pct = sum(recent_drops_30) / max(1, len(recent_drops_30) + sum(recent_drops_30)) * 100.0

            if prev_host_ts is not None:
                host_dt_list.append(host_dt_ms)
                jitter_list.append(abs(frame_jitter_ms))
            if math.isfinite(stream_rx_mbps_1s):
                stream_mbps_list.append(stream_rx_mbps_1s)

            prev_host_ts = host_ts
            prev_gap8_ts_us = gap8_ts_us

            gap8_rtt_ms = float("nan")
            if metadata.reply_frame_timestamp != 0 and metadata.reply_recv_timestamp >= metadata.reply_frame_timestamp:
                gap8_rtt_ms = (metadata.reply_recv_timestamp - metadata.reply_frame_timestamp) / 1000.0

            save_this_frame = True
            board_found = False
            if mode == "calib":
                flags = cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY
                board_found, corners = cv2.findChessboardCornersSB(frame_u8, (board_cols, board_rows), flags=flags)
                if not board_found:
                    board_found, corners = cv2.findChessboardCorners(
                        frame_u8,
                        (board_cols, board_rows),
                        flags=cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE,
                    )
                save_this_frame = bool(board_found and (host_ts - last_calib_save_t) >= calib_interval_s)
                if save_this_frame:
                    last_calib_save_t = host_ts
                    saved_calib += 1
                    print(f"\n[calib] Captured checkerboard frame {saved_calib}/{target_calib_frames}", flush=True)

            if use_enhance and (preview or save_this_frame):
                filtered_f = temp_filter.apply_float(frame_u8)
                frame_enhanced = enhance_grayscale(filtered_f, mode=enhance)
            else:
                frame_enhanced = None

            if preview:
                if mode == "calib":
                    vis = cv2.cvtColor(frame_enhanced if frame_enhanced is not None else frame_u8, cv2.COLOR_GRAY2BGR)
                    if board_found and corners is not None:
                        cv2.drawChessboardCorners(vis, (board_cols, board_rows), corners, board_found)
                    vis_big = cv2.resize(vis, (480, 480), interpolation=cv2.INTER_LINEAR)
                    cv2.putText(
                        vis_big,
                        f"seq={seq} id={frame_id} raw=({inf_x:.2f},{inf_y:.2f}) kf=({live_body_odom.pose.position.x:.2f},{live_body_odom.pose.position.y:.2f})",
                        (8, 22),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.46,
                        (0, 255, 0),
                        1,
                    )
                    cv2.imshow("Himax Streamer Calibration Preview (q to quit)", vis_big)
                    if (cv2.waitKey(1) & 0xFF) == ord("q"):
                        _shutdown_client()
                        break
                else:
                    if plt_viewer_inst is None:
                        plt_viewer_inst = _create_nanocockpit_plt_viewer(_shutdown_client)
                    disp_frame = frame_enhanced if frame_enhanced is not None else frame_u8
                    plt_viewer_inst.display(disp_frame, _tof_frame, metadata)

            if save_this_frame:
                fname = f"{seq:05d}.png"
                png_writer.submit(frames_dir / fname, frame_u8)
                if enhanced_writer is not None and frames_enhanced_dir is not None:
                    enhanced_writer.submit(
                        frames_enhanced_dir / fname,
                        frame_enhanced if frame_enhanced is not None else frame_u8,
                    )
                if nc_frame_saver is not None and nc_inf_saver is not None:
                    nc_frame_saver.save(frame_u8, _tof_frame, metadata)
                    nc_inf_saver.save(metadata, [inf_x, inf_y, inf_z, inf_phi])
                wifi_snap = wifi_mon.latest_snapshot() if wifi_mon is not None else {}
                radio_snap = radio_mon.latest_snapshot() if radio_mon is not None else {}

                row_dict: dict[str, Any] = {
                    "seq": seq,
                    "frame_id": frame_id,
                    "frame_file": f"frames_raw/{fname}",
                    "gap8_ts_us": gap8_ts_us,
                    "host_rx_ts_s": host_ts,
                    "host_dt_ms": host_dt_ms,
                    "dropped_since_prev": dropped_here,
                    "gap8_dt_ms": gap8_dt_ms,
                    "frame_jitter_ms": frame_jitter_ms,
                    "frame_bytes": frame_bytes,
                    "stream_fps_1s": stream_fps_1s,
                    "stream_rx_mbps_1s": stream_rx_mbps_1s,
                    "drop_rate_win30_pct": drop_rate_win30_pct,
                    "stm32_ts_ms": int(metadata.inference.stm32_timestamp),
                    "gap8_rtt_ms": gap8_rtt_ms,
                    "gt_x": gt_x,
                    "gt_y": gt_y,
                    "gt_phi": gt_phi,
                    "gap8_kf_ms": gap8_kf_ms,
                    "drone_x": drone_x if stm32_state_ts != 0 else float("nan"),
                    "drone_y": drone_y if stm32_state_ts != 0 else float("nan"),
                    "drone_z": drone_z if stm32_state_ts != 0 else float("nan"),
                    "drone_yaw": drone_yaw if stm32_state_ts != 0 else float("nan"),
                    "world_kf_x": world_kf_x,
                    "world_kf_y": world_kf_y,
                    "world_kf_z": world_kf_z,
                    "world_kf_phi": world_kf_phi,
                    "gap8_raw_x": inf_x,
                    "gap8_raw_y": inf_y,
                    "gap8_raw_z": inf_z,
                    "gap8_raw_phi": inf_phi,
                }
                for wk in WIFI_SNAPSHOT_KEYS:
                    row_dict[wk] = wifi_snap.get(wk, float("nan"))
                for rk in RADIO_SNAPSHOT_KEYS:
                    row_dict[rk] = radio_snap.get(rk, float("nan"))
                rows.append(row_dict)
                seq += 1

            if max_frames > 0 and seq >= max_frames:
                _shutdown_client()
                break
            if mode == "calib" and saved_calib >= target_calib_frames:
                _shutdown_client()
                break
    finally:
        if timer is not None:
            timer.cancel()
        _shutdown_client()
        signal.signal(signal.SIGINT, prev_sigint)
        signal.signal(signal.SIGTERM, prev_sigterm)
        if preview:
            if plt_viewer_inst is not None:
                try:
                    import matplotlib.pyplot as plt

                    plt.close(plt_viewer_inst.fig)
                except Exception:
                    pass
            try:
                cv2.destroyAllWindows()
            except Exception:
                pass
        if webcam_rec is not None:
            webcam_rec.stop()
        written_pngs, dropped_pngs = png_writer.close()
        if enhanced_writer is not None:
            enhanced_writer.close()
        if nc_frame_saver is not None:
            nc_frame_saver.close()
        if nc_inf_saver is not None:
            nc_inf_saver.close()

        wifi_summary: dict[str, Any] = {}
        if wifi_mon is not None:
            wifi_mon.stop()
            wifi_mon.write_summary()
            wifi_summary = wifi_mon.summary_dict()

        radio_summary: dict[str, Any] = {}
        if radio_mon is not None:
            radio_mon.stop()
            radio_mon.write_summary()
            radio_summary = radio_mon.summary_dict()

        _align_gap8_predictions(rows, gap8_lag=gap8_lag)
        _populate_aligned_kf_columns(rows)
        _write_frames_csv(session_dir / "frames.csv", rows)

        if wifi_mon is not None or radio_mon is not None:
            try:
                from offload.analysis import plot_wifi_diagnostics

                plot_wifi_diagnostics(session_dir, session_dir / "wifi_diagnostics.png")
            except Exception:
                pass

        elapsed_s = max(1e-6, time.time() - t_start)
        if len(rows) >= 2:
            span_s = max(1e-6, rows[-1]["host_rx_ts_s"] - rows[0]["host_rx_ts_s"])
            actual_fps = (len(rows) - 1) / span_s
        else:
            actual_fps = len(rows) / elapsed_s

        stream_summary = {
            "host_dt_median_ms": round(float(np.median(host_dt_list)), 3) if host_dt_list else None,
            "host_dt_p95_ms": round(float(np.percentile(host_dt_list, 95)), 3) if host_dt_list else None,
            "frame_jitter_p95_ms": round(float(np.percentile(jitter_list, 95)), 3) if jitter_list else None,
            "stream_rx_mbps_mean": round(float(np.mean(stream_mbps_list)), 4) if stream_mbps_list else None,
        }

        nanocockpit_dir = Path(__file__).resolve().parents[1] / "vendor" / "nanocockpit"
        meta = {
            "mode": mode,
            "label": session_dir.name,
            "host": host,
            "port": port,
            "gap8_lag": gap8_lag,
            "gt_x": None if math.isnan(gt_x) else gt_x,
            "gt_y": None if math.isnan(gt_y) else gt_y,
            "gt_phi": None if math.isnan(gt_phi) else gt_phi,
            "frames_saved": len(rows),
            "png_written": written_pngs,
            "png_dropped": dropped_pngs,
            "dropped_frame_ids": total_dropped_ids,
            "actual_fps": round(actual_fps, 3),
            "duration_s": round(elapsed_s, 3),
            "nanocockpit_commit": _git_head(nanocockpit_dir),
            "webcam_frames": webcam_rec.frames_written if webcam_rec is not None else 0,
            "kf_summary": {
                "gap8_kf_med_ms": round(float(np.median(kf_times_ms)), 4) if kf_times_ms else None,
                "world_kf_updates": world_kf_updates,
                "radio_uri": radio_mon.resolved_uri if radio_mon is not None else radio_uri,
            },
            "stream_summary": stream_summary,
            "wifi_summary": wifi_summary,
            "radio_summary": radio_summary,
        }
        (session_dir / "session_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    print(
        f"\n[capture] Saved {len(rows)} frames ({actual_fps:.2f} fps, "
        f"{total_dropped_ids} dropped IDs, dt_p95={stream_summary['host_dt_p95_ms']} ms) to {session_dir}",
        flush=True,
    )
    if wifi_summary:
        print(
            f"[wifi]    ip={wifi_summary.get('target_ip')} ping={wifi_summary.get('ping_median_ms')}/{wifi_summary.get('ping_p95_ms')} ms "
            f"jitter_med={wifi_summary.get('ping_jitter_median_ms')} ms loss={wifi_summary.get('ping_loss_pct')}% "
            f"rssi={wifi_summary.get('signal_mean_dbm')} dBm tcp_rtt={wifi_summary.get('tcp_rtt_median_ms')} ms "
            f"cwnd={wifi_summary.get('tcp_cwnd_last')} st_rx={wifi_summary.get('station_rx_mbps_mean')} Mbps "
            f"retries_delta={wifi_summary.get('tx_retries_delta')}",
            flush=True,
        )
    if radio_summary and radio_summary.get("samples", 0) > 0:
        print(
            f"[radio]   uri={radio_summary.get('uri')} lq_mean={radio_summary.get('link_quality_mean_pct')}% "
            f"rssi_mean={radio_summary.get('uplink_rssi_mean_dbm')} dBm lat_med={radio_summary.get('latency_median_ms')} ms "
            f"vbat={radio_summary.get('cf_vbat_mean_v')} V",
            flush=True,
        )
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["calib", "static", "dynamic"], default="dynamic", help="Session mode (default: dynamic)")
    parser.add_argument("--host", default="aideck.local", help="AI-deck hostname or IP (default: aideck.local)")
    parser.add_argument("--port", type=int, default=5000, help="AI-deck CPX TCP port (default: 5000)")
    parser.add_argument("--no-udp-send", action="store_false", dest="udp_send", help="Disable UDP for CPX replies")
    parser.add_argument("--send-reply", action="store_true", help="Send CPX StreamerStats reply per frame (for GAP8 RTT)")
    parser.add_argument("--out-dir", default="data", help="Root output directory")
    parser.add_argument("--label", default=None, help="Session subfolder name")
    parser.add_argument("--duration", type=float, default=0.0, help="Capture duration in seconds (0 = until Ctrl+C)")
    parser.add_argument("--max-frames", type=int, default=0, help="Stop after N frames (0 = unlimited)")
    parser.add_argument("--gt-x", type=float, default=float("nan"), help="Static GT x [m]")
    parser.add_argument("--gt-y", type=float, default=float("nan"), help="Static GT y [m]")
    parser.add_argument("--gt-phi", type=float, default=float("nan"), help="Static GT phi [rad]")
    parser.add_argument("--gap8-lag", type=int, default=1, help="GAP8 metadata.inference lag in frames (1 for upstream pulp-frontnet)")
    parser.add_argument("--guided-part-a", action="store_true", help="Interactive wizard walking through all 7 Part A spots + +/-45 deg turns")
    parser.add_argument("--no-wifi-stats", action="store_true", help="Disable ping/iw/ss Wi-Fi telemetry collection")
    parser.add_argument("--wifi-iface", default=None, help="Wireless interface override (auto-detected by default)")
    parser.add_argument("--ping-interval", type=float, default=0.2, help="ICMP ping interval in seconds (min 0.2 without root)")
    parser.add_argument("--poll-interval", type=float, default=0.2, help="iw/ss/netdev polling interval in seconds (default: 0.2 = 5 Hz)")
    parser.add_argument("--webcam", default=None, help="Optional webcam device path or index (e.g. /dev/video0)")
    parser.add_argument("--webcam-res", default="1920x1080", help="Webcam capture WxH")
    parser.add_argument("--webcam-fps", type=float, default=30.0, help="Webcam capture FPS")
    parser.add_argument("--preview", action="store_true", help="Show live NanoCockpit PltViewer window of incoming Himax frames")
    parser.add_argument("--board-cols", type=int, default=9, help="Checkerboard inner corners (cols)")
    parser.add_argument("--board-rows", type=int, default=6, help="Checkerboard inner corners (rows)")
    parser.add_argument("--target-frames", type=int, default=30, help="Checkerboard frames to capture in calib mode")
    parser.add_argument("--radio-uri", default=None, help="Optional Crazyradio URI ('auto' or radio://...) for link telemetry & AppChannel")
    parser.add_argument("--no-radio", action="store_true", help="Disable Crazyradio PA link telemetry")
    parser.add_argument("--stamped-pose", action="store_true", help="Send 20B stamped pose (with src_ts_ms) over AppChannel")
    parser.add_argument("--send-world-kf", action="store_true", help="Forward 16B/20B world KF pose over Crazyradio AppChannel")
    parser.add_argument(
        "--enhance",
        choices=["none", "nanocockpit", "raw", "auto", "steady", "bright", "clahe", "stretch"],
        default="none",
        help="Frame tone-mapping (default: none — exact unmodified NanoCockpit raw frames)",
    )
    parser.add_argument(
        "--nanocockpit-dataset",
        action="store_true",
        help="Also save camera_raw/camera_rgb/metadata.csv/inference.csv via upstream NanoCockpit FrameSaver/InferenceSaver",
    )
    args = parser.parse_args()
    effective_radio_uri = None if args.no_radio else args.radio_uri

    out_root = Path(args.out_dir)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    if args.mode == "static" and args.guided_part_a:
        batch_dir = out_root / f"part_a_{stamp}"
        print(f"[part-a] Guided capture across {len(PART_A_SPOTS)} configurations -> {batch_dir}")
        for idx, (spot_label, gx, gy, gphi, default_dur) in enumerate(PART_A_SPOTS, start=1):
            dur = args.duration if args.duration > 0.0 else default_dur
            print(
                f"\n=== Spot {idx}/{len(PART_A_SPOTS)}: {spot_label} | "
                f"Stand at x={gx:.2f} m, y={gy:+.2f} m, phi={math.degrees(gphi):+.0f} deg ==="
            )
            resp = input("Press ENTER to record (or 's' to skip, 'q' to quit): ").strip().lower()
            if resp == "q":
                break
            if resp == "s":
                continue
            run_capture_session(
                mode="static",
                session_dir=batch_dir / spot_label,
                host=args.host,
                port=args.port,
                udp_send=args.udp_send,
                send_reply=args.send_reply,
                duration_s=dur,
                max_frames=args.max_frames,
                gt_x=gx,
                gt_y=gy,
                gt_phi=gphi,
                gap8_lag=args.gap8_lag,
                wifi_stats=not args.no_wifi_stats,
                wifi_iface=args.wifi_iface,
                ping_interval_s=args.ping_interval,
                poll_interval_s=args.poll_interval,
                preview=args.preview,
                radio_uri=effective_radio_uri,
                stamped_pose=args.stamped_pose,
                send_world_kf=args.send_world_kf,
                enhance=args.enhance,
                nanocockpit_dataset=args.nanocockpit_dataset,
            )
        return

    default_subdir = {
        "calib": f"calib_{stamp}",
        "static": f"part_a/{args.label or f'static_{stamp}'}",
        "dynamic": f"part_b/{args.label or f'clip_{stamp}'}",
    }[args.mode]
    if args.label and (args.mode == "calib" or (args.out_dir != "data" and not args.guided_part_a)):
        session_dir = out_root / args.label
    else:
        session_dir = out_root / default_subdir

    run_capture_session(
        mode=args.mode,
        session_dir=session_dir,
        host=args.host,
        port=args.port,
        udp_send=args.udp_send,
        send_reply=args.send_reply,
        duration_s=args.duration,
        max_frames=args.max_frames,
        gt_x=args.gt_x,
        gt_y=args.gt_y,
        gt_phi=args.gt_phi,
        gap8_lag=args.gap8_lag,
        wifi_stats=not args.no_wifi_stats,
        wifi_iface=args.wifi_iface,
        ping_interval_s=args.ping_interval,
        poll_interval_s=args.poll_interval,
        webcam_dev=args.webcam,
        webcam_res=args.webcam_res,
        webcam_fps=args.webcam_fps,
        preview=args.preview,
        board_cols=args.board_cols,
        board_rows=args.board_rows,
        target_calib_frames=args.target_frames,
        radio_uri=effective_radio_uri,
        stamped_pose=args.stamped_pose,
        send_world_kf=args.send_world_kf,
        enhance=args.enhance,
        nanocockpit_dataset=args.nanocockpit_dataset,
    )


if __name__ == "__main__":
    main()
