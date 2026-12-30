#!/usr/bin/env python3
"""Live laptop NPU offload server + OpenCV dashboard for STnet on GAP8 AI-deck.

Bidirectional CPX over Wi-Fi (draining TCP receive; 25-byte OffboardBuffer
STREAMER_TYPE_INFERENCE replies over UDP by default or TCP with --no-udp-send).
Zero changes to NINA or STM32 binaries.
"""

from __future__ import annotations

import argparse
from collections import deque
import csv
import ctypes
import json
import math
from pathlib import Path
import struct
import time
import types
from typing import Any, Iterator, Optional

import cv2
import numpy as np
from aideck_cpx_streamer.cpx import StreamerClient
from aideck_cpx_streamer.cpx.cpx import CPXPacket
from aideck_cpx_streamer.cpx.streamer import OffboardBuffer, StreamerType
from aideck_cpx_streamer.cpx.transport.tcp import CPX_TCP_MTU, TCPHeader

from offload.geometry import compute_frame_markers, default_himax_intrinsics
from offload.models.metrabs_ov_runner import MetrabsOvRunner


SRV_APPCHANNEL_FMT = "<HBBff"  # 12 bytes matching STM32 srv_app_pkt_t


def _pack_srv_appchannel_pkt(frame_id: int, detected: bool, srv_x: float, srv_y: float) -> bytes:
    det = 1 if detected else 0
    x = float(srv_x) if det else 0.0
    y = float(srv_y) if det else 0.0
    return struct.pack(SRV_APPCHANNEL_FMT, int(frame_id) & 0xFF, det, 0, x, y)


def pack_wifi_offboard_reply(
    metadata: Any,
    detected: bool,
    srv_x: float,
    srv_y: float,
    srv_z: float = 0.0,
    srv_phi: float = 0.0,
) -> OffboardBuffer:
    """Pack 25-byte Wi-Fi CPX OffboardBuffer matching GAP8 offboard_buffer_t (<IBIffff)."""
    reply = OffboardBuffer()
    reply.stats.reply_frame_timestamp = int(metadata.frame_timestamp) & 0xFFFFFFFF
    reply.stats.reply_frame_id = int(metadata.frame_id) & 0xFF
    if detected:
        # Non-zero sentinel prevents dropping valid detections before STM32 !STA arrives.
        reply.inference_stamped.stm32_timestamp = (int(metadata.state.timestamp) & 0xFFFFFFFF) or 1
        reply.inference_stamped.x = float(srv_x)
        reply.inference_stamped.y = float(srv_y)
        reply.inference_stamped.z = float(srv_z)
        reply.inference_stamped.phi = float(srv_phi)
    else:
        reply.inference_stamped.stm32_timestamp = 0
        reply.inference_stamped.x = 0.0
        reply.inference_stamped.y = 0.0
        reply.inference_stamped.z = 0.0
        reply.inference_stamped.phi = 0.0
    return reply


def send_wifi_server_pose(
    client: StreamerClient,
    metadata: Any,
    detected: bool,
    srv_x: float,
    srv_y: float,
    srv_z: float = 0.0,
    srv_phi: float = 0.0,
) -> bool:
    """Send 25-byte pose reply over Wi-Fi CPX (STREAMER_TYPE_INFERENCE)."""
    reply = pack_wifi_offboard_reply(metadata, detected, srv_x, srv_y, srv_z, srv_phi)
    try:
        client.send_buffer(StreamerType.INFERENCE, reply)
        client.replies_sent = True
        return True
    except OSError as exc:
        print(f"[cpx] Wi-Fi reply send failed: {exc}", flush=True)
        return False


def _iter_cpx_tcp_packets(
    stream_iter: Iterator[tuple[bool, bytes]],
    on_oversize: Any = None,
) -> Iterator[tuple[bool, Optional[CPXPacket]]]:
    header_size = ctypes.sizeof(TCPHeader)
    buf = bytearray()
    tcp_header: Optional[TCPHeader] = None

    for reset, chunk in stream_iter:
        if reset:
            buf.clear()
            tcp_header = None
            yield True, None
            continue

        buf.extend(chunk)
        while True:
            if tcp_header is None:
                if len(buf) < header_size:
                    break
                tcp_header = TCPHeader.from_buffer_copy(buf)
                del buf[:header_size]

            expected_length = tcp_header.length
            if expected_length > CPX_TCP_MTU:
                if on_oversize is not None:
                    on_oversize(expected_length)
                return

            if len(buf) < expected_length:
                break

            payload = bytes(buf[:expected_length])
            del buf[:expected_length]
            packet = CPXPacket(tcp_header.cpx, payload)
            tcp_header = None
            yield False, packet


def _install_draining_tcp_receive(client: StreamerClient) -> None:
    tcp_transport = client.cpx.transport.tcp_transport

    def _on_oversize(expected_length: int) -> None:
        tcp_transport.log(
            f"Length ({expected_length}) in TCP header is over the supported maximum ({CPX_TCP_MTU}), resetting"
        )
        tcp_transport.disconnect()

    def _draining_receive(self) -> Iterator[tuple[bool, Optional[CPXPacket]]]:
        return _iter_cpx_tcp_packets(self._receive_stream(), on_oversize=_on_oversize)

    tcp_transport.receive = types.MethodType(_draining_receive, tcp_transport)


def _project_pt(K: np.ndarray, xyz_cf: tuple[float, float, float]) -> Optional[tuple[int, int]]:
    """Project Crazyflie body-frame (x=fwd, y=left, z=up) meter point to 160x160 px."""
    x_fwd, y_left, z_up = xyz_cf
    if x_fwd <= 0.15:
        return None
    u = float(K[0, 0]) * (-y_left / x_fwd) + float(K[0, 2])
    v = float(K[1, 1]) * (-z_up / x_fwd) + float(K[1, 2])
    if 0.0 <= u < 160.0 and 0.0 <= v < 160.0:
        return int(round(u)), int(round(v))
    return None


def _draw_dashed_line(
    img: np.ndarray,
    p1: tuple[int, int],
    p2: tuple[int, int],
    color: tuple[int, int, int],
    thickness: int = 1,
    dash: int = 6,
    gap: int = 4,
) -> None:
    x1, y1 = float(p1[0]), float(p1[1])
    x2, y2 = float(p2[0]), float(p2[1])
    dist_px = math.hypot(x2 - x1, y2 - y1)
    if dist_px < 1.0:
        return
    step = float(dash + gap)
    n_steps = int(dist_px // step) + 1
    dx, dy = (x2 - x1) / dist_px, (y2 - y1) / dist_px
    for i in range(n_steps):
        s0 = i * step
        s1 = min(dist_px, s0 + float(dash))
        if s0 >= dist_px:
            break
        pt0 = (int(round(x1 + dx * s0)), int(round(y1 + dy * s0)))
        pt1 = (int(round(x1 + dx * s1)), int(round(y1 + dy * s1)))
        cv2.line(img, pt0, pt1, color, thickness, cv2.LINE_AA)


def _draw_pill_cv(
    img: np.ndarray,
    text: str,
    cx: int,
    cy: int,
    color: tuple[int, int, int],
) -> None:
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale_f = 0.40
    (tw, th), _ = cv2.getTextSize(text, font, scale_f, 1)
    pad_x, pad_y = 4, 3
    bw, bh = tw + pad_x * 2, th + pad_y * 2
    x0 = max(2, min(img.shape[1] - bw - 2, cx - bw // 2))
    y0 = max(36, min(img.shape[0] - bh - 24, cy - bh // 2))
    cv2.rectangle(img, (x0, y0), (x0 + bw, y0 + bh), (18, 22, 28), -1)
    cv2.rectangle(img, (x0, y0), (x0 + bw, y0 + bh), color, 1)
    cv2.putText(img, text, (x0 + pad_x, y0 + bh - pad_y - 1), font, scale_f, color, 1, cv2.LINE_AA)


def _draw_diamond(
    img: np.ndarray,
    cx: int,
    cy: int,
    r: int,
    color: tuple[int, int, int],
    thickness: int = 2,
) -> None:
    pts = np.array([[cx, cy - r], [cx + r, cy], [cx, cy + r], [cx - r, cy]], dtype=np.int32)
    cv2.polylines(img, [pts], isClosed=True, color=color, thickness=thickness, lineType=cv2.LINE_AA)
    cv2.circle(img, (cx, cy), 2, color, -1)


def _draw_dashboard(
    frame_gray: np.ndarray,
    K: np.ndarray,
    frame_count: int,
    frame_id: int,
    infer_ms: float,
    offload_hz: float,
    onboard_xy: tuple[float, float],
    srv_pred,
    onboard_trail: deque[tuple[float, float]],
    srv_trail: deque[tuple[float, float]],
    dist: Optional[np.ndarray] = None,
    onboard_z: float = 0.0,
) -> np.ndarray:
    """Render 900x480 live dashboard: offloaded frame (left) + 2D radar & telemetry (right)."""
    scale = 3
    img_bgr = cv2.cvtColor(frame_gray, cv2.COLOR_GRAY2BGR)
    vis = cv2.resize(img_bgr, (160 * scale, 160 * scale), interpolation=cv2.INTER_NEAREST)
    srv_col = (80, 240, 100)   # green BGR
    onl_col = (20, 175, 245)   # amber BGR
    h_in, w_in = int(frame_gray.shape[0]), int(frame_gray.shape[1])

    # Subtle GAP8 160x96 crop line
    if h_in > 96:
        y_crop = 96 * scale
        _draw_dashed_line(vis, (0, y_crop), (vis.shape[1] - 1, y_crop), (160, 170, 185), thickness=1)
        cv2.putText(vis, "GAP8 160x96", (6, y_crop - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (200, 210, 225), 1, cv2.LINE_AA)

    markers = compute_frame_markers(
        K,
        dist,
        onboard_xy,
        float(onboard_z),
        bool(srv_pred.detected),
        (float(srv_pred.x), float(srv_pred.y), float(srv_pred.z)),
        width=w_in,
        height=h_in,
    )
    srv_m = markers["srv"]
    onl_m = markers["online"]
    sx_px = int(round(srv_m["u"] * scale)) if srv_m is not None else 0
    sy_px = int(round(srv_m["v"] * scale)) if srv_m is not None else 0
    ox_px = int(round(onl_m["u"] * scale)) if onl_m is not None else 0
    oy_px = int(round(onl_m["v"] * scale)) if onl_m is not None else 0

    if srv_m is not None and onl_m is not None and srv_m["in_frame"] and onl_m["in_frame"]:
        _draw_dashed_line(vis, (ox_px, oy_px), (sx_px, sy_px), (220, 225, 235), thickness=1, dash=4, gap=4)

    onl_pill_cy: Optional[int] = None
    if onl_m is not None:
        if onl_m["in_frame"]:
            if onl_m["bearing_only"]:
                _draw_dashed_line(vis, (ox_px, 35), (ox_px, min(96, h_in) * scale), onl_col, thickness=1, dash=5, gap=4)
            _draw_diamond(vis, ox_px, oy_px, 9, onl_col, thickness=2)
            onl_pill_cy = oy_px - 20 if oy_px > 60 else oy_px + 22
            _draw_pill_cv(vis, f"ONLINE {onboard_xy[0]:.2f}m", ox_px, onl_pill_cy, onl_col)
        else:
            cx_c = max(48, min(vis.shape[1] - 48, ox_px))
            cy_c = max(48, min(vis.shape[0] - 32, oy_px))
            lbl = f"< ONLINE {onboard_xy[0]:.2f}m" if ox_px < 0 else f"ONLINE {onboard_xy[0]:.2f}m >"
            _draw_pill_cv(vis, lbl, cx_c, cy_c, onl_col)
            onl_pill_cy = cy_c

    if srv_m is not None:
        if srv_m["in_frame"]:
            cv2.circle(vis, (sx_px, sy_px), 10, srv_col, 2, cv2.LINE_AA)
            cv2.line(vis, (sx_px - 15, sy_px), (sx_px - 6, sy_px), srv_col, 2, cv2.LINE_AA)
            cv2.line(vis, (sx_px + 6, sy_px), (sx_px + 15, sy_px), srv_col, 2, cv2.LINE_AA)
            cv2.line(vis, (sx_px, sy_px - 15), (sx_px, sy_px - 6), srv_col, 2, cv2.LINE_AA)
            cv2.line(vis, (sx_px, sy_px + 6), (sx_px, sy_px + 15), srv_col, 2, cv2.LINE_AA)
            cv2.circle(vis, (sx_px, sy_px), 2, srv_col, -1)
            srv_pill_cy = sy_px + 22 if sy_px < vis.shape[0] - 54 else sy_px - 22
            if onl_pill_cy is not None and abs(srv_pill_cy - onl_pill_cy) < 22 and abs(sx_px - ox_px) < 120:
                srv_pill_cy = onl_pill_cy + 24 if onl_pill_cy + 24 <= vis.shape[0] - 34 else max(48, onl_pill_cy - 24)
            _draw_pill_cv(vis, f"SERVER {srv_pred.x:.2f}m", sx_px, srv_pill_cy, srv_col)
        else:
            cx_c = max(48, min(vis.shape[1] - 48, sx_px))
            cy_c = max(48, min(vis.shape[0] - 32, sy_px))
            lbl = f"< SERVER {srv_pred.x:.2f}m" if sx_px < 0 else f"SERVER {srv_pred.x:.2f}m >"
            _draw_pill_cv(vis, lbl, cx_c, cy_c, srv_col)

    cv2.rectangle(vis, (0, 0), (480, 34), (20, 24, 32), -1)
    status_txt = f"OFFLOADED #{frame_count} (id={frame_id}) | NPU {infer_ms:.1f}ms | {offload_hz:.1f} Hz"
    cv2.putText(vis, status_txt, (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (240, 245, 255), 1, cv2.LINE_AA)
    cv2.rectangle(vis, (0, 458), (480, 480), (18, 22, 28), -1)
    cv2.putText(vis, "Green: Server (NPU)  |  Amber: Online (GAP8)", (10, 473), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (220, 228, 240), 1, cv2.LINE_AA)

    panel = np.full((480, 420, 3), (18, 22, 28), dtype=np.uint8)
    cv2.putText(panel, "STnet Offload Server (Intel NPU)", (16, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2, cv2.LINE_AA)

    det_color = srv_col if srv_pred.detected else (70, 90, 240)
    det_label = "SERVER: DETECTED" if srv_pred.detected else "SERVER: MISSED (GAP8 fallback)"
    cv2.putText(panel, det_label, (16, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.52, det_color, 1, cv2.LINE_AA)

    cv2.putText(
        panel,
        f"Online GAP8 (x,y): ({onboard_xy[0]:+.2f}, {onboard_xy[1]:+.2f}) m",
        (16, 86),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        onl_col,
        1,
        cv2.LINE_AA,
    )
    if srv_pred.detected:
        srv_txt = f"Server NPU  (x,y): ({srv_pred.x:+.2f}, {srv_pred.y:+.2f}) m"
    else:
        srv_txt = "Server NPU  (x,y): (  -- ,   -- ) m"
    cv2.putText(panel, srv_txt, (16, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.48, srv_col, 1, cv2.LINE_AA)

    rx0, ry0, rw, rh = 20, 132, 380, 320
    cv2.rectangle(panel, (rx0, ry0), (rx0 + rw, ry0 + rh), (32, 38, 48), -1)
    cv2.rectangle(panel, (rx0, ry0), (rx0 + rw, ry0 + rh), (70, 80, 95), 1)

    def to_radar_unclamped(x_m: float, y_m: float) -> tuple[int, int]:
        px = int(round(rx0 + rw * 0.5 - (y_m / 2.0) * (rw * 0.45)))
        py = int(round(ry0 + rh - 18 - (x_m / 4.5) * (rh - 36)))
        return px, py

    def to_radar(x_m: float, y_m: float) -> tuple[int, int]:
        px, py = to_radar_unclamped(x_m, y_m)
        return max(rx0 + 4, min(rx0 + rw - 4, px)), max(ry0 + 4, min(ry0 + rh - 18, py))

    drone_px = (rx0 + rw // 2, ry0 + rh - 18)
    for r_m in (1.0, 2.0, 3.0, 4.0):
        ry_line = int(round(ry0 + rh - 18 - (r_m / 4.5) * (rh - 36)))
        cv2.line(panel, (rx0, ry_line), (rx0 + rw, ry_line), (45, 52, 65), 1)
        cv2.putText(panel, f"{r_m:.0f}m", (rx0 + 6, ry_line - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (120, 130, 145), 1)

    # +/-43.5 deg (87 deg HFOV) cone lines
    fov_tan = math.tan(math.radians(43.5))
    for sgn in (-1.0, 1.0):
        x_hit = min(4.5, 2.0 / fov_tan)
        y_hit = sgn * x_hit * fov_tan
        _draw_dashed_line(panel, drone_px, to_radar(x_hit, y_hit), (120, 150, 180), thickness=1, dash=4, gap=4)

    cv2.putText(panel, "+y L", (rx0 + 6, ry0 + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (140, 150, 165), 1)
    cv2.putText(panel, "-y R", (rx0 + rw - 38, ry0 + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (140, 150, 165), 1)

    cv2.circle(panel, drone_px, 6, (255, 255, 255), -1)
    cv2.putText(panel, "Drone", (drone_px[0] + 8, drone_px[1] + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (200, 200, 210), 1)

    for ox, oy in onboard_trail:
        if math.isfinite(ox) and math.isfinite(oy):
            cv2.circle(panel, to_radar(ox, oy), 2, onl_col, -1)
    for sx, sy in srv_trail:
        if math.isfinite(sx) and math.isfinite(sy):
            cv2.circle(panel, to_radar(sx, sy), 3, srv_col, -1)

    has_onl = math.isfinite(onboard_xy[0]) and math.isfinite(onboard_xy[1])
    has_srv = bool(srv_pred.detected) and math.isfinite(srv_pred.x) and math.isfinite(srv_pred.y)
    o_pt = to_radar(onboard_xy[0], onboard_xy[1]) if has_onl else None
    s_pt = to_radar(srv_pred.x, srv_pred.y) if has_srv else None
    if o_pt is not None and s_pt is not None:
        _draw_dashed_line(panel, o_pt, s_pt, (220, 225, 235), thickness=1, dash=3, gap=3)
    if o_pt is not None:
        _draw_diamond(panel, o_pt[0], o_pt[1], 7, onl_col, thickness=2)
        cv2.putText(panel, "ONL", (max(rx0 + 4, o_pt[0] - 32), o_pt[1] + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.38, onl_col, 1, cv2.LINE_AA)
    if s_pt is not None:
        cv2.circle(panel, s_pt, 7, srv_col, 2, cv2.LINE_AA)
        cv2.circle(panel, s_pt, 2, srv_col, -1)
        cv2.putText(panel, "SRV", (min(rx0 + rw - 30, s_pt[0] + 9), s_pt[1] + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.38, srv_col, 1, cv2.LINE_AA)

    cv2.putText(panel, "ONL: Online GAP8 | SRV: Server NPU | 'q' quit", (16, 470), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (140, 150, 165), 1)
    return np.hstack([vis, panel])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--host", default="aideck.local", help="AI-deck hostname or IP (default: aideck.local)")
    ap.add_argument("--port", type=int, default=5000, help="CPX TCP port (default: 5000)")
    ap.add_argument("--ov-device", default="NPU", choices=["NPU", "GPU", "CPU"], help="OpenVINO device (default: NPU)")
    ap.add_argument("--model-path", default="models/metrabs_mob3l_y4t_ov")
    ap.add_argument("--no-udp-send", action="store_false", dest="udp_send", default=True, help="Send Wi-Fi replies over TCP instead of UDP (default: UDP)")
    ap.add_argument("--no-gui", action="store_true", help="Disable OpenCV window (headless terminal mode)")
    ap.add_argument(
        "--log-dir",
        default=None,
        help="Directory to save frames, offload_log.csv, and session_report.md (default: results/live_sessions/<timestamp>)",
    )
    ap.add_argument("--no-log", action="store_true", help="Disable saving session logs/report")
    args = ap.parse_args()

    K = default_himax_intrinsics(160, 160)
    dist = np.array([-0.088, 0.0, 0.0, 0.0], dtype=np.float32)

    print(f"[server] Loading MetrabsOvRunner on {args.ov_device}...", flush=True)
    runner = MetrabsOvRunner(
        model_path=args.model_path,
        device=args.ov_device,
        distortion_coeffs=dist,
        warmup=True,
    )
    print(f"[server] Connecting to {args.host}:{args.port} (udp_send={args.udp_send})...", flush=True)

    out_dir: Optional[Path] = None
    log_writer = None
    log_file = None
    frames_dir = None
    if not args.no_log:
        out_dir = Path(args.log_dir) if args.log_dir else Path(f"results/live_sessions/session_{time.strftime('%Y%m%d_%H%M%S')}")
        frames_dir = out_dir / "offloaded_frames"
        frames_dir.mkdir(parents=True, exist_ok=True)
        log_file = open(out_dir / "offload_log.csv", "w", newline="")
        log_writer = csv.writer(log_file)
        log_writer.writerow(["count", "frame_id", "host_ts", "gap8_x", "gap8_y", "srv_detected", "srv_x", "srv_y", "srv_z", "srv_phi", "infer_ms"])

    client = StreamerClient(print, args.host, args.port, udp_send=args.udp_send)
    _install_draining_tcp_receive(client)
    prev_xy: Optional[tuple[float, float]] = None
    onboard_trail: deque[tuple[float, float]] = deque(maxlen=40)
    srv_trail: deque[tuple[float, float]] = deque(maxlen=40)
    rx_times: deque[float] = deque(maxlen=30)
    infer_ms_all: list[float] = []
    wifi_rtt_ms_all: list[float] = []
    wifi_replies_sent = 0
    det_count = 0
    xy_errs: list[float] = []
    t_session_start = time.time()
    count = 0
    total_cam_frames = 0
    prev_fid: Optional[int] = None

    try:
        for frame, _tof, metadata in client.receive():
            now = time.time()
            rx_times.append(now)
            offload_hz = (len(rx_times) - 1) / max(1e-3, rx_times[-1] - rx_times[0]) if len(rx_times) >= 2 else 0.0

            gray = frame.squeeze() if frame.ndim == 3 else frame
            if gray.dtype != np.uint8:
                gray = np.clip(gray, 0, 255).astype(np.uint8)

            t0 = time.perf_counter()
            try:
                pred = runner.predict(gray, K, prev_xy=prev_xy, dist=dist)
            except RuntimeError as exc:
                if "ZE_RESULT_NOT_READY" in str(exc):
                    break
                raise
            infer_ms = (time.perf_counter() - t0) * 1000.0

            fid = int(metadata.frame_id) & 0xFF
            if pred.detected:
                prev_xy = (pred.x, pred.y)
                srv_trail.append((pred.x, pred.y))

            if send_wifi_server_pose(
                client,
                metadata,
                bool(pred.detected),
                pred.x,
                pred.y,
                pred.z,
                pred.phi,
            ):
                wifi_replies_sent += 1
            reply_frame_ts = int(metadata.reply_frame_timestamp)
            if reply_frame_ts != 0:
                wifi_rtt_ms_all.append(((int(metadata.reply_recv_timestamp) - reply_frame_ts) & 0xFFFFFFFF) / 1000.0)

            gx = float(metadata.inference.x)
            gy = float(metadata.inference.y)
            onboard_trail.append((gx, gy))
            count += 1
            if prev_fid is None:
                total_cam_frames = 1
            else:
                delta = (fid - prev_fid) & 0xFF
                total_cam_frames += delta if delta > 0 else 1
            prev_fid = fid
            infer_ms_all.append(infer_ms)
            if pred.detected:
                det_count += 1
                xy_errs.append(float(np.hypot(gx - pred.x, gy - pred.y)))

            if log_writer is not None and frames_dir is not None:
                cv2.imwrite(str(frames_dir / f"{count:05d}.png"), gray)
                log_writer.writerow([
                    count,
                    fid,
                    f"{now:.6f}",
                    f"{gx:.4f}",
                    f"{gy:.4f}",
                    int(pred.detected),
                    f"{pred.x:.4f}" if pred.detected else "",
                    f"{pred.y:.4f}" if pred.detected else "",
                    f"{pred.z:.4f}" if pred.detected else "",
                    f"{pred.phi:.4f}" if pred.detected else "",
                    f"{infer_ms:.2f}",
                ])

            if not args.no_gui:
                dash = _draw_dashboard(
                    gray,
                    K,
                    count,
                    fid,
                    infer_ms,
                    offload_hz,
                    (gx, gy),
                    pred,
                    onboard_trail,
                    srv_trail,
                    dist=dist,
                    onboard_z=float(metadata.inference.z),
                )
                cv2.imshow("STnet Offload Server Dashboard (NPU)", dash)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
            elif count % 10 == 0:
                print(
                    f"[#{count:4d} | {offload_hz:4.1f} Hz | {infer_ms:4.1f} ms] "
                    f"GAP8=({gx:+.2f},{gy:+.2f}) | NPU={'DET' if pred.detected else 'MISS'} ({pred.x:+.2f},{pred.y:+.2f})",
                    flush=True,
                )
    except KeyboardInterrupt:
        pass
    finally:
        client.shutdown()
        if log_file is not None:
            log_file.close()
        if not args.no_gui:
            cv2.destroyAllWindows()
        if out_dir is not None and count > 0:
            dur_s = max(1e-3, time.time() - t_session_start)
            lat_arr = np.asarray(infer_ms_all, dtype=np.float64)
            total_frames = max(count, total_cam_frames)
            kept_onboard = total_frames - count
            summary = {
                "host": args.host,
                "ov_device": args.ov_device,
                "duration_s": round(dur_s, 2),
                "total_camera_frames": total_frames,
                "frames_offloaded": count,
                "frames_kept_onboard": kept_onboard,
                "offload_pct": round(100.0 * count / total_frames, 2),
                "avg_offload_hz": round(count / dur_s, 2),
                "wifi_replies_sent": wifi_replies_sent,
                "wifi_rtt_med_ms": round(float(np.median(wifi_rtt_ms_all)), 2) if wifi_rtt_ms_all else None,
                "server_detected_frames": det_count,
                "server_detection_pct": round(100.0 * det_count / count, 2),
                "npu_infer_med_ms": round(float(np.median(lat_arr)), 2),
                "npu_infer_p95_ms": round(float(np.percentile(lat_arr, 95)), 2),
                "gap8_vs_srv_mae_xy_m": round(float(np.mean(xy_errs)), 4) if xy_errs else None,
                "gap8_vs_srv_rmse_xy_m": round(float(np.sqrt(np.mean(np.square(xy_errs)))), 4) if xy_errs else None,
            }
            (out_dir / "session_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
            report_md = (
                f"# Live STnet Offload Session Report\n\n"
                f"- **Host / Device:** `{args.host}` / `{args.ov_device}`\n"
                f"- **Duration:** `{summary['duration_s']} s`\n"
                f"- **Total Camera Frames:** `{total_frames}`\n"
                f"- **Frames Offloaded:** `{count} / {total_frames}` (`{summary['offload_pct']}%`, `{summary['avg_offload_hz']} Hz` avg)\n"
                f"- **Frames Kept Onboard:** `{kept_onboard} / {total_frames}` (`{round(100.0 - summary['offload_pct'], 2)}%`)\n"
                f"- **Wi-Fi Replies Sent:** `{wifi_replies_sent}`\n"
                f"- **Wi-Fi RTT (med):** `{summary['wifi_rtt_med_ms']} ms`\n"
                f"- **Server Detections:** `{det_count}/{count}` (`{summary['server_detection_pct']}%`)\n"
                f"- **NPU Inference Latency:** `{summary['npu_infer_med_ms']} ms` med / `{summary['npu_infer_p95_ms']} ms` P95\n"
                f"- **GAP8 STnet vs Server NPU (on offloaded frames):** MAE `{summary['gap8_vs_srv_mae_xy_m']} m` | RMSE `{summary['gap8_vs_srv_rmse_xy_m']} m`\n"
            )
            (out_dir / "session_report.md").write_text(report_md, encoding="utf-8")
            print(f"\n[server] Report saved -> {out_dir / 'session_report.md'}", flush=True)


if __name__ == "__main__":
    main()
