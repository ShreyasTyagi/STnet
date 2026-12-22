#!/usr/bin/env python3
"""Live laptop NPU offload server + OpenCV dashboard for STnet on GAP8 AI-deck.

Unidirectional CPX TCP receive (udp_send=False — never sends CPX replies to NINA).
Optionally returns 12-byte (frame_id, detected, srv_x, srv_y) over Crazyradio PA
AppChannel when --radio-uri is specified.
"""

from __future__ import annotations

import argparse
from collections import deque
import csv
import json
from pathlib import Path
import struct
import time
from typing import Optional

import cv2
import numpy as np
from aideck_cpx_streamer.cpx import StreamerClient

from offload.geometry import default_himax_intrinsics
from offload.models.metrabs_ov_runner import MetrabsOvRunner


SRV_APPCHANNEL_FMT = "<HBBff"  # 12 bytes matching STM32 srv_app_pkt_t


def _pack_srv_appchannel_pkt(frame_id: int, detected: bool, srv_x: float, srv_y: float) -> bytes:
    det = 1 if detected else 0
    x = float(srv_x) if det else 0.0
    y = float(srv_y) if det else 0.0
    return struct.pack(SRV_APPCHANNEL_FMT, int(frame_id) & 0xFF, det, 0, x, y)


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
) -> np.ndarray:
    """Render 900x480 live dashboard: offloaded frame (left) + 2D radar & telemetry (right)."""
    scale = 3
    img_bgr = cv2.cvtColor(frame_gray, cv2.COLOR_GRAY2BGR)
    vis = cv2.resize(img_bgr, (160 * scale, 160 * scale), interpolation=cv2.INTER_NEAREST)

    if srv_pred.detected and srv_pred.raw_head_mm is not None:
        pt = _project_pt(K, (srv_pred.x, srv_pred.y, srv_pred.z))
        if pt is not None:
            cv2.circle(vis, (pt[0] * scale, pt[1] * scale), 8, (0, 255, 100), 2)
            cv2.circle(vis, (pt[0] * scale, pt[1] * scale), 2, (0, 255, 100), -1)

    cv2.rectangle(vis, (0, 0), (480, 34), (20, 24, 32), -1)
    status_txt = f"OFFLOADED #{frame_count} (id={frame_id}) | NPU {infer_ms:.1f}ms | {offload_hz:.1f} Hz"
    cv2.putText(vis, status_txt, (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (240, 245, 255), 1, cv2.LINE_AA)

    panel = np.full((480, 420, 3), (18, 22, 28), dtype=np.uint8)
    cv2.putText(panel, "STnet Offload Server (Intel NPU)", (16, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2, cv2.LINE_AA)

    det_color = (60, 230, 120) if srv_pred.detected else (70, 90, 240)
    det_label = "SERVER: DETECTED" if srv_pred.detected else "SERVER: MISSED (GAP8 fallback)"
    cv2.putText(panel, det_label, (16, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.52, det_color, 1, cv2.LINE_AA)

    cv2.putText(
        panel,
        f"GAP8 STnet (x,y): ({onboard_xy[0]:+.2f}, {onboard_xy[1]:+.2f}) m",
        (16, 86),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.50,
        (235, 200, 60),
        1,
        cv2.LINE_AA,
    )
    if srv_pred.detected:
        srv_txt = f"NPU Server (x,y): ({srv_pred.x:+.2f}, {srv_pred.y:+.2f}) m"
    else:
        srv_txt = "NPU Server (x,y): (  -- ,   -- ) m"
    cv2.putText(panel, srv_txt, (16, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (80, 240, 130), 1, cv2.LINE_AA)

    rx0, ry0, rw, rh = 20, 132, 380, 320
    cv2.rectangle(panel, (rx0, ry0), (rx0 + rw, ry0 + rh), (32, 38, 48), -1)
    cv2.rectangle(panel, (rx0, ry0), (rx0 + rw, ry0 + rh), (70, 80, 95), 1)

    def to_radar(x_m: float, y_m: float) -> Optional[tuple[int, int]]:
        px = int(round(rx0 + rw * 0.5 - (y_m / 2.0) * (rw * 0.45)))
        py = int(round(ry0 + rh - 18 - (x_m / 4.5) * (rh - 36)))
        if rx0 <= px <= rx0 + rw and ry0 <= py <= ry0 + rh:
            return px, py
        return None

    drone_px = (rx0 + rw // 2, ry0 + rh - 18)
    for r_m in (1.0, 2.0, 3.0, 4.0):
        ry_line = int(round(ry0 + rh - 18 - (r_m / 4.5) * (rh - 36)))
        cv2.line(panel, (rx0, ry_line), (rx0 + rw, ry_line), (45, 52, 65), 1)
        cv2.putText(panel, f"{r_m:.0f}m", (rx0 + 6, ry_line - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (120, 130, 145), 1)

    cv2.circle(panel, drone_px, 6, (255, 255, 255), -1)
    cv2.putText(panel, "Drone", (drone_px[0] + 8, drone_px[1] + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (200, 200, 210), 1)

    for ox, oy in onboard_trail:
        p = to_radar(ox, oy)
        if p is not None:
            cv2.circle(panel, p, 3, (235, 200, 60), -1)
    for sx, sy in srv_trail:
        p = to_radar(sx, sy)
        if p is not None:
            cv2.circle(panel, p, 4, (80, 240, 130), -1)

    cv2.putText(panel, "Press 'q' or ESC to quit", (16, 470), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (140, 150, 165), 1)
    return np.hstack([vis, panel])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--host", default="aideck.local", help="AI-deck hostname or IP (default: aideck.local)")
    ap.add_argument("--port", type=int, default=5000, help="CPX TCP port (default: 5000)")
    ap.add_argument("--radio-uri", default=None, help="Optional Crazyradio URI to return !SRV poses over AppChannel")
    ap.add_argument("--ov-device", default="NPU", choices=["NPU", "GPU", "CPU"], help="OpenVINO device (default: NPU)")
    ap.add_argument("--model-path", default="models/metrabs_mob3l_y4t_ov")
    ap.add_argument("--no-udp-send", action="store_false", dest="udp_send", help="Deprecated no-op (CPX replies disabled)")
    ap.add_argument("--no-gui", action="store_true", help="Disable OpenCV window (headless terminal mode)")
    ap.add_argument(
        "--log-dir",
        default=None,
        help="Directory to save frames, offload_log.csv, and session_report.md (default: results/live_sessions/<timestamp>)",
    )
    ap.add_argument("--no-log", action="store_true", help="Disable saving session logs/report")
    args = ap.parse_args()

    scf_ctx = None
    scf = None
    if args.radio_uri:
        import cflib.crtp
        from cflib.crazyflie import Crazyflie
        from cflib.crazyflie.syncCrazyflie import SyncCrazyflie

        cflib.crtp.init_drivers(enable_debug_driver=False)
        scf_ctx = SyncCrazyflie(args.radio_uri, cf=Crazyflie(rw_cache="/tmp/cfcache"))
        scf = scf_ctx.__enter__()
        print(f"[radio] Connected to {args.radio_uri} (AppChannel !SRV return enabled)", flush=True)

    K = default_himax_intrinsics(160, 160)
    dist = np.array([-0.088, 0.0, 0.0, 0.0], dtype=np.float32)

    print(f"[server] Loading MetrabsOvRunner on {args.ov_device}...", flush=True)
    runner = MetrabsOvRunner(
        model_path=args.model_path,
        device=args.ov_device,
        distortion_coeffs=dist,
        warmup=True,
    )
    print(f"[server] Connecting to {args.host}:{args.port} (unidirectional CPX, udp_send=False)...", flush=True)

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

    client = StreamerClient(print, args.host, args.port, udp_send=False)
    prev_xy: Optional[tuple[float, float]] = None
    onboard_trail: deque[tuple[float, float]] = deque(maxlen=40)
    srv_trail: deque[tuple[float, float]] = deque(maxlen=40)
    rx_times: deque[float] = deque(maxlen=30)
    infer_ms_all: list[float] = []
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

            if scf is not None:
                try:
                    scf.cf.appchannel.send_packet(
                        _pack_srv_appchannel_pkt(fid, bool(pred.detected), pred.x, pred.y)
                    )
                except Exception as exc:
                    print(f"[radio] appchannel send failed: {exc}", flush=True)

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
        if scf_ctx is not None:
            scf_ctx.__exit__(None, None, None)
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
                f"- **Server Detections:** `{det_count}/{count}` (`{summary['server_detection_pct']}%`)\n"
                f"- **NPU Inference Latency:** `{summary['npu_infer_med_ms']} ms` med / `{summary['npu_infer_p95_ms']} ms` P95\n"
                f"- **GAP8 STnet vs Server NPU (on offloaded frames):** MAE `{summary['gap8_vs_srv_mae_xy_m']} m` | RMSE `{summary['gap8_vs_srv_rmse_xy_m']} m`\n"
            )
            (out_dir / "session_report.md").write_text(report_md, encoding="utf-8")
            print(f"\n[server] Report saved -> {out_dir / 'session_report.md'}", flush=True)


if __name__ == "__main__":
    main()
