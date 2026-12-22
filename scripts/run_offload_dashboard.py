#!/usr/bin/env python3
"""Unified STnet NPU Offload Server + Crazyradio Flight Control Web Dashboard.

Architecture (NINA firmware 100% unmodified):
  1. Unidirectional CPX TCP receive (aideck.local:5000, udp_send=False — zero
     CPX replies sent back to NINA, identical to verified capture_session.py).
  2. Stateless Intel NPU inference (MetrabsOvRunner).
  3. 12-byte Crazyradio PA AppChannel return (frame_id, detected, srv_x, srv_y)
     -> bare-minimum STM32 tracking_min3d.c -> 20-byte CRC32 "!SRV" over UART1
     -> GAP8 onboard kalman 2 rewind-and-replay.
  4. Local Web Dashboard (http://127.0.0.1:8080) with auto-reconnect and
     bounded background PNG disk writer so I/O never stalls TCP.
"""

from __future__ import annotations

import argparse
import base64
from collections import deque
import csv
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import queue
import struct
import threading
import time
from typing import Any, Optional

import cv2
import numpy as np
from aideck_cpx_streamer.cpx import StreamerClient
import cflib.crtp
from cflib.crazyflie import Crazyflie
from cflib.crazyflie.log import LogConfig
from cflib.crazyflie.syncCrazyflie import SyncCrazyflie

from offload.geometry import default_himax_intrinsics
from offload.models.metrabs_ov_runner import MetrabsOvRunner


SRV_APPCHANNEL_FMT = "<HBBff"  # 12 bytes matching STM32 srv_app_pkt_t


def pack_srv_appchannel_pkt(frame_id: int, detected: bool, srv_x: float, srv_y: float) -> bytes:
    """Pack 12-byte Crazyradio AppChannel payload matching STM32 srv_app_pkt_t."""
    det = 1 if detected else 0
    x = float(srv_x) if det else 0.0
    y = float(srv_y) if det else 0.0
    return struct.pack(SRV_APPCHANNEL_FMT, int(frame_id) & 0xFF, det, 0, x, y)


DASHBOARD_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>STnet Offload + Crazyradio Flight Dashboard</title>
<style>
  :root { --bg:#0f172a; --card:#1e293b; --border:#334155; --text:#f1f5f9; --muted:#94a3b8; --green:#22c55e; --red:#ef4444; --amber:#f59e0b; --blue:#38bdf8; }
  * { box-sizing:border-box; font-family: system-ui, -apple-system, sans-serif; }
  body { margin:0; padding:16px; background:var(--bg); color:var(--text); }
  h1 { margin:0 0 12px; font-size:20px; display:flex; align-items:center; gap:12px; }
  .grid { display:grid; grid-template-columns: 360px 1fr; gap:16px; align-items:start; }
  .card { background:var(--card); border:1px solid var(--border); border-radius:10px; padding:14px; margin-bottom:14px; }
  .card h2 { margin:0 0 10px; font-size:14px; color:var(--blue); text-transform:uppercase; letter-spacing:.05em; }
  .row { display:flex; gap:8px; margin-bottom:8px; flex-wrap:wrap; }
  button { border:0; border-radius:8px; padding:10px 14px; font-weight:600; cursor:pointer; color:#fff; font-size:13px; }
  .btn-green { background:var(--green); color:#052e16; }
  .btn-amber { background:var(--amber); color:#451a03; }
  .btn-red { background:var(--red); }
  .btn-blue { background:var(--blue); color:#082f49; }
  .kv { display:grid; grid-template-columns: 1fr auto; gap:4px 12px; font-size:13px; }
  .k { color:var(--muted); }
  .v { font-family: ui-monospace, monospace; font-weight:600; }
  .badge { display:inline-block; padding:2px 8px; border-radius:999px; font-size:11px; font-weight:700; }
  .ok { background:#14532d; color:#86efac; }
  .off { background:#7f1d1d; color:#fca5a5; }
  .param-row { display:grid; grid-template-columns: 120px 1fr 64px; gap:8px; align-items:center; margin-bottom:6px; font-size:12px; }
  input[type=number] { width:100%; background:#0f172a; color:var(--text); border:1px solid var(--border); border-radius:6px; padding:4px 6px; font-family:ui-monospace,monospace; }
  #frameImg { width:100%; max-width:480px; aspect-ratio:1/1; image-rendering:pixelated; background:#020617; border:1px solid var(--border); border-radius:8px; }
  .split { display:grid; grid-template-columns: 1fr 1fr; gap:16px; }
</style>
</head>
<body>
  <h1>
    STnet Offload + Crazyradio Dashboard
    <span id="radioBadge" class="badge off">RADIO: DISCONNECTED</span>
    <span id="cpxBadge" class="badge off">AI-DECK: WAITING</span>
  </h1>

  <div class="grid">
    <div>
      <div class="card">
        <h2>Flight Control (Radio)</h2>
        <div class="row">
          <button class="btn-green" onclick="cmd('/api/enable', {enable:1})">Takeoff &amp; Track (enable=1)</button>
          <button class="btn-amber" onclick="cmd('/api/enable', {enable:0})">Land (enable=0)</button>
          <button class="btn-red" onclick="cmd('/api/estop', {})">E-STOP</button>
        </div>
        <div class="kv">
          <span class="k">Track State</span><span class="v" id="tState">-</span>
          <span class="k">Battery (V)</span><span class="v" id="vbat">-</span>
          <span class="k">Altitude Z (m)</span><span class="v" id="estZ">-</span>
          <span class="k">Target Z (m)</span><span class="v" id="zTgt">-</span>
          <span class="k">Fresh / SatXY / SatYaw</span><span class="v" id="flags">-</span>
          <span class="k">Cmd (vx, vy, yaw)</span><span class="v" id="cmds">-</span>
          <span class="k">STM32 SrvRx</span><span class="v" id="srvRx">0</span>
        </div>
      </div>

      <div class="card">
        <h2>Tracking Params (Live)</h2>
        <div class="param-row"><span>hoverZ (m)</span><input id="p_hoverZ" type="number" step="0.05" value="0.80" /><button class="btn-blue" onclick="setParam('track.hoverZ','p_hoverZ')">Set</button></div>
        <div class="param-row"><span>desiredDist (m)</span><input id="p_desiredDist" type="number" step="0.1" value="1.50" /><button class="btn-blue" onclick="setParam('track.desiredDist','p_desiredDist')">Set</button></div>
        <div class="param-row"><span>velMax (m/s)</span><input id="p_velMax" type="number" step="0.05" value="0.25" /><button class="btn-blue" onclick="setParam('track.velMax','p_velMax')">Set</button></div>
        <div class="param-row"><span>yawMax (deg/s)</span><input id="p_yawMax" type="number" step="5" value="25" /><button class="btn-blue" onclick="setParam('track.yawMax','p_yawMax')">Set</button></div>
        <div class="param-row"><span>alpha (EMA)</span><input id="p_alpha" type="number" step="0.05" value="0.30" /><button class="btn-blue" onclick="setParam('track.alpha','p_alpha')">Set</button></div>
        <div class="param-row"><span>accelMax (m/s2)</span><input id="p_accelMax" type="number" step="0.1" value="0.80" /><button class="btn-blue" onclick="setParam('track.accelMax','p_accelMax')">Set</button></div>
      </div>
    </div>

    <div>
      <div class="card split">
        <div>
          <h2>Offloaded Frame (GAP8 &rarr; NPU)</h2>
          <img id="frameImg" alt="Waiting for offloaded frame..." />
        </div>
        <div>
          <h2>Offload &amp; Pose Telemetry</h2>
          <div class="kv">
            <span class="k">Total Cam Frames</span><span class="v" id="totCam">0</span>
            <span class="k">Frames Offloaded</span><span class="v" id="offCnt">0 (0.0%)</span>
            <span class="k">Offload Rate</span><span class="v" id="offHz">0.0 Hz</span>
            <span class="k">Radio Reply Sent</span><span class="v" id="replySent">0</span>
            <span class="k">NPU Latency</span><span class="v" id="npuMs">-</span>
            <span class="k">Server Status</span><span class="v" id="srvDet">-</span>
            <span class="k">GAP8 STnet (x, y)</span><span class="v" id="gapXY">-</span>
            <span class="k">NPU Server (x, y)</span><span class="v" id="srvXY">-</span>
            <span class="k">STM32 Track (x, y)</span><span class="v" id="trkXY">-</span>
          </div>
        </div>
      </div>
    </div>
  </div>

<script>
const STATES = ["IDLE", "TAKEOFF", "TRACK", "LAND", "STOP"];
async function cmd(url, body) {
  await fetch(url, {method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify(body)});
}
async function setParam(name, inputId) {
  const val = document.getElementById(inputId).value;
  await cmd("/api/param", {name, value: String(val)});
}
async function poll() {
  try {
    const r = await fetch("/api/state");
    const d = await r.json();
    const rb = document.getElementById("radioBadge");
    rb.textContent = d.radio_connected ? "RADIO: CONNECTED" : "RADIO: DISCONNECTED";
    rb.className = "badge " + (d.radio_connected ? "ok" : "off");
    const cb = document.getElementById("cpxBadge");
    cb.textContent = d.cpx_connected ? "AI-DECK: STREAMING" : "AI-DECK: WAITING";
    cb.className = "badge " + (d.cpx_connected ? "ok" : "off");

    document.getElementById("tState").textContent = STATES[d.track.state] ?? d.track.state;
    document.getElementById("vbat").textContent = d.radio.vbat.toFixed(2) + " V";
    document.getElementById("estZ").textContent = d.radio.est_z.toFixed(2) + " m";
    document.getElementById("zTgt").textContent = d.track.zTgt.toFixed(2) + " m";
    document.getElementById("flags").textContent = `${d.track.fresh} / ${d.track.satXY} / ${d.track.satYaw}`;
    document.getElementById("cmds").textContent = `${d.track.vx.toFixed(2)}, ${d.track.vy.toFixed(2)}, ${d.track.yawCmd.toFixed(1)}`;
    document.getElementById("srvRx").textContent = d.track.srvRx;

    document.getElementById("totCam").textContent = d.offload.total_cam_frames;
    document.getElementById("offCnt").textContent = `${d.offload.count} (${d.offload.pct.toFixed(1)}%)`;
    document.getElementById("offHz").textContent = d.offload.hz.toFixed(1) + " Hz";
    document.getElementById("replySent").textContent = d.offload.reply_sent;
    document.getElementById("npuMs").textContent = d.offload.infer_ms.toFixed(1) + " ms";
    document.getElementById("srvDet").textContent = d.offload.srv_detected ? "DETECTED" : "MISSED";
    document.getElementById("gapXY").textContent = `(${d.offload.gap8_x.toFixed(2)}, ${d.offload.gap8_y.toFixed(2)}) m`;
    document.getElementById("srvXY").textContent = d.offload.srv_detected ? `(${d.offload.srv_x.toFixed(2)}, ${d.offload.srv_y.toFixed(2)}) m` : "(--, --)";
    document.getElementById("trkXY").textContent = `(${d.track.x.toFixed(2)}, ${d.track.y.toFixed(2)}) m`;

    if (d.frame_b64) {
      document.getElementById("frameImg").src = "data:image/jpeg;base64," + d.frame_b64;
    }
  } catch (e) {}
}
setInterval(poll, 100);
poll();
</script>
</body>
</html>
"""


class DashboardState:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.radio_connected = False
        self.cpx_connected = False
        self.radio = {"vbat": 0.0, "est_z": 0.0}
        self.track = {
            "state": 0, "fresh": 0, "satXY": 0, "satYaw": 0, "srvRx": 0,
            "x": 0.0, "y": 0.0, "vx": 0.0, "vy": 0.0, "yawCmd": 0.0, "zTgt": 0.0,
        }
        self.offload = {
            "total_cam_frames": 0, "count": 0, "pct": 0.0, "hz": 0.0, "reply_sent": 0,
            "infer_ms": 0.0, "srv_detected": False,
            "gap8_x": 0.0, "gap8_y": 0.0, "srv_x": 0.0, "srv_y": 0.0,
        }
        self.frame_b64 = ""


class AsyncFrameWriter:
    """Bounded background PNG writer so disk I/O never back-pressures TCP receive."""

    def __init__(self, frames_dir: Path, maxsize: int = 64) -> None:
        self.frames_dir = frames_dir
        self._q: queue.Queue[Optional[tuple[int, np.ndarray]]] = queue.Queue(maxsize=maxsize)
        self.dropped = 0
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def submit(self, count: int, gray: np.ndarray) -> None:
        try:
            self._q.put_nowait((count, gray.copy()))
        except queue.Full:
            self.dropped += 1

    def _run(self) -> None:
        while True:
            item = self._q.get()
            if item is None:
                return
            count, gray = item
            cv2.imwrite(str(self.frames_dir / f"{count:05d}.png"), gray)

    def close(self) -> None:
        try:
            self._q.put(None, timeout=1.0)
        except queue.Full:
            pass
        self._thread.join(timeout=2.0)


class RadioController:
    def __init__(self, uri: str, state: DashboardState) -> None:
        self.uri = uri
        self.state = state
        self.scf: Optional[SyncCrazyflie] = None
        self._tx_lock = threading.Lock()
        self.stop_evt = threading.Event()
        self.thread: Optional[threading.Thread] = None

    def start(self) -> None:
        cflib.crtp.init_drivers(enable_debug_driver=False)
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self) -> None:
        while not self.stop_evt.is_set():
            try:
                with SyncCrazyflie(self.uri, cf=Crazyflie(rw_cache="/tmp/cfcache")) as scf:
                    self.scf = scf
                    with self.state.lock:
                        self.state.radio_connected = True
                    print(f"[radio] Connected to {self.uri}", flush=True)

                    # Lightweight CRTP log periods to keep STM32 CPU & radio load low
                    lg_trk1 = LogConfig(name="Track1", period_in_ms=100)
                    for var in ("track.state", "track.fresh", "track.satXY", "track.satYaw"):
                        lg_trk1.add_variable(var, "uint8_t")
                    for var in ("track.x", "track.y", "track.zTgt"):
                        lg_trk1.add_variable(var, "float")

                    lg_trk2 = LogConfig(name="Track2", period_in_ms=100)
                    for var in ("track.vx", "track.vy", "track.yawCmd"):
                        lg_trk2.add_variable(var, "float")
                    lg_trk2.add_variable("track.srvRx", "uint16_t")

                    lg_sys = LogConfig(name="Sys", period_in_ms=250)
                    lg_sys.add_variable("pm.vbat", "float")
                    lg_sys.add_variable("stateEstimate.z", "float")

                    def on_trk1(_ts, data, _lg):
                        with self.state.lock:
                            self.state.track["state"] = int(data["track.state"])
                            self.state.track["fresh"] = int(data["track.fresh"])
                            self.state.track["satXY"] = int(data["track.satXY"])
                            self.state.track["satYaw"] = int(data["track.satYaw"])
                            self.state.track["x"] = float(data["track.x"])
                            self.state.track["y"] = float(data["track.y"])
                            self.state.track["zTgt"] = float(data["track.zTgt"])

                    def on_trk2(_ts, data, _lg):
                        with self.state.lock:
                            self.state.track["vx"] = float(data["track.vx"])
                            self.state.track["vy"] = float(data["track.vy"])
                            self.state.track["yawCmd"] = float(data["track.yawCmd"])
                            self.state.track["srvRx"] = int(data["track.srvRx"])

                    def on_sys(_ts, data, _lg):
                        with self.state.lock:
                            self.state.radio["vbat"] = float(data["pm.vbat"])
                            self.state.radio["est_z"] = float(data["stateEstimate.z"])

                    scf.cf.log.add_config(lg_trk1)
                    scf.cf.log.add_config(lg_trk2)
                    scf.cf.log.add_config(lg_sys)
                    lg_trk1.data_received_cb.add_callback(on_trk1)
                    lg_trk2.data_received_cb.add_callback(on_trk2)
                    lg_sys.data_received_cb.add_callback(on_sys)
                    lg_trk1.start()
                    lg_trk2.start()
                    lg_sys.start()

                    while not self.stop_evt.is_set() and scf.cf.is_connected():
                        time.sleep(0.2)
            except Exception as exc:
                print(f"[radio] Connection error ({exc}); retrying in 2s...", flush=True)
            finally:
                with self._tx_lock:
                    self.scf = None
                with self.state.lock:
                    self.state.radio_connected = False
            time.sleep(2.0)

    def send_server_pose(self, frame_id: int, detected: bool, srv_x: float, srv_y: float) -> bool:
        pkt = pack_srv_appchannel_pkt(frame_id, detected, srv_x, srv_y)
        try:
            with self._tx_lock:
                if self.scf is None:
                    return False
                self.scf.cf.appchannel.send_packet(pkt)
            with self.state.lock:
                self.state.offload["reply_sent"] += 1
            return True
        except Exception as exc:
            print(f"[radio] appchannel send failed: {exc}", flush=True)
            return False

    def set_param(self, name: str, value: str) -> bool:
        with self._tx_lock:
            if self.scf is None:
                return False
            self.scf.cf.param.set_value(name, value)
            return True

    def estop(self) -> bool:
        with self._tx_lock:
            if self.scf is None:
                return False
            self.scf.cf.param.set_value("track.enable", "0")
            self.scf.cf.commander.send_stop_setpoint()
            return True

    def stop(self) -> None:
        self.stop_evt.set()


def start_web_ui(state: DashboardState, radio: RadioController, port: int) -> ThreadingHTTPServer:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args: Any) -> None:
            pass

        def do_GET(self) -> None:
            if self.path == "/api/state":
                with state.lock:
                    payload = json.dumps({
                        "radio_connected": state.radio_connected,
                        "cpx_connected": state.cpx_connected,
                        "radio": state.radio,
                        "track": state.track,
                        "offload": state.offload,
                        "frame_b64": state.frame_b64,
                    }).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(payload)
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(DASHBOARD_HTML.encode("utf-8"))

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length) or b"{}")
            ok = False
            if self.path == "/api/enable":
                ok = radio.set_param("track.enable", "1" if body.get("enable") else "0")
            elif self.path == "/api/param":
                ok = radio.set_param(str(body["name"]), str(body["value"]))
            elif self.path == "/api/estop":
                ok = radio.estop()
            self.send_response(200 if ok else 503)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps({"ok": ok}).encode("utf-8"))

    srv = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--radio-uri", default="radio://0/80/2M/E7E7E7E7E7", help="Crazyradio URI")
    ap.add_argument("--host", default="aideck.local", help="AI-deck hostname or IP")
    ap.add_argument("--port", type=int, default=5000, help="AI-deck CPX TCP port")
    ap.add_argument("--ui-port", type=int, default=8080, help="Local web dashboard port")
    ap.add_argument("--ov-device", default="NPU", choices=["NPU", "GPU", "CPU"])
    ap.add_argument("--model-path", default="models/metrabs_mob3l_y4t_ov")
    ap.add_argument("--no-udp-send", action="store_false", dest="udp_send", help="Deprecated no-op (CPX replies disabled)")
    ap.add_argument("--log-dir", default=None)
    ap.add_argument("--no-log", action="store_true")
    args = ap.parse_args()

    state = DashboardState()
    radio = RadioController(args.radio_uri, state)
    radio.start()
    http_srv = start_web_ui(state, radio, args.ui_port)
    print(f"[ui] Dashboard running at http://127.0.0.1:{args.ui_port}", flush=True)

    K = default_himax_intrinsics(160, 160)
    dist = np.array([-0.088, 0.0, 0.0, 0.0], dtype=np.float32)
    runner = MetrabsOvRunner(model_path=args.model_path, device=args.ov_device, distortion_coeffs=dist, warmup=True)

    out_dir: Optional[Path] = None
    log_file = None
    log_writer = None
    frame_writer: Optional[AsyncFrameWriter] = None
    if not args.no_log:
        out_dir = Path(args.log_dir) if args.log_dir else Path(f"results/live_sessions/session_{time.strftime('%Y%m%d_%H%M%S')}")
        frames_dir = out_dir / "offloaded_frames"
        frames_dir.mkdir(parents=True, exist_ok=True)
        frame_writer = AsyncFrameWriter(frames_dir, maxsize=64)
        log_file = open(out_dir / "offload_log.csv", "w", newline="")
        log_writer = csv.writer(log_file)
        log_writer.writerow(["count", "frame_id", "host_ts", "gap8_x", "gap8_y", "srv_detected", "srv_x", "srv_y", "srv_z", "srv_phi", "infer_ms"])

    stop_evt = threading.Event()
    prev_xy: Optional[tuple[float, float]] = None
    rx_times: deque[float] = deque(maxlen=30)
    infer_ms_all: list[float] = []
    det_count = 0
    xy_errs: list[float] = []
    count = 0
    total_cam_frames = 0
    prev_fid: Optional[int] = None
    t_start = time.time()

    try:
        while not stop_evt.is_set():
            client: Optional[StreamerClient] = None
            try:
                # Never send CPX replies to NINA (keeps NINA 100% unidirectional like capture_session.py).
                client = StreamerClient(print, args.host, args.port, udp_send=False)
                for frame, _tof, metadata in client.receive():
                    if stop_evt.is_set():
                        break
                    now = time.time()
                    rx_times.append(now)
                    hz = (len(rx_times) - 1) / max(1e-3, rx_times[-1] - rx_times[0]) if len(rx_times) >= 2 else 0.0

                    gray = frame.squeeze() if frame.ndim == 3 else frame
                    if gray.dtype != np.uint8:
                        gray = np.clip(gray, 0, 255).astype(np.uint8)

                    t0 = time.perf_counter()
                    try:
                        pred = runner.predict(gray, K, prev_xy=prev_xy, dist=dist)
                    except RuntimeError as exc:
                        if "ZE_RESULT_NOT_READY" in str(exc):
                            stop_evt.set()
                            break
                        raise
                    infer_ms = (time.perf_counter() - t0) * 1000.0

                    fid = int(metadata.frame_id) & 0xFF
                    if pred.detected:
                        prev_xy = (pred.x, pred.y)
                        det_count += 1
                    radio.send_server_pose(fid, bool(pred.detected), pred.x, pred.y)

                    gx, gy = float(metadata.inference.x), float(metadata.inference.y)
                    count += 1
                    total_cam_frames = 1 if prev_fid is None else total_cam_frames + (((fid - prev_fid) & 0xFF) or 1)
                    prev_fid = fid
                    infer_ms_all.append(infer_ms)
                    if pred.detected:
                        xy_errs.append(float(np.hypot(gx - pred.x, gy - pred.y)))

                    _, jpg = cv2.imencode(".jpg", gray, [cv2.IMWRITE_JPEG_QUALITY, 80])
                    b64 = base64.b64encode(jpg.tobytes()).decode("ascii")
                    with state.lock:
                        state.cpx_connected = True
                        state.frame_b64 = b64
                        state.offload.update({
                            "total_cam_frames": total_cam_frames,
                            "count": count,
                            "pct": 100.0 * count / max(1, total_cam_frames),
                            "hz": hz,
                            "infer_ms": infer_ms,
                            "srv_detected": bool(pred.detected),
                            "gap8_x": gx, "gap8_y": gy,
                            "srv_x": float(pred.x) if pred.detected else 0.0,
                            "srv_y": float(pred.y) if pred.detected else 0.0,
                        })

                    if frame_writer is not None:
                        frame_writer.submit(count, gray)
                    if log_writer is not None:
                        log_writer.writerow([
                            count, fid, f"{now:.6f}", f"{gx:.4f}", f"{gy:.4f}",
                            int(pred.detected),
                            f"{pred.x:.4f}" if pred.detected else "", f"{pred.y:.4f}" if pred.detected else "",
                            f"{pred.z:.4f}" if pred.detected else "", f"{pred.phi:.4f}" if pred.detected else "",
                            f"{infer_ms:.2f}",
                        ])
            except KeyboardInterrupt:
                stop_evt.set()
            except (OSError, ConnectionError, RuntimeError) as exc:
                if "ZE_RESULT_NOT_READY" in str(exc):
                    stop_evt.set()
                elif not stop_evt.is_set():
                    print(f"[cpx] Stream error ({exc}); reconnecting in 1s...", flush=True)
            finally:
                with state.lock:
                    state.cpx_connected = False
                if client is not None:
                    try:
                        client.shutdown()
                    except Exception:
                        pass
            if not stop_evt.is_set():
                time.sleep(1.0)
    except KeyboardInterrupt:
        pass
    finally:
        stop_evt.set()
        radio.stop()
        http_srv.shutdown()
        if frame_writer is not None:
            frame_writer.close()
        if log_file is not None:
            log_file.close()
        if out_dir is not None and count > 0:
            dur_s = max(1e-3, time.time() - t_start)
            lat_arr = np.asarray(infer_ms_all, dtype=np.float64)
            tot = max(count, total_cam_frames)
            with state.lock:
                reply_sent = state.offload["reply_sent"]
            summary = {
                "host": args.host, "ov_device": args.ov_device, "duration_s": round(dur_s, 2),
                "total_camera_frames": tot, "frames_offloaded": count, "frames_kept_onboard": tot - count,
                "offload_pct": round(100.0 * count / tot, 2), "avg_offload_hz": round(count / dur_s, 2),
                "radio_replies_sent": reply_sent,
                "server_detected_frames": det_count, "server_detection_pct": round(100.0 * det_count / count, 2),
                "png_dropped": frame_writer.dropped if frame_writer is not None else 0,
                "npu_infer_med_ms": round(float(np.median(lat_arr)), 2),
                "npu_infer_p95_ms": round(float(np.percentile(lat_arr, 95)), 2),
                "gap8_vs_srv_mae_xy_m": round(float(np.mean(xy_errs)), 4) if xy_errs else None,
                "gap8_vs_srv_rmse_xy_m": round(float(np.sqrt(np.mean(np.square(xy_errs)))), 4) if xy_errs else None,
            }
            (out_dir / "session_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
            (out_dir / "session_report.md").write_text(
                f"# Live STnet Offload Session Report\n\n"
                f"- **Total Camera Frames:** `{tot}`\n"
                f"- **Frames Offloaded:** `{count} / {tot}` (`{summary['offload_pct']}%`, `{summary['avg_offload_hz']} Hz`)\n"
                f"- **Radio Replies Sent:** `{reply_sent}`\n"
                f"- **NPU Latency:** `{summary['npu_infer_med_ms']} ms` med / `{summary['npu_infer_p95_ms']} ms` P95\n"
                f"- **GAP8 STnet vs NPU:** MAE `{summary['gap8_vs_srv_mae_xy_m']} m` | RMSE `{summary['gap8_vs_srv_rmse_xy_m']} m`\n",
                encoding="utf-8",
            )
            print(f"[server] Report saved -> {out_dir / 'session_report.md'}", flush=True)


if __name__ == "__main__":
    main()
