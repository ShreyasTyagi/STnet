#!/usr/bin/env python3
"""Unified STnet NPU Offload Server + Optional Crazyradio Flight Control Web Dashboard.

Architecture (NINA and STM32 binaries 100% unmodified):
  1. Bidirectional CPX over Wi-Fi (aideck.local:5000, draining TCP receive).
  2. Stateless Intel NPU inference (MetrabsOvRunner).
  3. 25-byte Wi-Fi CPX reply (OffboardBuffer, STREAMER_TYPE_INFERENCE, UDP by
     default or TCP with --no-udp-send) -> NINA -> SPI (7.2 MHz) -> GAP8
     streamer_rx_task -> onboard kalman 2 rewind-and-replay.
  4. Optional Crazyradio PA link for flight control & telemetry (--no-radio to
     disable). Local Web Dashboard (http://127.0.0.1:8080) with auto-reconnect
     and bounded background PNG disk writer so I/O never stalls TCP.
"""

from __future__ import annotations

import argparse
import base64
from collections import deque
import csv
import ctypes
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import queue
import struct
import threading
import time
import types
from typing import Any, Iterator, Optional

import cv2
import numpy as np
from aideck_cpx_streamer.cpx import StreamerClient
from aideck_cpx_streamer.cpx.cpx import CPXPacket
from aideck_cpx_streamer.cpx.streamer import OffboardBuffer, StreamerType
from aideck_cpx_streamer.cpx.transport.tcp import CPX_TCP_MTU, TCPHeader
import cflib.crtp
from cflib.crazyflie import Crazyflie
from cflib.crazyflie.log import LogConfig
from cflib.crazyflie.syncCrazyflie import SyncCrazyflie

from offload.geometry import compute_frame_markers, default_himax_intrinsics
from offload.models.metrabs_ov_runner import MetrabsOvRunner
from offload.wifi_monitor import WIFI_SNAPSHOT_KEYS, WifiMonitor


SRV_APPCHANNEL_FMT = "<HBBff"  # 12 bytes matching STM32 srv_app_pkt_t


def pack_srv_appchannel_pkt(frame_id: int, detected: bool, srv_x: float, srv_y: float) -> bytes:
    """Pack 12-byte Crazyradio AppChannel payload matching STM32 srv_app_pkt_t."""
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


def iter_cpx_tcp_packets(
    stream_iter: Iterator[tuple[bool, bytes]],
    on_oversize: Any = None,
) -> Iterator[tuple[bool, Optional[CPXPacket]]]:
    """Drain all complete CPX TCP packets per recv() chunk (fixes vendor tcp.py 500 ms stall)."""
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
        return iter_cpx_tcp_packets(self._receive_stream(), on_oversize=_on_oversize)

    tcp_transport.receive = types.MethodType(_draining_receive, tcp_transport)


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
  .frame-wrap { position:relative; width:100%; max-width:480px; aspect-ratio:1/1; background:#020617; border:1px solid var(--border); border-radius:8px; overflow:hidden; }
  .frame-wrap #frameImg { position:absolute; inset:0; width:100%; height:100%; max-width:none; border:0; border-radius:0; object-fit:fill; }
  #frameOverlay { position:absolute; inset:0; width:100%; height:100%; pointer-events:none; }
  .legend { display:flex; flex-wrap:wrap; gap:12px; align-items:center; margin-top:8px; font-size:12px; color:var(--muted); }
  .legend-item { display:inline-flex; align-items:center; gap:5px; }
  .dot-srv { width:10px; height:10px; border-radius:50%; border:2px solid var(--green); display:inline-block; }
  .dia-onl { width:9px; height:9px; border:2px solid var(--amber); transform:rotate(45deg); display:inline-block; }
  .dash-crop { width:14px; border-top:2px dashed rgba(148,163,184,0.8); display:inline-block; }
  #radarCanvas { width:100%; max-width:380px; height:auto; display:block; background:#020617; border:1px solid var(--border); border-radius:8px; margin-bottom:12px; }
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
          <div class="frame-wrap">
            <img id="frameImg" alt="Waiting for offloaded frame..." />
            <canvas id="frameOverlay" width="480" height="480"></canvas>
          </div>
          <div class="legend">
            <span class="legend-item"><span class="dot-srv"></span><strong style="color:var(--green)">Server (NPU)</strong></span>
            <span class="legend-item"><span class="dia-onl"></span><strong style="color:var(--amber)">Online (GAP8 STnet)</strong></span>
            <span class="legend-item"><span class="dash-crop"></span>GAP8 160&times;96 crop</span>
          </div>
        </div>
        <div>
          <h2>Top-Down 2D (X, Y) Map</h2>
          <canvas id="radarCanvas" width="380" height="270"></canvas>
          <h2>Offload &amp; Pose Telemetry</h2>
          <div class="kv">
            <span class="k">Total Cam Frames</span><span class="v" id="totCam">0</span>
            <span class="k">Frames Offloaded</span><span class="v" id="offCnt">0 (0.0%)</span>
            <span class="k">Offload Rate</span><span class="v" id="offHz">0.0 Hz</span>
            <span class="k">Wi-Fi Reply Sent</span><span class="v" id="replySent">0</span>
            <span class="k">Wi-Fi RTT</span><span class="v" id="wifiRtt">-</span>
            <span class="k">Ping / Jitter</span><span class="v" id="wifiPing">-</span>
            <span class="k">Wi-Fi Signal</span><span class="v" id="wifiSig">-</span>
            <span class="k">Link RX / TX</span><span class="v" id="wifiRate">-</span>
            <span class="k">TCP RTT / Retrans</span><span class="v" id="wifiTcpRtt">-</span>
            <span class="k">NPU Latency</span><span class="v" id="npuMs">-</span>
            <span class="k">Server Status</span><span class="v" id="srvDet">-</span>
            <span class="k">Online / GAP8 STnet (x, y)</span><span class="v" id="gapXY" style="color:var(--amber)">-</span>
            <span class="k">Server / NPU (x, y)</span><span class="v" id="srvXY" style="color:var(--green)">-</span>
            <span class="k">Server vs Online &Delta;</span><span class="v" id="xyErr">-</span>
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
function drawPill(ctx, text, cx, cy, fg, maxW, maxH) {
  ctx.font = "bold 11px ui-monospace, monospace";
  const padX = 5, h = 16;
  const w = ctx.measureText(text).width + padX * 2;
  const x = Math.max(2, Math.min(maxW - w - 2, cx - w / 2));
  const y = Math.max(2, Math.min(maxH - h - 2, cy - h / 2));
  ctx.fillStyle = "rgba(15, 23, 42, 0.88)";
  ctx.fillRect(x, y, w, h);
  ctx.strokeStyle = fg;
  ctx.lineWidth = 1;
  ctx.strokeRect(x, y, w, h);
  ctx.fillStyle = fg;
  ctx.textAlign = "left";
  ctx.textBaseline = "middle";
  ctx.fillText(text, x + padX, y + h / 2 + 0.5);
  return { x, y, w, h };
}
function drawFrameOverlay(d) {
  const canvas = document.getElementById("frameOverlay");
  const ctx = canvas.getContext("2d");
  const W = canvas.width, H = canvas.height;
  ctx.clearRect(0, 0, W, H);
  const m = d.markers || {};
  const fw = m.frame_w || 160, fh = m.frame_h || 160;
  const sx = W / fw, sy = H / fh;

  // Subtle dashed crop boundary for GAP8 160x96 input.
  if (fh > 96) {
    const cy96 = 96 * sy;
    ctx.save();
    ctx.strokeStyle = "rgba(148, 163, 184, 0.55)";
    ctx.lineWidth = 1.2;
    ctx.setLineDash([6, 4]);
    ctx.beginPath();
    ctx.moveTo(0, cy96);
    ctx.lineTo(W, cy96);
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.font = "bold 10px ui-monospace, monospace";
    ctx.fillStyle = "rgba(226, 232, 240, 0.85)";
    ctx.textAlign = "left";
    ctx.textBaseline = "bottom";
    ctx.fillText("GAP8 160x96", 6, cy96 - 3);
    ctx.restore();
  }

  const srv = m.srv || null;
  const onl = m.online || null;
  const srvX = srv ? srv.u * sx : 0, srvY = srv ? srv.v * sy : 0;
  const onlX = onl ? onl.u * sx : 0, onlY = onl ? onl.v * sy : 0;

  if (srv && onl && srv.in_frame && onl.in_frame) {
    ctx.save();
    ctx.strokeStyle = "rgba(255, 255, 255, 0.55)";
    ctx.lineWidth = 1.4;
    ctx.setLineDash([4, 4]);
    ctx.beginPath();
    ctx.moveTo(onlX, onlY);
    ctx.lineTo(srvX, srvY);
    ctx.stroke();
    ctx.restore();
  }

  let onlPillCy = null;
  if (onl) {
    const col = "#f59e0b";
    const lbl = `ONLINE ${d.offload.gap8_x.toFixed(2)}m`;
    if (onl.in_frame) {
      if (onl.bearing_only) {
        const yBot = (Math.min(96, fh) / fh) * H;
        ctx.save();
        ctx.strokeStyle = "rgba(245, 158, 11, 0.65)";
        ctx.lineWidth = 1.4;
        ctx.setLineDash([5, 4]);
        ctx.beginPath();
        ctx.moveTo(onlX, 0);
        ctx.lineTo(onlX, yBot);
        ctx.stroke();
        ctx.restore();
      }
      ctx.save();
      ctx.strokeStyle = col;
      ctx.lineWidth = 2.2;
      ctx.beginPath();
      ctx.moveTo(onlX, onlY - 9);
      ctx.lineTo(onlX + 9, onlY);
      ctx.lineTo(onlX, onlY + 9);
      ctx.lineTo(onlX - 9, onlY);
      ctx.closePath();
      ctx.stroke();
      ctx.fillStyle = col;
      ctx.beginPath();
      ctx.arc(onlX, onlY, 2.5, 0, Math.PI * 2);
      ctx.fill();
      ctx.restore();
      onlPillCy = onlY > 28 ? onlY - 20 : onlY + 22;
      drawPill(ctx, lbl, onlX, onlPillCy, col, W, H);
    } else {
      const clampedX = Math.max(12, Math.min(W - 12, onlX));
      const clampedY = Math.max(16, Math.min(H - 16, onlY));
      const badge = onlX < 0 ? `\u25C0 ONLINE ${d.offload.gap8_x.toFixed(2)}m` : `ONLINE ${d.offload.gap8_x.toFixed(2)}m \u25B6`;
      drawPill(ctx, badge, clampedX, clampedY, col, W, H);
      onlPillCy = clampedY;
    }
  }

  if (srv) {
    const col = "#22c55e";
    const lbl = `SERVER ${d.offload.srv_x.toFixed(2)}m`;
    if (srv.in_frame) {
      ctx.save();
      ctx.strokeStyle = col;
      ctx.lineWidth = 2.2;
      ctx.beginPath();
      ctx.arc(srvX, srvY, 10, 0, Math.PI * 2);
      ctx.stroke();
      ctx.beginPath();
      ctx.moveTo(srvX - 15, srvY); ctx.lineTo(srvX - 6, srvY);
      ctx.moveTo(srvX + 6, srvY); ctx.lineTo(srvX + 15, srvY);
      ctx.moveTo(srvX, srvY - 15); ctx.lineTo(srvX, srvY - 6);
      ctx.moveTo(srvX, srvY + 6); ctx.lineTo(srvX, srvY + 15);
      ctx.stroke();
      ctx.fillStyle = col;
      ctx.beginPath();
      ctx.arc(srvX, srvY, 2.5, 0, Math.PI * 2);
      ctx.fill();
      ctx.restore();
      let srvPillCy = srvY < H - 30 ? srvY + 22 : srvY - 22;
      if (onlPillCy !== null && Math.abs(srvPillCy - onlPillCy) < 22 && Math.abs(srvX - onlX) < 110) {
        srvPillCy = onlPillCy + 24 <= H - 10 ? onlPillCy + 24 : Math.max(10, onlPillCy - 24);
      }
      drawPill(ctx, lbl, srvX, srvPillCy, col, W, H);
    } else {
      const clampedX = Math.max(12, Math.min(W - 12, srvX));
      const clampedY = Math.max(16, Math.min(H - 16, srvY));
      const badge = srvX < 0 ? `\u25C0 SERVER ${d.offload.srv_x.toFixed(2)}m` : `SERVER ${d.offload.srv_x.toFixed(2)}m \u25B6`;
      drawPill(ctx, badge, clampedX, clampedY, col, W, H);
    }
  }
}
function drawRadar(d) {
  const canvas = document.getElementById("radarCanvas");
  const ctx = canvas.getContext("2d");
  const W = canvas.width, H = canvas.height;
  ctx.clearRect(0, 0, W, H);
  const padL = 22, padR = 22, padT = 16, padB = 22;
  const xMin = 0.0, xMax = 4.5, yMax = 2.0;
  const plotW = W - padL - padR, plotH = H - padT - padB;
  const cx = padL + plotW / 2, oy = H - padB;
  const toPt = (xm, ym) => {
    const px = cx - (ym / yMax) * (plotW * 0.5);
    const py = oy - ((xm - xMin) / (xMax - xMin)) * plotH;
    return [px, py];
  };
  const clampPt = (px, py) => [
    Math.max(padL, Math.min(W - padR, px)),
    Math.max(padT, Math.min(oy, py)),
  ];

  // Grid & range lines
  ctx.strokeStyle = "#1e293b";
  ctx.lineWidth = 1;
  ctx.font = "10px ui-monospace, monospace";
  ctx.fillStyle = "#64748b";
  for (let r = 1; r <= 4; r++) {
    const [, py] = toPt(r, 0);
    ctx.beginPath(); ctx.moveTo(padL, py); ctx.lineTo(W - padR, py); ctx.stroke();
    ctx.textAlign = "left"; ctx.textBaseline = "bottom";
    ctx.fillText(`${r}m`, padL + 3, py - 2);
  }
  for (const yl of [-2, -1, 0, 1, 2]) {
    const [px] = toPt(0, yl);
    ctx.beginPath(); ctx.moveTo(px, padT); ctx.lineTo(px, oy); ctx.stroke();
  }
  ctx.textAlign = "left"; ctx.textBaseline = "top";
  ctx.fillText("+y L", padL + 2, 3);
  ctx.textAlign = "right";
  ctx.fillText("-y R", W - padR - 2, 3);

  // +/-43.5 deg (87 deg HFOV) cone
  const fovTan = Math.tan(43.5 * Math.PI / 180.0);
  ctx.save();
  ctx.strokeStyle = "rgba(56, 189, 248, 0.35)";
  ctx.setLineDash([4, 4]);
  for (const sgn of [-1, 1]) {
    const xHit = Math.min(xMax, yMax / fovTan);
    const yHit = sgn * xHit * fovTan;
    const [ex, ey] = toPt(xHit, yHit);
    ctx.beginPath(); ctx.moveTo(cx, oy); ctx.lineTo(ex, ey); ctx.stroke();
  }
  ctx.restore();

  // Fading trails
  const trails = d.trails || {};
  const onlTrail = trails.online || [];
  const srvTrail = trails.srv || [];
  onlTrail.forEach((pt, idx) => {
    const a = 0.12 + 0.55 * (idx + 1) / Math.max(1, onlTrail.length);
    const [px, py] = clampPt(...toPt(pt[0], pt[1]));
    ctx.fillStyle = `rgba(245, 158, 11, ${a.toFixed(2)})`;
    ctx.beginPath(); ctx.arc(px, py, 2.2, 0, Math.PI * 2); ctx.fill();
  });
  srvTrail.forEach((pt, idx) => {
    const a = 0.12 + 0.65 * (idx + 1) / Math.max(1, srvTrail.length);
    const [px, py] = clampPt(...toPt(pt[0], pt[1]));
    ctx.fillStyle = `rgba(34, 197, 94, ${a.toFixed(2)})`;
    ctx.beginPath(); ctx.arc(px, py, 2.6, 0, Math.PI * 2); ctx.fill();
  });

  // Drone triangle at (0, 0)
  ctx.fillStyle = "#f1f5f9";
  ctx.beginPath();
  ctx.moveTo(cx, oy - 7);
  ctx.lineTo(cx - 6, oy + 5);
  ctx.lineTo(cx + 6, oy + 5);
  ctx.closePath();
  ctx.fill();
  ctx.fillStyle = "#cbd5e1";
  ctx.textAlign = "center"; ctx.textBaseline = "top";
  ctx.fillText("Drone", cx, oy + 7);

  const hasLatestOnl = d.offload.total_cam_frames > 0 && Number.isFinite(d.offload.gap8_x) && Number.isFinite(d.offload.gap8_y);
  const hasLatestSrv = !!d.offload.srv_detected && Number.isFinite(d.offload.srv_x) && Number.isFinite(d.offload.srv_y);
  const oPt = hasLatestOnl ? clampPt(...toPt(d.offload.gap8_x, d.offload.gap8_y)) : null;
  const sPt = hasLatestSrv ? clampPt(...toPt(d.offload.srv_x, d.offload.srv_y)) : null;

  if (oPt && sPt) {
    ctx.save();
    ctx.strokeStyle = "rgba(255, 255, 255, 0.65)";
    ctx.setLineDash([3, 3]);
    ctx.beginPath(); ctx.moveTo(oPt[0], oPt[1]); ctx.lineTo(sPt[0], sPt[1]); ctx.stroke();
    ctx.restore();
    if (d.offload.xy_err_m !== null && Number.isFinite(d.offload.xy_err_m)) {
      ctx.font = "bold 10px ui-monospace, monospace";
      ctx.fillStyle = "#f8fafc";
      ctx.textAlign = "center"; ctx.textBaseline = "bottom";
      ctx.fillText(`\u0394=${d.offload.xy_err_m.toFixed(2)}m`, (oPt[0] + sPt[0]) / 2, Math.min(oPt[1], sPt[1]) - 6);
    }
  }
  if (oPt) {
    ctx.strokeStyle = "#f59e0b"; ctx.fillStyle = "#f59e0b"; ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(oPt[0], oPt[1] - 7); ctx.lineTo(oPt[0] + 7, oPt[1]);
    ctx.lineTo(oPt[0], oPt[1] + 7); ctx.lineTo(oPt[0] - 7, oPt[1]);
    ctx.closePath(); ctx.stroke();
    ctx.beginPath(); ctx.arc(oPt[0], oPt[1], 2, 0, Math.PI * 2); ctx.fill();
    ctx.font = "bold 10px ui-monospace, monospace";
    ctx.textAlign = "right"; ctx.textBaseline = "middle";
    ctx.fillText("ONL", Math.max(24, oPt[0] - 9), oPt[1]);
  }
  if (sPt) {
    ctx.strokeStyle = "#22c55e"; ctx.fillStyle = "#22c55e"; ctx.lineWidth = 2;
    ctx.beginPath(); ctx.arc(sPt[0], sPt[1], 7, 0, Math.PI * 2); ctx.stroke();
    ctx.beginPath(); ctx.arc(sPt[0], sPt[1], 2.2, 0, Math.PI * 2); ctx.fill();
    ctx.font = "bold 10px ui-monospace, monospace";
    ctx.textAlign = "left"; ctx.textBaseline = "middle";
    ctx.fillText("SRV", Math.min(W - 24, sPt[0] + 9), sPt[1]);
  }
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
    document.getElementById("wifiRtt").textContent = (d.offload.wifi_rtt_ms !== null && Number.isFinite(d.offload.wifi_rtt_ms)) ? `${d.offload.wifi_rtt_ms.toFixed(1)} ms` : "-";
    const pingOk = d.offload.wifi_ping_ms !== null && Number.isFinite(d.offload.wifi_ping_ms);
    const jitOk = d.offload.wifi_ping_jitter_ms !== null && Number.isFinite(d.offload.wifi_ping_jitter_ms);
    document.getElementById("wifiPing").textContent = pingOk ? `${d.offload.wifi_ping_ms.toFixed(1)} ms` + (jitOk ? ` (±${d.offload.wifi_ping_jitter_ms.toFixed(1)})` : "") : "-";
    document.getElementById("wifiSig").textContent = (d.offload.wifi_signal_dbm !== null && Number.isFinite(d.offload.wifi_signal_dbm)) ? `${d.offload.wifi_signal_dbm.toFixed(0)} dBm` : "-";
    const rxOk = d.offload.wifi_rx_mbps !== null && Number.isFinite(d.offload.wifi_rx_mbps);
    const txOk = d.offload.wifi_tx_mbps !== null && Number.isFinite(d.offload.wifi_tx_mbps);
    document.getElementById("wifiRate").textContent = (rxOk || txOk) ? `${rxOk ? d.offload.wifi_rx_mbps.toFixed(1) : "--"} / ${txOk ? d.offload.wifi_tx_mbps.toFixed(1) : "--"} Mbps` : "-";
    const tcpOk = d.offload.wifi_tcp_rtt_ms !== null && Number.isFinite(d.offload.wifi_tcp_rtt_ms);
    const retOk = d.offload.wifi_tcp_retrans !== null && Number.isFinite(d.offload.wifi_tcp_retrans);
    document.getElementById("wifiTcpRtt").textContent = tcpOk ? `${d.offload.wifi_tcp_rtt_ms.toFixed(1)} ms` + (retOk ? ` / ${Math.round(d.offload.wifi_tcp_retrans)}` : "") : "-";
    document.getElementById("npuMs").textContent = d.offload.infer_ms.toFixed(1) + " ms";
    document.getElementById("srvDet").textContent = d.offload.srv_detected ? "DETECTED" : "MISSED";
    document.getElementById("gapXY").textContent = `(${d.offload.gap8_x.toFixed(2)}, ${d.offload.gap8_y.toFixed(2)}) m`;
    document.getElementById("srvXY").textContent = d.offload.srv_detected ? `(${d.offload.srv_x.toFixed(2)}, ${d.offload.srv_y.toFixed(2)}) m` : "(--, --)";
    document.getElementById("xyErr").textContent = (d.offload.xy_err_m !== null && Number.isFinite(d.offload.xy_err_m)) ? `${d.offload.xy_err_m.toFixed(2)} m` : "--";
    document.getElementById("trkXY").textContent = `(${d.track.x.toFixed(2)}, ${d.track.y.toFixed(2)}) m`;

    if (d.frame_b64) {
      document.getElementById("frameImg").src = "data:image/jpeg;base64," + d.frame_b64;
    }
    drawFrameOverlay(d);
    drawRadar(d);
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
            "wifi_rtt_ms": None,
            "wifi_ping_ms": None, "wifi_ping_jitter_ms": None,
            "wifi_signal_dbm": None, "wifi_rx_mbps": None, "wifi_tx_mbps": None,
            "wifi_tcp_rtt_ms": None, "wifi_tcp_retrans": None,
            "infer_ms": 0.0, "srv_detected": False,
            "gap8_x": 0.0, "gap8_y": 0.0, "srv_x": 0.0, "srv_y": 0.0, "xy_err_m": None,
        }
        self.markers: dict[str, Any] = {"frame_w": 160, "frame_h": 160, "srv": None, "online": None}
        self.trails: dict[str, deque[list[float]]] = {"srv": deque(maxlen=35), "online": deque(maxlen=35)}
        self.frame_b64 = ""


def _fmt_wifi_cell(val: Any) -> str:
    if val is None:
        return ""
    if isinstance(val, float):
        return f"{val:.4f}" if np.isfinite(val) else ""
    return str(val)


def _wifi_float_or_none(snap: dict[str, Any], key: str) -> Optional[float]:
    val = snap.get(key)
    if isinstance(val, (int, float)) and np.isfinite(val):
        return float(val)
    return None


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
                        "markers": state.markers,
                        "trails": {
                            "srv": list(state.trails["srv"]),
                            "online": list(state.trails["online"]),
                        },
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
    ap.add_argument("--no-udp-send", action="store_false", dest="udp_send", default=True, help="Send Wi-Fi replies over TCP instead of UDP (default: UDP)")
    ap.add_argument("--no-radio", action="store_true", help="Disable Crazyradio flight control link")
    ap.add_argument("--log-dir", default=None)
    ap.add_argument("--no-log", action="store_true")
    ap.add_argument("--wifi-iface", default=None)
    ap.add_argument("--ping-interval", type=float, default=0.2)
    ap.add_argument("--poll-interval", type=float, default=0.2)
    ap.add_argument("--no-wifi-stats", action="store_true")
    args = ap.parse_args()

    state = DashboardState()
    radio = RadioController(args.radio_uri, state)
    if not args.no_radio:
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
    wifi_mon: Optional[WifiMonitor] = None
    if not args.no_log:
        out_dir = Path(args.log_dir) if args.log_dir else Path(f"results/live_sessions/session_{time.strftime('%Y%m%d_%H%M%S')}")
        frames_dir = out_dir / "offloaded_frames"
        frames_dir.mkdir(parents=True, exist_ok=True)
        frame_writer = AsyncFrameWriter(frames_dir, maxsize=64)
        log_file = open(out_dir / "offload_log.csv", "w", newline="")
        log_writer = csv.writer(log_file)
        log_writer.writerow(["count", "frame_id", "host_ts", "gap8_x", "gap8_y", "srv_detected", "srv_x", "srv_y", "srv_z", "srv_phi", "infer_ms", "wifi_rtt_ms", *WIFI_SNAPSHOT_KEYS])
        if not args.no_wifi_stats:
            wifi_mon = WifiMonitor(
                host=args.host,
                port=args.port,
                iface=args.wifi_iface,
                out_dir=out_dir,
                ping_interval_s=args.ping_interval,
                poll_interval_s=args.poll_interval,
            )
            wifi_mon.start()

    stop_evt = threading.Event()
    prev_xy: Optional[tuple[float, float]] = None
    rx_times: deque[float] = deque(maxlen=30)
    infer_ms_all: list[float] = []
    wifi_rtt_ms_all: list[float] = []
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
                # Send Wi-Fi CPX pose replies (UDP by default, TCP with --no-udp-send).
                client = StreamerClient(print, args.host, args.port, udp_send=args.udp_send)
                _install_draining_tcp_receive(client)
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
                    wifi_reply_ok = send_wifi_server_pose(
                        client,
                        metadata,
                        bool(pred.detected),
                        pred.x,
                        pred.y,
                        pred.z,
                        pred.phi,
                    )
                    reply_frame_ts = int(metadata.reply_frame_timestamp)
                    wifi_rtt_ms = (
                        ((int(metadata.reply_recv_timestamp) - reply_frame_ts) & 0xFFFFFFFF) / 1000.0
                        if reply_frame_ts != 0
                        else None
                    )
                    if wifi_rtt_ms is not None:
                        wifi_rtt_ms_all.append(wifi_rtt_ms)

                    gx, gy, gz = float(metadata.inference.x), float(metadata.inference.y), float(metadata.inference.z)
                    markers = compute_frame_markers(
                        K,
                        dist,
                        (gx, gy),
                        gz,
                        bool(pred.detected),
                        (float(pred.x), float(pred.y), float(pred.z)),
                        width=int(gray.shape[1]),
                        height=int(gray.shape[0]),
                    )
                    xy_err = float(np.hypot(gx - pred.x, gy - pred.y)) if pred.detected else None
                    count += 1
                    total_cam_frames = 1 if prev_fid is None else total_cam_frames + (((fid - prev_fid) & 0xFF) or 1)
                    prev_fid = fid
                    infer_ms_all.append(infer_ms)
                    if xy_err is not None:
                        xy_errs.append(xy_err)

                    _, jpg = cv2.imencode(".jpg", gray, [cv2.IMWRITE_JPEG_QUALITY, 80])
                    b64 = base64.b64encode(jpg.tobytes()).decode("ascii")
                    wifi_snap = wifi_mon.latest_snapshot() if wifi_mon is not None else {}
                    with state.lock:
                        state.cpx_connected = True
                        state.frame_b64 = b64
                        state.markers = markers
                        if np.isfinite(gx) and np.isfinite(gy):
                            state.trails["online"].append([round(gx, 3), round(gy, 3)])
                        if pred.detected and np.isfinite(pred.x) and np.isfinite(pred.y):
                            state.trails["srv"].append([round(float(pred.x), 3), round(float(pred.y), 3)])
                        if wifi_reply_ok:
                            state.offload["reply_sent"] += 1
                        state.offload.update({
                            "total_cam_frames": total_cam_frames,
                            "count": count,
                            "pct": 100.0 * count / max(1, total_cam_frames),
                            "hz": hz,
                            "wifi_rtt_ms": wifi_rtt_ms,
                            "wifi_ping_ms": _wifi_float_or_none(wifi_snap, "wifi_ping_rtt_ms"),
                            "wifi_ping_jitter_ms": _wifi_float_or_none(wifi_snap, "wifi_ping_jitter_ms"),
                            "wifi_signal_dbm": _wifi_float_or_none(wifi_snap, "wifi_signal_dbm"),
                            "wifi_rx_mbps": _wifi_float_or_none(wifi_snap, "wifi_rx_bitrate_mbps"),
                            "wifi_tx_mbps": _wifi_float_or_none(wifi_snap, "wifi_tx_bitrate_mbps"),
                            "wifi_tcp_rtt_ms": _wifi_float_or_none(wifi_snap, "wifi_tcp_rtt_ms"),
                            "wifi_tcp_retrans": _wifi_float_or_none(wifi_snap, "wifi_tcp_retrans"),
                            "infer_ms": infer_ms,
                            "srv_detected": bool(pred.detected),
                            "gap8_x": gx, "gap8_y": gy,
                            "srv_x": float(pred.x) if pred.detected else 0.0,
                            "srv_y": float(pred.y) if pred.detected else 0.0,
                            "xy_err_m": xy_err,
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
                            _fmt_wifi_cell(wifi_rtt_ms),
                            *[_fmt_wifi_cell(wifi_snap.get(k)) for k in WIFI_SNAPSHOT_KEYS],
                        ])
                        if log_file is not None:
                            log_file.flush()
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
        wifi_sum: Optional[dict[str, Any]] = None
        if wifi_mon is not None:
            wifi_mon.stop()
            if out_dir is not None:
                wifi_mon.write_summary()
                wifi_sum = wifi_mon.summary_dict()
                try:
                    from offload.analysis import plot_wifi_diagnostics

                    plot_wifi_diagnostics(out_dir, out_dir / "wifi_diagnostics.png")
                except Exception as exc:
                    print(f"[wifi] diagnostics plot skipped: {exc}", flush=True)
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
                "wifi_replies_sent": reply_sent,
                "wifi_rtt_med_ms": round(float(np.median(wifi_rtt_ms_all)), 2) if wifi_rtt_ms_all else None,
                "server_detected_frames": det_count, "server_detection_pct": round(100.0 * det_count / count, 2),
                "png_dropped": frame_writer.dropped if frame_writer is not None else 0,
                "npu_infer_med_ms": round(float(np.median(lat_arr)), 2),
                "npu_infer_p95_ms": round(float(np.percentile(lat_arr, 95)), 2),
                "gap8_vs_srv_mae_xy_m": round(float(np.mean(xy_errs)), 4) if xy_errs else None,
                "gap8_vs_srv_rmse_xy_m": round(float(np.sqrt(np.mean(np.square(xy_errs)))), 4) if xy_errs else None,
            }
            if wifi_sum is not None:
                summary["wifi_summary"] = wifi_sum
            (out_dir / "session_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
            report_lines = [
                "# Live STnet Offload Session Report\n",
                f"- **Total Camera Frames:** `{tot}`",
                f"- **Frames Offloaded:** `{count} / {tot}` (`{summary['offload_pct']}%`, `{summary['avg_offload_hz']} Hz`)",
                f"- **Wi-Fi Replies Sent:** `{reply_sent}`",
                f"- **Wi-Fi RTT (med):** `{summary['wifi_rtt_med_ms']} ms`",
                f"- **NPU Latency:** `{summary['npu_infer_med_ms']} ms` med / `{summary['npu_infer_p95_ms']} ms` P95",
                f"- **GAP8 STnet vs NPU:** MAE `{summary['gap8_vs_srv_mae_xy_m']} m` | RMSE `{summary['gap8_vs_srv_rmse_xy_m']} m`",
            ]
            if wifi_sum is not None:
                ping_s = wifi_sum.get("ping", {})
                iw_s = wifi_sum.get("iw", {})
                tcp_s = wifi_sum.get("tcp", {})
                nd_s = wifi_sum.get("netdev", {})
                report_lines.extend([
                    f"- **Wi-Fi Ping:** med `{ping_s.get('rtt_med_ms')} ms` | P95 `{ping_s.get('rtt_p95_ms')} ms` | loss `{ping_s.get('loss_pct')}%`",
                    f"- **Wi-Fi Signal / Bitrate:** `{iw_s.get('signal_mean_dbm')} dBm` (min `{iw_s.get('signal_min_dbm')}`) | RX `{iw_s.get('rx_mbps_mean')} Mbps` / TX `{iw_s.get('tx_mbps_mean')} Mbps`",
                    f"- **Wi-Fi Kernel TCP:** RTT med `{tcp_s.get('rtt_med_ms')} ms` / P95 `{tcp_s.get('rtt_p95_ms')} ms` | retrans `{tcp_s.get('retrans_delta')}`",
                    f"- **Wi-Fi Drops (Netdev / TXQ):** RX `{nd_s.get('rx_dropped_delta')}` / TX `{nd_s.get('tx_dropped_delta')}` | TXQ `{iw_s.get('txq_drops_delta')}`",
                ])
            (out_dir / "session_report.md").write_text("\n".join(report_lines) + "\n", encoding="utf-8")
            print(f"[server] Report saved -> {out_dir / 'session_report.md'}", flush=True)


if __name__ == "__main__":
    main()
