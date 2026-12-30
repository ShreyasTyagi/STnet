"""Tests for bidirectional Wi-Fi CPX reply and fallback AppChannel !SRV wire protocol."""

from __future__ import annotations

from collections import deque
from pathlib import Path
import ctypes
import struct
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from aideck_cpx_streamer.cpx.cpx import CPXFunction, CPXHeader, CPXTarget
from aideck_cpx_streamer.cpx.streamer import OffboardBuffer, StreamerMetadata, StreamerType
from aideck_cpx_streamer.cpx.transport.tcp import CPX_TCP_MTU, TCPHeader

from offload.geometry import compute_frame_markers, default_himax_intrinsics, project_cf_to_pixel
from offload.models.base import PosePrediction
from scripts.run_offload_dashboard import (
    DASHBOARD_HTML,
    SRV_APPCHANNEL_FMT,
    iter_cpx_tcp_packets,
    pack_srv_appchannel_pkt,
    pack_wifi_offboard_reply,
    send_wifi_server_pose,
)
from scripts.run_offload_server_dashboard import (
    _draw_dashboard,
    _pack_srv_appchannel_pkt,
    pack_wifi_offboard_reply as pack_wifi_offboard_reply_srv,
    send_wifi_server_pose as send_wifi_server_pose_srv,
)


def test_pack_srv_appchannel_pkt_format_and_size() -> None:
    pkt = pack_srv_appchannel_pkt(frame_id=255, detected=True, srv_x=1.25, srv_y=-0.375)
    assert len(pkt) == 12
    fid, det, res, x, y = struct.unpack(SRV_APPCHANNEL_FMT, pkt)
    assert fid == 255
    assert det == 1
    assert res == 0
    assert abs(x - 1.25) < 1e-6
    assert abs(y - (-0.375)) < 1e-6

    # Matches OpenCV dashboard helper identically
    assert pkt == _pack_srv_appchannel_pkt(255, True, 1.25, -0.375)


def test_pack_srv_appchannel_pkt_wraparound_and_miss_zeroes() -> None:
    pkt = pack_srv_appchannel_pkt(frame_id=258, detected=False, srv_x=9.9, srv_y=-4.2)
    assert len(pkt) == 12
    fid, det, res, x, y = struct.unpack(SRV_APPCHANNEL_FMT, pkt)
    assert fid == 2
    assert det == 0
    assert res == 0
    assert x == 0.0
    assert y == 0.0


def test_dashboards_use_wifi_cpx_replies_and_gap8_bidi() -> None:
    for rel in ("scripts/run_offload_dashboard.py", "scripts/run_offload_server_dashboard.py"):
        src = (ROOT / rel).read_text(encoding="utf-8")
        assert "send_wifi_server_pose(" in src, f"{rel} must call send_wifi_server_pose"
        assert "appchannel.send_packet" not in src, f"{rel} must not call appchannel.send_packet"
        assert "udp_send=args.udp_send" in src, f"{rel} must pass udp_send=args.udp_send"

    cfg = (ROOT / "firmware/gap8_streamer/config.h").read_text(encoding="utf-8")
    assert "#define CPX_SPI_BIDIRECTIONAL" in cfg

    main_c = (ROOT / "firmware/gap8_streamer/main.c").read_text(encoding="utf-8")
    assert "streamer_rx_task" in main_c
    assert "stnet_on_server_pose(" in main_c
    assert "stnet_on_server_miss(" in main_c


def test_pack_wifi_offboard_reply_wire_format_and_detected_sentinel() -> None:
    assert ctypes.sizeof(OffboardBuffer) == 25

    meta_zero_ts = StreamerMetadata()
    meta_zero_ts.frame_timestamp = 123456
    meta_zero_ts.frame_id = 255
    meta_zero_ts.state.timestamp = 0

    reply = pack_wifi_offboard_reply(meta_zero_ts, True, 1.5, -0.25, 0.3, 0.1)
    assert bytes(reply) == bytes(pack_wifi_offboard_reply_srv(meta_zero_ts, True, 1.5, -0.25, 0.3, 0.1))
    raw = bytes(reply)
    assert len(raw) == 25
    frame_ts, fid, stm_ts, x, y, z, phi = struct.unpack("<IBIffff", raw)
    assert frame_ts == 123456
    assert fid == 255
    assert stm_ts == 1
    assert abs(x - 1.5) < 1e-6
    assert abs(y - (-0.25)) < 1e-6
    assert abs(z - 0.3) < 1e-6
    assert abs(phi - 0.1) < 1e-6

    meta_ts = StreamerMetadata()
    meta_ts.frame_timestamp = 654321
    meta_ts.frame_id = 7
    meta_ts.state.timestamp = 4242
    reply_ts = pack_wifi_offboard_reply(meta_ts, True, 2.0, 0.5)
    assert struct.unpack("<IBIffff", bytes(reply_ts))[2] == 4242

    reply_miss = pack_wifi_offboard_reply(meta_ts, False, 9.9, -4.2, 1.0, 0.5)
    assert struct.unpack("<IBIffff", bytes(reply_miss)) == (654321, 7, 0, 0.0, 0.0, 0.0, 0.0)

    class _FakeClient:
        def __init__(self) -> None:
            self.sent: list[tuple[StreamerType, bytes]] = []
            self.replies_sent = False

        def send_buffer(self, buf_type: StreamerType, buf: OffboardBuffer) -> None:
            self.sent.append((buf_type, bytes(buf)))

    for sender in (send_wifi_server_pose, send_wifi_server_pose_srv):
        fake = _FakeClient()
        assert sender(fake, meta_zero_ts, True, 1.5, -0.25, 0.3, 0.1) is True
        assert fake.replies_sent is True
        assert fake.sent == [(StreamerType.INFERENCE, raw)]


def _make_tcp_frame(payload: bytes) -> bytes:
    hdr = TCPHeader(
        length=len(payload),
        cpx=CPXHeader(destination=CPXTarget.WIFI_HOST, function=CPXFunction.STREAMER, source=CPXTarget.GAP),
    )
    return bytes(hdr) + payload


def test_iter_cpx_tcp_packets_drains_full_25748b_frame_in_1024b_chunks() -> None:
    # Exact 7-packet layout for a 25,748 B offloaded frame: 6 x 4092 B + 1260 B.
    pkt_payload_sizes = [4088, 4088, 4088, 4088, 4088, 4088, 1256]
    payloads = [bytes([(i * 37) & 0xFF]) * sz for i, sz in enumerate(pkt_payload_sizes)]
    wire = b"".join(_make_tcp_frame(p) for p in payloads)
    assert len(wire) == 6 * 4092 + 1260

    chunks = [(True, b"")] + [(False, wire[i : i + 1024]) for i in range(0, len(wire), 1024)]
    out = list(iter_cpx_tcp_packets(iter(chunks)))
    assert out[0] == (True, None)
    packets = [pkt for reset, pkt in out if not reset]
    assert len(packets) == 7
    for pkt, expected in zip(packets, payloads):
        assert pkt is not None
        assert pkt.payload == expected


def test_iter_cpx_tcp_packets_coalesced_and_reset_discards_partial() -> None:
    p1 = b"alpha"
    p2 = b"beta-payload"
    partial = _make_tcp_frame(b"0123456789")[: 4 + 3]
    p3 = b"gamma"

    stream = [
        (True, b""),
        (False, _make_tcp_frame(p1) + _make_tcp_frame(p2) + partial),
        (True, b""),
        (False, _make_tcp_frame(p3)),
    ]
    out = list(iter_cpx_tcp_packets(iter(stream)))
    assert [(r, p.payload if p is not None else None) for r, p in out] == [
        (True, None),
        (False, p1),
        (False, p2),
        (True, None),
        (False, p3),
    ]


def test_iter_cpx_tcp_packets_oversize_aborts() -> None:
    seen: list[int] = []
    bad_hdr = bytes(
        TCPHeader(
            length=CPX_TCP_MTU + 1,
            cpx=CPXHeader(destination=CPXTarget.WIFI_HOST, function=CPXFunction.STREAMER, source=CPXTarget.GAP),
        )
    )
    out = list(iter_cpx_tcp_packets(iter([(True, b""), (False, bad_hdr)]), on_oversize=seen.append))
    assert out == [(True, None)]
    assert seen == [CPX_TCP_MTU + 1]
    assert ctypes.sizeof(TCPHeader) == 4


def test_project_cf_to_pixel_axes_and_distortion_clamp() -> None:
    K = default_himax_intrinsics(160, 160)
    center = project_cf_to_pixel(K, 1.5, 0.0, 0.0)
    assert center is not None
    assert abs(center[0] - 79.5) < 1e-4
    assert abs(center[1] - 79.5) < 1e-4
    assert center[2] is True

    left = project_cf_to_pixel(K, 1.5, 0.5, 0.0)
    right = project_cf_to_pixel(K, 1.5, -0.5, 0.0)
    up = project_cf_to_pixel(K, 1.5, 0.0, 0.5)
    assert left is not None and left[0] < 79.5
    assert right is not None and right[0] > 79.5
    assert up is not None and up[1] < 79.5

    assert project_cf_to_pixel(K, 0.10, 0.0, 0.0) is None
    assert project_cf_to_pixel(K, float("nan"), 0.0, 0.0) is None

    dist = np.array([-0.088, 0.0, 0.0, 0.0], dtype=np.float32)
    extreme_left = project_cf_to_pixel(K, 0.5, 20.0, 0.0, dist=dist)
    assert extreme_left is not None
    assert extreme_left[0] < 0.0
    assert extreme_left[2] is False


def test_compute_frame_markers_bearing_only_and_full_3d() -> None:
    K = default_himax_intrinsics(160, 160)
    dist = np.array([-0.088, 0.0, 0.0, 0.0], dtype=np.float32)

    m_det = compute_frame_markers(
        K, dist, gap8_xy=(1.5, 0.2), gap8_z=0.0, srv_detected=True, srv_xyz=(1.5, -0.1, 0.3)
    )
    assert m_det["srv"] is not None and m_det["srv"]["in_frame"] is True
    assert m_det["online"] is not None
    assert m_det["online"]["bearing_only"] is True
    assert abs(m_det["online"]["v"] - m_det["srv"]["v"]) < 1e-4

    m_miss = compute_frame_markers(
        K, dist, gap8_xy=(1.5, 0.2), gap8_z=0.0, srv_detected=False, srv_xyz=(0.0, 0.0, 0.0)
    )
    assert m_miss["srv"] is None
    assert m_miss["online"] is not None
    assert m_miss["online"]["bearing_only"] is True
    assert abs(m_miss["online"]["v"] - 48.0) < 1e-4

    m_3d = compute_frame_markers(
        K, dist, gap8_xy=(1.5, 0.2), gap8_z=0.25, srv_detected=False, srv_xyz=(0.0, 0.0, 0.0)
    )
    assert m_3d["online"] is not None
    assert m_3d["online"]["bearing_only"] is False
    assert m_3d["online"]["v"] < 79.5


def test_draw_dashboard_marks_server_and_online_without_mutating_input() -> None:
    K = default_himax_intrinsics(160, 160)
    dist = np.array([-0.088, 0.0, 0.0, 0.0], dtype=np.float32)
    gray = np.full((160, 160), 64, dtype=np.uint8)
    gray_copy = gray.copy()
    pred = PosePrediction(
        detected=True,
        x=1.6,
        y=-0.25,
        z=0.2,
        phi=0.0,
        infer_ms=17.5,
        num_detections=1,
        score=0.9,
        raw_head_mm=(250.0, -200.0, 1600.0),
        raw_lsho_mm=(400.0, 100.0, 1600.0),
        raw_rsho_mm=(100.0, 100.0, 1600.0),
    )
    dash = _draw_dashboard(
        gray,
        K,
        frame_count=1,
        frame_id=7,
        infer_ms=17.5,
        offload_hz=12.0,
        onboard_xy=(1.5, 0.25),
        srv_pred=pred,
        onboard_trail=deque([(1.5, 0.25)]),
        srv_trail=deque([(1.6, -0.25)]),
        dist=dist,
        onboard_z=0.0,
    )
    assert dash.shape == (480, 900, 3)
    assert dash.dtype == np.uint8
    assert np.array_equal(gray, gray_copy)

    # Verify both Server green (80, 240, 100) and Online amber (20, 175, 245) appear on the camera view
    cam = dash[:, :480]
    assert np.any(np.all(cam == np.array([80, 240, 100], dtype=np.uint8), axis=-1))
    assert np.any(np.all(cam == np.array([20, 175, 245], dtype=np.uint8), axis=-1))


def test_web_dashboard_html_contains_marker_overlays() -> None:
    for token in ("frameOverlay", "radarCanvas", "ONLINE", "SERVER"):
        assert token in DASHBOARD_HTML, f"DASHBOARD_HTML missing {token}"


def test_web_dashboard_wifi_metrics_wiring() -> None:
    from scripts.run_offload_dashboard import DashboardState, _fmt_wifi_cell, _wifi_float_or_none

    for token in ("wifiPing", "wifiSig", "wifiRate", "wifiTcpRtt"):
        assert token in DASHBOARD_HTML, f"DASHBOARD_HTML missing {token}"

    st = DashboardState()
    for key in (
        "wifi_rtt_ms",
        "wifi_ping_ms",
        "wifi_ping_jitter_ms",
        "wifi_signal_dbm",
        "wifi_rx_mbps",
        "wifi_tx_mbps",
        "wifi_tcp_rtt_ms",
        "wifi_tcp_retrans",
    ):
        assert key in st.offload

    assert _fmt_wifi_cell(None) == ""
    assert _fmt_wifi_cell(float("nan")) == ""
    assert _fmt_wifi_cell(12.34567) == "12.3457"
    assert _wifi_float_or_none({"wifi_ping_rtt_ms": float("nan")}, "wifi_ping_rtt_ms") is None
    assert _wifi_float_or_none({"wifi_ping_rtt_ms": 8.5}, "wifi_ping_rtt_ms") == 8.5
