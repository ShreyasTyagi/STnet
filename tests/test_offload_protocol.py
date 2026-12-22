"""Tests for unidirectional CPX offload + Crazyradio AppChannel !SRV wire protocol."""

from __future__ import annotations

from pathlib import Path
import struct
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_offload_dashboard import SRV_APPCHANNEL_FMT, pack_srv_appchannel_pkt
from scripts.run_offload_server_dashboard import _pack_srv_appchannel_pkt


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


def test_dashboards_never_send_cpx_replies() -> None:
    for rel in ("scripts/run_offload_dashboard.py", "scripts/run_offload_server_dashboard.py"):
        src = Path(rel).read_text(encoding="utf-8")
        assert ".send_reply(" not in src, f"{rel} must not call client.send_reply"
        assert "udp_send=False" in src, f"{rel} must pass udp_send=False"
