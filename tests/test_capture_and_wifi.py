"""End-to-end capture test with mock CPX_F_STREAMER TCP server and live Wi-Fi monitor."""

from __future__ import annotations

import binascii
import ctypes
from pathlib import Path
import socket
import struct
import threading
import time

import numpy as np
import pandas as pd
from PIL import Image

from aideck_cpx_streamer.cpx.cpx import CPXFunction, CPXHeader, CPXTarget
from aideck_cpx_streamer.cpx.streamer import (
    StreamerBegin,
    StreamerCommand,
    StreamerData,
    StreamerHeader,
    StreamerMetadata,
    StreamerType,
)
from offload.radio_monitor import RadioLinkMonitor
from offload.wifi_monitor import (
    parse_iw_info,
    parse_iw_station_dump,
    parse_proc_net_wireless,
    parse_ss_output,
)

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from capture_session import run_capture_session  # noqa: E402


def _send_cpx_tcp_packet(conn: socket.socket, payload: bytes) -> None:
    hdr = CPXHeader(destination=CPXTarget.WIFI_HOST, function=CPXFunction.STREAMER, source=CPXTarget.GAP)
    tcp_hdr = struct.pack("<H", len(payload)) + bytes(hdr)
    conn.sendall(tcp_hdr + payload)


def _send_mock_frame(
    conn: socket.socket,
    frame: np.ndarray,
    frame_id: int,
    ts_us: int,
    inf_xy: tuple[float, float, float, float],
) -> None:
    meta = StreamerMetadata()
    meta.metadata_version = StreamerMetadata.METADATA_VERSION
    meta.frame_width = frame.shape[1]
    meta.frame_height = frame.shape[0]
    meta.frame_bpp = 1
    meta.frame_format = 0
    meta.frame_id = frame_id & 0xFF
    meta.frame_timestamp = ts_us
    meta.state_timestamp = ts_us
    meta.state.timestamp = max(1, ts_us // 1000)
    meta.state.x = 500
    meta.state.y = -200
    meta.state.z = 800
    meta.state.quat = (3 << 30)  # identity compressed quaternion (i_largest = 3 -> qw = 1.0)
    meta.inference.stm32_timestamp = ts_us // 1000
    meta.inference.x = inf_xy[0]
    meta.inference.y = inf_xy[1]
    meta.inference.z = inf_xy[2]
    meta.inference.phi = inf_xy[3]

    buf = bytes(meta) + frame.tobytes()
    checksum = binascii.crc32(buf)
    max_mtu = 4088

    offset = 0
    first = True
    while offset < len(buf):
        if first:
            cmd = StreamerHeader(command=StreamerCommand.BUFFER_BEGIN)
            beg = StreamerBegin(type=StreamerType.IMAGE, size=len(buf), checksum=checksum)
            prefix = bytes(cmd) + bytes(beg)
            first = False
        else:
            cmd = StreamerHeader(command=StreamerCommand.BUFFER_DATA)
            dat = StreamerData()
            prefix = bytes(cmd) + bytes(dat)
        chunk_len = max_mtu - len(prefix)
        chunk = buf[offset : offset + chunk_len]
        _send_cpx_tcp_packet(conn, prefix + chunk)
        offset += len(chunk)


def test_parse_iw_and_ss() -> None:
    iw_sample = """Station 76:7f:f0:12:cf:84 (on wlp2s0)
\tinactive time:\t26 ms
\trx bytes:\t8821046
\ttx bytes:\t98690894
\ttx retries:\t4
\ttx failed:\t11
\tbeacon loss:\t0
\trx drop misc:\t69
\tsignal:\t-49 [-49, -53] dBm
\tsignal avg:\t-48 [-48, -51] dBm
\ttx bitrate:\t720.6 MBit/s 80MHz HE-MCS 7 HE-NSS 2
\trx bitrate:\t1200.9 MBit/s 80MHz HE-MCS 11 HE-NSS 2
\ttx duration:\t12500 us
\trx duration:\t45000 us
\tconnected time:\t1571 seconds
"""
    parsed_iw = parse_iw_station_dump(iw_sample, target_mac="76:7f:f0:12:cf:84")
    assert parsed_iw is not None
    assert parsed_iw["signal_dbm"] == -49
    assert parsed_iw["signal_ant0_dbm"] == -49
    assert parsed_iw["signal_ant1_dbm"] == -53
    assert parsed_iw["tx_retries"] == 4
    assert parsed_iw["tx_mcs"] == 7
    assert parsed_iw["rx_mcs"] == 11
    assert parsed_iw["rx_width_mhz"] == 80
    assert parsed_iw["rx_duration_us"] == 45000
    assert parsed_iw["connected_time_s"] == 1571
    assert abs(parsed_iw["rx_bitrate_mbps"] - 1200.9) < 1e-6

    ss_sample = """ESTAB 512 128 10.42.0.1:42312 10.42.0.55:5000
\t skmem:(r512,rb1679836,t0,tb87040,f0,w0,o0,bl0,d3) cubic wscale:7,7 rto:204 rtt:3.45/1.12 ato:40 mss:1448 cwnd:10 bytes_received:42000 send 11588205bps lastrcv:12 pacing_rate 13905240bps delivery_rate 24.5Mbps rwnd_limited:293ms retrans:0/2 lost:1 minrtt:2.1 rcv_rtt:18.4 rcv_ooopack:4 dsack_dups:1
"""
    parsed_ss = parse_ss_output(ss_sample, port=5000)
    assert parsed_ss is not None
    assert parsed_ss["recv_q_bytes"] == 512
    assert parsed_ss["send_q_bytes"] == 128
    assert parsed_ss["skmem_drops"] == 3
    assert abs(parsed_ss["tcp_rtt_ms"] - 3.45) < 1e-6
    assert abs(parsed_ss["minrtt_ms"] - 2.1) < 1e-6
    assert abs(parsed_ss["rcv_rtt_ms"] - 18.4) < 1e-6
    assert parsed_ss["lastrcv_ms"] == 12
    assert parsed_ss["rcv_ooopack"] == 4
    assert parsed_ss["rwnd_limited_ms"] == 293
    assert parsed_ss["retrans_total"] == 2
    assert parsed_ss["lost"] == 1
    assert abs(parsed_ss["delivery_rate_mbps"] - 24.5) < 1e-6
    assert abs(parsed_ss["pacing_rate_mbps"] - 13.90524) < 1e-4

    proc_sample = """Inter-| sta-|   Quality        |   Discarded packets               | Missed | WE
 face | tus | link level noise |  nwid  crypt   frag  retry   misc | beacon | 22
wlp2s0: 0000   66.  -44.  -256        0      0      0     27    115        2
"""
    parsed_proc = parse_proc_net_wireless(proc_sample, "wlp2s0")
    assert parsed_proc is not None
    assert parsed_proc["proc_link_quality"] == 66.0
    assert parsed_proc["proc_level_dbm"] == -44.0
    assert parsed_proc["proc_discard_retry"] == 27
    assert parsed_proc["proc_missed_beacon"] == 2

    iw_info_sample = """Interface wlp2s0
\tchannel 6 (2437 MHz), width: 20 MHz, center1: 2437 MHz
\ttxpower 20.00 dBm
\tmulticast TXQ:
\t\tqsz-byt\tqsz-pkt\tflows\tdrops\tmarks\toverlmt\thashcol\ttx-bytes\ttx-packets
\t\t0\t0\t39\t2\t0\t1\t0\t24785\t93
"""
    parsed_info = parse_iw_info(iw_info_sample)
    assert parsed_info["channel_num"] == 6
    assert parsed_info["channel_freq_mhz"] == 2437
    assert parsed_info["channel_width_mhz"] == 20
    assert abs(parsed_info["txpower_dbm"] - 20.0) < 1e-6
    assert parsed_info["txq_drops"] == 2
    assert parsed_info["txq_bytes"] == 24785


def test_radio_link_monitor_logging_and_summary(tmp_path: Path) -> None:
    rm = RadioLinkMonitor(uri="radio://0/80/2M/E7E7E7E7E7", out_dir=tmp_path)
    rm.record_sample(
        {
            "connected": 1,
            "radio_link_quality_pct": 98.5,
            "radio_uplink_rssi_dbm": -42.0,
            "radio_uplink_rate_hz": 120.0,
            "radio_downlink_rate_hz": 115.0,
            "radio_uplink_congestion": 0.15,
            "radio_downlink_congestion": 0.20,
            "radio_latency_p95_ms": 4.2,
            "radio_latency_inst_ms": 2.8,
            "cf_radio_rssi": 42,
            "cf_radio_connected": 1,
            "cf_radio_rx_uc": 100,
            "cf_vbat_v": 4.05,
            "cf_frontnet_latency_ms": 12,
            "cf_frontnet_hz": 30,
            "cf_kf_us": 35,
        },
        host_ts_s=1000.0,
    )
    rm.record_sample(
        {
            "connected": 1,
            "radio_link_quality_pct": 95.0,
            "radio_uplink_rssi_dbm": -44.0,
            "radio_latency_p95_ms": 5.0,
            "radio_latency_inst_ms": 3.4,
            "cf_radio_rx_uc": 150,
            "cf_vbat_v": 4.03,
        },
        host_ts_s=1000.5,
    )
    snap = rm.latest_snapshot()
    assert snap["connected"] == 1
    assert abs(snap["radio_link_quality_pct"] - 95.0) < 1e-6
    assert abs(snap["cf_radio_rx_uc_per_s"] - 100.0) < 1e-4

    summary = rm.summary_dict()
    rm.write_summary()
    rm.stop()

    assert summary["samples"] == 2
    assert summary["cf_radio_rx_uc_delta"] == 50
    assert abs(summary["link_quality_min_pct"] - 95.0) < 1e-6
    assert (tmp_path / "radio_link.csv").exists()
    assert (tmp_path / "radio_summary.json").exists()
    df_r = pd.read_csv(tmp_path / "radio_link.csv")
    assert len(df_r) == 2
    assert "radio_uplink_congestion" in df_r.columns
    assert "cf_frontnet_latency_ms" in df_r.columns


def test_radio_link_monitor_nan_snapshot_and_missing_toc_vars(tmp_path: Path) -> None:
    rm = RadioLinkMonitor(uri="radio://0/80/2M/E7E7E7E7E7", out_dir=tmp_path)
    # Initial snapshot has float("nan") for cf_radio_rx_uc and cf_radio_rx_uc_per_s
    rm.record_sample(rm.latest_snapshot(), host_ts_s=100.0)
    rm.record_sample({"connected": 1, "radio_link_quality_pct": 99.0}, host_ts_s=100.2)

    class _FakeCbList:
        def __init__(self) -> None:
            self.cbs = []

        def add_callback(self, cb) -> None:
            self.cbs.append(cb)

    class _FakeLogConfig:
        def __init__(self, name: str, period_in_ms: int = 50) -> None:
            self.name = name
            self.period_in_ms = period_in_ms
            self.vars: list[str] = []
            self.data_received_cb = _FakeCbList()
            self.started = False

        def add_variable(self, name: str, fetch_as: str) -> None:
            del fetch_as
            self.vars.append(name)

        def start(self) -> None:
            self.started = True

        def stop(self) -> None:
            self.started = False

    class _FakeToc:
        def __init__(self, present: set[str]) -> None:
            self._present = present

        def get_element_by_complete_name(self, name: str):
            return object() if name in self._present else None

    class _FakeLog:
        def __init__(self, present: set[str]) -> None:
            self.toc = _FakeToc(present)
            self.added: list[_FakeLogConfig] = []

        def add_config(self, lg: _FakeLogConfig) -> None:
            for v in lg.vars:
                if v not in self.toc._present:
                    raise KeyError(v)
            self.added.append(lg)

    class _FakeCf:
        def __init__(self, present: set[str]) -> None:
            self.log = _FakeLog(present)

    cf = _FakeCf({"radio.rssi", "pm.vbat", "frontnet.inf_latency"})
    rm._setup_log_configs(cf, _FakeLogConfig)
    started_vars = [v for lg in rm._log_configs if lg.started for v in lg.vars]
    assert "radio.rssi" in started_vars
    assert "pm.vbat" in started_vars
    assert "frontnet.inf_latency" in started_vars
    assert "radio.numRxUc" not in started_vars

    summary = rm.summary_dict()
    rm.stop()
    assert summary["samples"] == 2
    df_r = pd.read_csv(tmp_path / "radio_link.csv")
    assert len(df_r) == 2


def test_capture_session_against_mock_cpx_server(tmp_path: Path) -> None:
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", 0))
    srv.listen(1)
    port = srv.getsockname()[1]

    # Frame IDs: 10, 11, 12, (drop 13), 14, 15 -> 5 frames received
    # GAP8 1-frame lag means frame i's true GAP8 prediction arrives in frame i+1's metadata!
    frame_ids = [10, 11, 12, 14, 15]

    def _server_worker() -> None:
        conn, _ = srv.accept()
        with conn:
            for k, fid in enumerate(frame_ids):
                img = np.full((160, 160), (k * 30 + 20) % 255, dtype=np.uint8)
                # Put marker value (1.0 + prev_fid) in metadata.inference.x
                prev_val = float(fid - 1)
                _send_mock_frame(conn, img, frame_id=fid, ts_us=(k + 1) * 33333, inf_xy=(prev_val, 0.25, 0.1, 0.05))
                time.sleep(0.035)
            time.sleep(0.3)

    t = threading.Thread(target=_server_worker, daemon=True)
    t.start()

    out_dir = tmp_path / "mock_static"
    meta = run_capture_session(
        mode="static",
        session_dir=out_dir,
        host="127.0.0.1",
        port=port,
        udp_send=False,
        max_frames=len(frame_ids),
        duration_s=5.0,
        gt_x=2.0,
        gt_y=0.0,
        gt_phi=0.0,
        gap8_lag=1,
        wifi_stats=True,
        ping_interval_s=0.2,
    )
    srv.close()

    assert meta["frames_saved"] == 5
    assert meta["dropped_frame_ids"] == 1
    assert (out_dir / "frames.csv").exists()
    assert (out_dir / "wifi_ping.csv").exists()
    assert (out_dir / "wifi_station.csv").exists()
    assert (out_dir / "wifi_tcp.csv").exists()
    assert (out_dir / "wifi_netdev.csv").exists()
    assert (out_dir / "wifi_summary.json").exists()
    assert (out_dir / "wifi_diagnostics.png").exists()

    df = pd.read_csv(out_dir / "frames.csv")
    for col in ("gap8_dt_ms", "frame_jitter_ms", "stream_fps_1s", "stream_rx_mbps_1s", "drop_rate_win30_pct", "wifi_ping_jitter_ms", "wifi_tcp_cwnd", "wifi_netdev_rx_mbps"):
        assert col in df.columns
    assert np.isfinite(df.loc[4, "gap8_dt_ms"])
    assert np.isfinite(df.loc[4, "stream_fps_1s"])
    assert np.isfinite(df.loc[4, "stream_rx_mbps_1s"])
    assert np.isfinite(df.loc[4, "drop_rate_win30_pct"])
    assert len(df) == 5
    # Frame 0 (fid=10) aligns with frame 1 (fid=11) whose raw metadata.x == 10.0
    assert df.loc[0, "gap8_aligned_ok"] == 1
    assert abs(df.loc[0, "gap8_x"] - 10.0) < 1e-4
    # Frame 1 (fid=11) aligns with frame 2 (fid=12) whose raw metadata.x == 11.0
    assert df.loc[1, "gap8_aligned_ok"] == 1
    assert abs(df.loc[1, "gap8_x"] - 11.0) < 1e-4
    # Frame 2 (fid=12) followed by fid=14 (dropped fid=13) -> cannot align cleanly!
    assert df.loc[2, "gap8_aligned_ok"] == 0
    assert pd.isna(df.loc[2, "gap8_x"])
    # Frame 3 (fid=14) aligns with frame 4 (fid=15) whose raw metadata.x == 14.0
    assert df.loc[3, "gap8_aligned_ok"] == 1
    assert abs(df.loc[3, "gap8_x"] - 14.0) < 1e-4

    im0 = np.array(Image.open(out_dir / "frames_raw" / "00000.png"))
    assert im0.shape == (160, 160)
    assert im0.dtype == np.uint8
    assert int(im0[0, 0]) == 20
    assert not (out_dir / "frames_enhanced").exists()

    # Verify body-frame & world-frame Frontnet KF columns were populated
    assert np.isfinite(df.loc[0, "gap8_kf_x"])
    assert np.isfinite(df.loc[0, "gap8_kf_ms"])
    assert np.isfinite(df.loc[0, "world_kf_x"])
    assert np.isfinite(df.loc[0, "world_kf_y"])
    assert meta["kf_summary"]["world_kf_updates"] == 5


def test_nanocockpit_plt_viewer_and_framesaver_wiring(tmp_path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from aideck_cpx_streamer.plt_viewer import PltViewer
    from capture_session import _create_nanocockpit_plt_viewer

    closed = False

    def _on_close() -> None:
        nonlocal closed
        closed = True

    viewer = _create_nanocockpit_plt_viewer(_on_close)
    assert isinstance(viewer, PltViewer)
    viewer.display(np.full((160, 160), 113, dtype=np.uint8), None, None)
    assert viewer.im is not None
    plt.close(viewer.fig)
