"""High-rate Wi-Fi, TCP socket, 802.11 station, and kernel netdev telemetry monitor."""

from __future__ import annotations

import csv
from collections import deque
import json
import math
from pathlib import Path
import re
import socket
import subprocess
import threading
import time
from typing import Any, Optional


_PING_OK_RE = re.compile(
    r"^\[(?P<ts>\d+\.\d+)\]\s+.*icmp_seq=(?P<seq>\d+)\s+ttl=(?P<ttl>\d+)\s+time=(?P<ms>\d+(?:\.\d+)?)\s*ms"
)
_IFACE_RE = re.compile(r"^\s*Interface\s+(\S+)")
_TYPE_RE = re.compile(r"^\s*type\s+(\S+)")
_STATION_RE = re.compile(r"^Station\s+([0-9a-fA-F:]{17})\s+\(on\s+\S+\)")
_INT_FIELD_RE = {
    "tx_retries": re.compile(r"tx retries:\s*(\d+)"),
    "tx_failed": re.compile(r"tx failed:\s*(\d+)"),
    "rx_drop_misc": re.compile(r"rx drop misc:\s*(\d+)"),
    "beacon_loss": re.compile(r"beacon loss:\s*(\d+)"),
    "rx_bytes": re.compile(r"rx bytes:\s*(\d+)"),
    "tx_bytes": re.compile(r"tx bytes:\s*(\d+)"),
    "rx_packets": re.compile(r"rx packets:\s*(\d+)"),
    "tx_packets": re.compile(r"tx packets:\s*(\d+)"),
    "tx_duration_us": re.compile(r"tx duration:\s*(\d+)\s*us"),
    "rx_duration_us": re.compile(r"rx duration:\s*(\d+)\s*us"),
    "inactive_ms": re.compile(r"inactive time:\s*(\d+)\s*ms"),
    "connected_time_s": re.compile(r"connected time:\s*(\d+)\s*s"),
}
_SIGNAL_RE = re.compile(r"signal:\s*(-?\d+)(?:\s*\[([^\]]+)\])?")
_SIGNAL_AVG_RE = re.compile(r"signal avg:\s*(-?\d+)")
_TX_BITRATE_RE = re.compile(r"tx bitrate:\s*(\d+(?:\.\d+)?)\s*([kMG])?Bit/s(.*)$")
_RX_BITRATE_RE = re.compile(r"rx bitrate:\s*(\d+(?:\.\d+)?)\s*([kMG])?Bit/s(.*)$")
_EXPECTED_TPUT_RE = re.compile(r"expected throughput:\s*(\d+(?:\.\d+)?)\s*([kMG])?bps", re.IGNORECASE)
_WIDTH_RE = re.compile(r"\b(\d+)\s*MHz\b")
_MCS_RE = re.compile(r"\b(?:HE-|VHT-|EHT-)?MCS\s+(\d+)\b")

_SS_SKMEM_RE = re.compile(
    r"skmem:\(r(\d+),rb(\d+),t(\d+),tb(\d+),f\d+,w\d+,o\d+,bl\d+(?:,d(\d+))?\)"
)
_SS_RTT_RE = re.compile(r"\brtt:(\d+(?:\.\d+)?)/(\d+(?:\.\d+)?)")
_SS_RTO_RE = re.compile(r"\brto:(\d+(?:\.\d+)?)")
_SS_ATO_RE = re.compile(r"\bato:(\d+(?:\.\d+)?)")
_SS_MSS_RE = re.compile(r"\bmss:(\d+)")
_SS_RCVMSS_RE = re.compile(r"\brcvmss:(\d+)")
_SS_CWND_RE = re.compile(r"\bcwnd:(\d+)")
_SS_SSTHRESH_RE = re.compile(r"\bssthresh:(\d+)")
_SS_SND_WND_RE = re.compile(r"\bsnd_wnd:(\d+)")
_SS_RCV_WND_RE = re.compile(r"\brcv_wnd:(\d+)")
_SS_RCV_SPACE_RE = re.compile(r"\brcv_space:(\d+)")
_SS_RCV_SSTHRESH_RE = re.compile(r"\brcv_ssthresh:(\d+)")
_SS_MINRTT_RE = re.compile(r"\bminrtt:(\d+(?:\.\d+)?)")
_SS_RCV_RTT_RE = re.compile(r"\brcv_rtt:(\d+(?:\.\d+)?)")
_SS_BYTES_SENT_RE = re.compile(r"\bbytes_sent:(\d+)")
_SS_BYTES_ACKED_RE = re.compile(r"\bbytes_acked:(\d+)")
_SS_BYTES_RX_RE = re.compile(r"\bbytes_received:(\d+)")
_SS_BYTES_RET_RE = re.compile(r"\bbytes_retrans:(\d+)")
_SS_SEGS_OUT_RE = re.compile(r"\bsegs_out:(\d+)")
_SS_SEGS_IN_RE = re.compile(r"\bsegs_in:(\d+)")
_SS_DATA_SEGS_OUT_RE = re.compile(r"\bdata_segs_out:(\d+)")
_SS_DATA_SEGS_IN_RE = re.compile(r"\bdata_segs_in:(\d+)")
_SS_LASTSND_RE = re.compile(r"\blastsnd:(\d+)")
_SS_LASTRCV_RE = re.compile(r"\blastrcv:(\d+)")
_SS_LASTACK_RE = re.compile(r"\blastack:(\d+)")
_SS_BUSY_RE = re.compile(r"\bbusy:(\d+)ms")
_SS_RWND_LIM_RE = re.compile(r"\brwnd_limited:(\d+)ms")
_SS_SNDBUF_LIM_RE = re.compile(r"\bsndbuf_limited:(\d+)ms")
_SS_RETRANS_RE = re.compile(r"\bretrans:(\d+)/(\d+)")
_SS_LOST_RE = re.compile(r"\blost:(\d+)")
_SS_DSACK_RE = re.compile(r"\bdsack_dups:(\d+)")
_SS_REORD_RE = re.compile(r"\breordering:(\d+)")
_SS_REORD_SEEN_RE = re.compile(r"\breord_seen:(\d+)")
_SS_OOOPACK_RE = re.compile(r"\brcv_ooopack:(\d+)")
_SS_REHASH_RE = re.compile(r"\brehash:(\d+)")
_SS_DELIV_RE = re.compile(r"\bdelivery_rate\s+(\d+(?:\.\d+)?)([kMG])?bps")
_SS_PACING_RE = re.compile(r"\bpacing_rate\s+(\d+(?:\.\d+)?)([kMG])?bps")
_SS_SEND_RE = re.compile(r"\bsend\s+(\d+(?:\.\d+)?)([kMG])?bps")

_SYSFS_STAT_KEYS = (
    "rx_bytes",
    "tx_bytes",
    "rx_packets",
    "tx_packets",
    "rx_dropped",
    "tx_dropped",
    "rx_errors",
    "tx_errors",
    "rx_crc_errors",
    "rx_frame_errors",
    "rx_fifo_errors",
    "rx_missed_errors",
    "collisions",
)


def _rate_to_mbps(val_str: str, unit_prefix: Optional[str], default_bps: bool = False) -> float:
    val = float(val_str)
    if unit_prefix == "G":
        return val * 1000.0
    if unit_prefix == "k":
        return val / 1000.0
    if unit_prefix == "M":
        return val
    if default_bps:
        return val / 1e6
    return val / 1e6 if val > 10000.0 else val


def detect_wireless_interface() -> Optional[str]:
    """Return the active wireless interface from `iw dev`, preferring AP/hotspot mode."""
    try:
        res = subprocess.run(["iw", "dev"], capture_output=True, text=True, timeout=2.0, check=False)
    except (OSError, subprocess.SubprocessError):
        return None
    if res.returncode != 0:
        return None

    ifaces: list[tuple[str, str]] = []
    cur_iface: Optional[str] = None
    cur_type = ""
    for line in res.stdout.splitlines():
        m_if = _IFACE_RE.match(line)
        if m_if:
            if cur_iface is not None:
                ifaces.append((cur_iface, cur_type))
            cur_iface = m_if.group(1)
            cur_type = ""
            continue
        m_tp = _TYPE_RE.match(line)
        if m_tp and cur_iface is not None:
            cur_type = m_tp.group(1)
    if cur_iface is not None:
        ifaces.append((cur_iface, cur_type))

    if not ifaces:
        return None
    for name, tp in ifaces:
        if tp.upper() == "AP":
            return name
    for name, tp in ifaces:
        if tp.lower() == "managed":
            return name
    return ifaces[0][0]


def parse_iw_station_dump(text: str, target_mac: Optional[str] = None) -> Optional[dict[str, Any]]:
    """Parse `iw dev <iface> station dump` output for target_mac (or single associated station)."""
    blocks: list[dict[str, Any]] = []
    cur: Optional[dict[str, Any]] = None

    for raw_line in text.splitlines():
        m_st = _STATION_RE.match(raw_line)
        if m_st:
            if cur is not None:
                blocks.append(cur)
            cur = {"mac": m_st.group(1).lower()}
            continue
        if cur is None:
            continue
        line = raw_line.strip()
        m_sig = _SIGNAL_RE.match(line)
        if m_sig:
            cur["signal_dbm"] = int(m_sig.group(1))
            if m_sig.group(2):
                chains = [int(x.strip()) for x in m_sig.group(2).split(",") if re.fullmatch(r"-?\d+", x.strip())]
                if len(chains) >= 1:
                    cur["signal_ant0_dbm"] = chains[0]
                if len(chains) >= 2:
                    cur["signal_ant1_dbm"] = chains[1]
        m_savg = _SIGNAL_AVG_RE.match(line)
        if m_savg:
            cur["signal_avg_dbm"] = int(m_savg.group(1))
        m_txb = _TX_BITRATE_RE.match(line)
        if m_txb:
            cur["tx_bitrate_mbps"] = _rate_to_mbps(m_txb.group(1), m_txb.group(2))
            rest = m_txb.group(3) or ""
            m_w = _WIDTH_RE.search(rest)
            if m_w:
                cur["tx_width_mhz"] = int(m_w.group(1))
            m_mcs = _MCS_RE.search(rest)
            if m_mcs:
                cur["tx_mcs"] = int(m_mcs.group(1))
        m_rxb = _RX_BITRATE_RE.match(line)
        if m_rxb:
            cur["rx_bitrate_mbps"] = _rate_to_mbps(m_rxb.group(1), m_rxb.group(2))
            rest = m_rxb.group(3) or ""
            m_w = _WIDTH_RE.search(rest)
            if m_w:
                cur["rx_width_mhz"] = int(m_w.group(1))
            m_mcs = _MCS_RE.search(rest)
            if m_mcs:
                cur["rx_mcs"] = int(m_mcs.group(1))
        m_exp = _EXPECTED_TPUT_RE.match(line)
        if m_exp:
            cur["expected_throughput_mbps"] = _rate_to_mbps(m_exp.group(1), m_exp.group(2), default_bps=False)
        for key, pat in _INT_FIELD_RE.items():
            m = pat.match(line)
            if m:
                cur[key] = int(m.group(1))

    if cur is not None:
        blocks.append(cur)
    if not blocks:
        return None
    if target_mac:
        tmac = target_mac.lower()
        for b in blocks:
            if b.get("mac") == tmac:
                return b
    return blocks[0]


def parse_ss_output(text: str, port: Optional[int] = None) -> Optional[dict[str, Any]]:
    """Parse `ss -tinm` output and return comprehensive kernel TCP metrics for the target socket."""
    lines = text.splitlines()
    for i, line in enumerate(lines):
        if line.strip().startswith("Recv-Q") or line.strip().startswith("State"):
            continue
        if port is not None and f":{port}" not in line and i + 1 < len(lines):
            continue
        detail = lines[i + 1] if i + 1 < len(lines) else line
        if "rtt:" not in detail and "cwnd:" not in detail and "skmem:" not in detail:
            detail = line
        m_rtt = _SS_RTT_RE.search(detail)
        if not m_rtt and "cwnd:" not in detail and "skmem:" not in detail:
            continue

        out: dict[str, Any] = {}
        # Header tokens can be either "<Recv-Q> <Send-Q> <local> <peer>" or "<State> <Recv-Q> <Send-Q> <local> <peer>"
        hdr_toks = line.split()
        for tok_idx in range(min(3, max(0, len(hdr_toks) - 2))):
            if hdr_toks[tok_idx].isdigit() and hdr_toks[tok_idx + 1].isdigit():
                out["recv_q_bytes"] = int(hdr_toks[tok_idx])
                out["send_q_bytes"] = int(hdr_toks[tok_idx + 1])
                break

        m_skm = _SS_SKMEM_RE.search(detail)
        if m_skm:
            out["skmem_rmem_alloc"] = int(m_skm.group(1))
            out["skmem_rcvbuf"] = int(m_skm.group(2))
            out["skmem_wmem_alloc"] = int(m_skm.group(3))
            out["skmem_sndbuf"] = int(m_skm.group(4))
            if m_skm.group(5) is not None:
                out["skmem_drops"] = int(m_skm.group(5))

        if m_rtt:
            out["tcp_rtt_ms"] = float(m_rtt.group(1))
            out["tcp_rttvar_ms"] = float(m_rtt.group(2))

        float_patterns = (
            ("rto_ms", _SS_RTO_RE),
            ("ato_ms", _SS_ATO_RE),
            ("minrtt_ms", _SS_MINRTT_RE),
            ("rcv_rtt_ms", _SS_RCV_RTT_RE),
        )
        for k, pat in float_patterns:
            m = pat.search(detail)
            if m:
                out[k] = float(m.group(1))

        int_patterns = (
            ("mss", _SS_MSS_RE),
            ("rcvmss", _SS_RCVMSS_RE),
            ("cwnd", _SS_CWND_RE),
            ("ssthresh", _SS_SSTHRESH_RE),
            ("snd_wnd", _SS_SND_WND_RE),
            ("rcv_wnd", _SS_RCV_WND_RE),
            ("rcv_space", _SS_RCV_SPACE_RE),
            ("rcv_ssthresh", _SS_RCV_SSTHRESH_RE),
            ("bytes_sent", _SS_BYTES_SENT_RE),
            ("bytes_acked", _SS_BYTES_ACKED_RE),
            ("bytes_received", _SS_BYTES_RX_RE),
            ("bytes_retrans", _SS_BYTES_RET_RE),
            ("segs_out", _SS_SEGS_OUT_RE),
            ("segs_in", _SS_SEGS_IN_RE),
            ("data_segs_out", _SS_DATA_SEGS_OUT_RE),
            ("data_segs_in", _SS_DATA_SEGS_IN_RE),
            ("lastsnd_ms", _SS_LASTSND_RE),
            ("lastrcv_ms", _SS_LASTRCV_RE),
            ("lastack_ms", _SS_LASTACK_RE),
            ("busy_ms", _SS_BUSY_RE),
            ("rwnd_limited_ms", _SS_RWND_LIM_RE),
            ("sndbuf_limited_ms", _SS_SNDBUF_LIM_RE),
            ("lost", _SS_LOST_RE),
            ("dsack_dups", _SS_DSACK_RE),
            ("reordering", _SS_REORD_RE),
            ("reord_seen", _SS_REORD_SEEN_RE),
            ("rcv_ooopack", _SS_OOOPACK_RE),
            ("rehash", _SS_REHASH_RE),
        )
        for k, pat in int_patterns:
            m = pat.search(detail)
            if m:
                out[k] = int(m.group(1))

        m_ret = _SS_RETRANS_RE.search(detail)
        if m_ret:
            out["retrans_cur"] = int(m_ret.group(1))
            out["retrans_total"] = int(m_ret.group(2))

        out["app_limited"] = 1 if re.search(r"\bapp_limited\b", detail) else 0

        m_del = _SS_DELIV_RE.search(detail)
        if m_del:
            out["delivery_rate_mbps"] = _rate_to_mbps(m_del.group(1), m_del.group(2), default_bps=True)
        m_pac = _SS_PACING_RE.search(detail)
        if m_pac:
            out["pacing_rate_mbps"] = _rate_to_mbps(m_pac.group(1), m_pac.group(2), default_bps=True)
        m_snd = _SS_SEND_RE.search(detail)
        if m_snd:
            out["send_rate_mbps"] = _rate_to_mbps(m_snd.group(1), m_snd.group(2), default_bps=True)
        return out
    return None


def parse_proc_net_wireless(text: str, iface: Optional[str] = None) -> Optional[dict[str, Any]]:
    """Parse `/proc/net/wireless` metrics for the given interface."""
    for raw in text.splitlines()[2:]:
        if ":" not in raw:
            continue
        dev_part, rest = raw.split(":", 1)
        dev = dev_part.strip()
        if iface is not None and dev != iface:
            continue
        toks = [t.rstrip(".") for t in rest.split()]
        if len(toks) < 10:
            continue
        try:
            return {
                "iface": dev,
                "proc_link_quality": float(toks[1]),
                "proc_level_dbm": float(toks[2]),
                "proc_noise_dbm": float(toks[3]),
                "proc_discard_nwid": int(toks[4]),
                "proc_discard_crypt": int(toks[5]),
                "proc_discard_frag": int(toks[6]),
                "proc_discard_retry": int(toks[7]),
                "proc_discard_misc": int(toks[8]),
                "proc_missed_beacon": int(toks[9]),
            }
        except ValueError:
            continue
    return None


def parse_iw_info(text: str) -> dict[str, Any]:
    """Parse `iw dev <iface> info` output for channel, TX power, and multicast TXQ stats."""
    out: dict[str, Any] = {}
    in_txq_table = False
    for raw in text.splitlines():
        line = raw.strip()
        m_ch = re.search(r"channel\s+(\d+)\s+\((\d+)\s*MHz\)", line)
        if m_ch:
            out["channel_num"] = int(m_ch.group(1))
            out["channel_freq_mhz"] = int(m_ch.group(2))
        m_w = re.search(r"width:\s*(\d+)\s*MHz", line)
        if m_w:
            out["channel_width_mhz"] = int(m_w.group(1))
        m_tp = re.search(r"txpower\s+(-?\d+(?:\.\d+)?)\s*dBm", line)
        if m_tp:
            out["txpower_dbm"] = float(m_tp.group(1))
        if "qsz-byt" in line and "tx-bytes" in line:
            in_txq_table = True
            continue
        if in_txq_table:
            nums = line.split()
            if len(nums) >= 9 and all(tok.isdigit() for tok in nums[:9]):
                out["txq_qsz_bytes"] = int(nums[0])
                out["txq_qsz_packets"] = int(nums[1])
                out["txq_drops"] = int(nums[3])
                out["txq_overlmt"] = int(nums[5])
                out["txq_bytes"] = int(nums[7])
                out["txq_packets"] = int(nums[8])
            in_txq_table = False
    return out


def read_sysfs_netdev_stats(iface: str) -> dict[str, int]:
    """Read Linux kernel `/sys/class/net/<iface>/statistics/*` counters."""
    stat_dir = Path("/sys/class/net") / iface / "statistics"
    out: dict[str, int] = {}
    if not stat_dir.exists():
        return out
    for key in _SYSFS_STAT_KEYS:
        p = stat_dir / key
        if p.exists():
            try:
                out[key] = int(p.read_text(encoding="utf-8").strip())
            except (OSError, ValueError):
                pass
    return out


def _resolve_mac_from_neigh(target_ip: str) -> Optional[str]:
    try:
        res = subprocess.run(
            ["ip", "neigh", "show", target_ip],
            capture_output=True,
            text=True,
            timeout=1.5,
            check=False,
        )
        m = re.search(r"lladdr\s+([0-9a-fA-F:]{17})", res.stdout)
        if m:
            return m.group(1).lower()
    except (OSError, subprocess.SubprocessError):
        pass
    return None


def _percentile(vals: list[float], p: float) -> float:
    if not vals:
        return float("nan")
    s = sorted(vals)
    if len(s) == 1:
        return s[0]
    k = (len(s) - 1) * (p / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return s[int(k)]
    return s[f] + (s[c] - s[f]) * (k - f)


WIFI_SNAPSHOT_KEYS = (
    "wifi_ping_ms",
    "wifi_ping_jitter_ms",
    "wifi_ping_loss_win_pct",
    "wifi_signal_dbm",
    "wifi_signal_avg_dbm",
    "wifi_signal_ant0_dbm",
    "wifi_signal_ant1_dbm",
    "wifi_rx_bitrate_mbps",
    "wifi_tx_bitrate_mbps",
    "wifi_tx_mcs",
    "wifi_rx_mcs",
    "wifi_tx_width_mhz",
    "wifi_rx_width_mhz",
    "wifi_expected_tput_mbps",
    "wifi_tx_retries",
    "wifi_tx_retries_per_s",
    "wifi_tx_retry_ratio",
    "wifi_tx_failed",
    "wifi_rx_drop_misc",
    "wifi_beacon_loss",
    "wifi_inactive_ms",
    "wifi_station_rx_mbps",
    "wifi_station_tx_mbps",
    "wifi_station_rx_pps",
    "wifi_station_tx_pps",
    "wifi_airtime_rx_pct",
    "wifi_airtime_tx_pct",
    "wifi_tcp_rtt_ms",
    "wifi_tcp_rttvar_ms",
    "wifi_tcp_minrtt_ms",
    "wifi_tcp_rcv_rtt_ms",
    "wifi_tcp_rto_ms",
    "wifi_tcp_cwnd",
    "wifi_tcp_ssthresh",
    "wifi_tcp_recv_q_bytes",
    "wifi_tcp_send_q_bytes",
    "wifi_tcp_skmem_rmem",
    "wifi_tcp_skmem_drops",
    "wifi_tcp_retrans_cur",
    "wifi_tcp_retrans_total",
    "wifi_tcp_lost",
    "wifi_tcp_dsack_dups",
    "wifi_tcp_reordering",
    "wifi_tcp_rcv_ooopack",
    "wifi_tcp_lastrcv_ms",
    "wifi_tcp_lastsnd_ms",
    "wifi_tcp_delivery_rate_mbps",
    "wifi_tcp_pacing_rate_mbps",
    "wifi_tcp_rx_mbps",
    "wifi_channel_freq_mhz",
    "wifi_channel_width_mhz",
    "wifi_txpower_dbm",
    "wifi_txq_drops",
    "wifi_proc_link_quality",
    "wifi_proc_level_dbm",
    "wifi_proc_noise_dbm",
    "wifi_netdev_rx_mbps",
    "wifi_netdev_tx_mbps",
    "wifi_netdev_rx_pps",
    "wifi_netdev_rx_dropped",
    "wifi_netdev_tx_dropped",
    "wifi_netdev_rx_errors",
)


class WifiMonitor:
    """High-rate collector for ICMP ping/jitter, 802.11 station stats, kernel TCP socket metrics, and netdev stats."""

    def __init__(
        self,
        host: str,
        port: int = 5000,
        iface: Optional[str] = None,
        out_dir: str | Path = ".",
        ping_interval_s: float = 0.2,
        poll_interval_s: float = 0.2,
    ) -> None:
        self.host = host
        self.port = int(port)
        self.iface = iface if iface is not None else detect_wireless_interface()
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.ping_interval_s = max(0.2, float(ping_interval_s))
        self.poll_interval_s = max(0.1, float(poll_interval_s))

        self._stop_event = threading.Event()
        self._lock = threading.Lock()
        self._threads: list[threading.Thread] = []
        self._ping_proc: Optional[subprocess.Popen[str]] = None

        self.target_ip: Optional[str] = None
        self.target_mac: Optional[str] = None
        self._latest: dict[str, Any] = {k: float("nan") for k in WIFI_SNAPSHOT_KEYS}

        self._ping_vals: list[float] = []
        self._ping_jitters: list[float] = []
        self._ping_win20: deque[int] = deque(maxlen=20)
        self._ping_sent_est: int = 0
        self._ping_ok_cnt: int = 0
        self._ping_timeout_cnt: int = 0
        self._last_icmp_seq: Optional[int] = None
        self._prev_ping_ms: Optional[float] = None

        self._station_signals: list[float] = []
        self._station_rx_rates: list[float] = []
        self._station_tx_rates: list[float] = []
        self._station_rx_mbps: list[float] = []
        self._station_tx_mbps: list[float] = []
        self._station_inactive_max: Optional[int] = None
        self._first_station: Optional[dict[str, Any]] = None
        self._last_station: Optional[dict[str, Any]] = None
        self._prev_station: Optional[dict[str, Any]] = None
        self._prev_station_ts: Optional[float] = None

        self._tcp_rtts: list[float] = []
        self._tcp_rx_mbps: list[float] = []
        self._tcp_recv_q_max: Optional[int] = None
        self._tcp_lastrcv_max: Optional[int] = None
        self._tcp_last: Optional[dict[str, Any]] = None
        self._prev_tcp: Optional[dict[str, Any]] = None
        self._prev_tcp_ts: Optional[float] = None

        self._first_netdev: Optional[dict[str, Any]] = None
        self._last_netdev: Optional[dict[str, Any]] = None
        self._prev_netdev: Optional[dict[str, Any]] = None
        self._prev_netdev_ts: Optional[float] = None

    def start(self) -> None:
        """Start ping, station, TCP, and netdev monitoring threads."""
        self._try_resolve_target()
        targets = [
            ("wifi-ping", self._run_ping),
            ("wifi-station", self._run_station_poll),
            ("wifi-tcp", self._run_tcp_poll),
            ("wifi-netdev", self._run_netdev_poll),
        ]
        for name, fn in targets:
            t = threading.Thread(target=fn, name=name, daemon=True)
            t.start()
            self._threads.append(t)

    def stop(self) -> None:
        """Stop all monitoring threads and terminate ping subprocess cleanly."""
        self._stop_event.set()
        proc = self._ping_proc
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
            except OSError:
                pass
        for t in self._threads:
            t.join(timeout=2.0)
        if proc is not None and proc.poll() is None:
            try:
                proc.kill()
            except OSError:
                pass

    def latest_snapshot(self) -> dict[str, Any]:
        with self._lock:
            return dict(self._latest)

    def _try_resolve_target(self) -> Optional[str]:
        if self.target_ip is None:
            try:
                self.target_ip = socket.gethostbyname(self.host)
            except OSError:
                return None
        if self.target_mac is None and self.target_ip is not None:
            self.target_mac = _resolve_mac_from_neigh(self.target_ip)
        return self.target_ip

    def _run_ping(self) -> None:
        csv_path = self.out_dir / "wifi_ping.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(["host_ts_s", "icmp_seq", "ttl", "ping_ms", "ok", "ping_jitter_ms", "ping_loss_win20_pct"])
            fh.flush()

            while not self._stop_event.is_set():
                ip = self._try_resolve_target()
                if ip is None:
                    self._stop_event.wait(0.3)
                    continue

                cmd = ["ping", "-i", f"{self.ping_interval_s:.2f}", "-n", "-D", ip]
                try:
                    proc = subprocess.Popen(
                        cmd,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT,
                        text=True,
                        bufsize=1,
                    )
                except OSError:
                    self._stop_event.wait(1.0)
                    continue

                self._ping_proc = proc
                assert proc.stdout is not None
                for line in proc.stdout:
                    if self._stop_event.is_set():
                        break
                    line_s = line.strip()
                    m = _PING_OK_RE.match(line_s)
                    if m:
                        ts = float(m.group("ts"))
                        seq = int(m.group("seq"))
                        ttl = int(m.group("ttl"))
                        ms = float(m.group("ms"))
                        with self._lock:
                            if self._last_icmp_seq is not None and seq > self._last_icmp_seq + 1:
                                missed = seq - self._last_icmp_seq - 1
                                self._ping_timeout_cnt += missed
                                self._ping_sent_est += missed
                                for miss_seq in range(self._last_icmp_seq + 1, seq):
                                    self._ping_win20.append(0)
                                    loss_w = (1.0 - sum(self._ping_win20) / len(self._ping_win20)) * 100.0
                                    writer.writerow([f"{ts:.6f}", miss_seq, "", "", 0, "", f"{loss_w:.1f}"])
                            self._last_icmp_seq = seq
                            self._ping_ok_cnt += 1
                            self._ping_sent_est += 1
                            self._ping_vals.append(ms)
                            self._ping_win20.append(1)
                            loss_w = (1.0 - sum(self._ping_win20) / len(self._ping_win20)) * 100.0
                            jitter = abs(ms - self._prev_ping_ms) if self._prev_ping_ms is not None else 0.0
                            if self._prev_ping_ms is not None:
                                self._ping_jitters.append(jitter)
                            self._prev_ping_ms = ms
                            self._latest["wifi_ping_ms"] = ms
                            self._latest["wifi_ping_jitter_ms"] = jitter
                            self._latest["wifi_ping_loss_win_pct"] = loss_w
                        writer.writerow([f"{ts:.6f}", seq, ttl, f"{ms:.3f}", 1, f"{jitter:.3f}", f"{loss_w:.1f}"])
                        fh.flush()
                    elif "no answer yet" in line_s or "Unreachable" in line_s:
                        ts = time.time()
                        with self._lock:
                            self._ping_timeout_cnt += 1
                            self._ping_sent_est += 1
                            self._ping_win20.append(0)
                            loss_w = (1.0 - sum(self._ping_win20) / len(self._ping_win20)) * 100.0
                            self._latest["wifi_ping_loss_win_pct"] = loss_w
                        writer.writerow([f"{ts:.6f}", "", "", "", 0, "", f"{loss_w:.1f}"])
                        fh.flush()

                if proc.poll() is None:
                    proc.terminate()
                proc.wait(timeout=1.0)
                if not self._stop_event.is_set():
                    self._stop_event.wait(0.5)

    def _run_station_poll(self) -> None:
        csv_path = self.out_dir / "wifi_station.csv"
        fields = [
            "host_ts_s",
            "iface",
            "mac",
            "signal_dbm",
            "signal_avg_dbm",
            "signal_ant0_dbm",
            "signal_ant1_dbm",
            "tx_bitrate_mbps",
            "rx_bitrate_mbps",
            "tx_mcs",
            "rx_mcs",
            "tx_width_mhz",
            "rx_width_mhz",
            "expected_throughput_mbps",
            "tx_retries",
            "tx_retries_delta",
            "tx_retries_per_s",
            "tx_retry_ratio",
            "tx_failed",
            "tx_failed_delta",
            "rx_drop_misc",
            "rx_drop_misc_delta",
            "beacon_loss",
            "rx_bytes",
            "tx_bytes",
            "rx_packets",
            "tx_packets",
            "rx_mbps",
            "tx_mbps",
            "rx_pps",
            "tx_pps",
            "tx_duration_us",
            "rx_duration_us",
            "airtime_rx_pct",
            "airtime_tx_pct",
            "inactive_ms",
            "connected_time_s",
        ]
        with csv_path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(fields)
            fh.flush()

            while not self._stop_event.is_set():
                if self.iface is None:
                    self.iface = detect_wireless_interface()
                self._try_resolve_target()
                if self.iface:
                    try:
                        res = subprocess.run(
                            ["iw", "dev", self.iface, "station", "dump"],
                            capture_output=True,
                            text=True,
                            timeout=1.5,
                            check=False,
                        )
                        if res.returncode == 0 and res.stdout.strip():
                            parsed = parse_iw_station_dump(res.stdout, self.target_mac)
                            if parsed is not None:
                                now_s = time.time()
                                with self._lock:
                                    if self._first_station is None:
                                        self._first_station = dict(parsed)
                                    self._last_station = dict(parsed)

                                    dt = (now_s - self._prev_station_ts) if (self._prev_station_ts is not None and now_s > self._prev_station_ts) else 0.0
                                    prev = self._prev_station or {}

                                    def _delta_rate(key: str, scale: float = 1.0) -> tuple[Any, Any]:
                                        if key in parsed and key in prev and dt > 1e-3:
                                            d = max(0, int(parsed[key]) - int(prev[key]))
                                            return d, (d * scale / dt)
                                        return "", ""

                                    d_rx_b, rx_mbps = _delta_rate("rx_bytes", 8.0 / 1e6)
                                    d_tx_b, tx_mbps = _delta_rate("tx_bytes", 8.0 / 1e6)
                                    d_rx_p, rx_pps = _delta_rate("rx_packets", 1.0)
                                    d_tx_p, tx_pps = _delta_rate("tx_packets", 1.0)
                                    d_ret, ret_per_s = _delta_rate("tx_retries", 1.0)
                                    d_fail, _ = _delta_rate("tx_failed", 1.0)
                                    d_drop, _ = _delta_rate("rx_drop_misc", 1.0)
                                    _, rx_air = _delta_rate("rx_duration_us", 100.0 / 1e6)
                                    _, tx_air = _delta_rate("tx_duration_us", 100.0 / 1e6)

                                    retry_ratio: Any = ""
                                    if isinstance(d_ret, int) and isinstance(d_tx_p, int) and (d_tx_p + d_ret) > 0:
                                        retry_ratio = d_ret / float(d_tx_p + d_ret)

                                    if "signal_dbm" in parsed:
                                        sig = float(parsed["signal_dbm"])
                                        self._station_signals.append(sig)
                                        self._latest["wifi_signal_dbm"] = sig
                                    if "signal_avg_dbm" in parsed:
                                        self._latest["wifi_signal_avg_dbm"] = float(parsed["signal_avg_dbm"])
                                    if "signal_ant0_dbm" in parsed:
                                        self._latest["wifi_signal_ant0_dbm"] = float(parsed["signal_ant0_dbm"])
                                    if "signal_ant1_dbm" in parsed:
                                        self._latest["wifi_signal_ant1_dbm"] = float(parsed["signal_ant1_dbm"])
                                    if "rx_bitrate_mbps" in parsed:
                                        rxb = float(parsed["rx_bitrate_mbps"])
                                        self._station_rx_rates.append(rxb)
                                        self._latest["wifi_rx_bitrate_mbps"] = rxb
                                    if "tx_bitrate_mbps" in parsed:
                                        txb = float(parsed["tx_bitrate_mbps"])
                                        self._station_tx_rates.append(txb)
                                        self._latest["wifi_tx_bitrate_mbps"] = txb
                                    if "tx_mcs" in parsed:
                                        self._latest["wifi_tx_mcs"] = int(parsed["tx_mcs"])
                                    if "rx_mcs" in parsed:
                                        self._latest["wifi_rx_mcs"] = int(parsed["rx_mcs"])
                                    if "tx_width_mhz" in parsed:
                                        self._latest["wifi_tx_width_mhz"] = int(parsed["tx_width_mhz"])
                                    if "rx_width_mhz" in parsed:
                                        self._latest["wifi_rx_width_mhz"] = int(parsed["rx_width_mhz"])
                                    if "expected_throughput_mbps" in parsed:
                                        self._latest["wifi_expected_tput_mbps"] = float(parsed["expected_throughput_mbps"])
                                    if "tx_retries" in parsed:
                                        self._latest["wifi_tx_retries"] = int(parsed["tx_retries"])
                                    if "tx_failed" in parsed:
                                        self._latest["wifi_tx_failed"] = int(parsed["tx_failed"])
                                    if "rx_drop_misc" in parsed:
                                        self._latest["wifi_rx_drop_misc"] = int(parsed["rx_drop_misc"])
                                    if "beacon_loss" in parsed:
                                        self._latest["wifi_beacon_loss"] = int(parsed["beacon_loss"])
                                    if "inactive_ms" in parsed:
                                        inact = int(parsed["inactive_ms"])
                                        self._latest["wifi_inactive_ms"] = inact
                                        if self._station_inactive_max is None or inact > self._station_inactive_max:
                                            self._station_inactive_max = inact

                                    if isinstance(rx_mbps, float):
                                        self._station_rx_mbps.append(rx_mbps)
                                        self._latest["wifi_station_rx_mbps"] = rx_mbps
                                    if isinstance(tx_mbps, float):
                                        self._station_tx_mbps.append(tx_mbps)
                                        self._latest["wifi_station_tx_mbps"] = tx_mbps
                                    if isinstance(rx_pps, float):
                                        self._latest["wifi_station_rx_pps"] = rx_pps
                                    if isinstance(tx_pps, float):
                                        self._latest["wifi_station_tx_pps"] = tx_pps
                                    if isinstance(ret_per_s, float):
                                        self._latest["wifi_tx_retries_per_s"] = ret_per_s
                                    if isinstance(retry_ratio, float):
                                        self._latest["wifi_tx_retry_ratio"] = retry_ratio
                                    if isinstance(rx_air, float):
                                        self._latest["wifi_airtime_rx_pct"] = rx_air
                                    if isinstance(tx_air, float):
                                        self._latest["wifi_airtime_tx_pct"] = tx_air

                                    self._prev_station = dict(parsed)
                                    self._prev_station_ts = now_s

                                parsed_row = dict(parsed)
                                parsed_row.update(
                                    {
                                        "tx_retries_delta": d_ret,
                                        "tx_retries_per_s": f"{ret_per_s:.3f}" if isinstance(ret_per_s, float) else "",
                                        "tx_retry_ratio": f"{retry_ratio:.4f}" if isinstance(retry_ratio, float) else "",
                                        "tx_failed_delta": d_fail,
                                        "rx_drop_misc_delta": d_drop,
                                        "rx_mbps": f"{rx_mbps:.4f}" if isinstance(rx_mbps, float) else "",
                                        "tx_mbps": f"{tx_mbps:.4f}" if isinstance(tx_mbps, float) else "",
                                        "rx_pps": f"{rx_pps:.2f}" if isinstance(rx_pps, float) else "",
                                        "tx_pps": f"{tx_pps:.2f}" if isinstance(tx_pps, float) else "",
                                        "airtime_rx_pct": f"{rx_air:.2f}" if isinstance(rx_air, float) else "",
                                        "airtime_tx_pct": f"{tx_air:.2f}" if isinstance(tx_air, float) else "",
                                    }
                                )
                                writer.writerow([f"{now_s:.6f}", self.iface] + [parsed_row.get(k, "") for k in fields[2:]])
                                fh.flush()
                    except (OSError, subprocess.SubprocessError):
                        pass

                self._stop_event.wait(self.poll_interval_s)

    def _run_tcp_poll(self) -> None:
        csv_path = self.out_dir / "wifi_tcp.csv"
        fields = [
            "host_ts_s",
            "recv_q_bytes",
            "send_q_bytes",
            "tcp_rtt_ms",
            "tcp_rttvar_ms",
            "minrtt_ms",
            "rcv_rtt_ms",
            "rto_ms",
            "ato_ms",
            "mss",
            "rcvmss",
            "cwnd",
            "ssthresh",
            "snd_wnd",
            "rcv_wnd",
            "rcv_space",
            "rcv_ssthresh",
            "skmem_rmem_alloc",
            "skmem_rcvbuf",
            "skmem_wmem_alloc",
            "skmem_sndbuf",
            "skmem_drops",
            "skmem_drops_delta",
            "retrans_cur",
            "retrans_total",
            "retrans_delta",
            "lost",
            "dsack_dups",
            "reordering",
            "reord_seen",
            "rcv_ooopack",
            "rcv_ooopack_delta",
            "rehash",
            "bytes_sent",
            "bytes_acked",
            "bytes_received",
            "bytes_retrans",
            "segs_out",
            "segs_in",
            "data_segs_out",
            "data_segs_in",
            "tcp_rx_mbps",
            "tcp_tx_mbps",
            "segs_in_per_s",
            "lastsnd_ms",
            "lastrcv_ms",
            "lastack_ms",
            "busy_ms",
            "rwnd_limited_ms",
            "sndbuf_limited_ms",
            "app_limited",
            "delivery_rate_mbps",
            "pacing_rate_mbps",
            "send_rate_mbps",
        ]
        with csv_path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(fields)
            fh.flush()

            while not self._stop_event.is_set():
                ip = self._try_resolve_target()
                if ip is not None:
                    try:
                        res = subprocess.run(
                            ["ss", "-tinm", "dst", ip],
                            capture_output=True,
                            text=True,
                            timeout=1.5,
                            check=False,
                        )
                        if res.returncode == 0 and res.stdout.strip():
                            parsed = parse_ss_output(res.stdout, port=self.port)
                            if parsed is not None:
                                now_s = time.time()
                                with self._lock:
                                    self._tcp_last = dict(parsed)
                                    dt = (now_s - self._prev_tcp_ts) if (self._prev_tcp_ts is not None and now_s > self._prev_tcp_ts) else 0.0
                                    prev = self._prev_tcp or {}

                                    def _tdelta(k: str) -> Any:
                                        if k in parsed and k in prev:
                                            return max(0, int(parsed[k]) - int(prev[k]))
                                        return ""

                                    d_rx_b = _tdelta("bytes_received")
                                    d_tx_b = _tdelta("bytes_sent")
                                    d_segs_in = _tdelta("segs_in")
                                    d_ret = _tdelta("retrans_total")
                                    d_ooo = _tdelta("rcv_ooopack")
                                    d_skd = _tdelta("skmem_drops")

                                    tcp_rx_mbps = (d_rx_b * 8.0 / 1e6 / dt) if (isinstance(d_rx_b, int) and dt > 1e-3) else ""
                                    tcp_tx_mbps = (d_tx_b * 8.0 / 1e6 / dt) if (isinstance(d_tx_b, int) and dt > 1e-3) else ""
                                    segs_in_s = (d_segs_in / dt) if (isinstance(d_segs_in, int) and dt > 1e-3) else ""

                                    if isinstance(tcp_rx_mbps, float):
                                        self._tcp_rx_mbps.append(tcp_rx_mbps)
                                        self._latest["wifi_tcp_rx_mbps"] = tcp_rx_mbps
                                    if "tcp_rtt_ms" in parsed:
                                        rtt = float(parsed["tcp_rtt_ms"])
                                        self._tcp_rtts.append(rtt)
                                        self._latest["wifi_tcp_rtt_ms"] = rtt
                                    if "tcp_rttvar_ms" in parsed:
                                        self._latest["wifi_tcp_rttvar_ms"] = float(parsed["tcp_rttvar_ms"])
                                    if "minrtt_ms" in parsed:
                                        self._latest["wifi_tcp_minrtt_ms"] = float(parsed["minrtt_ms"])
                                    if "rcv_rtt_ms" in parsed:
                                        self._latest["wifi_tcp_rcv_rtt_ms"] = float(parsed["rcv_rtt_ms"])
                                    if "rto_ms" in parsed:
                                        self._latest["wifi_tcp_rto_ms"] = float(parsed["rto_ms"])
                                    if "cwnd" in parsed:
                                        self._latest["wifi_tcp_cwnd"] = int(parsed["cwnd"])
                                    if "ssthresh" in parsed:
                                        self._latest["wifi_tcp_ssthresh"] = int(parsed["ssthresh"])
                                    if "recv_q_bytes" in parsed:
                                        rq = int(parsed["recv_q_bytes"])
                                        self._latest["wifi_tcp_recv_q_bytes"] = rq
                                        if self._tcp_recv_q_max is None or rq > self._tcp_recv_q_max:
                                            self._tcp_recv_q_max = rq
                                    if "send_q_bytes" in parsed:
                                        self._latest["wifi_tcp_send_q_bytes"] = int(parsed["send_q_bytes"])
                                    if "skmem_rmem_alloc" in parsed:
                                        self._latest["wifi_tcp_skmem_rmem"] = int(parsed["skmem_rmem_alloc"])
                                    if "skmem_drops" in parsed:
                                        self._latest["wifi_tcp_skmem_drops"] = int(parsed["skmem_drops"])
                                    if "retrans_cur" in parsed:
                                        self._latest["wifi_tcp_retrans_cur"] = int(parsed["retrans_cur"])
                                    if "retrans_total" in parsed:
                                        self._latest["wifi_tcp_retrans_total"] = int(parsed["retrans_total"])
                                    if "lost" in parsed:
                                        self._latest["wifi_tcp_lost"] = int(parsed["lost"])
                                    if "dsack_dups" in parsed:
                                        self._latest["wifi_tcp_dsack_dups"] = int(parsed["dsack_dups"])
                                    if "reordering" in parsed:
                                        self._latest["wifi_tcp_reordering"] = int(parsed["reordering"])
                                    if "rcv_ooopack" in parsed:
                                        self._latest["wifi_tcp_rcv_ooopack"] = int(parsed["rcv_ooopack"])
                                    if "lastrcv_ms" in parsed:
                                        lr = int(parsed["lastrcv_ms"])
                                        self._latest["wifi_tcp_lastrcv_ms"] = lr
                                        if self._tcp_lastrcv_max is None or lr > self._tcp_lastrcv_max:
                                            self._tcp_lastrcv_max = lr
                                    if "lastsnd_ms" in parsed:
                                        self._latest["wifi_tcp_lastsnd_ms"] = int(parsed["lastsnd_ms"])
                                    if "delivery_rate_mbps" in parsed:
                                        self._latest["wifi_tcp_delivery_rate_mbps"] = float(parsed["delivery_rate_mbps"])
                                    if "pacing_rate_mbps" in parsed:
                                        self._latest["wifi_tcp_pacing_rate_mbps"] = float(parsed["pacing_rate_mbps"])

                                    self._prev_tcp = dict(parsed)
                                    self._prev_tcp_ts = now_s

                                row_map = dict(parsed)
                                row_map.update(
                                    {
                                        "skmem_drops_delta": d_skd,
                                        "retrans_delta": d_ret,
                                        "rcv_ooopack_delta": d_ooo,
                                        "tcp_rx_mbps": f"{tcp_rx_mbps:.4f}" if isinstance(tcp_rx_mbps, float) else "",
                                        "tcp_tx_mbps": f"{tcp_tx_mbps:.4f}" if isinstance(tcp_tx_mbps, float) else "",
                                        "segs_in_per_s": f"{segs_in_s:.2f}" if isinstance(segs_in_s, float) else "",
                                    }
                                )
                                writer.writerow([f"{now_s:.6f}"] + [row_map.get(k, "") for k in fields[1:]])
                                fh.flush()
                    except (OSError, subprocess.SubprocessError):
                        pass

                self._stop_event.wait(self.poll_interval_s)

    def _run_netdev_poll(self) -> None:
        csv_path = self.out_dir / "wifi_netdev.csv"
        fields = [
            "host_ts_s",
            "iface",
            "channel_num",
            "channel_freq_mhz",
            "channel_width_mhz",
            "txpower_dbm",
            "txq_qsz_bytes",
            "txq_qsz_packets",
            "txq_drops",
            "txq_overlmt",
            "proc_link_quality",
            "proc_level_dbm",
            "proc_noise_dbm",
            "proc_discard_retry",
            "proc_discard_misc",
            "proc_missed_beacon",
            "rx_bytes",
            "tx_bytes",
            "rx_packets",
            "tx_packets",
            "rx_dropped",
            "tx_dropped",
            "rx_errors",
            "tx_errors",
            "rx_crc_errors",
            "collisions",
            "netdev_rx_mbps",
            "netdev_tx_mbps",
            "netdev_rx_pps",
            "netdev_rx_dropped_delta",
            "netdev_tx_dropped_delta",
        ]
        with csv_path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(fields)
            fh.flush()

            while not self._stop_event.is_set():
                if self.iface is None:
                    self.iface = detect_wireless_interface()
                if self.iface:
                    now_s = time.time()
                    snap: dict[str, Any] = {}
                    snap.update(read_sysfs_netdev_stats(self.iface))

                    proc_path = Path("/proc/net/wireless")
                    if proc_path.exists():
                        try:
                            pw = parse_proc_net_wireless(proc_path.read_text(encoding="utf-8"), self.iface)
                            if pw:
                                snap.update(pw)
                        except OSError:
                            pass

                    try:
                        res = subprocess.run(
                            ["iw", "dev", self.iface, "info"],
                            capture_output=True,
                            text=True,
                            timeout=1.5,
                            check=False,
                        )
                        if res.returncode == 0 and res.stdout.strip():
                            snap.update(parse_iw_info(res.stdout))
                    except (OSError, subprocess.SubprocessError):
                        pass

                    if snap:
                        with self._lock:
                            if self._first_netdev is None:
                                self._first_netdev = dict(snap)
                            self._last_netdev = dict(snap)

                            dt = (now_s - self._prev_netdev_ts) if (self._prev_netdev_ts is not None and now_s > self._prev_netdev_ts) else 0.0
                            prev = self._prev_netdev or {}

                            def _ndelta(k: str) -> Any:
                                if k in snap and k in prev:
                                    return max(0, int(snap[k]) - int(prev[k]))
                                return ""

                            d_rxb = _ndelta("rx_bytes")
                            d_txb = _ndelta("tx_bytes")
                            d_rxp = _ndelta("rx_packets")
                            d_rxd = _ndelta("rx_dropped")
                            d_txd = _ndelta("tx_dropped")

                            nd_rx_mbps = (d_rxb * 8.0 / 1e6 / dt) if (isinstance(d_rxb, int) and dt > 1e-3) else ""
                            nd_tx_mbps = (d_txb * 8.0 / 1e6 / dt) if (isinstance(d_txb, int) and dt > 1e-3) else ""
                            nd_rx_pps = (d_rxp / dt) if (isinstance(d_rxp, int) and dt > 1e-3) else ""

                            mapping = (
                                ("wifi_channel_freq_mhz", "channel_freq_mhz"),
                                ("wifi_channel_width_mhz", "channel_width_mhz"),
                                ("wifi_txpower_dbm", "txpower_dbm"),
                                ("wifi_txq_drops", "txq_drops"),
                                ("wifi_proc_link_quality", "proc_link_quality"),
                                ("wifi_proc_level_dbm", "proc_level_dbm"),
                                ("wifi_proc_noise_dbm", "proc_noise_dbm"),
                                ("wifi_netdev_rx_dropped", "rx_dropped"),
                                ("wifi_netdev_tx_dropped", "tx_dropped"),
                                ("wifi_netdev_rx_errors", "rx_errors"),
                            )
                            for dst_k, src_k in mapping:
                                if src_k in snap:
                                    self._latest[dst_k] = snap[src_k]
                            if isinstance(nd_rx_mbps, float):
                                self._latest["wifi_netdev_rx_mbps"] = nd_rx_mbps
                            if isinstance(nd_tx_mbps, float):
                                self._latest["wifi_netdev_tx_mbps"] = nd_tx_mbps
                            if isinstance(nd_rx_pps, float):
                                self._latest["wifi_netdev_rx_pps"] = nd_rx_pps

                            self._prev_netdev = dict(snap)
                            self._prev_netdev_ts = now_s

                        snap["netdev_rx_mbps"] = f"{nd_rx_mbps:.4f}" if isinstance(nd_rx_mbps, float) else ""
                        snap["netdev_tx_mbps"] = f"{nd_tx_mbps:.4f}" if isinstance(nd_tx_mbps, float) else ""
                        snap["netdev_rx_pps"] = f"{nd_rx_pps:.2f}" if isinstance(nd_rx_pps, float) else ""
                        snap["netdev_rx_dropped_delta"] = d_rxd
                        snap["netdev_tx_dropped_delta"] = d_txd
                        writer.writerow([f"{now_s:.6f}", self.iface] + [snap.get(k, "") for k in fields[2:]])
                        fh.flush()

                self._stop_event.wait(self.poll_interval_s)

    def summary_dict(self) -> dict[str, Any]:
        with self._lock:
            pings = list(self._ping_vals)
            jitters = list(self._ping_jitters)
            sent = self._ping_sent_est
            ok = self._ping_ok_cnt
            loss_pct = ((sent - ok) / sent * 100.0) if sent > 0 else float("nan")

            sigs = list(self._station_signals)
            rx_rates = list(self._station_rx_rates)
            tx_rates = list(self._station_tx_rates)
            st_rx_mbps = list(self._station_rx_mbps)
            st_tx_mbps = list(self._station_tx_mbps)
            inact_max = self._station_inactive_max
            first_st = dict(self._first_station) if self._first_station else {}
            last_st = dict(self._last_station) if self._last_station else {}

            tcp_rtts = list(self._tcp_rtts)
            tcp_rx_mbps = list(self._tcp_rx_mbps)
            tcp_rq_max = self._tcp_recv_q_max
            tcp_lr_max = self._tcp_lastrcv_max
            tcp_last = dict(self._tcp_last) if self._tcp_last else {}

            first_nd = dict(self._first_netdev) if self._first_netdev else {}
            last_nd = dict(self._last_netdev) if self._last_netdev else {}

        def _delta(first_d: dict[str, Any], last_d: dict[str, Any], key: str) -> Optional[int]:
            if key in first_d and key in last_d:
                return int(last_d[key]) - int(first_d[key])
            return None

        return {
            "host": self.host,
            "target_ip": self.target_ip,
            "target_mac": self.target_mac or last_st.get("mac"),
            "iface": self.iface,
            "channel_freq_mhz": last_nd.get("channel_freq_mhz"),
            "channel_width_mhz": last_nd.get("channel_width_mhz") or last_st.get("rx_width_mhz"),
            "txpower_dbm": last_nd.get("txpower_dbm"),
            "ping_samples": len(pings),
            "ping_loss_pct": None if math.isnan(loss_pct) else round(loss_pct, 3),
            "ping_median_ms": None if not pings else round(_percentile(pings, 50.0), 3),
            "ping_p95_ms": None if not pings else round(_percentile(pings, 95.0), 3),
            "ping_max_ms": None if not pings else round(max(pings), 3),
            "ping_jitter_median_ms": None if not jitters else round(_percentile(jitters, 50.0), 3),
            "ping_jitter_p95_ms": None if not jitters else round(_percentile(jitters, 95.0), 3),
            "signal_mean_dbm": None if not sigs else round(sum(sigs) / len(sigs), 2),
            "signal_min_dbm": None if not sigs else round(min(sigs), 2),
            "rx_bitrate_mean_mbps": None if not rx_rates else round(sum(rx_rates) / len(rx_rates), 2),
            "tx_bitrate_mean_mbps": None if not tx_rates else round(sum(tx_rates) / len(tx_rates), 2),
            "station_rx_mbps_mean": None if not st_rx_mbps else round(sum(st_rx_mbps) / len(st_rx_mbps), 3),
            "station_rx_mbps_max": None if not st_rx_mbps else round(max(st_rx_mbps), 3),
            "station_tx_mbps_mean": None if not st_tx_mbps else round(sum(st_tx_mbps) / len(st_tx_mbps), 3),
            "inactive_ms_max": inact_max,
            "tx_retries_delta": _delta(first_st, last_st, "tx_retries"),
            "tx_failed_delta": _delta(first_st, last_st, "tx_failed"),
            "rx_drop_misc_delta": _delta(first_st, last_st, "rx_drop_misc"),
            "beacon_loss_delta": _delta(first_st, last_st, "beacon_loss"),
            "tcp_rtt_median_ms": None if not tcp_rtts else round(_percentile(tcp_rtts, 50.0), 3),
            "tcp_rtt_p95_ms": None if not tcp_rtts else round(_percentile(tcp_rtts, 95.0), 3),
            "tcp_minrtt_ms": tcp_last.get("minrtt_ms"),
            "tcp_cwnd_last": tcp_last.get("cwnd"),
            "tcp_recv_q_max": tcp_rq_max,
            "tcp_lastrcv_max_ms": tcp_lr_max,
            "tcp_rx_mbps_mean": None if not tcp_rx_mbps else round(sum(tcp_rx_mbps) / len(tcp_rx_mbps), 3),
            "tcp_retrans_total": tcp_last.get("retrans_total"),
            "tcp_lost": tcp_last.get("lost"),
            "tcp_rcv_ooopack_total": tcp_last.get("rcv_ooopack"),
            "tcp_skmem_drops_total": tcp_last.get("skmem_drops"),
            "netdev_rx_dropped_delta": _delta(first_nd, last_nd, "rx_dropped"),
            "netdev_tx_dropped_delta": _delta(first_nd, last_nd, "tx_dropped"),
            "txq_drops_delta": _delta(first_nd, last_nd, "txq_drops"),
        }

    def write_summary(self, path: str | Path | None = None) -> Path:
        out_path = Path(path) if path is not None else (self.out_dir / "wifi_summary.json")
        out_path.write_text(json.dumps(self.summary_dict(), indent=2) + "\n", encoding="utf-8")
        return out_path
