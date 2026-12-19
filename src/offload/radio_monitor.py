"""Non-blocking Crazyradio PA + Crazyflie CRTP radio-link telemetry monitor."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
import threading
import time
from typing import Any, Optional


RADIO_CSV_FIELDS = [
    "host_ts_s",
    "uri",
    "connected",
    "radio_link_quality_pct",
    "radio_uplink_rssi_dbm",
    "radio_uplink_rate_hz",
    "radio_downlink_rate_hz",
    "radio_uplink_congestion",
    "radio_downlink_congestion",
    "radio_latency_p95_ms",
    "radio_latency_inst_ms",
    "cf_radio_rssi",
    "cf_radio_connected",
    "cf_radio_rx_uc",
    "cf_radio_rx_uc_per_s",
    "cf_vbat_v",
    "cf_frontnet_latency_ms",
    "cf_frontnet_hz",
    "cf_kf_us",
]

RADIO_SNAPSHOT_KEYS = tuple(RADIO_CSV_FIELDS[2:])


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


class RadioLinkMonitor:
    """Monitors Crazyradio link_statistics (10 Hz) and Crazyflie radio/battery/frontnet logs (20 Hz)."""

    def __init__(
        self,
        uri: str = "auto",
        out_dir: str | Path = ".",
        poll_interval_s: float = 0.1,
        connect_timeout_s: float = 3.0,
    ) -> None:
        self.uri = str(uri).strip()
        self.resolved_uri: Optional[str] = None if self.uri == "auto" else self.uri
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.poll_interval_s = max(0.05, float(poll_interval_s))
        self.connect_timeout_s = float(connect_timeout_s)

        self._stop_event = threading.Event()
        self._lock = threading.Lock()
        self._thread: Optional[threading.Thread] = None
        self._cf: Any = None
        self._log_configs: list[Any] = []
        self._connected = False

        self._latest: dict[str, Any] = {k: float("nan") for k in RADIO_SNAPSHOT_KEYS}
        self._latest["connected"] = 0

        self._link_qualities: list[float] = []
        self._uplink_rssis: list[float] = []
        self._latencies_inst: list[float] = []
        self._latencies_p95: list[float] = []
        self._uplink_rates: list[float] = []
        self._downlink_rates: list[float] = []
        self._uplink_cong: list[float] = []
        self._downlink_cong: list[float] = []
        self._vbats: list[float] = []
        self._cf_rssis: list[float] = []
        self._cf_fn_lat_ms: list[float] = []
        self._cf_fn_hz: list[float] = []

        self._prev_rx_uc: Optional[int] = None
        self._prev_rx_uc_ts: Optional[float] = None
        self._rx_uc_total: int = 0
        self._sample_count: int = 0

        self._csv_fh = None
        self._csv_writer: Optional[csv.writer] = None
        self._open_csv()

    def _open_csv(self) -> None:
        csv_path = self.out_dir / "radio_link.csv"
        self._csv_fh = csv_path.open("w", newline="", encoding="utf-8")
        self._csv_writer = csv.writer(self._csv_fh)
        self._csv_writer.writerow(RADIO_CSV_FIELDS)
        self._csv_fh.flush()

    def start(self) -> None:
        """Start background Crazyradio discovery, link monitoring, and 10 Hz CSV logging."""
        if self._thread is not None:
            return
        self._thread = threading.Thread(target=self._run, name="radio-monitor", daemon=True)
        self._thread.start()

    def record_sample(self, stats: dict[str, Any], host_ts_s: Optional[float] = None) -> None:
        """Ingest one radio telemetry dict, update rolling state, and write to radio_link.csv."""
        ts = float(time.time() if host_ts_s is None else host_ts_s)
        with self._lock:
            if "connected" in stats:
                self._connected = bool(stats["connected"])
                self._latest["connected"] = 1 if self._connected else 0

            def _upd(key: str, store: Optional[list[float]] = None) -> None:
                if key in stats and stats[key] is not None:
                    val = float(stats[key])
                    if math.isfinite(val):
                        self._latest[key] = val
                        if store is not None:
                            store.append(val)

            _upd("radio_link_quality_pct", self._link_qualities)
            _upd("radio_uplink_rssi_dbm", self._uplink_rssis)
            _upd("radio_uplink_rate_hz", self._uplink_rates)
            _upd("radio_downlink_rate_hz", self._downlink_rates)
            _upd("radio_uplink_congestion", self._uplink_cong)
            _upd("radio_downlink_congestion", self._downlink_cong)
            _upd("radio_latency_p95_ms", self._latencies_p95)
            _upd("radio_latency_inst_ms", self._latencies_inst)
            _upd("cf_radio_rssi", self._cf_rssis)
            _upd("cf_radio_connected")
            _upd("cf_vbat_v", self._vbats)
            _upd("cf_frontnet_latency_ms", self._cf_fn_lat_ms)
            _upd("cf_frontnet_hz", self._cf_fn_hz)
            _upd("cf_kf_us")

            if "cf_radio_rx_uc" in stats and stats["cf_radio_rx_uc"] is not None:
                raw_uc = float(stats["cf_radio_rx_uc"])
                if math.isfinite(raw_uc):
                    cur_uc = int(raw_uc) & 0xFFFF
                    self._latest["cf_radio_rx_uc"] = cur_uc
                    if self._prev_rx_uc is not None and self._prev_rx_uc_ts is not None and ts > self._prev_rx_uc_ts:
                        delta = (cur_uc - self._prev_rx_uc) & 0xFFFF
                        self._rx_uc_total += delta
                        self._latest["cf_radio_rx_uc_per_s"] = delta / (ts - self._prev_rx_uc_ts)
                    self._prev_rx_uc = cur_uc
                    self._prev_rx_uc_ts = ts
            elif "cf_radio_rx_uc_per_s" in stats and stats["cf_radio_rx_uc_per_s"] is not None:
                raw_rate = float(stats["cf_radio_rx_uc_per_s"])
                if math.isfinite(raw_rate):
                    self._latest["cf_radio_rx_uc_per_s"] = raw_rate

            self._sample_count += 1
            snap = dict(self._latest)
            uri_str = self.resolved_uri or self.uri

            if self._csv_writer is not None and self._csv_fh is not None:
                row = [f"{ts:.6f}", uri_str]
                for col in RADIO_CSV_FIELDS[2:]:
                    v = snap.get(col, "")
                    if isinstance(v, float):
                        row.append("" if math.isnan(v) else f"{v:.4f}")
                    else:
                        row.append(v)
                self._csv_writer.writerow(row)
                self._csv_fh.flush()

    def _run(self) -> None:
        try:
            import cflib.crtp
            from cflib.crazyflie import Crazyflie
            from cflib.crazyflie.log import LogConfig

            cflib.crtp.init_drivers(enable_debug_driver=False)
            uri = self.resolved_uri
            if not uri:
                found = cflib.crtp.scan_interfaces()
                radio_uris = [item[0] for item in found if item and str(item[0]).startswith("radio://")]
                if not radio_uris:
                    print("[radio] No Crazyflie found on Crazyradio PA — continuing Wi-Fi capture only.", flush=True)
                    return
                uri = radio_uris[0]
                self.resolved_uri = uri

            cache_dir = Path.home() / ".cache" / "cflib_cache"
            cache_dir.mkdir(parents=True, exist_ok=True)
            cf = Crazyflie(rw_cache=str(cache_dir))
            self._cf = cf

            connected_evt = threading.Event()
            fully_connected_evt = threading.Event()
            failed_evt = threading.Event()

            def _on_connected(_link_uri: str) -> None:
                with self._lock:
                    self._connected = True
                    self._latest["connected"] = 1
                connected_evt.set()
                print(f"[radio] Connected Crazyradio PA telemetry -> {uri}", flush=True)

            def _on_fully_connected(_link_uri: str) -> None:
                fully_connected_evt.set()

            def _on_conn_failed(_link_uri: str, msg: str) -> None:
                print(f"[radio] Crazyradio connection failed ({uri}): {msg}. Wi-Fi capture unaffected.", flush=True)
                failed_evt.set()

            def _on_disconnected(_link_uri: str) -> None:
                with self._lock:
                    self._connected = False
                    self._latest["connected"] = 0

            def _stat_cb(key: str):
                def _cb(val: float) -> None:
                    with self._lock:
                        self._latest[key] = float(val)
                        if key == "radio_latency_p95_ms":
                            lat_list = getattr(cf.link_statistics.latency, "_latencies", None)
                            if lat_list:
                                self._latest["radio_latency_inst_ms"] = float(lat_list[-1])
                return _cb

            cf.connected.add_callback(_on_connected)
            if hasattr(cf, "fully_connected"):
                cf.fully_connected.add_callback(_on_fully_connected)
            cf.connection_failed.add_callback(_on_conn_failed)
            cf.disconnected.add_callback(_on_disconnected)

            ls = cf.link_statistics
            ls.link_quality_updated.add_callback(_stat_cb("radio_link_quality_pct"))
            ls.uplink_rssi_updated.add_callback(_stat_cb("radio_uplink_rssi_dbm"))
            ls.uplink_rate_updated.add_callback(_stat_cb("radio_uplink_rate_hz"))
            ls.downlink_rate_updated.add_callback(_stat_cb("radio_downlink_rate_hz"))
            ls.uplink_congestion_updated.add_callback(_stat_cb("radio_uplink_congestion"))
            ls.downlink_congestion_updated.add_callback(_stat_cb("radio_downlink_congestion"))
            ls.latency_updated.add_callback(_stat_cb("radio_latency_p95_ms"))

            cf.open_link(uri)
            t_wait = time.time()
            while not self._stop_event.is_set() and not failed_evt.is_set():
                if fully_connected_evt.is_set():
                    break
                if not hasattr(cf, "fully_connected") and connected_evt.is_set():
                    break
                if (time.time() - t_wait) >= self.connect_timeout_s:
                    if not connected_evt.is_set():
                        print(f"[radio] Timed out waiting for Crazyflie ({uri}) — continuing Wi-Fi capture only.", flush=True)
                    break
                self._stop_event.wait(0.05)

            if (fully_connected_evt.is_set() or connected_evt.is_set()) and not self._stop_event.is_set():
                self._setup_log_configs(cf, LogConfig)

            while not self._stop_event.is_set():
                if fully_connected_evt.is_set() or connected_evt.is_set():
                    with self._lock:
                        cur = dict(self._latest)
                    self.record_sample(cur)
                self._stop_event.wait(self.poll_interval_s)
        except Exception as exc:
            print(f"[radio] Crazyradio telemetry unavailable ({exc}); continuing Wi-Fi only.", flush=True)
        finally:
            self._cleanup_cf()

    def _setup_log_configs(self, cf: Any, LogConfigCls: Any) -> None:
        blocks = [
            (
                "offload_radio_pm",
                [
                    ("radio.rssi", "cf_radio_rssi", "uint8_t"),
                    ("radio.isConnected", "cf_radio_connected", "uint8_t"),
                    ("radio.numRxUc", "cf_radio_rx_uc", "uint16_t"),
                    ("pm.vbat", "cf_vbat_v", "float"),
                ],
            ),
            (
                "offload_frontnet",
                [
                    ("frontnet.inf_latency", "cf_frontnet_latency_ms", "uint32_t"),
                    ("frontnet.update_frequency", "cf_frontnet_hz", "uint8_t"),
                    ("frontnet.kf_us", "cf_kf_us", "uint32_t"),
                ],
            ),
        ]
        toc = getattr(getattr(cf, "log", None), "toc", None)

        def _make_cb(mapping: list[tuple[str, str]]):
            def _on_data(_ts: int, data: dict[str, Any], _logconf: Any) -> None:
                now_s = time.time()
                with self._lock:
                    for vname, skey in mapping:
                        if vname in data:
                            val = float(data[vname])
                            if skey == "cf_radio_rx_uc":
                                if not math.isfinite(val):
                                    continue
                                cur_uc = int(val) & 0xFFFF
                                self._latest["cf_radio_rx_uc"] = cur_uc
                                if (
                                    self._prev_rx_uc is not None
                                    and self._prev_rx_uc_ts is not None
                                    and now_s > self._prev_rx_uc_ts
                                ):
                                    delta = (cur_uc - self._prev_rx_uc) & 0xFFFF
                                    self._rx_uc_total += delta
                                    self._latest["cf_radio_rx_uc_per_s"] = delta / (now_s - self._prev_rx_uc_ts)
                                self._prev_rx_uc = cur_uc
                                self._prev_rx_uc_ts = now_s
                            else:
                                self._latest[skey] = val

            return _on_data

        def _try_start(cfg_name: str, sub_specs: list[tuple[str, str, str]]) -> bool:
            lg = LogConfigCls(name=cfg_name, period_in_ms=50)
            added: list[tuple[str, str]] = []
            for var_name, snap_key, fetch_as in sub_specs:
                if toc is not None and toc.get_element_by_complete_name(var_name) is None:
                    continue
                lg.add_variable(var_name, fetch_as)
                added.append((var_name, snap_key))
            if not added:
                return True
            lg.data_received_cb.add_callback(_make_cb(added))
            cf.log.add_config(lg)
            lg.start()
            self._log_configs.append(lg)
            return True

        for name, specs in blocks:
            try:
                _try_start(name, specs)
            except KeyError:
                for var_name, snap_key, fetch_as in specs:
                    try:
                        _try_start(f"{name}_{snap_key}", [(var_name, snap_key, fetch_as)])
                    except Exception:
                        continue
            except Exception:
                continue

    def _cleanup_cf(self) -> None:
        for lg in self._log_configs:
            try:
                lg.stop()
            except Exception:
                pass
        self._log_configs.clear()
        if self._cf is not None:
            try:
                self._cf.close_link()
            except Exception:
                pass
            self._cf = None
        with self._lock:
            self._connected = False
            self._latest["connected"] = 0

    def send_appchannel(self, payload: bytes) -> bool:
        """Send raw payload over Crazyflie AppChannel when connected."""
        cf = self._cf
        if cf is None or not self._connected:
            return False
        try:
            cf.appchannel.send_packet(payload)
            return True
        except Exception:
            return False

    def latest_snapshot(self) -> dict[str, Any]:
        with self._lock:
            return dict(self._latest)

    def stop(self) -> None:
        """Stop monitoring thread, close CRTP link, and close radio_link.csv."""
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=3.0)
            self._thread = None
        self._cleanup_cf()
        with self._lock:
            if self._csv_fh is not None:
                try:
                    self._csv_fh.flush()
                    self._csv_fh.close()
                except OSError:
                    pass
                self._csv_fh = None
                self._csv_writer = None

    def summary_dict(self) -> dict[str, Any]:
        with self._lock:
            lqs = list(self._link_qualities)
            urssi = list(self._uplink_rssis)
            lats = list(self._latencies_inst) or list(self._latencies_p95)
            lp95 = list(self._latencies_p95)
            urates = list(self._uplink_rates)
            drates = list(self._downlink_rates)
            ucong = list(self._uplink_cong)
            dcong = list(self._downlink_cong)
            vbats = list(self._vbats)
            cf_rssi = list(self._cf_rssis)
            fn_lat = list(self._cf_fn_lat_ms)
            fn_hz = list(self._cf_fn_hz)

        return {
            "uri": self.resolved_uri or self.uri,
            "samples": self._sample_count,
            "link_quality_mean_pct": None if not lqs else round(sum(lqs) / len(lqs), 2),
            "link_quality_min_pct": None if not lqs else round(min(lqs), 2),
            "uplink_rssi_mean_dbm": None if not urssi else round(sum(urssi) / len(urssi), 2),
            "latency_median_ms": None if not lats else round(_percentile(lats, 50.0), 3),
            "latency_p95_ms": None if not lp95 else round(_percentile(lp95, 95.0), 3),
            "uplink_rate_mean_hz": None if not urates else round(sum(urates) / len(urates), 1),
            "downlink_rate_mean_hz": None if not drates else round(sum(drates) / len(drates), 1),
            "uplink_congestion_mean": None if not ucong else round(sum(ucong) / len(ucong), 3),
            "downlink_congestion_mean": None if not dcong else round(sum(dcong) / len(dcong), 3),
            "cf_radio_rssi_mean": None if not cf_rssi else round(sum(cf_rssi) / len(cf_rssi), 2),
            "cf_radio_rx_uc_delta": self._rx_uc_total,
            "cf_vbat_mean_v": None if not vbats else round(sum(vbats) / len(vbats), 3),
            "cf_frontnet_latency_med_ms": None if not fn_lat else round(_percentile(fn_lat, 50.0), 2),
            "cf_frontnet_hz_mean": None if not fn_hz else round(sum(fn_hz) / len(fn_hz), 1),
        }

    def write_summary(self, path: str | Path | None = None) -> Path:
        out_path = Path(path) if path is not None else (self.out_dir / "radio_summary.json")
        out_path.write_text(json.dumps(self.summary_dict(), indent=2) + "\n", encoding="utf-8")
        return out_path
