#!/usr/bin/env python3
"""Record a clean, isolated capture session for offline Two-Model comparison."""

from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import sys
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from capture_session import run_capture_session  # noqa: E402


def _record_one_clip(
    clip_dir: Path,
    args: argparse.Namespace,
    duration_s: float,
) -> dict[str, Any]:
    effective_radio = None if args.no_radio else args.radio_uri
    return run_capture_session(
        mode="dynamic",
        session_dir=clip_dir,
        host=args.host,
        port=args.port,
        duration_s=duration_s,
        gap8_lag=args.gap8_lag,
        wifi_stats=not args.no_wifi_stats,
        wifi_iface=args.wifi_iface,
        ping_interval_s=args.ping_interval,
        poll_interval_s=args.poll_interval,
        webcam_dev=args.webcam,
        webcam_res=args.webcam_res,
        webcam_fps=args.webcam_fps,
        preview=not args.no_preview,
        radio_uri=effective_radio,
        stamped_pose=args.stamped_pose,
        send_world_kf=args.send_world_kf,
    )


def _clip_manifest_entry(meta: dict[str, Any]) -> dict[str, Any]:
    return {
        "label": meta.get("label"),
        "frames_saved": meta.get("frames_saved"),
        "actual_fps": meta.get("actual_fps"),
        "duration_s": meta.get("duration_s"),
        "dropped_frame_ids": meta.get("dropped_frame_ids"),
        "stream_summary": meta.get("stream_summary"),
        "wifi_summary": meta.get("wifi_summary"),
        "radio_summary": meta.get("radio_summary"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", default=None, help="Session folder name under --out-dir (default: session_<timestamp>)")
    parser.add_argument("--out-dir", default="data", help="Root output directory (default: data)")
    parser.add_argument("--host", default="aideck.local", help="AI-deck hostname or IP (default: aideck.local)")
    parser.add_argument("--port", type=int, default=5000, help="AI-deck CPX TCP port (default: 5000)")
    parser.add_argument("--clip", default=None, help="Record one clip non-interactively and exit")
    parser.add_argument("--duration", type=float, default=20.0, help="Default clip duration in seconds (0 = manual q/Ctrl+C stop)")
    parser.add_argument("--no-preview", action="store_true", help="Disable live NanoCockpit PltViewer window")
    parser.add_argument("--webcam", default=None, help="Optional webcam device path/index (e.g. /dev/video0)")
    parser.add_argument("--webcam-res", default="1920x1080", help="Webcam capture WxH")
    parser.add_argument("--webcam-fps", type=float, default=30.0, help="Webcam capture FPS")
    parser.add_argument("--no-wifi-stats", action="store_true", help="Disable ping/iw/ss Wi-Fi telemetry collection")
    parser.add_argument("--wifi-iface", default=None, help="Wireless interface override")
    parser.add_argument("--ping-interval", type=float, default=0.2, help="ICMP ping interval in seconds")
    parser.add_argument("--poll-interval", type=float, default=0.2, help="iw/ss/netdev polling interval in seconds (5 Hz)")
    parser.add_argument("--radio-uri", default="auto", help="Crazyradio PA URI ('auto' or radio://...) for link telemetry (default: auto)")
    parser.add_argument("--no-radio", action="store_true", help="Disable Crazyradio PA link telemetry")
    parser.add_argument("--stamped-pose", action="store_true", help="Send 20B stamped pose over AppChannel")
    parser.add_argument("--send-world-kf", action="store_true", help="Forward world KF pose over Crazyradio AppChannel")
    parser.add_argument("--gap8-lag", type=int, default=1, help="GAP8 metadata.inference lag in frames (default: 1)")
    args = parser.parse_args()

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    session_name = args.name or f"session_{stamp}"
    session_dir = Path(args.out_dir) / session_name
    session_dir.mkdir(parents=True, exist_ok=True)

    radio_label = "OFF" if args.no_radio else f"{args.radio_uri} (CRTP 10-20 Hz)"
    print(f"=== New Capture Session: {session_dir} ===")
    print(f"    Host: {args.host}:{args.port} | Live preview: {'OFF' if args.no_preview else 'ON (NanoCockpit PltViewer)'}")
    print(f"    Telemetry: Wi-Fi 5 Hz (ping/iw/ss/netdev) + 30 Hz stream jitter + Radio ({radio_label})")
    print("    Saves: frames_raw/*.png (unmodified raw) + frames.csv + wifi_*.csv + radio_link.csv")

    recorded_clips: list[dict[str, Any]] = []
    if args.clip:
        meta = _record_one_clip(session_dir / args.clip, args, duration_s=args.duration)
        recorded_clips.append(_clip_manifest_entry(meta))
    else:
        idx = 1
        while True:
            default_clip = f"clip_{idx:02d}"
            try:
                raw_name = input(f"\nClip name [{default_clip}] (or 'q' to finish): ").strip()
            except EOFError:
                break
            if raw_name.lower() == "q":
                break
            clip_name = raw_name or default_clip

            dur_default = args.duration
            try:
                raw_dur = input(
                    f"Duration seconds [{dur_default:g}] (0 = press q/Ctrl+C to stop): "
                ).strip()
            except EOFError:
                break
            try:
                dur = float(raw_dur) if raw_dur else float(dur_default)
            except ValueError:
                print(f"[warn] Invalid duration '{raw_dur}', using {dur_default:g} s.")
                dur = float(dur_default)

            meta = _record_one_clip(session_dir / clip_name, args, duration_s=dur)
            recorded_clips.append(_clip_manifest_entry(meta))
            idx += 1

    manifest = {
        "session_name": session_name,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "host": args.host,
        "port": args.port,
        "camera_datasheet_calib": "calibration/himax_hm01b0_datasheet.yaml",
        "clips": recorded_clips,
    }
    (session_dir / "session_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    print(f"\n=== Session Saved: {session_dir} ({len(recorded_clips)} clip(s)) ===")
    print("When ready to process & analyze ONLY this session, run:")
    print(f"  python scripts/compare.py --dir {session_dir} --variants full crop")


if __name__ == "__main__":
    main()
