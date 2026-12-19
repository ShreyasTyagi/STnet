#!/usr/bin/env python3
"""Flash a Crazyflie 2.x STM32 binary over Crazyradio PA via cflib Bootloader."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import cflib.crtp
from cflib.bootloader import Bootloader, Target


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bin_path", help="Path to cf2.bin firmware image")
    parser.add_argument(
        "--uri",
        default=None,
        help="Optional Crazyflie radio URI for warm-boot (default: cold-boot bootloader scan)",
    )
    args = parser.parse_args()

    bin_path = Path(args.bin_path)
    if not bin_path.is_file():
        print(f"ERROR: Firmware binary not found: {bin_path}", file=sys.stderr)
        return 2

    cflib.crtp.init_drivers(enable_debug_driver=False)
    warm_boot = args.uri is not None
    bl = Bootloader(clink=args.uri) if warm_boot else Bootloader()
    bl.progress_cb = lambda msg, pct: print(f"[flash] {pct:3d}% {msg}", flush=True)

    target = (
        Target("cf2", "stm32", "fw", [], [])
        if len(Target._fields) >= 5
        else Target("cf2", "stm32", "fw")
    )

    try:
        mode_desc = f"warm-boot ({args.uri})" if warm_boot else "cold-boot (hold power ~3 s until blue LED blinks)"
        print(f"[flash] Waiting for Crazyflie bootloader [{mode_desc}]...", flush=True)
        if not bl.start_bootloader(warm_boot=warm_boot):
            print(
                "ERROR: Crazyflie not found in bootloader mode. "
                "Power off, hold power button ~3 s until blue LED blinks, and retry.",
                file=sys.stderr,
            )
            return 1
        bl.flash(str(bin_path), targets=[target])
        bl.reset_to_firmware()
        print("[flash] DONE — Crazyflie reset to firmware.", flush=True)
        return 0
    except Exception as exc:
        print(f"ERROR: Flashing failed: {exc}", file=sys.stderr)
        return 1
    finally:
        try:
            bl.close()
        except Exception:
            pass


if __name__ == "__main__":
    raise SystemExit(main())
