#!/usr/bin/env python3
"""Download, SHA256-verify, and summarize official IDSIA PULP-Frontnet train/test pickles."""

from __future__ import annotations

import argparse
import base64
import gc
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import urllib.request
from typing import Any

import numpy as np
import pandas as pd


WEBDAV_BASE = "https://drive.switch.ch/public.php/webdav"
SHARE_TOKEN = "FMQOLsBlbLmZWxm"

PULP_FRONTNET_FILES: dict[str, dict[str, Any]] = {
    "160x96OthersTrainsetAug.pickle": {
        "size_bytes": 1104111355,
        "sha256": "51a6f8241051366a2e4747922274ae4d41f66962b54850702cfc134916095b51",
    },
    "160x96StrangersTestset.pickle": {
        "size_bytes": 62712404,
        "sha256": "9fd5a25cffb27c4f15fa43cc9c6e5ca53ade6e743ba4687485ecb2d216620f30",
    },
    "80x48OthersTrainsetAug.pickle": {
        "size_bytes": 103387551,
        "sha256": "1efb57854305a867a2804ab9face47e83ea983642e1419cb66acb69bf85b7ad4",
    },
    "80x48StrangersTestset.pickle": {
        "size_bytes": 16296733,
        "sha256": "1fc92beb4671ceaf85257df75722cf41c1868afd5e15a97fbc597f6f411bd228",
    },
}


def sha256_file(path: Path, chunk_bytes: int = 4 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            buf = fh.read(chunk_bytes)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def download_and_verify_file(
    filename: str,
    out_dir: Path,
    expected_sha256: str,
    expected_size: int | None = None,
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    dst = out_dir / filename
    if dst.exists():
        actual = sha256_file(dst)
        if actual == expected_sha256:
            print(f"[skip] {filename} already exists and SHA256 matches ({actual[:12]}...)")
            return dst
        print(f"[warn] Existing {filename} SHA256 mismatch ({actual[:12]} != {expected_sha256[:12]}); re-downloading.")

    url = f"{WEBDAV_BASE}/{filename}"
    part = dst.with_suffix(dst.suffix + ".part")
    token_b64 = base64.b64encode(f"{SHARE_TOKEN}:".encode("ascii")).decode("ascii")
    headers = {
        "Authorization": f"Basic {token_b64}",
        "User-Agent": "offload-dataset-downloader/1.0",
    }

    print(f"[download] {filename} ({(expected_size or 0) / 1e6:.1f} MB) <- {url}")
    try:
        req = urllib.request.Request(url, headers=headers)
        h = hashlib.sha256()
        written = 0
        with urllib.request.urlopen(req, timeout=180) as resp, part.open("wb") as fh:
            while True:
                buf = resp.read(4 * 1024 * 1024)
                if not buf:
                    break
                fh.write(buf)
                h.update(buf)
                written += len(buf)
        actual = h.hexdigest()
    except Exception as exc:
        print(f"[warn] urllib failed for {filename} ({exc}); trying curl resume fallback...")
        curl_bin = shutil.which("curl")
        if not curl_bin:
            part.unlink(missing_ok=True)
            raise
        subprocess.run(
            [curl_bin, "-fSL", "-C", "-", "-u", f"{SHARE_TOKEN}:", "-o", str(part), url],
            check=True,
        )
        actual = sha256_file(part)

    if actual != expected_sha256:
        part.unlink(missing_ok=True)
        raise RuntimeError(f"SHA256 mismatch for {filename}: got {actual}, expected {expected_sha256}")

    part.replace(dst)
    print(f"[ok] Verified {filename}: {dst.stat().st_size} bytes, sha256={actual[:16]}...")
    return dst


def summarize_pulp_frontnet_pickle(path: Path) -> dict[str, Any]:
    """Load one PULP-Frontnet DataFrame/dict pickle, compute stats, and release RAM."""
    df = pd.read_pickle(path)
    try:
        if isinstance(df, pd.DataFrame):
            h = int(df["h"].values[0])
            w = int(df["w"].values[0])
            c = int(df["c"].values[0])
            n = int(len(df))
            x_raw = df["x"].values
            sample_idx = np.linspace(0, max(0, n - 1), num=min(200, n), dtype=int) if n > 0 else np.empty(0, dtype=int)
            p50_vals: list[float] = []
            p95_vals: list[float] = []
            for idx in sample_idx:
                arr = np.asarray(x_raw[idx], dtype=np.float32)
                p50_vals.append(float(np.percentile(arr, 50)))
                p95_vals.append(float(np.percentile(arr, 95)))
            ys = np.vstack(df["y"].values).astype(np.float64)[:, :4]
        else:
            raise ValueError(f"Unsupported pickle type in {path}: {type(df)}")

        axis_stats: dict[str, dict[str, float]] = {}
        for col_idx, name in enumerate(("x", "y", "z", "phi")):
            col = ys[:, col_idx]
            axis_stats[name] = {
                "min": float(np.min(col)),
                "p05": float(np.percentile(col, 5)),
                "median": float(np.median(col)),
                "p95": float(np.percentile(col, 95)),
                "max": float(np.max(col)),
                "std": float(np.std(col)),
            }

        return {
            "filename": path.name,
            "size_bytes": int(path.stat().st_size),
            "sha256": sha256_file(path),
            "sha256_verified": True,
            "n_samples": n,
            "image_shape": [h, w, c],
            "brightness_p50_median": float(np.median(p50_vals)) if p50_vals else float("nan"),
            "brightness_p95_median": float(np.median(p95_vals)) if p95_vals else float("nan"),
            "targets": axis_stats,
        }
    finally:
        del df
        gc.collect()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", default="data/pulp_frontnet", help="Output folder (default: data/pulp_frontnet)")
    parser.add_argument(
        "--files",
        nargs="+",
        default=list(PULP_FRONTNET_FILES.keys()),
        choices=list(PULP_FRONTNET_FILES.keys()),
        help="Subset of dataset pickle files to download",
    )
    parser.add_argument("--skip-summary", action="store_true", help="Skip pickle statistical summary")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    downloaded: list[Path] = []
    for fname in args.files:
        spec = PULP_FRONTNET_FILES[fname]
        p = download_and_verify_file(
            filename=fname,
            out_dir=out_dir,
            expected_sha256=spec["sha256"],
            expected_size=spec["size_bytes"],
        )
        downloaded.append(p)

    if not args.skip_summary:
        summaries: dict[str, Any] = {}
        for p in downloaded:
            print(f"[summary] Inspecting {p.name}...")
            info = summarize_pulp_frontnet_pickle(p)
            summaries[p.name] = info
            xt = info["targets"]["x"]
            yt = info["targets"]["y"]
            print(
                f"  n={info['n_samples']} shape={info['image_shape']} "
                f"p50={info['brightness_p50_median']:.1f} p95={info['brightness_p95_median']:.1f} "
                f"x=[{xt['min']:.2f},{xt['max']:.2f}] y=[{yt['min']:.2f},{yt['max']:.2f}]"
            )
        sum_path = out_dir / "dataset_summary.json"
        sum_path.write_text(json.dumps(summaries, indent=2) + "\n", encoding="utf-8")
        print(f"[summary] Saved -> {sum_path}")


if __name__ == "__main__":
    main()
