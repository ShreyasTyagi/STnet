#!/usr/bin/env python3
"""Download and verify server pose models (MeTRAbs, NLF, YOLOv8-Pose)."""

from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import statistics
import time
import urllib.request
import zipfile

import numpy as np


MODEL_URLS = {
    "metrabs_mob3l_y4t": "https://omnomnom.vision.rwth-aachen.de/data/metrabs/metrabs_mob3l_y4t_20211019.zip",
    "metrabs_eff2s_y4": "https://omnomnom.vision.rwth-aachen.de/data/metrabs/metrabs_eff2s_y4_20211019.zip",
    "nlf_l_multi": "https://github.com/isarandi/nlf/releases/download/v0.3.2/nlf_l_multi_0.3.2.torchscript",
    "yolov8s-pose": "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8s-pose.pt",
}


def _download_file(url: str, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and dst.stat().st_size > 1024:
        print(f"[download] Using cached {dst} ({dst.stat().st_size / 1e6:.1f} MB)")
        return
    print(f"[download] Fetching {url} -> {dst}")
    tmp = dst.with_suffix(dst.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "offload-model-downloader/1.0"})
    with urllib.request.urlopen(req, timeout=120) as resp, tmp.open("wb") as out:
        shutil.copyfileobj(resp, out, length=1024 * 1024)
    tmp.replace(dst)
    print(f"[download] Saved {dst} ({dst.stat().st_size / 1e6:.1f} MB)")


def _extract_metrabs_zip(zip_path: Path, target_dir: Path) -> Path:
    if (target_dir / "saved_model.pb").exists():
        print(f"[extract] Already extracted at {target_dir}")
        return target_dir
    tmp_dir = target_dir.parent / (target_dir.name + "_tmp")
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(tmp_dir)

    saved_pbs = list(tmp_dir.rglob("saved_model.pb"))
    if not saved_pbs:
        raise RuntimeError(f"No saved_model.pb found inside {zip_path}")
    src_root = saved_pbs[0].parent
    if target_dir.exists():
        shutil.rmtree(target_dir)
    shutil.move(str(src_root), str(target_dir))
    shutil.rmtree(tmp_dir, ignore_errors=True)
    print(f"[extract] Ready at {target_dir}")
    return target_dir


def verify_metrabs(model_dir: Path, runs: int = 10, threads: int = 8) -> None:
    from offload.models.metrabs_runner import MetrabsRunner

    runner = MetrabsRunner(model_dir, threads=threads, warmup=True)
    print(f"[verify] Loaded {runner.name}, skeleton={runner.skeleton}")
    print(f"[verify] Joints ({len(runner.joint_names)}): {runner.joint_names}")
    print(
        f"[verify] Resolved indices: head={runner.head_idx} ({runner.joint_names[runner.head_idx]}), "
        f"lsho={runner.lsho_idx} ({runner.joint_names[runner.lsho_idx]}), "
        f"rsho={runner.rsho_idx} ({runner.joint_names[runner.rsho_idx]})"
    )
    K = np.array([[100.0, 0.0, 80.0], [0.0, 100.0, 80.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    for h, w in ((160, 160), (96, 160)):
        dummy = np.full((h, w), 128, dtype=np.uint8)
        times = []
        for _ in range(runs):
            pred = runner.predict(dummy, K)
            times.append(pred.infer_ms)
        print(
            f"[bench]  {w}x{h} (num_aug=1, threads={threads}): "
            f"median={statistics.median(times):.2f} ms, "
            f"p95={np.percentile(times, 95):.2f} ms, min={min(times):.2f} ms"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--models",
        nargs="+",
        default=["metrabs_mob3l_y4t"],
        choices=["metrabs_mob3l_y4t", "metrabs_eff2s_y4", "nlf_l_multi", "yolov8n-pose", "yolov8s-pose"],
        help="Models to download into models/",
    )
    parser.add_argument("--models-dir", default="models", help="Target directory for models")
    parser.add_argument("--threads", type=int, default=8, help="CPU threads for verification benchmark")
    parser.add_argument("--skip-verify", action="store_true", help="Skip load & CPU benchmark after download")
    args = parser.parse_args()

    models_dir = Path(args.models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    archives_dir = models_dir / "_archives"

    for name in args.models:
        if name.startswith("metrabs_"):
            zip_path = archives_dir / f"{name}.zip"
            _download_file(MODEL_URLS[name], zip_path)
            target = _extract_metrabs_zip(zip_path, models_dir / name)
            if not args.skip_verify:
                verify_metrabs(target, threads=args.threads)
        elif name == "nlf_l_multi":
            dst = models_dir / "nlf_l_multi_0.3.2.torchscript"
            _download_file(MODEL_URLS[name], dst)
            if not args.skip_verify:
                from offload.models.nlf_runner import NlfRunner
                r = NlfRunner(dst, threads=args.threads, warmup=True)
                K = np.array([[100.0, 0.0, 80.0], [0.0, 100.0, 80.0], [0.0, 0.0, 1.0]], dtype=np.float32)
                pred = r.predict(np.full((160, 160), 128, dtype=np.uint8), K)
                print(f"[bench]  NLF 160x160 single run: {pred.infer_ms:.2f} ms")
        elif name in ("yolov8n-pose", "yolov8s-pose"):
            from ultralytics import YOLO
            dst = models_dir / f"{name}.pt"
            if name in MODEL_URLS:
                _download_file(MODEL_URLS[name], dst)
            t0 = time.perf_counter()
            yolo = YOLO(str(dst) if dst.exists() else f"{name}.pt")
            if not dst.exists() and Path(f"{name}.pt").exists():
                shutil.move(f"{name}.pt", dst)
            _ = yolo.predict(np.zeros((480, 640, 3), dtype=np.uint8), verbose=False)
            print(f"[verify] {name} ready ({(time.perf_counter()-t0)*1000:.0f} ms init+dummy)")


if __name__ == "__main__":
    main()
