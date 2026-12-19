# STnet & Offload: Crazyflie AI-deck Pose Offloading Pipeline

Self-contained experimental pipeline for **STnet** (adaptive onboard-vs-server pose offloading on Crazyflie + AI-deck GAP8) and Two-Model Frame Check evaluation: capturing live 160×160 Himax frames + GAP8 predictions + Wi-Fi hotspot link telemetry using [`idsia-robotics/nanocockpit`](https://github.com/idsia-robotics/nanocockpit) (`vendor/nanocockpit`), calibrating Himax intrinsics, extracting external webcam homography ground truth, running server 3D pose estimation (`MeTRAbs`, `NLF`, `YOLOv8-Pose`, or `ResNet-18` fallback), exporting quantized STnet/Frontnet models to GAP8/DORY, and generating Go/No-Go diagnostics.

## Quick Setup (Recreating the Environment)

1. **Clone with submodules:**
   ```bash
   git clone --recursive https://github.com/ShreyasTyagi/STnet.git
   cd STnet
   ```
   *(If you already cloned without `--recursive`, run `git submodule update --init --recursive`.)*

2. **Create a Python 3.11+ virtual environment and install dependencies:**
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install --upgrade pip
   pip install -e ".[all]"
   pip install -e ./vendor/nanocockpit/src/client/aideck_cpx_streamer
   ```

3. **Verify the installation:**
   ```bash
   pytest
   ```

4. **Download datasets & server pose models (optional, for training / server eval):**
   ```bash
   # Official IDSIA PULP-Frontnet train/test pickles -> data/pulp_frontnet/
   python scripts/download_pulp_frontnet_data.py

   # Pretrained server pose models -> models/
   python scripts/download_models.py --models metrabs_mob3l_y4t yolov8s-pose
   ```
   *(Pretrained custom checkpoints `models/STnet.pt`, `models/stnet.pt`, `models/unified_stnet.pt`, `models/gap8_frontnet_xy.pt`, and the DORY export `models/gap8_frontnet_xy_dory/` are included directly in the repository.)*

## 0. Build & Flash AI-deck GAP8 + STM32 Firmware

> **Requires Docker** (`registry.gitlab.com/eliacereda/gapsdk` for GAP8 and `bitcraze/builder` for STM32) and the corresponding programmer/Crazyradio hardware.

To stream `160×160` Himax frames alongside live GAP8 predictions:

```bash
./scripts/build_flash_gap8_streamer.sh flash
./scripts/build_flash_stm32_datacap.sh build && ./scripts/build_flash_stm32_datacap.sh flash
```

### Where the 1:1 Frontnet Kalman Filter Runs
1. **Onboard STM32 (Data-Collection-Only, No Flight)** ([firmware/stm32_datacap](firmware/stm32_datacap/src/datacap_main.c)): forwards 50 Hz `!STA` state to GAP8 and runs the 1:1 Frontnet KF (`LOG_GROUP(frontnet)`) with zero motor/commander calls.
2. **Live on laptop during capture** (`scripts/capture_session.py`): updates both a body-frame `FrontnetKf` (`gap8_kf_*`) and a world-frame `FrontnetKf` (`world_kf_*`, whenever `metadata.state.timestamp != 0` from STM32 `!STA`), with optional `--radio-uri radio://0/80/2M/E7E7E7E7E7` forwarding over Crazyradio AppChannel.
3. **Offline evaluation & diagnostics** (`scripts/run_server_eval.py` & `scripts/analyze_experiment.py`): computes `GAP8 + KF` (`gap8_kf_*`) and `Server + KF` (`srv_kf_*`, configurable `--srv-r-xx`) across Diagnostics 1–4 and `report.md`.

Make sure the AI-deck is associated with your laptop hotspot (check `iw dev wlp2s0 station dump` and `ping -c 3 aideck.local` — or pass `--host <aideck_ip>` if mDNS is not resolving).

## Step 0 — Calibrate Himax Intrinsics `K`

1. Print a `9×6` inner-corner checkerboard and measure its square side length in mm.
2. Stream ~25–30 `160×160` frames at varied distances and tilt angles:
   ```bash
   python scripts/capture_session.py --mode calib --host aideck.local --board-cols 9 --board-rows 6 --target-frames 30 --preview
   ```
3. Solve `K` and `dist`:
   ```bash
   python scripts/calibrate_camera.py --images data/calib_<timestamp>/frames_raw --cols 9 --rows 6 --square-mm 25.0 --out calibration/himax_160x160.yaml
   ```

## Part A — Static Tape-Measured Check (7 Spots + `±45°` Turns)

Keep the Crazyflie stationary, level, props off (~0.8 m height). The guided wizard steps through `(1.0, 0)`, `(1.5, 0)`, `(2.0, -0.5)`, `(2.0, 0)`, `(2.0, +0.5)`, `(2.5, 0)`, `(3.0, 0)` and `±45°` turns at `(2.0, 0)`, saving PNGs, lag-aligned GAP8 predictions, ICMP ping, `iw` RSSI/bitrate/retries, and `ss` TCP RTT:

```bash
python scripts/capture_session.py --mode static --guided-part-a --host aideck.local
```

## Part B — Dynamic Walking Stress Test + Elevated Webcam GT

Record each ~30 s clip with simultaneous 1080p webcam capture (`/dev/video0`):

```bash
python scripts/capture_session.py --mode dynamic --label clip1_calm --duration 32 --host aideck.local --webcam /dev/video0
python scripts/capture_session.py --mode dynamic --label clip2_range_speed --duration 32 --host aideck.local --webcam /dev/video0
python scripts/capture_session.py --mode dynamic --label clip3_hard_clutter --duration 32 --host aideck.local --webcam /dev/video0
```

Compute floor homography from 4 taped floor corners and extract `YOLOv8-Pose` ankle-midpoint GT:

```bash
python scripts/extract_webcam_gt.py homography --video data/part_b/clip1_calm/webcam.mp4 --world-points "1.0,-0.8;3.2,-0.8;3.2,0.8;1.0,0.8" --out calibration/homography.json
for clip in clip1_calm clip2_range_speed clip3_hard_clutter; do
  python scripts/extract_webcam_gt.py extract --session-dir data/part_b/$clip --homography calibration/homography.json
done
```

## Offline Server Inference & Diagnostic Report

Run `MeTRAbs` on both `full` (`160×160`) and `crop` (`160×96`) across Part A and Part B:

```bash
python scripts/run_server_eval.py --sessions-root data/part_a_<timestamp> --backend metrabs --model-path models/metrabs_mob3l_y4t --calib calibration/himax_160x160.yaml --variants full crop
python scripts/run_server_eval.py --sessions-root data/part_b --backend metrabs --model-path models/metrabs_mob3l_y4t --calib calibration/himax_160x160.yaml --variants full crop
```

Generate all 4 diagnostics, empirical $R_{\text{loc}}$ / $R_{\text{srv}}$, Wi-Fi summary, and Go/Yellow/Red decision:

```bash
python scripts/analyze_experiment.py --part-a-dir data/part_a_<timestamp> --part-b-dir data/part_b --variant full --out-dir results/report_full
python scripts/analyze_experiment.py --part-a-dir data/part_a_<timestamp> --part-b-dir data/part_b --variant crop --out-dir results/report_crop
```

If pretrained RGB models hit a **YELLOW LIGHT**, train the ResNet-18 fallback and re-evaluate on the exact same saved frames:

```bash
python scripts/train_resnet18_fallback.py --pickle /path/to/160x96OthersTrainsetAug.pickle --static-dir data/part_a_<timestamp> --out models/resnet18_fallback.pt
python scripts/run_server_eval.py --sessions-root data/part_b --backend resnet18 --model-path models/resnet18_fallback.pt --variants crop
```
