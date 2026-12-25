# Autonomous Person-Following Nano-Drone with STnet Selective Offloading on Crazyflie 2.1

A 27-gram drone that finds a person with its own camera and follows them in real time. A single unified neural network called **STnet** runs onboard the drone at 30 frames per second, predicts where the person is, and decides frame by frame whether to trust itself or ask my laptop's NPU for a sharper measurement over Wi-Fi. When the laptop replies over Crazyradio, the drone rewinds its onboard Kalman Filter, drops the accurate answer into the past frame it came from, and replays the motion forward to the present without ever stalling the flight loop.

## Core concepts implemented :

- Single unified onboard CNN + RL policy network (`STnet`, 310,230 parameters) on a 9-core RISC-V SoC
- 8-bit quantized CNN deployment (DORY `.hex` + C99 runtime) split across the GAP8 Cluster and Fabric Controller
- Selective frame offloading driven by a Double DQN reinforcement learning policy
- Zero-hardcoded per-frame hardware delay modeling (Wi-Fi TX + ping RTT + NPU inference latency)
- Onboard 2D constant-velocity Kalman Filter with a 16-frame ring buffer for rewind-and-replay fusion
- Intel NPU acceleration via OpenVINO (`YOLOv8s-pose` + `MeTRAbs`) with zero TensorFlow dependency at runtime
- Unidirectional CPX Wi-Fi streaming (leaving NINA-W102 stock) paired with Crazyradio PA AppChannel return
- Single-task 50 Hz STM32 flight controller with EMA filtering, hard velocity/yaw clamps, and slew limiting
- Live browser dashboard marking both Server (NPU) and Online (GAP8) poses on the camera frame and 2D radar
- Clean 5-step training pipeline using raw detections only (no interpolated or smoothed labels)

## What the system does

Think of the drone as a pilot with **good reflexes** and the laptop as a **sharp-eyed spotter** across the room. Here is what happens from the moment the camera snaps a photo, in plain English :

1. **The camera snaps a photo.** The tiny grayscale camera on the AI-deck captures a 160x160 frame, 30 times a second.
2. **STnet looks at the photo plus 7 context clues.** In one forward pass, `STnet` reads the top 160x96 strip along with 7 numbers from memory : where the person was on the previous frame, where the smooth tracker thinks they are right now, how long it has been since the laptop last helped, whether a request is already in flight, and how fast the last Wi-Fi round-trip was.
3. **STnet gives two answers at once.** It outputs a position `(x, y)` and a binary decision (`0` = keep onboard, `1` = offload this frame to the laptop).
4. **The drone flies immediately and never waits on Wi-Fi.** The onboard Kalman Filter (`kalman 2`) blends the onboard `(x, y)` with the person's motion, writes that frame into a short **16-frame notepad** (ring buffer), and sends the smoothed position straight over UART1 to the STM32 flight controller at 30 Hz.
5. **If `action == 0` ("I've got this") :** Nothing goes over Wi-Fi. The drone saves bandwidth and moves on to the next frame.
6. **If `action == 1` ("Ask the laptop") :** GAP8 drops the full 160x160 frame into an async Wi-Fi outbox and immediately moves on to the next camera frame. My laptop receives it over TCP, runs `YOLOv8s-pose + MeTRAbs` on the Intel NPU, draws both the **amber Online (GAP8)** and **green Server (NPU)** markers on the live dashboard, and sends the accurate `(x, y)` back over Crazyradio PA.
7. **The drone catches up (rewind and replay).** By the time the laptop's answer lands ~1 to 2 frames later, the drone has already moved forward. GAP8 finds the exact frame that was sent inside its 16-frame ring buffer, swaps in the laptop's low-noise position, and replays all the intermediate frames forward to "now" so the track snaps cleanly into place without lag.

## Hardware

- **Crazyflie 2.1** : Base 27-gram quadcopter. Runs the flight controller on an **STM32F405** and the 2.4 GHz radio on an **NRF51822**.
- **AI-deck 1.1** : Vision add-on board with three chips :
  - **GAP8** : 9-core RISC-V processor (1 Fabric Controller core + 8-core Cluster) with 512 KB of L2 memory and HyperFlash/HyperRAM. This runs `STnet` and the 16-frame Kalman Filter.
  - **Himax HM01B0** : Ultra-low-power grayscale camera running at 30 Hz in 160x160 half-mode with hardware Auto-Exposure (`HIMAX_AE=1`).
  - **NINA-W102** : ESP32 Wi-Fi module running **stock unmodified firmware**. Used strictly to stream offloaded frames from GAP8 to my laptop hotspot.
- **Crazyradio PA** : USB 2.4 GHz dongle used to send the 12-byte server pose replies back to the drone, receive telemetry, tune tracking parameters live, and trigger takeoff/land/E-STOP.
- **Olimex ARM-USB-TINY-H** : JTAG programmer for flashing the GAP8.
- **Laptop (Offload Server)** : Intel Core Ultra 5 125H with **Intel NPU 3720** (`/dev/accel/accel0`), Intel Arc iGPU (`/dev/dri/renderD128`), and `openvino==2026.5.1` + `linux-npu-driver`.

## System Architecture

Four processors cooperate in a closed loop, and the design rule is simple : **nothing on the slow wireless link can ever block the 30 Hz camera loop or the 50 Hz flight loop.**

```text
  Himax HM01B0 (160x160 grayscale, 30 Hz)
          |
          v
  +----------------------------------------------------------+
  | GAP8 (AI-deck)                                           |
  |  - 8-core Cluster : INT8 DORY CNN (160x96 -> x,u,z,phi)  |
  |                     + layer7 sum tap (128 ch)            |
  |  - Fabric Ctrl    : vis_proj (128->16) + policy_head     |
  |                     (25->64->32->2) + kalman 2 ring (16) |
  +----+-----------------------------------------+-----------+
       | UART1 (115200 baud)                     | async CPX SPI -> NINA Wi-Fi
       | 24 B !INF (30 Hz)                       | 160x160 frame (only if action==1)
       | <--- 20 B !SRV + CRC32 (priority)       | unidirectional TCP :5000
       | <--- 40 B !STA + CRC32 (25 Hz)          v
       v                                +--------------------+
  +---------------------------+         | Laptop Server      |
  | STM32F405 (Crazyflie)     |         | Intel NPU 3720     |
  |  - Single 50 Hz appMain   | <-------+ YOLOv8s-pose +     |
  |  - EMA + P + hard clamps  | 12 B    | MeTRAbs (OpenVINO) |
  |  - 5-state FSM (hoverZ)   | Radio   | Web UI (:8080)     |
  +---------------------------+ AppCh   +--------------------+
```

### Wire protocol (byte-for-byte across Python, STM32, and GAP8)

| Link | Packet | Size | Contents |
|---|---|---:|---|
| GAP8 -> STM32 (UART1) | `!INF` (`\x90\x19\x08\x32`) | 24 B | `header[4], stm32_timestamp, x, y, z, phi` (filtered KF pose; `z=0.0`, `phi=did_offload`) |
| GAP8 -> Laptop (Wi-Fi TCP :5000) | CPX Streamer | 25,748 B | Full 160x160 uint8 frame + `frame_id` + metadata (no CPX reply ever sent back to NINA) |
| Laptop -> STM32 (Crazyradio AppChannel) | `srv_app_pkt_t` | 12 B | `<HBBff` : `frame_id, detected, reserved, srv_x, srv_y` |
| STM32 -> GAP8 (UART1 DMA) | `!SRV` | 20 B | `header[4], frame_id, detected, reserved, srv_x, srv_y, crc32` (priority TX) |
| STM32 -> GAP8 (UART1 DMA) | `!STA` | 40 B | `header[4], timestamp, x,y,z, vx,vy,vz, ax,ay,az, quat, rates, crc32` (25 Hz) |

Why route the server reply back over Crazyradio instead of Wi-Fi? Because stock NINA Wi-Fi firmware handles one-way TCP streaming reliably (`udp_send=False`), whereas bidirectional CPX replies stalled the link. Returning 12 bytes over the already-connected Crazyradio PA keeps NINA 100% untouched.

## The Network (STnet)

On the drone there is **only one single neural network** : `UnifiedSTNet` (`arch="gap_fusion"`, **310,230 parameters total**), saved at `models/STnet.pt` and exported to `firmware/gap8_streamer/networks/stnet_gap8/`.

### Input tensor

- **Shape** : `1 x 96 x 160` (`C x H x W` — **15,360 elements**, `NETWORK_INPUT_COUNT = 15360`)
- **Type and range** : `uint8_t`, raw `[0, 255]` grayscale values (no mean/std normalization)
- **Framing** : The camera produces 160x160, and the CNN consumes only the **top 96 rows** (`160x96`). When `STnet` decides to offload, it sends the full **160x160** frame to the laptop so the server sees the wider vertical field of view.

### CNN backbone (runs in INT8 on the 8-core GAP8 Cluster)

The backbone has 299,844 parameters and compiles to **311,088 bytes** of INT8 weights across 9 DORY layers :

| DORY Layer | Operation | Output Shape (C x H x W) | Weights (bytes) |
|---|---|---|---:|
| `layer0_BNReluConvolution` | Conv 5x5, s=2, p=2, 1->32 + BN + ReLU | 32 x 48 x 80 | 1,312 |
| `layer1_Pooling` | MaxPool 2x2, s=2 | 32 x 24 x 40 | 0 |
| `layer2_BNReluConvolution` | Conv 3x3, s=2, p=1, 32->32 + BN + ReLU | 32 x 12 x 20 | 9,728 |
| `layer3_BNReluConvolution` | Conv 3x3, s=1, p=1, 32->32 + BN + ReLU | 32 x 12 x 20 | 9,728 |
| `layer4_BNReluConvolution` | Conv 3x3, s=2, p=1, 32->64 + BN + ReLU | 64 x 6 x 10 | 19,456 |
| `layer5_BNReluConvolution` | Conv 3x3, s=1, p=1, 64->64 + BN + ReLU | 64 x 6 x 10 | 37,888 |
| `layer6_BNReluConvolution` | Conv 3x3, s=2, p=1, 64->128 + BN + ReLU | 128 x 3 x 5 | 75,776 |
| `layer7_BNReluConvolution` | Conv 3x3, s=1, p=1, 128->128 + BN + ReLU | 128 x 3 x 5 | 149,504 |
| `layer8_FullyConnected` | Linear 1920 -> 4 | 4 | 7,696 |

The final linear layer uses the pinhole-coupled `unorm` head mode :

| Raw Output | Meaning |
|---|---|
| `x` | Forward distance to the person, in metres |
| `u_norm` | Normalized horizontal ray (`y = -u_norm * x`, positive `y` is left) |
| `z` | Vertical height relative to the drone, in metres (active during training, ignored by altitude controller) |
| `phi` | Person facing angle, in radians |

All four outputs stay active after training, with per-channel INT8 dequantization scales `network_out_eps = [2.54e-6, 3.96e-6, 2.50e-6, 3.27e-6]` and `STNET_ACT7_SCALE = 6.9228e-4`.

### The 7 extra inputs (`prior7`) and the policy branch

Besides the 160x96 image, `STnet` takes **7 scalar context values** known before the current frame runs :

| Index | Name | Range / Clamp | Meaning |
|---:|---|---|---|
| 0 | `prev_x` | metres | Previous frame's onboard CNN forward distance |
| 1 | `prev_y` | metres | Previous frame's onboard CNN lateral offset |
| 2 | `kf_x` | metres | Current `kalman 2` forward estimate before frame `t` |
| 3 | `kf_y` | metres | Current `kalman 2` lateral estimate before frame `t` |
| 4 | `age_s` | `[0.0, 2.0]` s | Seconds since the last server pose was fused into the KF |
| 5 | `busy` | `{0.0, 1.0}` | `1.0` if an offload reply is already in flight (500 ms timeout) |
| 6 | `last_rtt_s` | `[0.0, 0.5]` s | Measured round-trip time of the most recent server reply |

### How the single network splits across GAP8's Cluster and Fabric Controller

In PyTorch, `UnifiedSTNet` is one graph. On GAP8, DORY runs the heavy INT8 convolutions on the 8-core Cluster, and `stnet_step()` on the Fabric Controller (FC) finishes the last 4 tiny linear layers (10,386 parameters) in float32 :

1. **Layer 7 visual tap (Cluster Core 0, integer-only)** : Right after `layer7_BNReluConvolution` outputs the `3 x 5 x 128` HWC UINT8 feature map, `stnet_capture_layer7()` sums each channel across the 15 spatial cells into `uint16_t stnet_l7_sum[128]`.
2. **Visual projection (FC float32)** : `stnet_compute_vis_feat()` multiplies by `STNET_ACT7_SCALE / 15.0` and runs `Linear(128 -> 16) + ReLU` (`vis_proj`, 2,064 params).
3. **State assembly (FC float32)** : Combines the decoded `(x, y)` with `prior7` to build the 9-dim state vector :
   `state9 = [x, y, x - prev_x, y - prev_y, kf_x - x, kf_y - y, age_s, busy, last_rtt_s]`
4. **Policy MLP (FC float32)** : Concatenates `[state9 (9), vis16 (16)]` -> 25 dims, then runs `Linear(25 -> 64) + ReLU -> Linear(64 -> 32) + ReLU -> Linear(32 -> 2)` (`policy_head`, 8,322 params). Returns `action = (q[1] > q[0]) ? 1 : 0`.

Why split it this way? Scalar values like `busy`, `age_s`, and `last_rtt_s` change every frame on the FC. Keeping the 4 small linear layers in C float32 matches the PyTorch graph mathematically without forcing DORY to tile and quantize scalar priors alongside an image.

## The Server Model (Intel NPU)

When `STnet` offloads a frame, the laptop runs `MetrabsOvRunner` (`src/offload/models/metrabs_ov_runner.py`), which has zero TensorFlow runtime dependency :

- **Detector (Stage 1A)** : `YOLOv8s-pose` exported to OpenVINO IR at `192x192` for a fast single pass, falling back to multi-scale `(192, 288)` horizontal flip-TTA on hard frames.
- **3D Pose Estimator** : `MeTRAbs-Mob3L` (`models/metrabs_mob3l_y4t_ov/metrabs_cnn.xml`) on a perspective-warped 256x256 crop around the detected person, followed by exact NumPy absolute 3D reconstruction (`reconstruct_abs`, max diff `0.0005 mm` vs TensorFlow).
- **Temporal ROI Bridge (Stage 1C)** : Short-horizon causal box reuse (up to 8 missed frames) gated by `0.65 m` motion consistency and strict anatomy checks.

Measured end-to-end `YOLOv8s-pose + MeTRAbs` latency across 300 frames :

| Backend | Median | P95 | P99 |
|---|---:|---:|---:|
| Old TensorFlow CPU (logs) | 85.77 ms | 151.30 ms | 291.09 ms |
| OpenVINO CPU | 52.17 ms | 76.81 ms | 88.15 ms |
| OpenVINO GPU (Intel Arc) | 35.68 ms | 57.01 ms | 81.76 ms |
| **OpenVINO NPU (Intel 3720)** | **20.56 ms** | **26.08 ms** | **28.47 ms** |

## Onboard Kalman Filter with Rewind and Replay

Both the Python RL simulator (`SimpleKF2D` in `src/offload/rl/env.py`) and the GAP8 C runtime (`stnet_runtime.h`) run the exact same decoupled 2D constant-velocity Kalman Filter (`x, y, vx, vy`) :

- Onboard measurement noise : `R_GAP8 = 0.012`
- Server measurement noise : `R_SRV = 0.0025` (4.8x lower variance than onboard)
- Velocity process noise : `Q_VV = 16.0`
- Timestamp step clamp : `dt ∈ [0.001, 0.50] s`
- Ring buffer length : **`STNET_KF_RING_LEN = 16`** frames

On every frame `t` :
1. Predict `x` and `y` forward by `dt`.
2. Save the **pre-update** KF state, `frame_id`, `dt`, and onboard `(gx, gy)` into the 16-frame ring buffer.
3. Update with the onboard measurement using `R_GAP8 = 0.012`.

When a server reply `!SRV` arrives later for an earlier frame `src_frame_id` :
1. Update `last_rtt_s` (clamped to `[0, 0.5] s`) and clear `busy`.
2. Search the 16-frame ring buffer for `src_frame_id`.
3. **If it fell out of the 16-frame buffer, discard it.** Never fuse a stale measurement into the present frame.
4. Otherwise, rewind the KF to the saved pre-update state at `src_frame_id`, update with `(srv_x, srv_y)` using `R_SRV = 0.0025`, and replay every intermediate frame `src_frame_id + 1 ... t` using the logged `dt` and `(gx, gy)`.

The unit test `test_kalman2_rewind_and_replay_matches_zero_delay` verifies that delayed rewind-and-replay matches an instant zero-delay server update to `1e-12` precision.

## Reinforcement Learning Policy (Double DQN)

### Why this is sequential RL and not a simple threshold

If each frame were independent, you could just offload whenever the image looked blurry. It is not independent because of the **Kalman Filter**. One offload injects a low-noise `(x, y)` measurement after network and inference delay, and the KF carries that correction forward for ~10 to 20 frames. Offloading again while a request is already in flight wastes bandwidth (`busy == 1`). So the policy has to reason about future tracking error across time.

### MDP formulation

- **State (9-dim, exact match to GAP8 `stnet_runtime.h`)** :
  `s_t = [gx, gy, dx, dy, innov_x, innov_y, age_s, busy, last_rtt_s]`
- **Actions (2)** :
  - `0` : keep the onboard estimate only
  - `1` : offload the full 160x160 frame to the laptop NPU
- **Reward function** :

  $$r_t = -e_t - \lambda \cdot \mathbb{1}[\text{did\_offload}_t]$$

  where $e_t = \sqrt{(\hat{x}_{\text{KF},t} - \text{srv}_{x,t})^2 + (\hat{y}_{\text{KF},t} - \text{srv}_{y,t})^2}$ is the instantaneous Euclidean error against the **raw, unmodified** MeTRAbs detection, and $\lambda = 0.10$ is the bandwidth cost paid only when an offload actually fires (`action == 1` and not `busy`). In plain English : *every metre of tracking error hurts by -1, and every frame you send over Wi-Fi costs -0.10 — so only ask the laptop when it saves more than 10 cm of future error.*

### Real per-frame delay model (zero hardcoded latency)

Earlier experiments used a fixed `75 ms` delay or synthetic `Uniform(0.8, 3.0)` jitter. The clean pipeline computes every frame's real delay directly from its logged telemetry with **zero hardcoded constants** :

$$d_t = \frac{\text{frame\_bytes}_t \times 8}{\text{wifi\_rx\_bitrate\_mbps}_t \times 10^6} + \frac{\text{wifi\_ping\_ms}_t}{1000} + \frac{\text{srv\_infer\_ms}_t}{1000}$$

Across the 9 captured clips, measured medians sit at **22.4 to 35.3 ms** (`tx ≈ 2.8–3.9 ms`, `ping ≈ 1.4–3.1 ms`, `npu ≈ 16.0–29.7 ms`, P95 `36.7–56.1 ms`, worst spikes up to `340 ms`).

### Double DQN hyperparameters (`src/offload/rl/dqn.py`)

- **Network** : `9 -> 64 (ReLU) -> 64 (ReLU) -> 2`
- **Algorithm** : Double DQN (online network picks the best next action, target network evaluates it to avoid overestimation bias)
- **Training** : 60 episodes cycling over all 8 clean training clips (15,345 frames), `train_freq = 8` (~14,400 stationary gradient updates)
- **Optimizer & loss** : Adam (`lr = 5e-4`), Huber (`SmoothL1Loss`), gradient clip `5.0`
- **Discount & cost** : `gamma = 0.90`, `lambda = 0.10`
- **Replay & target net** : capacity `50,000`, batch size `128`, target sync every `400` grad steps
- **Exploration** : epsilon annealed exponentially from `1.0 -> 0.05` over 70% of total gradient steps
- **Baselines included** : `always_gap8`, `always_offload`, `jump_threshold` (`0.05 m`, `0.10 m`), and `tabular_q` (`src/offload/rl/tabular_q.py`)

## How STnet Was Trained (The 5-Step Clean Pipeline)

I rebuilt the entire training pipeline from scratch so that **no fake labels, no interpolation, and no future-leaking smoothing** ever enter training or evaluation.

### Step 1 : Architecture (`src/offload/models/stnet.py`)
Keep the GAP8-compatible `UnifiedSTNet(arch="gap_fusion", config_name="160x32", head_mode="unorm", n_actions=2, prior_dim=7)` architecture (`310,230` params).

### Step 2 : Train fresh backbone from random init (`scripts/train_stnet_backbone.py`)
- Trained from scratch (`init_from=None`) **only** on official IDSIA MoCap ground truth (`160x96OthersTrainsetAug.pickle`, **26,230 frames** after dropping `x_gt < 0.30 m`; 80/20 split : 20,984 train / 5,246 val). Zero indoor drone clips or server pseudo-labels touched the backbone.
- Full 4-DoF + `u_norm` L1 loss with paired appearance-only clothing invariance (`PairedClothingDataset`, `apply_clothing_invariant_v2` on two views sharing identical flip/shift/pinhole-zoom geometry) :

$$\mathcal{L}_{\text{backbone}} = \|x_1 - x_{\text{gt}}\|_1 + \|u_1 - u_{\text{gt}}\|_1 + \|y_1 - y_{\text{gt}}\|_1 + \|z_1 - z_{\text{gt}}\|_1 + \|\phi_1 - \phi_{\text{gt}}\|_1 + 0.30 \sum_{k \in \{x,u,y,z,\phi\}} \|k_2 - k_1\|_1$$

- Trained with `lr = 1e-3`, early-stop patience 10 on val `MAE_xy`. Best checkpoint : **epoch 77 / 87**, saved to `models/stnet_backbone.pt`.

### Step 3 : Raw NPU server labeling (`results/raw_labels/`)
- Ran all **9 captured clips** (`25,652` raw frames) through OpenVINO NPU `MeTRAbs` (`results/raw_labels/*/raw_metrabs_labels.csv`).
- **Hard-dropped every frame with `srv_detected != 1` or non-finite `(srv_x, srv_y)`** : 2,975 frames dropped (including 2,640 of 3,737 dark `AE=0` frames on `striped_full_seleves`), leaving **22,677 real detected frames**. Zero interpolation, zero rolling median, zero smoothing.
- Split chronologically per clip (80% train / 15-frame guard / 20% `test20`) across 8 clips (`qplain black`, `qwhite full selves`, `selves`, `part_a/smoke_test`, `part_b/clip1_calm`, `part_b/clip2_range_speed`, `part_b/clip3_hard_clutter`, `striped_full_seleves`), while holding `ae1_session/test set` (**3,469 kept frames**) 100% unseen.

### Step 4 : Stationary Double DQN + action labels (`scripts/train_rl_offload.py`)
- Ran the frozen `stnet_backbone.pt` once over all 22,677 clean frames to get exact `(onb_x, onb_y)`.
- Trained the 9-dim Double DQN in the stationary `OffloadEnv` (real delays, 16-frame KF2 ring buffer, stale discard, raw `srv_x, srv_y` reward).
- Rolled out the greedy policy to write exact `(prior7, srv_x, srv_y, action_label)` CSVs : `15,345` train / `3,711` `test20` / `3,467` unseen.

### Step 5 : Frozen-backbone STnet distillation (`scripts/sweep_unified_stnet.py --freeze-backbone`)
- Loaded `models/stnet_backbone.pt` into `UnifiedSTNet(gap_fusion)` and **froze every single CNN weight and BatchNorm stat** (`299,844` params locked, `model.backbone.eval()`, verified bit-exact with `torch.equal` after training).
- Trained **only** `vis_proj + policy_head` (`10,386` params) for 20 epochs (`Adam lr = 1e-3`, batch `64`, 90/10 per-clip train/val with 15-frame guard, best epoch **19 / 20**) using Cross-Entropy imitation + appearance-only clothing consistency (zero geometric flip/shift/zoom so `prior7`, `(srv_x, srv_y)`, and `action_label` stay aligned) :

$$\mathcal{L}_{\text{Step5}} = \operatorname{CE}(\mathbf{z}_1, a_{\text{RL}}^*) + 0.30\,\mathcal{L}_{\text{Huber}}^{\beta=0.10}(\mathbf{z}_2, \mathbf{z}_1)$$

- Saved final model to `models/STnet.pt` and exported INT8 DORY `.hex` + C99 weights/runtime to `firmware/gap8_streamer/networks/stnet_gap8/` (`max_abs_diff_vs_fp32 = 0.02475 m`).

## Control Law (STM32)

The STM32 flight controller (`firmware/stm32_tracking/src/tracking_min3d.c`) builds out-of-tree against `vendor/crazyflie-firmware` (`9ea01cd`, Kbuild OOT) as a **single 50 Hz FreeRTOS task** with zero extra tasks, DMA-safe static SRAM buffers (never CCM stack), and zero `consolePutchar` flooding :

- **EMA smoothing** : `xF += alpha * (x - xF)`, `yF += alpha * (y - yF)` (`alpha = 0.30`)
- **Horizontal velocity + slew limit** : `vx = slew(clamp(distKp * (xF - desiredDist), velMax))`, `vy = slew(clamp(latKp * yF, velMax))`
- **Yaw rate** : `bearing = atan2f(yF, fmaxf(xF, bearFloor))`, `yawCmd = clamp(yawKp * bearing, yawMax)`
- **Altitude** : fixed to `hoverZ` (`inf_z` is logged only, never sent to motors)
- **Flight state machine** : `IDLE -> TAKEOFF -> TRACK -> LAND -> STOP -> IDLE`, controlled by `track.enable` (`1` = takeoff & track, `0` = land). If `!INF` goes stale for more than **250 ms**, velocities slew smoothly to zero while the drone keeps hovering.

| Parameter | Default | Meaning |
|---|---|---|
| `hoverZ` | 0.80 m | Fixed flight altitude |
| `alpha` | 0.30 | EMA smoothing factor |
| `desiredDist` | 1.50 m | Distance held from the person |
| `distKp` | 0.60 | Forward proportional gain |
| `latKp` | 0.80 | Lateral proportional gain |
| `velMax` | 0.25 m/s | Hard clamp on both horizontal axes |
| `yawKp` | 30.0 | Yaw proportional gain |
| `yawMax` | 25.0 deg/s | Hard clamp on yaw rate |
| `accelMax` | 0.80 m/s2 | Slew-rate limit (set `0` to disable) |
| `bearFloor` | 0.80 m | Floor on the `atan2` denominator |

## Live Web Dashboard

Running `scripts/run_offload_dashboard.py` launches the NPU offload server, Crazyradio link, async PNG disk writer, and a browser UI at `http://127.0.0.1:8080` :

- **Camera view overlay (`<canvas>`)** : draws raw frames unmodified while overlaying the **green circle + crosshair (`SERVER <x>m`)** for the NPU pose, the **amber diamond + dashed bearing guide (`ONLINE <x>m`)** for the GAP8 `STnet` pose (anchored horizontally because GAP8 sends `z=0.0f`), out-of-FOV edge arrows, and the dashed `GAP8 160x96` crop boundary.
- **Top-down 2D `(X, Y)` radar** : shows the `±43.5°` HFOV cone, 1–4 m range rings, 35-frame fading trails, `ONL` diamond vs `SRV` circle, and the connecting `Δ` error line.
- **Flight controls & live tuning** : Takeoff & Track (`enable=1`), Land (`enable=0`), E-STOP, live parameter setters, battery/altitude/state readouts, offload percentage/Hz, NPU latency, and `Server vs Online Δ`.
- **Standalone OpenCV option** : `scripts/run_offload_server_dashboard.py` mirrors the same markers without needing a browser.

## Results

### 1. Backbone on unseen official IDSIA MoCap (`160x96StrangersTestset`, N = 4,028)

Because `STnet`'s backbone is frozen bit-exact during Step 5, `models/STnet.pt` has zero pose forgetting on unseen people :

| Model | RMSE_xy | MAE_xy | corr_x | corr_y | MAE_z | MAE_phi |
|---|---:|---:|---:|---:|---:|---:|
| `stnet_backbone.pt` / `STnet.pt` (FP32) | **0.3358 m** | **0.2744 m** | **+0.945** | **+0.906** | 0.0684 m | 24.51 deg |

*(Validation split of `160x96OthersTrainsetAug`, N = 5,246 : `RMSE_xy = 0.3343 m`, `MAE_xy = 0.2264 m`, `corr_x = +0.943`, `corr_y = +0.926`.)*

### 2. Closed-loop RL + STnet evaluation (`kalman 2`, 16-frame ring buffer, real per-frame delays, raw MeTRAbs GT)

**`test20` split (8 clips, N = 3,711 RL / 3,695 Step-5 rollout)** :

| Policy | MAE_xy | RMSE_xy | Offload Rate | Mean Reward |
|---|---:|---:|---:|---:|
| `always_gap8` (onboard only) | 0.5274 m | 0.6333 m | 0.0% | -0.5274 |
| `jump_0.10` (heuristic) | 0.2498 m | 0.3646 m | 49.0% | -0.2988 |
| `jump_0.05` (heuristic) | 0.1960 m | 0.3067 m | 71.8% | -0.2678 |
| `dqn_state9` (Step-4 RL teacher) | 0.1932 m | 0.2801 m | 63.1% | -0.2562 |
| **`STnet` (Step-5 unified, `vis16 + state9`)** | **0.1922 m** | **0.2797 m** | **62.7%** | **-0.2549** |
| `always_offload` (upper bound) | 0.1632 m | 0.2560 m | 91.5% | -0.2547 |

**Completely unseen `ae1_session/test set` (N = 3,467 RL / 3,465 Step-5 rollout)** :

| Policy | MAE_xy | RMSE_xy | Offload Rate | Mean Reward |
|---|---:|---:|---:|---:|
| `always_gap8` (onboard only) | 0.8402 m | 1.0770 m | 0.0% | -0.8402 |
| `jump_0.10` (heuristic) | 0.5088 m | 0.7538 m | 29.7% | -0.5385 |
| `jump_0.05` (heuristic) | 0.3897 m | 0.6511 m | 54.4% | -0.4440 |
| `dqn_state9` (Step-4 RL teacher) | 0.3496 m | 0.6094 m | 66.4% | -0.4161 |
| **`STnet` (Step-5 unified, `vis16 + state9`)** | **0.3422 m** | **0.6042 m** | **69.2%** | **-0.4114** |
| `always_offload` (upper bound) | 0.3271 m | 0.6054 m | 84.0% | -0.4111 |

On both held-out splits, the unified `STnet` reaches **93.8% / 91.3% action agreement** with its Double DQN teacher and actually **beats** the state-only teacher in closed-loop KF2 tracking because the 16-dim clothing-invariant `layer7` visual features carry extra cue about when the onboard estimate is uncertain.

### 3. Live hardware verification (`results/live_sessions/session_20261223_150101`)

- **Total camera frames** : `1,546`
- **Frames offloaded** : `400 / 1,546` (**25.87%**, `7.11 Hz`)
- **Radio replies sent** : `382`
- **NPU latency** : **`16.93 ms` median** / `37.67 ms` P95
- **GAP8 `STnet` vs NPU (on offloaded frames)** : MAE `0.3002 m` | RMSE `0.3945 m`
- **Stability** : Zero GAP8 freezes across the full session.

### An honest caveat

Notice that on `test20` and `unseen_testset`, `always_gap8` is ~0.53–0.84 m MAE while on the official `160x96StrangersTestset` it is `0.2744 m` MAE. That is intentional : `stnet_backbone.pt` was never overfit to my indoor clips, so its onboard error against raw indoor MeTRAbs is genuinely higher — which is why the RL policy rationally offloads ~63–69% of frames there (and only ~25.9% in the calmer live session). Also, live `STnet` outputs classification logits for `argmax` rather than exact Bellman Q-values, and the Step-5 evaluation numbers above are FP32 (the INT8 DORY export matches FP32 within `0.02475 m` max abs diff on the golden frame).

## How to recreate this build

### Step 1 : Host environment (Python 3.11 required)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -e ".[all]"
pip install -e ./vendor/nanocockpit/src/client/aideck_cpx_streamer
pytest -q
```

### Step 2 : Datasets and server models (optional if using included `models/STnet.pt`)

```bash
# Official IDSIA MoCap train/test pickles -> data/idsia_mocap/
PYTHONPATH=src .venv/bin/python scripts/download_idsia_data.py

# Server models -> models/ (OpenVINO IR for Intel NPU)
PYTHONPATH=src .venv/bin/python scripts/download_models.py --models metrabs_mob3l_y4t yolov8s-pose
```

### Step 3 : Re-run the 5-step clean training pipeline and DORY export

```bash
# Step 2: fresh random-init backbone on official IDSIA MoCap
PYTHONPATH=src .venv/bin/python scripts/train_stnet_backbone.py \
  --fresh-official \
  --idsia-pickle data/idsia_mocap/160x96OthersTrainsetAug.pickle \
  --idsia-test data/idsia_mocap/160x96StrangersTestset.pickle \
  --out models/stnet_backbone.pt

# Step 3: generate raw NPU MeTRAbs labels (no interpolation or smoothing)
PYTHONPATH=src .venv/bin/python scripts/run_server_eval.py \
  --backend metrabs_ov --ov-device NPU --sessions-root data --variants full

# Step 4: train 9-dim Double DQN on raw detections + real delays + 16-frame KF2
PYTHONPATH=src .venv/bin/python scripts/train_rl_offload.py \
  --clean-pipeline --data-root data --raw-labels-root results/raw_labels \
  --backbone-ckpt models/stnet_backbone.pt --out-dir results/rl_clean

# Step 5: freeze backbone & distill vis_proj + policy_head into STnet.pt
PYTHONPATH=src .venv/bin/python scripts/sweep_unified_stnet.py \
  --data-root data --action-labels-dir results/rl_clean \
  --backbone-ckpt models/stnet_backbone.pt --freeze-backbone \
  --idsia-test data/idsia_mocap/160x96StrangersTestset.pickle \
  --out-model models/STnet.pt --out-dir results/final_stnet_clean

# Export INT8 DORY C/.hex + C99 policy/KF2 runtime
PYTHONPATH=src .venv/bin/python scripts/export_stnet_gap8.py \
  --model-path models/STnet.pt \
  --out-dir firmware/gap8_streamer/networks/stnet_gap8
```

### Step 4 : Build and flash GAP8 (`STnet` + `kalman 2`)

Requires Docker (`registry.gitlab.com/eliacereda/gapsdk:22.04-3.8.1`) and the Olimex ARM-USB-TINY-H JTAG programmer :

```bash
HIMAX_AE=1 ./scripts/build_flash_gap8_streamer.sh build
HIMAX_AE=1 ./scripts/build_flash_gap8_streamer.sh flash
```

### Step 5 : Build and flash STM32 flight controller

Requires `vendor/crazyflie-firmware` (`9ea01cd` with the 3-line `if (!uart1Test()) { uart1Init(115200); }` pre-reset guard in `src/deck/drivers/src/aideck.c`), Docker (`bitcraze/builder:latest`), and Crazyradio PA :

```bash
docker run --rm -v "$(pwd):/work" -w /work/firmware/stm32_tracking \
  bitcraze/builder:latest make -j$(nproc)
.venv/bin/python scripts/flash_stm32.py firmware/stm32_tracking/build/cf2.bin
```

### Step 6 : Run the live offload server + flight dashboard

Make sure the AI-deck is connected to your laptop hotspot (`ping -c 3 aideck.local`), then launch :

```bash
# Browser dashboard (http://127.0.0.1:8080) + Crazyradio flight control
PYTHONPATH=src .venv/bin/python scripts/run_offload_dashboard.py \
  --ov-device NPU --host aideck.local --radio-uri radio://0/80/2M/E7E7E7E7E7

# Standalone OpenCV dashboard (alternative)
PYTHONPATH=src .venv/bin/python scripts/run_offload_server_dashboard.py \
  --ov-device NPU --host aideck.local --radio-uri radio://0/80/2M/E7E7E7E7E7
```

Always do a props-off sign check before flying : move a target closer and further and confirm `track.vx` is positive when far and negative when close.

## Challenges faced

Almost none of these show up in papers, and every single one cost real debugging time.

### Synthesized labels silently corrupted 70.6% of dark frames
Early versions created `ref_x` and `ref_y` by linearly interpolating across missing server detections and smoothing with a 5-frame centered rolling median. On the dark `AE=0` clip `striped_full_seleves`, **2,640 of 3,737 frames (70.6%)** had no detection at all — meaning the RL policy and pose head were being graded against invented straight-line paths that leaked future frames. Dropping every undetected frame and training strictly on raw MeTRAbs outputs fixed it completely.

### Unfrozen joint RL training caused catastrophic pose drift
When I trained the CNN backbone and Double DQN head simultaneously, noisy TD-error gradients on un-augmented indoor frames drifted the conv weights and BatchNorm stats. Pose RMSE on unseen `StrangersTestset` got **4.6 cm worse** than the parent backbone, and the replay buffer went non-stationary (causing policies to collapse to 0.06% offload at epoch 10 before swinging wildly to 95% at epoch 20). Splitting into stationary Step-4 Double DQN + Step-5 frozen-backbone distillation eliminated both bugs.

### GAP8 froze silently after 1–2 minutes
The LED would just stop blinking mid-session. Two bugs were hiding together :
1. With `CAMERA_BUFFERS = 2`, a frame taking longer than 33.3 ms re-entered `camera_callback` concurrently on the shared coroutine context. Serializing a single-instance `inference_task` behind `while (inference_busy) CO_WAIT(&inference_done);` and making UART1 `!INF` TX fire-and-forget stopped the deadlock.
2. `cpx_spi.c` called `pi_gpio_pin_task_add` from interrupt context, which could double-enqueue inside PULP-OS `gpio-v2.c`. Switching to `pi_gpio_callback_add` with a `nina_rtt_task_queued` guard and a bounded 2000 us post-transfer low wait fixed it.

### 503 ms laptop TCP stall dropped most offloads
The vendored `tcp.py` receiver used `if/elif` and returned only one CPX packet per `recv()` call, leaving remaining packets sitting in the Python buffer and adding ~503 ms of artificial delay so 16-frame replies arrived too late. Adding `iter_cpx_tcp_packets()` to drain every complete packet per chunk plus a bounded background PNG writer dropped reply times back to ~3 frames.

### STM32 stabilizer saturation, CCM DMA traps, and `inf_z`
- Calling `consolePutchar` near an interrupt or running oversized legacy NanoCockpit tasks starved the STM32 stabilizer and caused instant flips. Moving to a single 50 Hz Kbuild OOT task (`Flash 29% / RAM 69% / CCM 95%`) solved it.
- On STM32F405, DMA cannot read from CCM stack memory, so `g_srv_msg` and `g_sta_msg` are static aligned buffers in regular SRAM.
- `inf_z` behaves like a nearly constant offset (~+0.33 m), so the controller logs it and nails altitude to `hoverZ`.

## Repository layout

```text
.
├── models/
│   ├── STnet.pt                        # Final unified STnet (310,230 params, frozen backbone)
│   ├── stnet_backbone.pt               # Fresh random-init IDSIA MoCap backbone
│   ├── stnet_backbone_metrics.json     # Step-2 validation & StrangersTestset metrics
│   ├── metrabs_mob3l_y4t_ov/           # OpenVINO IR MeTRAbs (Intel NPU)
│   └── yolov8s-pose_{192,288}_openvino_model/
├── src/offload/
│   ├── models/
│   │   ├── stnet_backbone.py           # 160x32 CNN backbone, QAT & decoding helpers
│   │   ├── stnet.py                    # UnifiedSTNet (gap_fusion / bottleneck / direct_concat)
│   │   ├── dory_export.py              # Pure-Python INT8 DORY C/.hex exporter & emulator
│   │   └── metrabs_ov_runner.py        # OpenVINO NPU/GPU/CPU YOLOv8s-pose + MeTRAbs runner
│   ├── rl/
│   │   ├── env.py                      # OffloadEnv, real delay model, SimpleKF2D (16-frame ring)
│   │   ├── dqn.py                      # DoubleDQNAgent & 9-dim QNetwork
│   │   ├── tabular_q.py                # Discretized Tabular Q warm-up baseline
│   │   └── baselines.py                # always_gap8, always_offload, jump_threshold
│   ├── geometry.py                     # Himax intrinsics, Crazyflie transforms & overlay markers
│   ├── kalman.py                       # 4-axis pose KF & delay/Allan helpers
│   └── radio_monitor.py                # Crazyradio link & telemetry logger
├── firmware/
│   ├── gap8_streamer/                  # GAP8 main.c, cpx_spi.c & networks/stnet_gap8/
│   └── stm32_tracking/                 # Kbuild OOT 50 Hz tracker & UART1/AppChannel bridge
├── scripts/                            # Training, RL, labeling, export, flash & dashboards
├── tests/                              # 51 unit tests (protocol, overlay, KF2, DORY, STnet)
└── vendor/                             # nanocockpit (submodule) + crazyflie-firmware (9ea01cd)
```

## Future Improvements

- **Closed-loop flight benchmarks** : Measure full hovering/following RMSE in flight with motion capture or an external camera across multiple speeds and clothing changes.
- **On-drone INT8 evaluation harness** : Run the exact exported DORY integer graph across the full `test20` and unseen `test set` clips (not just the golden frame check) to quantify INT8 vs FP32 action agreement.
- **Dynamic bandwidth cost (`lambda`)** : Condition the policy on live Wi-Fi congestion or battery voltage instead of a single fixed `lambda = 0.10`.
- **Re-identification after occlusion** : Reuse the `layer7` visual embeddings to re-lock onto the same person when they walk behind an obstacle and reappear.
- **Use `z` properly** : Decide whether to train with reliable height targets on drone footage or drop `z` from the runtime output head altogether.

## What I learned :

- Never trust interpolated or smoothed pseudo-labels — dropping missing detections completely changed how honestly the system behaved
- Freezing a strong backbone and keeping the RL replay buffer stationary beats unstable end-to-end joint updates on small robotics datasets
- Real sim-to-real parity matters : matching the exact 16-frame ring buffer, stale-reply discard rule, and per-frame hardware delays made training transfer cleanly to flight
- Splitting one PyTorch network across an INT8 Cluster and a float32 Fabric Controller keeps DORY simple without sacrificing model expressiveness
- Embedded bugs disguise themselves : a coroutine re-entrancy deadlock looked like a random Wi-Fi drop, and a `tcp.py` `if/elif` looked like slow NPU inference
- Hard clamps and non-blocking DMA paths beat fancy control tuning when a 27-gram drone has to stay in the air

## Credits

Built on [OpenVINO](https://github.com/openvinotoolkit/openvino), [MeTRAbs](https://github.com/isarandi/metrabs), [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics), [IDSIA NanoCockpit](https://github.com/idsia-robotics/nanocockpit), [DORY](https://github.com/pulp-platform/dory), and [crazyflie-firmware](https://github.com/bitcraze/crazyflie-firmware) by Bitcraze.
