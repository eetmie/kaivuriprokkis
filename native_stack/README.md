# Native control + IR camera bench stack

Built on Spark from 2026-10-11 on. The Python stack it replaced is frozen on branch [`python`](https://github.com/eetmie/kaivuriprokkis/tree/python); the few Python files the parity tests still load are in [`../reference/`](../reference/).

This is a working C++17 bench implementation: independent safety/valve service, Pico IMU parser, forward kinematics, and an IR RealSense service with optional same-sensor depth. The control and camera services have no inference runtime, ROS, IK/PID, Jacobian/SVD, video encoder, or GPU context. A separate hardware-free IK/PID preview exercises randomized data-collection commands. An optional separate C++ TensorRT process runs the validated OpenPI pi0.5 LIBERO policy for bench measurements. Python monitoring tools use the standard library.

Layout: `src/`, `include/` the C++ services; `ros2/` the robot's ROS side (`run_robot.sh` starts the whole stack,
[README](ros2/README.md)); `heightmaps/` the height map (`excavator_map.hpp`, live and offline,
[README](heightmaps/README.md)); `tools/` the Python tools ([index](tools/README.md)); `config/` algorithm settings
shared with replay and the sim; `notes/` ([index](notes/README.md)). Machine settings (cameras, ROS domains and
rates, control and servo configs) are the profile in `../configuration_files/profiles/jetson/`.

| Component | Current behavior |
| --- | --- |
| `kaivuri-control` | Configurable loop (100 Hz default); disarmed boot; one command owner; deadman/lease/IMU/deadline checks; direct Linux I2C PWM; complete per-tick FK/IMU snapshot |
| `kaivuri-camera` | One or two explicitly selected cameras; one IR1 or IR2 Y8 stream per camera; native timestamp metadata; latest frame in mapped memory; optional `--depth SERIAL` Z16 from the camera ASIC (`SERIAL-depth.frame` + calibration JSON) and `--depth-log DIR` zstd snapshots |
| `kaivuri-inference` | Optional OpenPI pi0.5 TensorRT + CUDA graph: LIBERO (AOT) bench, or the fine-tuned `pi05_openpi_state` bundle (native engines, joint-angle prompt per step); fixture parity gate; two fresh IR inputs; actions recorded, or sent as drive plans only with `--live` ([notes](notes/PI05_FINETUNE.md#runtime-branch-featpi05-finetune-runtime)) |
| `tools/vla_live.py` | One live runner for the VLA fine-tunes, picked by the bundle: GR00T N1.7 (`vla_groot.py`, jetson-orin-nano-vla engines) and pi0.5 (`vla_pi05.py` over `libkaivuri_pi05_runtime.so`, the same C++ runtime as `kaivuri-inference`). Fixture gate at every load, coherent dual-IR + IMU observations, timed plans, gamepad A/X/B/D-pad, typed prompts, GR00T RTC and frame history ([runbook](notes/VLA_LIVE.md)) |
| `tools/ppo_live.py` | The trained PPO arm controller (Isaac-hydraulic-actuator) through `kaivuri-control`: bucket-edge circle and gamepad edge control, NumPy only, bundle verified against its training reference at every load ([below](#ppo-arm-controller)) |
| `kaivuri-record` | C++ gamepad teleoperation, bounded dual-IR Y8 episode spool and full FK/IMU/action snapshots; offline LeRobot v3 export |
| `kaivuri-mlp-collect` | Separate 100 Hz actuator collector: manual/excitation control, direct PWM, every accepted raw IMU packet and bounded asynchronous CSV writer |
| `kaivuri-pid-collect` | Independent 100 Hz randomized IK/PID collector, guarded arm commands, manual takeover and committed PID sidecars; initial powered acceptance pending |
| `kaivuri-policy-collect` | The trained valve controller with the same recorder: sticks, circles and lines, PID for comparison ([how to drive](notes/POLICY_COLLECTION.md)) |
| `tools/client.py` | Status, disarm, emergency stop, bounded bench exercise; reusable IPC client for later TRT integration |
| `tools/frame_reader.py` | Coherent Y8 snapshot through the native C ABI; rejects stale frames |
| `tools/measure.py` | Per-process RSS, PSS, swap, CPU; no model or hardware imports |
| `tools/imu_audit.py` | IMU chain audit from recorded sessions: hinge axes, relative roll, angle gain/lag, cabin rocking, with bootstrap intervals |
| `tools/sidecam_tags.py`, `tools/sidecam_audit.py` | Calibration-only side camera with AprilTags: joint angles, pin-to-pin lengths, slew and ground-touch FK checks ([method and results](notes/IMU_FK_NOTES.md#side-camera-2026-10-21-imu-align-001-gentle-imu-align-002-aggressive)) |
| `tools/fusion_replay.py` | Offline replay of the Pico's Fusion AHRS over recorded gyro/accel to compare settings before reflashing |
| `tools/policy_probe.py` | Observation-only GR00T scaffold: inspect bundles, capture timestamped temporal IR/state inputs with arbitrary task text, and verify prebuilt AOT engines against their fixture; Python adapter, no actuator output ([runbook](notes/archive/GROOT_INFERENCE_SCAFFOLD.md)) |

The default `kaivuri-control` mode reads real IMUs but **does not open I2C**. `--simulate-imu` gives a completely hardware-free control run. `--live-pwm` enables physical output and refuses simulated IMUs. Slew and tracks also require their own daemon flags. The pump requires an explicit command flag and an armed state.

FK status includes tool XYZ/quaternion, upper-carriage XZ/XYZ/quaternion and bucket pitch, separate slew yaw, every joint pivot XYZ and link quaternion in both frames, local joint rotation quaternions, and firmware/corrected IMU quaternions plus gyro/acceleration. One snapshot is computed per healthy tick, without heap allocation, and reused by status readers. `fk_valid` and IMU timing distinguish valid observations from stale data. See [field names and frame conventions](notes/PROTOCOL.md#kinematic-observation-fields). The base frame is gravity level: the cabin ('base' role) IMU's tilt is applied to the slewed chain (`robot.level_frame`), and `cabin_roll_rad`/`cabin_pitch_rad`/`link_roll_rad` report it. Measured IMU-chain behaviour (cabin ringing, gain/lag, mounting, tipping under load) and the `imu_audit.py` and `sand_height.py` tools: [IMU and FK notes](notes/IMU_FK_NOTES.md). Camera mounts for the height map (`tools/fit_mounts.py`) and the track-end tilt (`tilt_pivot_dist`): [height map calibration](notes/HEIGHT_MAP_CALIBRATION.md).

For a full-stack stress run, add `--control-hz 200 --status-hz 200 --live-pwm` to the bench command below. It keeps control disarmed and logs complete FK/IMU replies to `fk-status.jsonl` while writing neutral PWM, capturing both IR streams and running pi0.5. High-rate observations stream to disk rather than accumulating in RAM. The controller CSV measures FK work separately from whole-tick work; the summary reports achieved status rate and distinct IMU/tick counts. This does not include LeRobot video encoding.

Optional `--rate-hz 2` on the inference executable or bench tool limits inference starts to one per 500 ms. Warm-up remains unrestricted. It sleeps on the host before reading the latest camera frames, then runs inference and records the result immediately; it does not retain an image across the pacing wait. Overruns start one fresh job when ready and schedule the following job from that actual start, so there is no catch-up burst or observation backlog. Shutdown interrupts the wait. CSV reports `rate_wait_ms` and `rate_lateness_ms`, and the inference summary includes the configured rate and work-overrun count. Pacing frees compute time between jobs; resident model weights/buffers remain allocated.

Prediction horizon, execution FPS and inference refresh rate are separate settings. OpenPI's default prediction horizon is 50, but this validated LIBERO bundle exports **10 action rows** with 10 denoising steps. The measured latency belongs to that 10-row export. At a future 30 Hz excavator action rate, 10 rows cover only 333 ms, which is insufficient for continuous execution at the measured latency. A 30–50-row excavator export is a starting point to evaluate: 50 rows span 1.67 s, 2 Hz replanning advances about 15 rows per update, and the current inference delay consumes about 13 additional 30 Hz steps. Longer exports may change inference latency; verify the resulting timing and plan coverage together. Switching chunks requires explicit delay handling and overlapping execution, rather than replaying an old chunk from its first row. Changing prediction horizon requires a new export and quality/performance validation. The inference bench currently publishes no actuator commands and does not implement RTC.

## Episode recording

The native recorder pairs camera `233522073919:2` (rotated 180°) with `141722076647:1`, runs teleoperation independently of its bounded disk writer, and exports committed takes to LeRobot 0.5.1/v3 after capture. See [recording instructions, controls and data fields](notes/RECORDING.md). Capture requires no LeRobot, Torch or Python loop.

`kaivuri-mlp-collect` implements the [native MLP logging plan](notes/archive/MLP_LOGGING_PLAN.md):
100 Hz manual/excitation control, shared calibration/PWM/gamepad modules, direct
live-by-default PWM and asynchronous `drive_log`/`imu_raw`/excitation output.
It is a separate tool from the VLA recorder. See the
[MLP runbook](notes/MLP_RECORDING.md) for build, controls, schema and training
preparation. Old-model MLP driving, circle tests and training remain deferred.
The independent `kaivuri-pid-collect` implements randomized 0.1–3 s pitch/velocity
commands, varied PID frequencies/gains, joint guards and controller sidecars;
see [PID collection](notes/PID_COLLECTION.md). `kaivuri-ik-preview` retains the
hardware-free synthetic preview. Full-reach routing and powered PID acceptance
are pending; see [IK-assisted collection](notes/IK_COLLECTION_PLAN.md).

## Build

Run from this folder. Needed: C++17 compiler, CMake, Git, pkg-config, Python 3, yaml-cpp development package, and libusb development package. The SDK build may also need the distro's OpenSSL development package. On Jetson, rebuild from source locally; Spark binaries and library paths are not a deployment package.

```bash
cd ~/kaivuriprokkis/native_stack

# Core-only build: no camera SDK needed.
cmake -S . -B build-control -DCMAKE_BUILD_TYPE=Release -DBUILD_CAMERA=OFF
cmake --build build-control --parallel 2
ctest --test-dir build-control --output-on-failure

# Full build: pinned beta SDK in .deps/, no system installation or kernel patches.
bash scripts/build_realsense.sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH="$PWD/.deps/realsense-2.58.4"
cmake --build build --parallel 2
ctest --test-dir build --output-on-failure
```

The SDK is [RealSense beta v2.58.4](https://github.com/realsenseai/librealsense/releases/tag/v2.58.4), commit `34d6c778e1134d8505adcd56bb57acbe7598a459`. This build uses RSUSB, disables DDS/CUDA/Python bindings/examples/tools, and installs only under `.deps/realsense-2.58.4`. The script omits upstream's generated `ldconfig` step. Existing camera access permissions are still required.

## OpenPI pi0.5 C++ bench

Tested on `pikkumasi2tb`, Ubuntu 24.04, L4T R39.2.1, CUDA 13.2 and TensorRT 10.16.2.10. The runtime ports the device chain from `jetson-orin-nano-vla/bench/vendor/pi05_trt.py`: refitted layer templates, one shared scratch allocation, device-resident K/V and Euler updates, and the existing serialized AOT attention plugin. It requires CUDA/TensorRT development files and OpenSSL. No Python interpreter, Torch, Triton compiler, or ONNX Runtime participates in the inference loop.

Use the **existing validated bundle and optimized cache built on this board**. The cache's template/engine checksums and each refitted weight checksum are checked. Before opening live input, the executable tests all five full normalized action chunks against the export's FP16 reference (cosine >= 0.99999 and maximum absolute error <= 0.005) and requires exact image preprocessing parity.

```bash
cd ~/kaivuriprokkis/native_stack
VLA_ROOT=/home/joel/vla-clean-install-20261012

# Build-time extraction only; verifies the portable bundle's MANIFEST.sha256.
"$VLA_ROOT/source/.venv-trt/bin/python" tools/prepare_pi05.py \
  --bundle "$VLA_ROOT/bundles/pi05-libero" --out results/pi05-parity-fixtures

cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DBUILD_INFERENCE=ON \
  -DCMAKE_PREFIX_PATH="$PWD/.deps/realsense-2.58.4"
cmake --build build --parallel 2
ctest --test-dir build --output-on-failure

# New output directory per run. Control stays dry and disarmed, with real IMUs.
python3 -B tools/bench_pi05.py --build build \
  --bundle "$VLA_ROOT/bundles/pi05-libero" \
  --cache "$VLA_ROOT/runs/pi05-libero/optimized-cache" \
  --fixtures results/pi05-parity-fixtures \
  --camera 233522073919:1 --camera 141722076647:1 \
  --duration-s 300 --out-dir results/pi05-dual-ir-new
```

Skip fixture preparation when that output directory already exists. `kaivuri-inference --help` describes standalone validation and capture inputs. `kaivuri-camera --list` reports firmware, SDK USB version and physical port; both tested cameras negotiate 5 Gbit/s on paths `2-1.3` and `2-1.4` under the 10 Gbit/s hub. Device enumeration is retained for both streams to avoid reopening an already claimed RSUSB interface.

The bench reports per-stage inference time, start interval variation, oldest camera arrival to completed action chunk, camera arrival intervals and callback counter gaps, RSS/PSS/swap, whole-system memory, CPU usage, and the control loop's wake-up lateness. Optional `kaivuri-control --timing-csv FILE --duration-s SEC` records in preallocated memory and writes only after neutral shutdown. Camera CSV logging can skip rows under load; callback gap counts distinguish that from actual missing frames.

This is an **unfinetuned LIBERO performance demo**. IR gray is replicated into three channels with OpenPI's antialiased resize and centered padding. Prompts use the exported token table; normalized seven-dimensional LIBERO outputs are not excavator valve commands. Fine-tuning must establish the IR view order/orientation, proprioception, action meaning, normalization and training FPS; then export that checkpoint and implement its runtime boundary. The current LIBERO exporter pins a specific public checkpoint, so a custom checkpoint needs an export path adapted to its trained contract. Camera arrival time is measured; exposure-to-host clock mapping and synchronized exposure are not established by this bench.

After the register-level hardware checks, `bench_pi05.py --live-pwm` also completed a 60-second inference run with real 100 Hz neutral I2C writes. It stays disarmed and refuses simulated IMUs. Inference p50/p99 was 425.50/426.98 ms; control wake-up lateness p99/max was 0.070/0.242 ms, and per-tick control work p99 was 1.108 ms. Both camera callback counters had zero gaps/resets. One camera skipped two shared-frame publications (latest-frame writer busy) across capture including model load; the other skipped none. Evidence is in `results/pi05-dual-ir-live-pwm-60s-20261012/`.

### PPO arm controller

`tools/ppo_live.py` runs the valve policy trained in Isaac-hydraulic-actuator (boom, arm and bucket
valves from a bucket-edge twist request; pivot tracking with absolute bucket angle and reference
lookahead). It follows `kaivuri-control`'s status at 100 Hz for the policy's gyro and command
histories, runs the policy at 20 Hz and sends one valve row per tick, so arming, lease, IMU and
deadline faults stay with the controller. Slew and tracks stay neutral.

```bash
python3 -B tools/ppo_live.py check                                         # bundle parity and step time, no devices
python3 -B tools/ppo_live.py run --start-control --live --out results/ppo-circle-new
python3 -B tools/ppo_live.py run --start-control --live --mode gamepad --speed-mm-s 40
```

Circle: 100 mm diameter at 20 mm/s from the current pose, bucket angle held (`--radius-mm`,
`--speed-mm-s`, `--direction`, `--cycles`). Gamepad: the left stick moves the edge target in X/Z and
the triggers turn the bucket (right curls in); released sticks hold the pose. A arms and starts with
pump permission; A or B stops. It stops by itself on tracking error, joint or self-collision margin,
joint rate, missed ticks and any controller fault. Pass `--serial` if the Pico is not `/dev/ttyACM0`.

The bundle in `ppo_bundles/controller_pivot` is the packaged seed-42 pivot controller, exported with
`export_robot_bundle.py native`. Angles and rates come from the raw IMU quaternions and gyros in the
training sensor contract, and the training USD is retargeted to this profile, so the bundle's
geometry is the machine's (pivots and edge agree to 1e-7 m; the bundle's joint limits are the USD's,
up to 4 degrees wider than `ik.joint_limits_relative` before the governor's 3.4 degree margin).
A policy step takes 3 ms on the Orin Nano, other ticks 1 ms. Measured on `pikkumasi2tb` 2026-11-16
with the hydraulics unpowered: both modes arm, command the valves through live PWM and disarm, with
no missed ticks. Powered motion is not yet tested; start with a small slow circle in free space.

### ROS 2

[ros2/README.md](ros2/README.md): read-only bridge onto the Isaac sim's topics (excavator-vla contract), for RViz on another machine.

### Live sand height beside pi0.5

`tools/sand_height_live.py live` reads the cabin camera's shared depth frame and control status (read-only) and keeps `sand_height.py`'s level height map, litres moved and slew correction while inference runs. `replay SESSION` times the same work on a recording. `tools/bench_fullstack.py` runs dry/disarmed control, both IR cameras with depth, pi0.5 without `--live`, and the sand process:

```bash
python3 -B tools/bench_fullstack.py --out results/fullstack-new \
  --bundle ~/bundles/pi05-excavator-smoke9 --cache ~/bundles/pi05-excavator-smoke9.cache \
  --fixtures PREPARED_FIXTURES --calibration SESSION/sand-calibration.json --duration-s 120 \
  --sand-hz 5 --sand-args "--reference live --field none --track-every 5"
```

The slew gyro is zeroed at power-on, so park the machine in its zero pose before boot. A stored calibration's reference map and sand outline are only valid for that zero (`--reference live --field none` builds the tracking map at start, with the machine still, and keeps it for the run only). Between tracker fixes the heading is the gyro plus the last correction.

Depth and arm masking (2026-11-10, `sand-depth-001`, emitter off): the D435 depth bends flat sand into a dome (centre +3–5 mm, corners −4 to −8 mm, the same at every pose). `calibrate` now fits a smooth per-pixel disparity correction on the flat take: planarity p50/p90 on held-out frames 2.2/6.3 → 1.4/3.5 mm, cabin flat residual through FK 2.1/6.8 → 1.4/4.0 mm. The wrist camera's FK residual stays 3.5/10 mm (FK, not depth). The arm is masked with the sim excavator's link meshes (`tools/arm_model.py URDF`, same machine) placed on the FK pivots, margins 2.5/2.5/8 cm (`--arm-margins-m`). On the flat take this removes as many arm points as the old 11 cm capsules but 4× less sand in the wrist camera (0.8 % vs 3.5 %; 0.1 % at 2.5 cm with the post-10-21 FK geometry). Same speed on the board (cabin update 26 ms). The bucket margin is wide because FK places the bucket 2–6 cm off where the cameras see it, varying with pose; recordings made with the 10-21 geometry (arm 0.240, new tip) should allow a tighter one. Fitting the cabin camera against the arm meshes consistently suggests a +4° turn about the slew axis that flat sand cannot see; not applied, to check on the next calibration take.

Close range (2026-11-16, both cameras on fairly flat sand, emitter off, 640x480): the wrist camera sat 24–28 cm
from the sand and the cabin camera 28–68 cm. Passive stereo already fills the sand completely there; the holes are
the left image band (as wide as the disparity, ~80 px at 25 cm) and anything nearer than 153 mm. Two camera options
help, both written on every start so nothing leaks between tools:

| Setting | Effect measured |
|---|---|
| `--depth-units-um 100` (recorder: same flag) | Depth steps 1 mm → 0.1 mm: the terraces on near sand go away, per-pixel temporal noise 0.36 → 0.22 mm (wrist), 0.76 → 0.71 mm (cabin). Z16 then ends at 6.5 m. `depth_scale_m` in the depth JSON carries it; `sand_height.py` and `view_native.py` read it |
| `--disparity-shift SERIAL:N` (recorder: `--camN-disparity-shift`) | Window 19290/(126+N) to 19290/N mm. Wrist camera: N=25 (128–772 mm) raises fill 0.77 → 0.81, N=50 (110–386 mm) 0.85 and halves the left band; N=75 already cuts sand beyond 257 mm. The fitted plane's distance is the same at every shift (within 1 mm). Leave the cabin camera at 0: it needs the far range |

The plane residual of this sand (1.4 mm rms wrist, 2.3 mm cabin) is its real relief (tracks, ripples), so it cannot
refit the dome correction above; that still needs a flattened take. The read-only on-chip calibration health check
gave −0.02 (wrist) and +0.14 (cabin), both inside the ±0.25 "good" band, so the factory calibration was left as is.
At this pose the two cameras' sand heights through FK and the 11-10 mounts differ by 7–10 mm (spread p50/p90 3/6 mm),
the known FK-limited wrist residual, not a depth error.

Measured on `pikkumasi2tb` on 2026-10-22, smoke9 at 2 Hz, 120 s runs:

| Sand process | pi0.5 p50/p99 ms | Overruns | Sand CPU (one core) | Sand RSS |
|---|---|---|---|---|
| none (depth on) | 437.1/438.4 | 0 | – | – |
| map 5 Hz, tracker 1 Hz | 441.2/445.9 | 0 | 35 % | 91 MB |
| unpaced, tracker every update (7.4 Hz) | 445.7/447.7 | 0 | 100 % | 91 MB |

System memory peaked at 6.5 of 7.5 GB. A map update takes about 39 ms and a tracker update about 80 ms; when the tracker loses its match it runs a ±40° search (about 210 ms). A manual ±70° yaw stayed matched while the view was in the map, and matched again after fast turns into unmapped sand. Gyro drift over 2.5 minutes was under 0.2°. In a replay of a recorded dig with an injected 15° gyro bias, the stored-reference tracker corrected it to within 0.1–0.7°. On flat sand, which has nothing to match, the residual was about 2°.

## Hardware-free use

In one terminal:

```bash
./build/kaivuri-control --simulate-imu
```

In another:

```bash
python3 -B tools/client.py status
python3 -B tools/client.py exercise --values 0,0.1,-0.1,0.1,0,0 --seconds 2
python3 -B tools/client.py disarm
```

Synthetic camera producer:

```bash
./build/kaivuri-camera --synthetic --camera test1:1 --camera test2:2
```

Reader, in another terminal:

```bash
python3 -B tools/frame_reader.py \
  "/tmp/kaivuri-native-$(id -u)/cameras/test1-ir1.frame" --seconds 5
```

Simulated IMUs emit identity raw quaternions. Existing mounting offsets still apply, so simulated reported joint angles need not all be zero.

## Results and next steps

**Depth (2026-10-19, pikkumasi2tb).** `kaivuri-camera --depth SERIAL` adds Z16 depth from the same stereo sensor. The camera computes it, so the host does no depth work and needs no GPU. In a 180 s paced 2 Hz pi0.5 run against a same-day baseline, `--depth` on both cameras plus the 2 Hz `--depth-log` gave:
- inference p50/p99/max 426.98/428.76/429.16 ms (baseline 426.89/435.71/440.72) and zero overruns;
- control lateness p99 0.077 ms and work p99 1.27 ms;
- both cameras at ~29.97 fps with zero unexplained counter gaps and zero depth gaps; latest-frame writer-busy skips were 5+1 (baseline 1+0);
- camera process 9.6% of one core (baseline 4.1%), RSS 49 MB (baseline 24 MB);
- 832 zstd snapshots (57 MB).

The emitter stays off: passive stereo fills the textured sand, and the 150 mW emitter saturates IR at these ranges. Depth pairs with IR by sensor timestamp; frame counters differ by ±1. Changing stream configuration takes 0.4–1.6 s, so streams stay open and a snapshot is just the latest frame. Emitter switching and alternation measurements, and the probe tools, are in `~/kaivuriprokkis/depth_snapshot_tests/` on the board. Recording and export: [notes/RECORDING.md](notes/RECORDING.md#depth).

FK/output extension session spanning 2026-10-12/13: local and Jetson CTest pass, and all 12,192 original-code parity cases pass across three profiles (maximum FK component difference `1.12e-7`). The **10-minute 200 Hz live-neutral full-stack run** validated 125,452 complete FK/IMU snapshots against independent Python FK, including all pivots and quaternions in both frames. No whole-tick work or wake-up lateness exceeded the 5 ms budget, including startup. During steady inference, FK preparation p50/p99 was 2.37/5.86 microseconds and control work p99/max was 1.25/2.47 ms. Control wake-up lateness p99/max was 0.071/0.300 ms. Full-status logging achieved 199.99 Hz; Pico decoding and control ticks both averaged 200 Hz. All sampled IMUs/FK stayed healthy. Both cameras remained near 30 fps with zero capture-counter gaps/resets and five combined latest-frame writer-busy skips. Minimum available system RAM was 1.056 GiB, median 1.074 GiB; control, camera and inference had no process swap. Inference p50/p99 was 427.32/429.97 ms over 1,390 runs. Artifacts: `results/pi05-fk200-full-stack-600s-20261012/`. The monitoring script hit `/proc` process-exit `ProcessLookupError` after inference completed normally; summaries were recovered from complete logs, the original monitor session retained, and that race fixed.

The following **five-minute paced comparison** completed 600 runs at 2 Hz: median start interval 500.059 ms, maximum 500.113 ms, zero inference work overruns. Median wait between jobs was 68.59 ms (about 13.7% of the 500 ms cycle). The wait precedes capture: oldest camera arrival age at input was 18.34 ms median and 33.24 ms p99; arrival-to-result median was 449.41 ms. Inference p50/p99 was 427.03/428.73 ms. 200 Hz control/FK and status logging continued; every one of 65,557 logged FK snapshots independently validated, and no 5 ms work/lateness budget was exceeded. Cameras had zero capture-counter gaps/resets and one shared-frame publication skip. Minimum available RAM was 1.070 GiB and model allocations remained resident. Both runs used disarmed neutral I2C writes; PCA9685 readback confirmed calibrated neutral and pump minimum after shutdown. Artifacts: `results/pi05-fk200-paced2hz-300s-20261012/`. Large full-status JSONL streams remain on the board; timing traces, summaries and calibration snapshots are also copied locally. These runs test the **10-action-row, 10-denoising-step LIBERO export**; they establish neither finetuned policy quality nor longer-horizon inference speed, and include no LeRobot video encoder. Cameras remain USB-only/free-running, with real timestamps and pair skew recorded.

Jetson session on 2026-10-12: all three CTest checks and all five C++ OpenPI policy fixtures pass. A 300-second run with two real D435i IR1 streams and healthy real Pico IMUs completed 698 inferences. Inference p50/p99 was 425.45/427.00 ms (0.672 ms standard deviation); oldest camera arrival to result p50/p99 was 451.22/463.32 ms. The dry 100 Hz controller's wake-up lateness p99/max was 0.071/0.816 ms. Both cameras sustained 29.99 fps with zero callback counter gaps, resets or writer drops. Whole-system RAM in use was about 6.27 GiB with at least 1.08 GiB available; these services had no process swap. RSS was 5.63 MiB for the instrumented controller and 24.30 MiB for capture. Inference RSS alone omits most CUDA allocations, so whole-system RAM is the appropriate fit measurement. Raw evidence and summary are in `results/pi05-dual-ir-300s-20261012/` on the board and local checkout.

With servos and pump confirmed unpowered, PCA9685 neutral, bounded boom output, pump permission, second-producer rejection, timeout decay, emergency stop and owner-disconnect checks passed using real IMUs and register readback. Shutdown left calibrated neutral and pump minimum. This establishes the programmed register behavior; physical waveform, hydraulic motion and independent watchdog acceptance remain pending.

Earlier Spark dry control measured **4.48 MiB RSS**; the process producing two synthetic IR streams measured **15.17 MiB RSS**, both stable across the sampled 20 seconds. See [the original validation](notes/archive/VALIDATION.md).

Start tomorrow with [the hardware runbook](notes/archive/HARDWARE_RUNBOOK.md). The critical limitation is unchanged by the language choice: a PCA9685 keeps its last outputs after a controller crash or `SIGKILL`. Physical pump disable or a hardware watchdog is needed to cover that failure. Normal process shutdown and detected faults write calibrated neutral plus pump minimum.

Further details: [architecture and research](notes/archive/ARCHITECTURE.md), [TRT integration contract](notes/PROTOCOL.md), [remaining work](notes/TODO.md).
