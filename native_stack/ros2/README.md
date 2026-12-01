# ROS 2 bridge

`kaivuri_bridge.py` puts the native stack on the topics the Isaac sim publishes (sim-scratchpad `ros2/`), so one
viewer, and later one client, works on either. It follows the excavator-vla topic contract v1 for the machine-facing
topics. Read-only by default (STATUS polls only); `live --commands` also accepts `/excavator/command`.

ROS 2 Jazzy runs bare metal on the board (`ros-jazzy-ros-base`, from the official ROS apt source, 2026-11-10).
The bridge is one Python file; no colcon build.

```bash
source /opt/ros/jazzy/setup.bash
python3 -B native_stack/ros2/kaivuri_bridge.py live [--calibration SESSION/sand-calibration.json]
python3 -B native_stack/ros2/kaivuri_bridge.py replay SESSION --episode 1   # a recorded take, looped
```

`live` reads the controller socket and the `kaivuri-camera` frame store at their default paths (`--socket`,
`--frames`). Viewer, on any machine with the sim-scratchpad checkout and `rviz2`:

```bash
ros2 launch scripts/sim-scratchpad/ros2/view_excavator.launch.py sim:=false   # sim:=true for Isaac
```

| Topic | Type | Rate | Notes |
| --- | --- | --- | --- |
| `/joint_states` | `sensor_msgs/JointState` | 50 Hz | URDF joints `revolute_carriage, revolute_lift, revolute_tilt, revolute_tool` (rad), for `robot_state_publisher` |
| `/excavator/joint_angles` | `std_msgs/Float32MultiArray` | 50 Hz | contract `[slew, lift, tilt, scoop]` in [-1, 1]; not published while unhealthy |
| `/excavator/feedback_healthy` | `std_msgs/Bool` | 50 Hz | no controller fault, IMUs healthy, FK valid, angles inside the profile bounds |
| `/excavator/adapter_info` | `std_msgs/String` | 1 Hz | `interface_id`, `calibration_id` derived from `kaivuri.profile.json` as the shared stack does |
| `/excavator/cameras/{cabin,arm}/image_raw` | `sensor_msgs/Image` mono8 | 5 Hz (`--camera-hz`) | IR; frames `cabin_camera`, `arm_camera` |
| `/excavator/cameras/{cabin,arm}/depth/{image_raw,camera_info}` | `Image` 16UC1 mm, `CameraInfo` | 5 Hz (`--depth-hz`) | cameras started with `--depth`; finer camera depth units are converted to mm |
| `/excavator/episode` | `std_msgs/String` JSON, latched | on the pad | A starts an episode of `--task` or ends it as a success, B ends it as a failure |
| `/tf_static` | | | with `--calibration`: the depth frames of both cameras on `upper_carriage` / `tilt_boom` |

## Commands, height map and a policy (2026-11-16)

`live --commands` sends `/excavator/command` `[slew, lift, tilt, scoop]` in [-1, 1] as native DRIVE rows (times
`native_command_sign`) on the bridge's one connection, which then owns the drive lease. The controller is armed
only from an all-zero command; a command older than 150 ms, an invalid one, an unhealthy IMU or a lost gamepad
disarms. Pump permission never comes from ROS: X on the gamepad toggles it. Checked on the board with live PWM
and the hydraulics unpowered: signs as in the profile, stop 140 ms after the last command.

The whole observation side of the sim runs on the board: with ROS sourced, build sim-scratchpad `ros2/setup_ws.sh`
(colcon from a venv is enough; 2 minutes), then

```bash
kaivuri-control ... & kaivuri-camera --camera 233522073919:2 --camera 141722076647:1 --rotate-180 233522073919 \
    --depth 141722076647 &
python3 -B native_stack/ros2/kaivuri_bridge.py live --commands --camera-hz 60 --calibration CAL --task "..." &
ros2 launch ~/sim-scratchpad/ros2/view_excavator.launch.py sim:=false rviz:=false teleop:=false calibration:=CAL
```

gives depth, the self-filtered cloud, FastDEM's scan and `/excavator/heightmap/image` at 5.0 Hz each (FastDEM
9 % and the bridge 9 % of one core). The sand reads about -0.23 m in `upper_carriage` here, against -0.15 m in
the sim (mid-gray): the height image is darker than the sim's until one of the two is moved.

A policy runs through ros-excavator `policy_node.py`. With an X-VLA TensorRT bundle it uses the python
branch's engine runtime, no LeRobot or Torch:

```bash
source /opt/ros/jazzy/setup.bash && cd ~/ros-excavator
~/kaivuriprokkis-python/.venv/bin/python policy_node.py profiles/kaivuri_xvla_ir.json \
    ~/bundles/xvla-masi_dual_camera-c30x10-full-17000-fp16 --execute 15
```

Measured with that bundle, both IR cameras at 30 Hz and live PWM (hydraulics unpowered): chunks of 30 in
342 ms (11 steps), commands at 29.9 Hz, the controller armed throughout an episode and neutral after it,
3.1 GB of RAM in use. `--execute` must leave more rows than the latency: 15 for a 30-row chunk.

URDF positions are the native angles plus fixed offsets (0, 0, −0.02813, +0.00355 rad), same signs: the URDF stick
line is 1.6° below its link axis and its bucket lip 0.2° off the native tip. Checked against the native FK
(boom 0.468, arm 0.240, tip [−0.009, 0, −0.1335]) and `sand_height.py`'s camera mounts at four poses: pivots and
camera frames agree exactly, the bucket lip to 1.3 mm (the sim bucket is 0.6 mm shorter).

Measured on pikkumasi2tb, dry controller with real IMUs and both IR cameras: 65 MB PSS, 5 % of one core,
50.8 Hz state and 5.0 Hz per camera. ROS discovery works on one LAN as is; across subnets (Tailscale) set
`ROS_STATIC_PEERS` to the other machine's address on both ends. Two raw IR feeds at 5 Hz are 3 MB/s, which a
Tailscale link could not carry (state fell to 2.6 Hz); with `--camera-hz 0.5` state held 49 Hz.

## Robot stack with the ROS height map (2026-12-01)

`run_robot.sh` starts `kaivuri-control` (dry unless `--live-pwm`) and `kaivuri-camera` (both cameras, 30 fps IR and
depth, capture settings from `config/heightmap_pipeline.json`), then `robot.launch.py`: this bridge (100 Hz state,
30 Hz IR, 5 Hz depth), `robot_state_publisher`, `depth_to_cloud` -> FastDEM -> `heightmap_image`. The stack runs
board-only (`ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST`, domain `KAIVURI_LOCAL_DOMAIN`, 77): depth and clouds would
fill the network. `--net` adds a `domain_bridge` (`sudo apt install ros-jazzy-domain-bridge`) that republishes only
`net_bridge.yaml`'s topics (heightmaps, state, TF) to `ROS_DOMAIN_ID` (42); viewers join that domain, and DDS sends a
topic over the network only while something there subscribes. Add a topic to the YAML for a demo that needs it.
Setup, once, in `~/kp-ros-ws` (`KAIVURI_ROS_WS`):

```bash
source /opt/ros/jazzy/setup.bash
git clone --filter=blob:none --sparse https://github.com/eetmie/sim-scratchpad.git ~/sim-scratchpad-main
git -C ~/sim-scratchpad-main sparse-checkout set ros2 assets/urdf config/heightmaps   # GIT_LFS_SKIP_SMUDGE=1
mkdir -p ~/kp-ros-ws/src && cd ~/kp-ros-ws/src
git clone https://github.com/eetmie/FastDEM.git && git -C FastDEM checkout 9958658722cf93487902c33dcc8d0c96f985c935
git clone https://github.com/ANYbotics/grid_map.git && git -C grid_map checkout d9614992e36c66d3fe67d9125ca105a0a47676fe
ln -s ~/sim-scratchpad-main/ros2/depth_to_cloud_cpp .
cd .. && colcon build --packages-up-to fastdem_ros2 excavator_depth_to_cloud --cmake-args -DCMAKE_BUILD_TYPE=Release
native_stack/ros2/run_robot.sh
```

Frames: `world` is the native level base (ground origin on the slew axis, z up). The bridge publishes
`world -> lower_carriage` from the controller's measured chassis tilt, about the track end as `mapper.py` does
(`tests/ros_bridge_chassis_test.py`), so the robot's URDF drops its fixed world joint. FastDEM uses `world` as its
base too (`tools/heightmap_bench/fastdem.yaml`): each camera's pose comes from TF at the scan stamp, and the
+-0.30 m height and 0.1-0.9 m range filters work about the slew axis, as `fastdem_replay`'s.

Checked on pikkumasi2tb against the native logger's pipeline on the same live frames (`mapper.py`, robot static,
hydraulics unpowered): self-filtered points per camera within 0.3 mm (cabin) and 0.2 mm (arm) p50, 1.8 / 0.4 mm
p90; the fused 160 x 160 surround within 1.6 mm p50, 13 mm p90. The difference left is fusion: native adds arm
points only to cells the cabin camera did not see in that frame, FastDEM's Kalman filter fuses both cameras
everywhere (the arm reads ~3 mm lower, p10-p90 -13..+10 mm, against the cabin).

Memory and CPU (PSS, % of one core; dry controller at 100 Hz, both cameras with depth):

| | native heightmaps (`record_native.py --depth heightmaps`) | this stack |
| --- | --- | --- |
| control + camera | 49 MB, 10 % | 49 MB, 10 % |
| maps | `log_heightmaps.py` + `fastdem_replay` 93 MB, 23 % | bridge 54, depth_to_cloud 25, FastDEM 46, heightmap_image 49, robot_state_publisher 15, `ros2 launch` 47 MB; 52 % |
| total | 145 MB, 48 % (with the recorder writing IR) | 284 MB, 62 % |

## Not done yet

- Command signs in the profile are not commissioned: check each axis with powered motion at a small magnitude
  first. Slew also needs `kaivuri-control --enable-slew`.
- Recorded depth in `replay`; compressed images for WiFi viewers.
- Cabin-first fusion and the native age/front-view outputs in the ROS map; `heightmap_image.py`'s front view is not
  `mapper.py`'s (max of FastDEM's rasterized scan vs. median of the cabin's points, arm filling).
- The recorded angles pass the profile bounds by ~1-2° at the end stops (sand-depth-001: boom -51°, arm 145.5°,
  bucket -121.3° / +21.7°), so `feedback_healthy` is false 18-28 % of a dig take. Widen the bounds (it changes the
  normalization) or keep them.
- Map latency during slew (edges smear): frames are stamped on arrival (`camera_main.cpp` `on_frame`), after
  exposure, readout, USB and the stereo ASIC, so the pose looked up for them is late; poses are stamped at the poll
  (bridge) or controller tick (native), not at their IMU sample. Fix the stamps, not the map: (1) frame stamp =
  exposure time from the SDK's global-time `sdk_timestamp_ms`/`sensor_timestamp_us` (per-frame latency, no jitter);
  (2) pose stamp = `imu_host_monotonic_ns` in the bridge and `mapper.pose_at`; (3) fit the constant left over on the
  complete export's slew episodes with `replay.py` (sweep about -60..+20 ms, keep the offset where consecutive frames
  agree best) and apply it at the frame stamp. TF-at-stamp then places every scan right; FastDEM needs no change.
  Test once the rest of the stack is in place.
- A TensorRT bundle of the sim-trained (cabin + height map) model: the tested bundle is the dual-IR X-VLA.
