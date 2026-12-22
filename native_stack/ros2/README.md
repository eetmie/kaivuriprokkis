# ROS 2 bridge

`kaivuri_bridge.py` puts the native stack on the topics the Isaac sim publishes (sim-scratchpad `ros2/`), so one
viewer, and later one client, works on either. It follows the excavator-vla topic contract v1 for the machine-facing
topics. Read-only by default (STATUS polls only); `live --commands` also accepts `/excavator/command`.

ROS 2 Jazzy runs bare metal on the board (`ros-jazzy-ros-base`, from the official ROS apt source, 2026-11-10).
On the robot the bridge is the `kaivuri_bridge` C++ node (`kaivuri_bridge/`, started by `robot.launch.py`): the
same topics, with state and commands, IR and depth each on their own executor thread. `kaivuri_bridge.py` is the
Python original, kept for `replay` and for a quick run without a colcon build.

```bash
source /opt/ros/jazzy/setup.bash
python3 -B native_stack/ros2/kaivuri_bridge.py live [--calibration SESSION/sand-calibration.json]
python3 -B native_stack/ros2/kaivuri_bridge.py replay SESSION --episode 1   # a recorded take, looped
```

`live` reads the controller socket and the `kaivuri-camera` frame store at their default paths (`--socket`,
`--frames`). Viewer, on any machine with a sim-scratchpad checkout at `1ac1316` or older (main dropped this launch file
in `2d27761`) and `rviz2`:

```bash
ros2 launch scripts/sim-scratchpad/ros2/view_excavator.launch.py sim:=false   # sim:=true for Isaac
```

Rates are `run_robot.sh`'s, from the machine profile (`state_hz`, `camera_hz`, `map_hz`); the Python `live` defaults to
50 Hz state and 5 Hz images.

| Topic | Type | Rate | Notes |
| --- | --- | --- | --- |
| `/joint_states` | `sensor_msgs/JointState` | 100 Hz | URDF joints `revolute_carriage, revolute_lift, revolute_tilt, revolute_tool` (rad), for `robot_state_publisher` |
| `/excavator/applied_command` | `std_msgs/Float32MultiArray` | 100 Hz | `[slew, lift, tilt, scoop]` in [-1, 1], signs as `/excavator/command`: the demand the controller drives the valves with, whoever commands it (gamepad, policy, this bridge). One after each `/joint_states`, from the same controller status |
| `/excavator/joint_angles` | `std_msgs/Float32MultiArray` | 100 Hz | contract `[slew, lift, tilt, scoop]` in [-1, 1]; not published while unhealthy |
| `/excavator/feedback_healthy` | `std_msgs/Bool` | 100 Hz | no controller fault, IMUs healthy, FK valid, angles inside the profile bounds |
| `/excavator/adapter_info` | `std_msgs/String` | 1 Hz | `interface_id`, `calibration_id` derived from `kaivuri.profile.json` as the shared stack does |
| `/excavator/cameras/{cabin,arm}/image_raw` | `sensor_msgs/Image` mono8 | 30 Hz | IR; frames `cabin_ir_optical`, `arm_ir_optical` |
| `/excavator/cameras/{cabin,arm}/camera_info` | `sensor_msgs/CameraInfo` | 30 Hz | of the IR image; C++ bridge only, cameras started with `--depth` |
| `/excavator/cameras/{cabin,arm}/depth/{image_raw,camera_info}` | `Image` 16UC1 mm, `CameraInfo` | 5 Hz | cameras started with `--depth`; finer camera depth units are converted to mm; frames `cabin_camera`, `arm_camera` |
| `/excavator/episode` | `std_msgs/String` JSON, latched | on the pad | A starts an episode of `--task` or ends it as a success, B ends it as a failure |
| `/tf_static` | | | with `--calibration`: `cabin_camera` on `upper_carriage`, `arm_camera` on `tilt_boom`; for cameras started with `--depth`: `<name>_ir_optical` in `<name>_camera` |

`applied_command` is `applied_action` of the controller status: the driver's row after the controller's own gates
(slew is 0 without `--enable-slew`), before the valve curves and ramps. It fades to 0 while `decaying` and is 0 in every
other state but `armed`. A dry controller reports it too. The pump is not in it.

Camera frames are optical (x right, y down, z forward) and turned with the published pixels, so the arm's are 180° from
its housing. The cabin's IR image and depth share the IR1 imager, so its two frames coincide. The arm's IR image is IR2,
49.9 mm along -x of `arm_camera`. The offset is the camera's own `depth_to_ir_extrinsics` (`camN.depth.json`); without
`--depth` there is none, and the IR images name a frame that TF does not have. With the arm's disparity shift of 25,
depth taken to the IR image this way lands 25 columns too far right (0 in takes without the shift): neither
`camera_info` nor TF holds that offset.

## Commands, height map and a policy (2026-11-16)

`live --commands` sends `/excavator/command` `[slew, lift, tilt, scoop]` in [-1, 1] as native DRIVE rows (times
`native_command_sign`) on the bridge's one connection, which then owns the drive lease. The controller is armed
only from an all-zero command; a command older than 150 ms, an invalid one, an unhealthy IMU or a lost gamepad
disarms. Run one command publisher at a time: the bridge cannot tell two apart, and the last message wins. Pump permission never comes from ROS: X on the gamepad toggles it. Checked on the board with live PWM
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
depth), then `robot.launch.py`: this bridge, `robot_state_publisher`, `depth_to_cloud` -> `excavator_maps`. Cameras,
ROS domains and rates (control 100 Hz, state 100 Hz, IR 30 Hz, maps 5 Hz) come from the machine profile
(`configuration_files/profiles/jetson/profile.yaml`, `cameras` and `ros`); capture settings from
`config/heightmap_pipeline.json` as in `record_native.py`. `commands:=true` lets the bridge drive from
`/excavator/command`. The stack runs board-only (`ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST` on `ros.local_domain`,
77): depth and clouds would fill the network. `--net` adds a `domain_bridge` (`sudo apt install
ros-jazzy-domain-bridge`) that republishes only `net_bridge.yaml`'s topics (heightmaps, state, TF) to
`ros.network_domain` (42); viewers join that domain, and DDS sends a topic over the network only while something
there subscribes. Add a topic to the YAML for a demo that needs it.
Setup, once, in `~/kp-ros-ws` (`KAIVURI_ROS_WS`):

```bash
source /opt/ros/jazzy/setup.bash
git clone --filter=blob:none --sparse https://github.com/eetmie/sim-scratchpad.git ~/sim-scratchpad-main
git -C ~/sim-scratchpad-main sparse-checkout set assets/urdf   # only the shared URDF; GIT_LFS_SKIP_SMUDGE=1
mkdir -p ~/kp-ros-ws/src && cd ~/kp-ros-ws/src
git clone https://github.com/eetmie/FastDEM.git && git -C FastDEM checkout 9958658722cf93487902c33dcc8d0c96f985c935
git clone https://github.com/ANYbotics/grid_map.git && git -C grid_map checkout d9614992e36c66d3fe67d9125ca105a0a47676fe
ln -s ~/kaivuriprokkis/native_stack/ros2/{depth_to_cloud_cpp,excavator_maps,kaivuri_bridge} .
cd .. && colcon build --packages-up-to excavator_maps excavator_depth_to_cloud kaivuri_bridge \
  --cmake-args -DCMAKE_BUILD_TYPE=Release
native_stack/ros2/run_robot.sh
```

`depth_to_cloud_cpp`, `arm_grid.py` and `robot_boxes.py` are sim-scratchpad `ros2/` at `1ac1316` unchanged (main
dropped them in `2d27761`); `self_filter.py` is that checkout's `mapping.launch.py` parameter part, reading the arm
filter from `config/heightmap_pipeline.json` and `config/arm_model.npz` (the same values, checked parameter by
parameter). The arm grids go to the runtime folder.

`excavator_maps` publishes the sim's map contract (sim-scratchpad `ros2/LATEST.md`): `/excavator/heightmap` (+`/image`,
64 x 64 front, cabin yaw), `/fastdem/mapping/{height,image,age}` (160 x 160 surround), `/fastdem/mapping/cloud` (RViz,
on subscription), latched `/excavator/maps/metadata`, TF `world -> excavator_{front,surround}_map` and
`/fastdem/reset_map`. The map itself is `heightmaps/excavator_map.hpp`, which `fastdem_replay` (offline
replay, the native logger, the sim's robot backend) also runs: one implementation, so live and replayed maps match.
Moving `mapper.update` into it changed no output (complete export episode 0, 150 frames, both modes: front,
surround and age bit-identical). One map per cabin scan, with the arm scan within 100 ms (cabin first, the arm only
fills cells the cabin did not see, as before).

Frames: `world` is the native level base (ground origin on the slew axis, z up). The bridge publishes
`world -> lower_carriage` from the controller's measured chassis tilt, about the track end as `mapper.py` does
(`tests/ros_bridge_chassis_test.py`), so the robot's URDF drops its fixed world joint.
`tests/ros_bridge_topics_test.py` runs both bridges against a fake controller and fake cameras: `applied_command`, the
image frames and their static transform.

Checked on pikkumasi2tb against the native logger on the same live frames (robot static, hydraulics unpowered):
self-filtered points per camera within 0.3 mm (cabin) and 0.2 mm (arm) p50; surround 1.0 mm p50, 5 mm p90 (the
rest is tall-object edges flipping between frames: the two pipelines pick different frames of the 30 fps stream);
front 0 mm p50, 1 mm p90. Maps at 4.9-5.0 Hz.

Memory and CPU (PSS, % of one core; dry controller at 100 Hz, both cameras with depth):

| | native heightmaps (`record_native.py --depth heightmaps`) | this stack |
| --- | --- | --- |
| control + camera | 49 MB, 10 % | 49 MB, 10 % |
| maps | `log_heightmaps.py` + `fastdem_replay` 93 MB, 23 % | bridge 20, depth_to_cloud 21, excavator_maps 18, robot_state_publisher 13, `ros2 launch` 44 MB; 35 % |
| total | 145 MB, 48 % (with the recorder writing IR) | 171 MB, 45 % |

The Python bridge was 57 MB here and, sharing one thread between 100 Hz state, 30 Hz IR, commands and depth,
held maps at 4.6 Hz under pi0.5. With the C++ bridge, pi0.5 (smoke9, 440 ms p50) and 30 Hz commands at once
(`sanity.sh`, 2026-12-01): maps 4.93 Hz (the native logger on the same frames 5.0), IR 30.0 Hz, state 100 Hz,
control 100 Hz and armed throughout, MemAvailable at least 690 MB. It matches the Python bridge on the same live
input: IR and depth pixel-identical, state and TF within sensor noise; depth is stamped after the read (the Python
stamped before converting, up to 8 ms early).

## Not done yet

- Command signs in the profile are not commissioned: check each axis with powered motion at a small magnitude
  first. Slew also needs `kaivuri-control --enable-slew`.
- Recorded depth in `replay`; compressed images for WiFi viewers.
- The idle `ros2 launch` process (44 MB) is the heaviest part left.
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
