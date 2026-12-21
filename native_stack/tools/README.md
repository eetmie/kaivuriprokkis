# tools

Python tools around the native stack. They stay in one flat folder on purpose: they import each other by name
(`client`, `frame_reader`, `export_episodes`, `sand_height`, `measure`, ...) with `tools/` on the path, and the
notes and recorded provenance use these paths. The height maps are in `../heightmaps`, the ROS side in `../ros2`.

**Run the robot**

| | |
| --- | --- |
| `record_native.py` | controller + dual-IR camera + recorder (teleop episodes; `--depth heightmaps` adds the 5 Hz maps) |
| `vla_live.py` (`vla_observe.py`, `vla_operator.py`, `vla_record.py`, `vla_groot.py`, `vla_pi05.py`) | drive with a VLA fine-tune (GR00T N1.7, pi0.5) |
| `virtual_gamepad.py` | script an operator through `kaivuri-record`'s gamepad FIFO |
| `sand_height_live.py` | live sand height beside a policy |
| `view_native.py` | Rerun playback / live tail of an episode |

**Libraries** (imported by the rest): `client.py` (control protocol), `frame_reader.py` (camera frame store),
`native_sessions.py` (session layout), `measure.py` (process memory/CPU), `policy_runtime/`.

**Data and analysis**

| | |
| --- | --- |
| `export_episodes.py` | native episodes -> LeRobot v3 |
| `pack_ir.py` | pack a session's raw IR (`camN.y8`) into AV1 video beside it, offline; about 170x smaller, raw kept (needs `pip install av`) |
| `sand_height.py`, `arm_model.py` | depth calibration and sand height; the arm surface model the masks use |
| `imu_audit.py`, `fusion_replay.py` (+ `fusion_replay/replay.c`) | IMU chain audit; offline Fusion AHRS replay |
| `sidecam_tags.py`, `sidecam_audit.py` | side-camera AprilTags; FK/IMU audit against them |
| `ik_preview_report.py` | summary of a synthetic IK/PID preview |

**Models and benchmarks**

| | |
| --- | --- |
| `prepare_pi05.py`, `build_pi05_cache.py` | verify a pi0.5 bundle and build its TensorRT cache on the Jetson |
| `policy_probe.py` | inspect GR00T bundles and engines, capture observations |
| `bench_pi05.py`, `bench_fullstack.py`, `mlp_bench.py` | pi0.5 / full-stack / MLP-collection benchmarks |
