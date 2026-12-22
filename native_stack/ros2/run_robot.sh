#!/usr/bin/env bash
# The robot stack with its ROS side: kaivuri-control and kaivuri-camera (native), then robot.launch.py.
#   native_stack/ros2/run_robot.sh [--live-pwm] [--net] [launch args, e.g. gamepad:=auto camera_hz:=30]
# PWM stays dry unless --live-pwm. Capture settings come from config/heightmap_pipeline.json as in record_native.py.
# Calibration, cameras, ROS domains and rates come from the machine profile folder (KAIVURI_PROFILE, default
# configuration_files/profiles/jetson). Needs /opt/ros/jazzy and the colcon workspace (KAIVURI_ROS_WS,
# default ~/kp-ros-ws). The stack runs board-only on ros.local_domain: depth and clouds would fill the network. --net
# adds a domain_bridge that republishes only net_bridge.yaml's topics (heightmaps, state, TF) to ros.network_domain;
# DDS sends a topic over the network only while something there subscribes to it.
set -eo pipefail
NATIVE="$(cd "$(dirname "$0")/.." && pwd)"
PWM=() NET=
while [ "$1" = --live-pwm ] || [ "$1" = --net ]; do
  [ "$1" = --live-pwm ] && PWM=(--live-pwm) || NET=1; shift
done
source /opt/ros/jazzy/setup.bash
source "${KAIVURI_ROS_WS:-$HOME/kp-ros-ws}/install/setup.bash"
PROFILE=${KAIVURI_PROFILE:-$NATIVE/../configuration_files/profiles/jetson}
read -r ARM ARM_IR CAB CAB_IR LOCAL_DOMAIN NET_DOMAIN CONTROL_HZ STATE_HZ CAMERA_HZ MAP_HZ < <(python3 -c "
import sys, yaml; p = yaml.safe_load(open(sys.argv[1] + '/profile.yaml')); c, r = p['cameras'], p['ros']
assert c['arm']['rotate_180'] and not c['cabin']['rotate_180'], 'run_robot.sh turns the arm camera only'
print(c['arm']['serial'], c['arm']['ir_index'], c['cabin']['serial'], c['cabin']['ir_index'], r['local_domain'],
      r['network_domain'], r['control_hz'], r['state_hz'], r['camera_hz'], r['map_hz'])" "$PROFILE")
export ROS_DOMAIN_ID=$LOCAL_DOMAIN ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
[ -z "$NET" ] || [ "$NET_DOMAIN" != "$LOCAL_DOMAIN" ] || { echo "--net: the profile's ros domains must differ" >&2; exit 1; }
RT=${KAIVURI_RUNTIME:-/tmp/kvr-ros}
read -r SHIFT_ARM SHIFT_CAB UNITS CLAMP < <(python3 -c "import json,sys; c=json.load(open(sys.argv[1]))['capture']; \
print(c['arm_disparity_shift'], c['cabin_disparity_shift'], c['depth_units_um'], c['depth_clamp_mm'])" \
  "$NATIVE/config/heightmap_pipeline.json")
rm -rf "$RT"; mkdir -p "$RT"
# Job control gives the launch its own process group. Stop it with SIGINT (how ros2 launch stops its nodes), and if
# SIGINT was ignored when this script started (inherited, it cannot be undone), TERM that group after 10 s.
set -m
PIDS=() LAUNCH=
stop() {
  trap - EXIT INT TERM
  set +e  # a launch that is already gone fails its kill; the controller and cameras must still be stopped
  if [ -n "$LAUNCH" ]; then
    kill -INT "$LAUNCH" 2>/dev/null
    for _ in $(seq 50); do kill -0 "$LAUNCH" 2>/dev/null || break; sleep .2; done
    kill -TERM -- -"$LAUNCH" 2>/dev/null
  fi
  kill "${PIDS[@]}" 2>/dev/null; wait
}
trap stop EXIT
trap 'exit 130' INT TERM
"$NATIVE/build/kaivuri-control" --profile "$PROFILE" \
  --safety "$NATIVE/config/safety.yaml" --socket "$RT/control.sock" --control-hz "$CONTROL_HZ" \
  --serial /dev/ttyACM0 "${PWM[@]}" &
PIDS+=($!)
"$NATIVE/build/kaivuri-camera" --camera $ARM:$ARM_IR --camera $CAB:$CAB_IR --output-dir "$RT/cameras" --fps 30 \
  --width 640 --height 480 --rotate-180 $ARM --depth $ARM --disparity-shift $ARM:$SHIFT_ARM \
  --depth $CAB --disparity-shift $CAB:$SHIFT_CAB --depth-units-um "$UNITS" --depth-clamp-mm "$CLAMP" &
PIDS+=($!)
for _ in $(seq 150); do
  [ -S "$RT/control.sock" ] && [ -e "$RT/cameras/$ARM-depth.frame" ] && [ -e "$RT/cameras/$CAB-depth.frame" ] && break
  sleep .1
done
[ -S "$RT/control.sock" ] || { echo "kaivuri-control did not start" >&2; exit 1; }
sleep 1  # USB streams start one after another; let exposure settle as record_native.py does
ros2 launch "$NATIVE/ros2/robot.launch.py" runtime:="$RT" state_hz:="$STATE_HZ" camera_hz:="$CAMERA_HZ" \
  map_hz:="$MAP_HZ" "$@" &
LAUNCH=$!
if [ -n "$NET" ]; then  # the bridge alone discovers over the network; it joins both domains
  ROS_AUTOMATIC_DISCOVERY_RANGE=SUBNET /opt/ros/jazzy/lib/domain_bridge/domain_bridge --from "$ROS_DOMAIN_ID" \
    --to "$NET_DOMAIN" "$NATIVE/ros2/net_bridge.yaml" &
  PIDS+=($!)
fi
# Poll rather than wait -n: with job control bash runs no trap while blocked in wait.
alive() { for p in "$LAUNCH" "${PIDS[@]}"; do kill -0 "$p" 2>/dev/null || return 1; done; }
while alive; do sleep 1; done
echo "a robot stack process exited; stopping the rest" >&2
exit 1
