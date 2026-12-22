"""The robot's ROS side in one launch: kaivuri_bridge, robot_state_publisher and the height maps (depth_to_cloud ->
excavator_maps, the map fastdem_replay makes offline). kaivuri-control and kaivuri-camera run first, natively
(run_robot.sh starts all of it).

  ros2 launch native_stack/ros2/robot.launch.py runtime:=/tmp/kvr-ros [scratchpad:=~/sim-scratchpad-main]

depth_to_cloud (depth_to_cloud_cpp, its parameters from self_filter.py), kaivuri_bridge and excavator_maps are
native_stack/ros2/; only the shared URDF (assets/urdf) comes from a sim-scratchpad checkout. All three build with
FastDEM in a colcon workspace. The URDF's fixed world joint
is left out: the bridge publishes world -> lower_carriage with the measured chassis tilt. world is the native level
base frame (ground origin, z up), so map heights are above the ground reference.
"""

import functools
import hashlib
import json
import os
import re
import subprocess
import sys

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction, Shutdown
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

HERE = os.path.dirname(os.path.abspath(__file__))
NATIVE = os.path.dirname(HERE)
HEIGHTMAPS = os.path.join(NATIVE, "heightmaps")


def digest(value):
    """kaivuri_bridge.py's (excavator_stack.contracts.digest): the shared stack checks these IDs."""
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def adapter_info(profile):
    names = ("slew", "lift", "tilt", "scoop")
    return json.dumps({"interface_id": digest({"version": 1, "names": names, "cameras": profile["cameras"],
                                               "state": "bounded_position_or_track_velocity_minus1_plus1",
                                               "action": "signed_actuation_minus1_plus1_zero_neutral"}),
                       "calibration_id": digest(profile)})


def nodes(context):
    arg = lambda name: os.path.expanduser(LaunchConfiguration(name).perform(context))  # noqa: E731
    scratchpad, runtime, calibration = arg("scratchpad"), arg("runtime"), arg("calibration")
    sys.path.insert(0, HERE)
    from robot_boxes import read_urdf
    from self_filter import depth_to_cloud_params

    urdf = re.sub(r'\s*<link name="world"\s*/>|\s*<joint name="world_fixed".*?</joint>', "",
                  read_urdf(os.path.join(scratchpad, "ros2")), flags=re.S)
    if "world_fixed" in urdf:
        raise RuntimeError("could not drop the URDF's world joint")
    wall = {"use_sim_time": False}
    profile_path = os.path.join(HERE, "kaivuri.profile.json")
    projection = json.loads(open(os.path.join(NATIVE, "config", "heightmap_pipeline.json")).read())["projection"]
    revision = subprocess.run(["git", "-C", NATIVE, "describe", "--always", "--dirty"], capture_output=True,
                              text=True).stdout.strip() or "unknown"
    # The nodes need each other: when one dies the launch ends, and run_robot.sh then stops the controller and cameras.
    node = functools.partial(Node, on_exit=Shutdown(reason="a robot stack node exited"))
    return [
        node(package="kaivuri_bridge", executable="kaivuri_bridge", name="kaivuri_bridge", output="screen",
             parameters=[{"socket": os.path.join(runtime, "control.sock"), "frames": os.path.join(runtime, "cameras"),
                          "profile": profile_path, "adapter_info": adapter_info(json.load(open(profile_path))),
                          "calibration": calibration, "gamepad": arg("gamepad"),
                          "camera_hz": float(arg("camera_hz")), "depth_hz": float(arg("map_hz")),
                          "state_hz": float(arg("state_hz")), "commands": arg("commands") == "true"}, wall]),
        node(package="robot_state_publisher", executable="robot_state_publisher",
             parameters=[{"robot_description": urdf}, wall]),
        # Stride 4 and the arm rules as the native mapper (config/heightmap_pipeline.json), so the maps match it.
        # The bridge sets the map rate (newest depth frame per tick, as the native logger); depth_to_cloud's own cap
        # sits above it, or ticks 167 ms apart on the 30 fps grid would be dropped.
        node(package="excavator_depth_to_cloud", executable="depth_to_cloud", name="depth_to_cloud",
             parameters=[depth_to_cloud_params(calibration, scratchpad, os.path.join(runtime, "arm_grids.bin")),
                         {"max_rate_hz": 2 * float(arg("map_hz")), "stride": projection["stride"]}, wall],
             output="screen"),
        node(package="excavator_maps", executable="excavator_maps", name="excavator_maps",
             parameters=[{"fastdem_config": os.path.join(HEIGHTMAPS, "fastdem.yaml"),
                          "arm_min_view_deg": float(projection["arm_min_view_deg"]),
                          "arm_min_forward_m": float(projection["arm_min_forward_m"]),
                          "robot_revision": revision}, wall],
             output="screen"),
    ]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("runtime", default_value="/tmp/kvr-ros", description="kaivuri-control/-camera runtime dir"),
        DeclareLaunchArgument("scratchpad", default_value="~/sim-scratchpad-main",
                              description="a sim-scratchpad checkout, for its assets/urdf"),
        DeclareLaunchArgument("calibration", default_value=os.path.join(HEIGHTMAPS, "calibration.json")),
        DeclareLaunchArgument("gamepad", default_value="none"),
        DeclareLaunchArgument("camera_hz", default_value="30"),
        DeclareLaunchArgument("map_hz", default_value="5"),
        DeclareLaunchArgument("state_hz", default_value="100"),
        DeclareLaunchArgument("commands", default_value="false",
                              description="true: the bridge drives the controller from /excavator/command"),
        OpaqueFunction(function=nodes),
    ])
