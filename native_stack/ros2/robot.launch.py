"""The robot's ROS side in one launch: bridge, robot_state_publisher and the height maps (depth_to_cloud ->
excavator_maps, the map fastdem_replay makes offline). kaivuri-control and kaivuri-camera run first, natively
(run_robot.sh starts all of it).

  ros2 launch native_stack/ros2/robot.launch.py runtime:=/tmp/kvr-ros [scratchpad:=~/sim-scratchpad-main]

depth_to_cloud and the URDF come from a sim-scratchpad checkout (its ros2/ and assets/urdf); excavator_maps is
native_stack/ros2/excavator_maps. Both build with FastDEM in a colcon workspace. The URDF's fixed world joint is
left out: the bridge publishes world -> lower_carriage with the measured chassis tilt. world is the native level base frame (ground
origin, z up), so map heights are above the ground reference.
"""

import importlib.util
import json
import os
import re
import subprocess
import sys

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

HERE = os.path.dirname(os.path.abspath(__file__))
NATIVE = os.path.dirname(HERE)
HEIGHTMAPS = os.path.join(NATIVE, "heightmaps")


def nodes(context):
    arg = lambda name: os.path.expanduser(LaunchConfiguration(name).perform(context))  # noqa: E731
    ros2_dir, runtime, calibration = os.path.join(arg("scratchpad"), "ros2"), arg("runtime"), arg("calibration")
    sys.path.insert(0, ros2_dir)
    spec = importlib.util.spec_from_file_location("sim_mapping", os.path.join(ros2_dir, "mapping.launch.py"))
    mapping = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mapping)
    from robot_boxes import read_urdf

    urdf = re.sub(r'\s*<link name="world"\s*/>|\s*<joint name="world_fixed".*?</joint>', "", read_urdf(ros2_dir),
                  flags=re.S)
    if "world_fixed" in urdf:
        raise RuntimeError("could not drop the URDF's world joint")
    wall = {"use_sim_time": False}
    projection = json.loads(open(os.path.join(NATIVE, "config", "heightmap_pipeline.json")).read())["projection"]
    revision = subprocess.run(["git", "-C", NATIVE, "describe", "--always", "--dirty"], capture_output=True,
                              text=True).stdout.strip() or "unknown"
    return [
        ExecuteProcess(
            cmd=["python3", "-B", os.path.join(HERE, "kaivuri_bridge.py"), "live",
                 "--socket", os.path.join(runtime, "control.sock"), "--frames", os.path.join(runtime, "cameras"),
                 "--library", os.path.join(NATIVE, "build", "libkaivuri_frames.so"), "--calibration", calibration,
                 "--gamepad", arg("gamepad"), "--camera-hz", arg("camera_hz"), "--depth-hz", arg("map_hz"),
                 "--state-hz", arg("state_hz"), *(["--commands"] if arg("commands") == "true" else [])],
            name="kaivuri_bridge", output="screen"),
        Node(package="robot_state_publisher", executable="robot_state_publisher",
             parameters=[{"robot_description": urdf}, wall]),
        # Stride 4 and the arm rules as the native mapper (config/heightmap_pipeline.json), so the maps match it.
        # The bridge sets the map rate (newest depth frame per tick, as the native logger); depth_to_cloud's own cap
        # sits above it, or ticks 167 ms apart on the 30 fps grid would be dropped.
        Node(package="excavator_depth_to_cloud", executable="depth_to_cloud", name="depth_to_cloud",
             parameters=[mapping.depth_to_cloud_params(calibration),
                         {"max_rate_hz": 2 * float(arg("map_hz")), "stride": projection["stride"]}, wall],
             output="screen"),
        Node(package="excavator_maps", executable="excavator_maps", name="excavator_maps",
             parameters=[{"fastdem_config": os.path.join(HEIGHTMAPS, "fastdem.yaml"),
                          "arm_min_view_deg": float(projection["arm_min_view_deg"]),
                          "arm_min_forward_m": float(projection["arm_min_forward_m"]),
                          "robot_revision": revision}, wall],
             output="screen"),
    ]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("runtime", default_value="/tmp/kvr-ros", description="kaivuri-control/-camera runtime dir"),
        DeclareLaunchArgument("scratchpad", default_value="~/sim-scratchpad-main"),
        DeclareLaunchArgument("calibration", default_value=os.path.join(HEIGHTMAPS, "calibration.json")),
        DeclareLaunchArgument("gamepad", default_value="none"),
        DeclareLaunchArgument("camera_hz", default_value="30"),
        DeclareLaunchArgument("map_hz", default_value="5"),
        DeclareLaunchArgument("state_hz", default_value="100"),
        DeclareLaunchArgument("commands", default_value="false",
                              description="true: the bridge drives the controller from /excavator/command"),
        OpaqueFunction(function=nodes),
    ])
