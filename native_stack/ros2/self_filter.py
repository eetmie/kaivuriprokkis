"""depth_to_cloud's parameters on the robot: self-filter (URDF link boxes + the arm filter) and depth correction.

Moved here from sim-scratchpad ros2/mapping.launch.py (1ac1316; its main dropped that file and depth_to_cloud_cpp in
2d27761), with the sensors.py constants it read written out. The arm filter values come from
config/heightmap_pipeline.json (projection), the arm model from config/arm_model.npz, so they are the ones the native
mapper and fastdem_replay use. Only the shared robot model (assets/urdf) still comes from a sim-scratchpad checkout.
"""

import json
import os

from arm_grid import GRID_LINKS, arm_params
from robot_boxes import box_params, read_urdf

NATIVE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CAMERAS = ["cabin", "arm"]  # FastDEM maps the cabin only (fastdem.yaml); arm points are for inspection
DEPTH_MAX_M = 0.9  # the real sand_height.py drops points beyond 0.8-0.9 m
CALIBRATION_KEYS = {"cabin": "cam2", "arm": "cam1"}
ROTATED_180_ON_ROBOT = ("arm",)
CAMERA_MASK_FRAMES = ["cabin_camera", "arm_camera"]  # the URDF frames of the cabin and arm depth cameras


def depth_correction(path):
    """depth_to_cloud parameters for the cameras' depth correction in a robot calibration file ({} for none)."""
    if not path:
        return {}
    with open(os.path.expanduser(path)) as f:
        corrections = json.load(f).get("depth_correction", {})
    params = {}
    for name in CAMERAS:
        fit = corrections.get(CALIBRATION_KEYS[name])
        if fit:
            params[f"{name}.correction_degree"] = int(fit["degree"])
            params[f"{name}.correction_coeffs"] = [float(c) for c in fit["coeffs"]]
            params[f"{name}.rotated_180"] = name in ROTATED_180_ON_ROBOT
    return params


def depth_to_cloud_params(calibration, scratchpad, grid_file):
    """All depth_to_cloud parameters but the rate and stride. scratchpad: a sim-scratchpad checkout (its assets/urdf);
    grid_file: where the arm grids are written for the node to read."""
    with open(os.path.join(NATIVE, "config", "heightmap_pipeline.json")) as f:
        projection = json.load(f)["projection"]
    ros2_dir = os.path.join(scratchpad, "ros2")  # read_urdf takes a checkout's ros2/ and reads ../assets/urdf
    urdf = read_urdf(ros2_dir)
    return {
        "cameras": CAMERAS,
        "max_range_m": DEPTH_MAX_M,
        **box_params(urdf, skip=("lower_carriage", *GRID_LINKS)),
        **arm_params(
            os.path.join(scratchpad, "assets", "urdf", "excavator.urdf"),
            os.path.join(NATIVE, "config", "arm_model.npz"),
            [float(m) for m in projection["arm_margins_m"]],  # boom, arm, bucket
            grid_file,
        ),
        "arm_silhouette_px": int(projection["arm_silhouette_cells"]) * int(projection["stride"]),
        "camera_mask_radius_m": float(projection["camera_mask_radius_m"]),
        "camera_mask_frames": CAMERA_MASK_FRAMES,
        "base_frame": "upper_carriage",
        "arm.min_view_deg": float(projection["arm_min_view_deg"]),
        "arm.min_forward_m": float(projection["arm_min_forward_m"]),
        **depth_correction(calibration),
    }
