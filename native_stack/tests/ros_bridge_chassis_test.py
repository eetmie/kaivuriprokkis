"""kaivuri_bridge.chassis_transform vs heightmaps/mapper.pose_at: a point on the slew link lands where the native
FK (with the track-end tilt pivot) puts it. Needs NumPy and SciPy (.venv-heightmaps); no ROS."""
from pathlib import Path
import sys, types, numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'ros2'), str(ROOT / 'heightmaps'), str(ROOT / 'tools')]
for m in ('rclpy', 'rclpy.executors', 'rclpy.node', 'rclpy.qos', 'geometry_msgs.msg', 'sensor_msgs.msg', 'std_msgs.msg', 'tf2_ros'):
    sys.modules[m] = types.SimpleNamespace(ExternalShutdownException=0, Node=object, TransformStamped=0, CameraInfo=0, Image=0,
        JointState=0, DurabilityPolicy=0, QoSProfile=0, Bool=0, Float32MultiArray=0, MultiArrayDimension=0, String=0,
        StaticTransformBroadcaster=0, TransformBroadcaster=0)
import kaivuri_bridge as kb
from mapper import pose_at
from scipy.spatial.transform import Rotation
rng = np.random.default_rng(1); offset0 = np.array([0, 0, .1045])
for _ in range(200):
    tilt = Rotation.from_rotvec(np.r_[rng.normal(0, .05, 2), 0]); R = tilt.as_matrix(); w = tilt.as_quat()[[3, 0, 1, 2]]
    yaw = rng.uniform(-3, 3); S = Rotation.from_euler('z', yaw).as_matrix()
    p = rng.normal(0, .2, 3)  # a point in the native slew frame (origin at the slew joint)
    st = {'fk_valid': True, 'cabin_tilt_quat_wxyz': w.tolist(), 'fk_joint_xyz_m': [R @ offset0] * 4,
          'fk_xyz_m': R @ S @ p + R @ offset0, 'fk_link_quat_wxyz': [w] * 4, 'slew_yaw_rad': yaw}
    native = pose_at(0., [0.], [st], .16)['fk_xyz_m']
    t, q = kb.chassis_transform(st, .16)
    Rq = Rotation.from_quat(q).as_matrix()
    urdf = Rq @ S @ (p + kb.CABIN_SHIFT) + t  # lower_carriage -> upper_carriage (slew), slew link 14 mm up
    assert np.allclose(native, urdf, atol=1e-9), (native, urdf)
    # A controller whose FK already tilts about the track end: its slew origin has the shift, the bridge adds none.
    end = -.16 if R[2, 0] > 0 else .16
    shifted = {**st, 'fk_joint_xyz_m': [R @ offset0 + end * (np.array([1., 0, 0]) - R[:, 0])] * 4, 'fk_tilt_pivot_m': .16}
    assert np.allclose(kb.chassis_transform(shifted, .16)[0], t, atol=1e-9)
print('chassis_transform matches mapper.pose_at at 200 random tilts, with the pivot in the FK or not')
from mapper import track_pivot
import tempfile
with tempfile.NamedTemporaryFile('w', suffix='.yaml') as f:   # null in the profile: the FK has no pivot
    for value, expected in (('null', .16), ('0.16', 0)):
        f.seek(0); f.truncate(); f.write(f'robot:\n  level_frame:\n    tilt_pivot_dist: {value}\n'); f.flush()
        assert track_pivot({'track_pivot_m': .16}, Path(f.name)) == expected
