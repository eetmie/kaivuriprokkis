"""The C++ kaivuri_bridge and kaivuri_bridge.py against a fake controller socket and fake frame stores: applied_command
(signs, one per joint_states, while disarmed and faulted, back from /excavator/command) and the image frames with the
static transform between them. Opens no device. Needs ROS and a built kaivuri_bridge sourced, NumPy and g++:

  source /opt/ros/jazzy/setup.bash && source WORKSPACE/install/setup.bash
  python3 -B native_stack/tests/ros_bridge_topics_test.py
"""
import ctypes
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time

# Never the robot's own domain: this test publishes /excavator/command.
os.environ.update(ROS_DOMAIN_ID='91', ROS_AUTOMATIC_DISCOVERY_RANGE='LOCALHOST')
os.environ.pop('ROS_STATIC_PEERS', None)
import numpy as np  # noqa: E402
import rclpy  # noqa: E402
from ament_index_python.packages import get_package_prefix  # noqa: E402
from rclpy.qos import DurabilityPolicy, QoSProfile  # noqa: E402
from sensor_msgs.msg import CameraInfo, Image, JointState  # noqa: E402
from std_msgs.msg import Bool, Float32MultiArray  # noqa: E402
from tf2_msgs.msg import TFMessage  # noqa: E402

NATIVE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(NATIVE / 'tools')]
import client  # noqa: E402
from frame_reader import Metadata  # noqa: E402

PROFILE = NATIVE / 'ros2/kaivuri.profile.json'
CAMERAS = json.loads(PROFILE.read_text())['cameras_native']
W, H = 640, 480
APPLIED = [.2, .3, .4, .5, .6]  # lift, tilt, scoop, tracks; the slew value counts the replies


def calibration(serial, depth, ir, rotation, translation, shift=0):
    """kaivuri-camera's <serial>-depth.json."""
    def intrinsics(fx, fy, ppx, ppy):
        return dict(width=W, height=H, fx=fx, fy=fy, ppx=ppx, ppy=ppy, model='Brown Conrady', coeffs=[0] * 5)
    turned = {c['serial']: c.get('rotation_deg', 0) for c in CAMERAS.values()}[serial]
    return dict(synthetic=False, serial=serial, depth_scale_m=1e-4, rotation_deg=turned, disparity_shift=shift,
                depth_intrinsics=intrinsics(*depth), ir_intrinsics=intrinsics(*ir),
                depth_to_ir_extrinsics=dict(rotation_column_major=rotation, translation_m=translation))


ARM, CABIN = CAMERAS['arm']['serial'], CAMERAS['cabin']['serial']
ARM_K, CABIN_K = (386.54718, 386.54718, 324.112732, 239.643127), (384.375977, 384.375977, 325.457062, 236.22963)
EYE, Q = np.eye(3), np.linalg.qr([[1, .02, -.03], [-.01, 1, .04], [.05, -.02, 1]])[0]
SMALL = (Q * np.sign(np.diag(Q))).ravel('F').tolist()  # a rotation of a few degrees, column-major
# The robot's two cameras, and two made up so that every number matters.
RECORDED = {'arm': calibration(ARM, ARM_K, ARM_K, EYE.ravel().tolist(), [-.0498959497, 0, 0], 25),
            'cabin': calibration(CABIN, CABIN_K, CABIN_K, EYE.ravel().tolist(), [0, 0, 0])}
GENERAL = {'arm': calibration(ARM, ARM_K, (380., 381., 318., 244.), SMALL, [-.05, .004, -.007], 13),
           'cabin': calibration(CABIN, CABIN_K, (390., 391., 322., 233.), SMALL, [-.05, .004, -.007])}


class Controller(threading.Thread):
    """kaivuri-control's socket: arms on the ARM flag, applies a DRIVE row at once, neutral on DISARM."""

    def __init__(self, path):
        super().__init__(daemon=True)
        self.listener = socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET)
        self.listener.bind(str(path)); self.listener.listen()
        self.counting, self.state, self.healthy, self.applied, self.replies = True, 'disarmed', True, [0.] * 6, 0

    def run(self):
        while True:
            peer, _ = self.listener.accept()
            while packet := peer.recv(8192):
                _, _, op, flags, *_ = client.HEADER.unpack_from(packet)
                if op == client.DRIVE and flags & client.ARM:
                    self.state = 'armed'
                elif op == client.DRIVE and self.state == 'armed':
                    self.applied = np.frombuffer(packet, '<f4', 6, client.HEADER.size).tolist()
                elif op == client.DISARM and not self.counting:
                    self.state, self.applied = 'disarmed', [0.] * 6
                elif op == client.STATUS:
                    self.replies += 1
                    slew = self.replies % 1000 * 1e-3
                    peer.send(json.dumps({
                        'state': self.state, 'reason': 'test', 'imu_healthy': self.healthy, 'fk_valid': self.healthy,
                        'angles_rad': [slew, -.5, 1.3, -1.4],
                        'applied_action': [slew, *APPLIED] if self.counting else self.applied,
                        'cabin_tilt_quat_wxyz': [1, 0, 0, 0], 'fk_joint_xyz_m': [[0, 0, .1045]] * 4}).encode())


def build_writer(folder):
    """libkaivuri_frames.so with a C call for its FrameWriter, so the fake stores are the real format."""
    shim, library = folder / 'writer.cpp', folder / 'libkaivuri_frames.so'
    shim.write_text('''#include "kaivuri/frame_store.hpp"
extern "C" void *writer_open(const char *path, uint32_t w, uint32_t h, uint32_t ir_index, uint32_t bytes) {
    return new kaivuri::FrameWriter(path, w, h, ir_index, bytes);
}
extern "C" int writer_publish(void *writer, const FrameMetadata *m, const void *pixels) {
    return static_cast<kaivuri::FrameWriter *>(writer)->publish(*m, pixels);
}
''')
    subprocess.run(['g++', '-std=c++17', '-shared', '-fPIC', '-pthread', f'-I{NATIVE}/include', str(shim),
                    str(NATIVE / 'src/frame_store.cpp'), '-o', str(library)], check=True)
    lib = ctypes.CDLL(str(library))
    lib.writer_open.restype, lib.writer_open.argtypes = ctypes.c_void_p, [ctypes.c_char_p] + [ctypes.c_uint32] * 4
    lib.writer_publish.argtypes = [ctypes.c_void_p, ctypes.POINTER(Metadata), ctypes.c_char_p]
    return library, lib


class Frames(threading.Thread):
    """IR stores of both cameras and the depth stores and calibration files of `cameras`, 30 frames a second."""

    def __init__(self, lib, folder, cameras):
        super().__init__(daemon=True)
        self.lib, self.stores, self.sequence, self.running = lib, [], 0, True
        folder.mkdir()
        for name, cam in CAMERAS.items():
            self.add(folder / f'{cam["serial"]}-ir{cam["ir_index"]}.frame', cam['ir_index'], 1)
            if name in cameras:
                (folder / f'{cam["serial"]}-depth.json').write_text(json.dumps(cameras[name]))
                self.add(folder / f'{cam["serial"]}-depth.frame', 0, 2)

    def add(self, path, ir_index, size):
        pixels = np.arange(W * H, dtype=f'<u{size}').tobytes()
        self.stores.append((self.lib.writer_open(str(path).encode(), W, H, ir_index, size), ir_index, size, pixels))

    def run(self):
        while self.running:
            self.sequence += 1
            for writer, ir_index, size, pixels in self.stores:
                m = Metadata(sequence=self.sequence, host_monotonic_ns=time.monotonic_ns(), width=W, height=H,
                             stride=W * size, ir_index=ir_index, pixel_bytes=len(pixels))
                self.lib.writer_publish(writer, ctypes.byref(m), pixels)
            time.sleep(1 / 30)


class Listener:
    """A bridge process and everything it publishes."""

    def __init__(self, command):
        self.node = rclpy.create_node('bridge_topics_test')
        self.got = {}
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        for topic, kind, qos in (
                ('/joint_states', JointState, 500), ('/excavator/applied_command', Float32MultiArray, 500),
                ('/excavator/joint_angles', Float32MultiArray, 500), ('/excavator/feedback_healthy', Bool, 500),
                ('/tf_static', TFMessage, latched),
                *((f'/excavator/cameras/{name}/{leaf}', kind, 10) for name in CAMERAS for leaf, kind in (
                    ('image_raw', Image), ('camera_info', CameraInfo),
                    ('depth/image_raw', Image), ('depth/camera_info', CameraInfo)))):
            self.got[topic] = []
            self.node.create_subscription(kind, topic, self.got[topic].append, qos)
        self.command = self.node.create_publisher(Float32MultiArray, '/excavator/command', 1)
        self.process = subprocess.Popen([str(c) for c in command])

    def wait(self, *topics, more=1, timeout=20):
        """Spin until each topic has `more` new messages; returns the newest of each."""
        want = {t: len(self.got[t]) + more for t in topics}
        self.until(lambda: all(len(self.got[t]) >= n for t, n in want.items()), topics, timeout)
        return [self.got[t][-1] for t in topics]

    def until(self, condition, what, timeout=20, command=None):
        end = time.monotonic() + timeout
        while not condition():
            assert self.process.poll() is None, f'the bridge exited with {self.process.returncode}'
            assert time.monotonic() < end, f'timed out: {what}'
            if command is not None:
                self.command.publish(Float32MultiArray(data=command))
            rclpy.spin_once(self.node, timeout_sec=.02)

    def close(self):
        self.process.send_signal(signal.SIGINT)
        try:
            self.process.wait(10)
        except subprocess.TimeoutExpired:
            self.process.kill(); self.process.wait()
        self.node.destroy_node()


def frame_transforms(messages):
    """{child: (parent, R, t)} of the newest /tf_static."""
    out = {}
    for m in messages[-1].transforms:
        t, q = m.transform.translation, m.transform.rotation
        x, y, z, w = q.x, q.y, q.z, q.w
        assert abs(x * x + y * y + z * z + w * w - 1) < 1e-6
        R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                      [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                      [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])
        out[m.child_frame_id] = m.header.frame_id, R, np.array([t.x, t.y, t.z])
    return out


def check_same(a, b):
    assert a[0] == b[0] and np.allclose(a[1], b[1], atol=1e-7) and np.allclose(a[2], b[2], atol=1e-9), (a, b)


def matrix(i, turned):
    ppx, ppy = (W - 1 - i['ppx'], H - 1 - i['ppy']) if turned else (i['ppx'], i['ppy'])
    return np.array([[i['fx'], 0, ppx], [0, i['fy'], ppy], [0, 0, 1]])


def depth_matrix(c, turned):
    """The SDK's calibration, for pixels that the disparity shift moved to the left on the sensor."""
    return matrix({**c['depth_intrinsics'], 'ppx': c['depth_intrinsics']['ppx'] - c['disparity_shift']}, turned)


def pixels(K, p):
    uv = p @ K.T
    return uv[:, :2] / uv[:, 2:]


def check_projection(transform, c, turned, K_depth, K_ir):
    """Published depth pixels taken to the IR image over TF land where the SDK's own calibration puts them."""
    _, R, t = transform
    random = np.random.default_rng(0)
    uv = np.c_[random.uniform(0, [W, H], (500, 2)), np.ones(500)]
    z = random.uniform(.1, .9, (500, 1))
    p = uv @ np.linalg.inv(K_depth).T * z  # in <name>_camera
    ros = pixels(K_ir, (p - t) @ R)
    raw = np.c_[W - 1 - uv[:, 0], H - 1 - uv[:, 1], uv[:, 2]] if turned else uv
    e = c['depth_to_ir_extrinsics']
    q = raw @ np.linalg.inv(depth_matrix(c, False)).T * z  # rs2_deproject_pixel_to_point
    r = e['rotation_column_major']
    q = np.array([[sum(r[k + 3 * j] * a[j] for j in range(3)) + e['translation_m'][k] for k in range(3)] for a in q])
    sdk = pixels(matrix(c['ir_intrinsics'], False), q)
    if turned:
        sdk = [W - 1, H - 1] - sdk
    assert np.allclose(ros, sdk, rtol=0, atol=1e-4), np.abs(ros - sdk).max()  # pixels


def check_images(bridge, cameras, cpp):
    topics = [f'/excavator/cameras/{name}/' for name in CAMERAS]
    bridge.wait(*(t + 'image_raw' for t in topics), *(f'/excavator/cameras/{name}/depth/{leaf}' for name in cameras
                                                      for leaf in ('image_raw', 'camera_info')))
    for name, cam in CAMERAS.items():
        got = {leaf: bridge.got[f'/excavator/cameras/{name}/{leaf}'] for leaf in (
            'image_raw', 'camera_info', 'depth/image_raw', 'depth/camera_info')}
        assert {m.header.frame_id for m in got['image_raw']} == {f'{name}_ir_optical'}
        assert bool(got['camera_info']) == (cpp and name in cameras)  # the Python bridge has none
        assert {m.header.frame_id for m in got['camera_info']} <= {f'{name}_ir_optical'}
        if name not in cameras:
            assert not got['depth/image_raw'] and not got['depth/camera_info']
            continue
        for leaf in ('depth/image_raw', 'depth/camera_info'):
            assert {m.header.frame_id for m in got[leaf]} == {f'{name}_camera'}
        c, turned = cameras[name], cam.get('rotation_deg') == 180
        K_ir = matrix(c['ir_intrinsics'], turned)
        if cpp:
            assert np.allclose(np.reshape(got['camera_info'][-1].k, (3, 3)), K_ir)
        frames = frame_transforms(bridge.got['/tf_static'])
        assert frames[f'{name}_ir_optical'][0] == f'{name}_camera'
        check_projection(frames[f'{name}_ir_optical'], c, turned,
                         np.reshape(got['depth/camera_info'][-1].k, (3, 3)), K_ir)


def check_applied(bridge, controller):
    states, applied, healthy = '/joint_states', '/excavator/applied_command', '/excavator/feedback_healthy'
    # DDS drops a state sample now and then while it carries the images too: count without them.
    for subscription in [s for s in bridge.node.subscriptions if '/cameras/' in s.topic_name]:
        bridge.node.destroy_subscription(subscription)
    bridge.wait(states, applied, more=20)
    bridge.got[states].clear(); bridge.got[applied].clear()
    layout = bridge.wait(states, applied, more=50)[1].layout
    assert [(d.label, d.size, d.stride) for d in layout.dim] == [('slew,lift,tilt,scoop', 4, 4)]
    # The slew value names the status: each joint_states has its applied_command and the other way round.
    slews = [np.float32([m.position[0] for m in bridge.got[states]]),
             np.float32([m.data[0] for m in bridge.got[applied]])]
    first, last = max(s[0] for s in slews), min(s[-1] for s in slews)
    slews = [s[(s >= first) & (s <= last)] for s in slews]
    assert len(slews[0]) > 40 and np.array_equal(*slews), slews
    assert np.allclose([m.data[1:] for m in bridge.got[applied]], [-.2, -.3, .4])  # native_command_sign
    assert bridge.got[healthy][-1].data and bridge.got['/excavator/joint_angles']

    controller.state, controller.healthy = 'fault', False
    bridge.until(lambda: not bridge.got[healthy][-1].data, 'unhealthy feedback')
    bridge.got['/excavator/joint_angles'].clear()
    bridge.wait(states, applied, more=10)
    assert np.allclose(bridge.got[applied][-1].data[1:], [-.2, -.3, .4]) and not bridge.got['/excavator/joint_angles']

    # Out over /excavator/command and back: the controller holds native demand, applied_command the command again.
    controller.state, controller.healthy, controller.counting = 'disarmed', True, False
    bridge.until(lambda: not any(bridge.got[applied][-1].data), 'neutral while disarmed')
    assert bridge.node.count_subscribers('/excavator/command') == 1  # this bridge only
    bridge.until(lambda: controller.state == 'armed', 'arming', command=[0.] * 4)
    command = [.5, -.25, .75, -1.]
    bridge.until(lambda: list(bridge.got[applied][-1].data) == command, 'the command applied', command=command)
    assert controller.applied == [.5, .25, -.75, -1., 0, 0]
    bridge.until(lambda: not any(bridge.got[applied][-1].data), 'neutral after the command timeout')
    assert controller.state == 'disarmed'


def replay_session(folder, cameras):
    """The parts of a recorded take that replay reads: two seconds of status and frames."""
    episode = folder / 'episode-1.ready'
    episode.mkdir(parents=True)
    for key, name in (('cam1', 'arm'), ('cam2', 'cabin')):
        (folder / f'{key}.depth.json').write_text(json.dumps(cameras[name]))
        (episode / f'{key}.y8').write_bytes(bytes(60 * W * H))
    status = {'state': 'armed', 'imu_healthy': True, 'fk_valid': True, 'angles_rad': [0, -.5, 1.3, -1.4],
              'cabin_tilt_quat_wxyz': [1, 0, 0, 0], 'fk_joint_xyz_m': [[0, 0, .1045]] * 4}
    rows = [{'frame_index': i * 3 // 10, 'status': {**status, 'host_monotonic_ns': i * 10_000_000,
                                                    'applied_action': [.1, *APPLIED]}} for i in range(200)]
    (episode / 'samples.jsonl').write_text('\n'.join(map(json.dumps, rows)))


def main():
    binary = Path(get_package_prefix('kaivuri_bridge')) / 'lib/kaivuri_bridge/kaivuri_bridge'
    mounts = NATIVE / 'heightmaps/calibration.json'
    script = [sys.executable, '-B', NATIVE / 'ros2/kaivuri_bridge.py']
    rclpy.init()
    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder)
        library, lib = build_writer(folder)

        def command(cpp, socket_path, frames, calibration, profile=PROFILE):
            if cpp:
                values = dict(socket=socket_path, frames=frames, profile=profile, commands='true', camera_hz='30.0')
                if calibration:
                    values['calibration'] = calibration
                return [binary, '--ros-args', *(a for k, v in values.items() for a in ('-p', f'{k}:={v}'))]
            return [*script, 'live', '--socket', socket_path, '--frames', frames, '--library', library, '--commands',
                    '--gamepad', 'none', '--profile', profile, *(['--calibration', calibration] if calibration else [])]

        results = {}
        # Without --depth there is no camera calibration to take the arm's IR frame from: its images still name it, TF
        # leaves it out. Without the mounts' calibration the IR frames hang on their depth frames alone.
        for case, cameras, calibration_path in (('recorded', RECORDED, mounts), ('general', GENERAL, mounts),
                                                ('no arm depth, no mounts', {'cabin': RECORDED['cabin']}, None)):
            for cpp in (True, False):
                run = folder / f'{case}-{cpp}'.replace(' ', '')
                controller = Controller(f'{run}.sock'); controller.start()
                frames = Frames(lib, run, cameras); frames.start()
                bridge = Listener(command(cpp, f'{run}.sock', run, calibration_path))
                try:
                    bridge.wait('/tf_static')
                    check_images(bridge, cameras, cpp)
                    if case == 'recorded':
                        check_applied(bridge, controller)
                    static = results[case, cpp] = frame_transforms(bridge.got['/tf_static'])
                finally:
                    bridge.close(); frames.running = False; frames.join()
                parents = {'upper_carriage': 'cabin', 'tilt_boom': 'arm'} if calibration_path else {}
                assert {(p, c) for c, (p, _, _) in static.items()} == {
                    *((f'{n}_camera', f'{n}_ir_optical') for n in cameras),
                    *((p, f'{n}_camera') for p, n in parents.items())}
                print(f'{"C++" if cpp else "Python"} bridge, {case}: ok')
            for child, transform in results[case, True].items():
                check_same(transform, results[case, False][child])
        for child, expected in (('arm_ir_optical', [-.0498959497, 0, 0]), ('cabin_ir_optical', [0, 0, 0])):
            _, R, t = results['recorded', True][child]
            assert np.allclose(R, EYE) and np.allclose(t, expected, atol=1e-9), (child, R, t)

        replay_session(folder / 'session', GENERAL)
        bridge = Listener([*script, 'replay', folder / 'session'])
        try:
            bridge.wait('/tf_static', '/excavator/applied_command',
                        *(f'/excavator/cameras/{n}/image_raw' for n in CAMERAS))
            assert np.allclose(bridge.got['/excavator/applied_command'][-1].data, [.1, -.2, -.3, .4])
            static = frame_transforms(bridge.got['/tf_static'])
            for name in CAMERAS:
                assert bridge.got[f'/excavator/cameras/{name}/image_raw'][-1].header.frame_id == f'{name}_ir_optical'
                check_same(static[f'{name}_ir_optical'], results['general', True][f'{name}_ir_optical'])
        finally:
            bridge.close()
        print('Python bridge, replay: ok')

        profile = folder / 'profile.json'
        profile.write_text(json.dumps({**json.loads(PROFILE.read_text()), 'native_command_sign': [1, -1, .5, 1]}))
        run = folder / 'recorded-True'
        Controller(folder / 'sign.sock').start()
        for cpp in (True, False):
            failed = subprocess.run([str(c) for c in command(cpp, folder / 'sign.sock', run, None, profile)],
                                    capture_output=True, text=True, timeout=20)
            assert failed.returncode and 'native_command_sign must be 1 or -1' in failed.stderr, failed.stderr
        print('Both bridges refuse a command sign that is not 1 or -1')
    rclpy.shutdown()


if __name__ == '__main__':
    main()
