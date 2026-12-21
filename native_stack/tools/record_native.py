"""Launch native controller, dual-IR camera and recorder; no Python capture loop.

A=start/save, B=discard, X=pump, Y=re-arm. The recorder arms itself and re-arms
after controller faults; sticks drive at all times. PWM is live by default (the
servo/pump power switch is the cut-off); --dry and --synthetic never open I2C.
Export is a separate post-session step, after controller shutdown.
Depth (Z16 from the cameras' stereo ASIC, same resolution as IR) is recorded for both
cameras by default as lossless zstd; --depth none restores IR-only capture.
"""
import argparse
import fcntl
import hashlib
import json
import os
import sys
from pathlib import Path
import signal
import subprocess
import tempfile
import time
import uuid

from client import stop
from native_sessions import check_resume

SOURCE = Path(__file__).resolve().parents[1]
PROJECT = SOURCE.parent
from machine_profile import camera
CAM1, CAM2 = camera('arm')[0], camera('cabin')[0]  # camera 1: wrist (mounted upside down), camera 2: cabin


def wait_for(path, process, timeout=15):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f'{process.args[0]} exited during startup: {process.returncode}')
        if path.exists():
            return
        time.sleep(.02)
    raise TimeoutError(f'timed out waiting for {path}')


def main():
    # A launcher started in the background by a non-interactive shell inherits an ignored
    # SIGINT; restore it so a scripted stop still saves the active take and shuts down.
    signal.signal(signal.SIGINT, signal.default_int_handler)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--session', type=Path, required=True, help='raw session directory; new unless --resume')
    p.add_argument('--resume', action='store_true', help='append a new recording run to an existing session')
    p.add_argument('--task', required=True)
    p.add_argument('--build', type=Path, default=SOURCE / 'build')
    p.add_argument('--profile', type=Path, default=PROJECT / 'configuration_files/profiles/jetson')
    p.add_argument('--safety', type=Path, default=SOURCE / 'config/safety.yaml')
    p.add_argument('--gamepad', help='Xbox evdev path, e.g. /dev/input/by-id/...-event-joystick')
    p.add_argument('--camera1', default=f'{CAM1}:2')
    p.add_argument('--camera2', default=f'{CAM2}:1')
    p.add_argument('--fps', type=int, default=30)
    p.add_argument('--resolution', choices=('640x480', '848x480', '1280x720'), default='640x480',
                   help='IR and depth size for both cameras; VLA training and inference use 640x480')
    p.add_argument('--control-hz', type=int, default=200)
    p.add_argument('--max-episode-s', type=float, default=180)
    p.add_argument('--max-pair-skew-ms', type=float, default=40)
    p.add_argument('--live-view', action='store_true', help='optional separate Rerun preview; off by default')
    p.add_argument('--rotate-camera1', action=argparse.BooleanOptionalAction, default=True,
                   help='rotate camera 1 capture by 180 degrees for its upside-down mount')
    p.add_argument('--view-rotate-camera1', action=argparse.BooleanOptionalAction, default=False,
                   help='camera 1 preview rotation for the upside-down mount; raw recording is unchanged')
    p.add_argument('--view-fps', type=float, default=10, help='preview rate cap; recording FPS is unchanged')
    p.add_argument('--view-python', type=Path, default=PROJECT / '.venv-rerun/bin/python')
    p.add_argument('--serial', default='/dev/ttyACM0')
    p.add_argument('--dry', action='store_true', help='do not open I2C; implied by --synthetic')
    p.add_argument('--live-pwm', action='store_true', help=argparse.SUPPRESS)  # old flag; live is the default
    p.add_argument('--enable-slew', action='store_true')
    p.add_argument('--enable-tracks', action='store_true')
    p.add_argument('--depth', choices=('both', 'cam1', 'cam2', 'none', 'heightmaps'), default='both',
                   help='record Z16 or fused 5 Hz heightmaps without saving Z16')
    for k in (1, 2):
        p.add_argument(f'--cam{k}-disparity-shift', type=int, default=0, choices=range(0, 256), metavar='N',
                       help=f'camera {k} depth window closer (640x480: ~19290/(126+N) to 19290/N mm); 0 = default')
    p.add_argument('--depth-units-um', type=int, default=1000, choices=(100, 1000),
                   help='depth step; 100 removes the 1 mm steps at close range (saved as depth_scale_m)')
    p.add_argument('--depth-clamp-mm', type=int, default=0,
                   help='camera drops depth beyond this; 0 = no clamp (heightmaps: pipeline config)')
    p.add_argument('--exposure-us', type=float)
    p.add_argument('--gain', type=float)
    p.add_argument('--synthetic', action='store_true', help='simulated cameras and IMUs, dry only')
    p.add_argument('--bench-seconds', type=float, help='automatic zero-command recording, dry only')
    p.add_argument('--bench-episodes', type=int, default=1, help='automatic takes in one bench session')
    p.add_argument('--bench-sine', type=float, default=0,
                   help='dry bench only: per-joint sine command amplitude in (0, 1] instead of zero commands')
    args = p.parse_args()
    heightmaps = args.depth == 'heightmaps'
    hm_tools = SOURCE / 'heightmaps'
    if heightmaps:
        if args.synthetic or args.resolution != '640x480' or args.fps != 30:
            p.error('heightmaps require real calibrated cameras at 640x480 and 30 FPS')
        if (args.camera1, args.camera2, args.rotate_camera1) != (f'{CAM1}:2', f'{CAM2}:1', True):
            p.error('heightmaps require the calibrated IR camera setup')
        pipeline = json.loads((SOURCE / 'config/heightmap_pipeline.json').read_text())
        capture = pipeline['capture']
        args.cam1_disparity_shift = capture['arm_disparity_shift']
        args.cam2_disparity_shift = capture['cabin_disparity_shift']
        args.depth_units_um = capture['depth_units_um']
        args.depth_clamp_mm = capture['depth_clamp_mm']
    if args.resume and not args.session.is_dir():
        p.error('--resume requires an existing native session directory')
    if args.session.exists() and not args.resume:
        p.error('--session already exists; use --resume to append or choose a new directory')
    if not args.task.strip():
        p.error('--task must not be empty')
    live_pwm = not (args.dry or args.synthetic)
    if not args.bench_seconds and not args.gamepad:
        p.error('--gamepad required outside --bench-seconds mode')
    if args.bench_seconds is not None and args.bench_seconds <= 0:
        p.error('--bench-seconds must be positive')
    if args.bench_seconds is None and (args.bench_episodes != 1 or args.bench_sine):
        p.error('--bench-episodes/--bench-sine require --bench-seconds')
    if args.bench_episodes < 1 or not 0 <= args.bench_sine <= 1:
        p.error('--bench-episodes must be >= 1 and --bench-sine in [0, 1]')
    if args.resolution == '1280x720' and args.depth == 'both' and not args.synthetic:
        p.error('1280x720 depth on both cameras stalls camera 1 on the shared USB root; use --depth cam2 (or cam1/none)')
    if args.synthetic and not args.bench_seconds:
        p.error('--synthetic requires --bench-seconds')
    specs = [args.camera1, args.camera2]
    parsed = [spec.split(':') for spec in specs]
    if (any(len(s) != 2 or not s[0].replace('-', '').replace('_', '').isalnum() or s[1] not in ('1', '2') for s in parsed)
            or parsed[0][0] == parsed[1][0]):
        p.error('select two different physical cameras as SERIAL:IR_INDEX')
    args.session = args.session.resolve()
    args.build, args.profile, args.safety = (path.resolve() for path in (args.build, args.profile, args.safety))
    args.session.parent.mkdir(parents=True, exist_ok=True)
    # Capture the exact calibration and source bytes before launching the services.
    snapshots = {str(path.relative_to(PROJECT)): path.read_bytes() for path in args.profile.rglob('*') if path.is_file() and path.is_relative_to(PROJECT)}
    if not args.profile.is_relative_to(PROJECT):
        snapshots.update({f'profile/{path.relative_to(args.profile)}': path.read_bytes() for path in args.profile.rglob('*') if path.is_file()})
    snapshots['safety.yaml'] = args.safety.read_bytes()
    for name in ('src/core.cpp', 'src/control_main.cpp', 'src/camera_main.cpp', 'src/record_main.cpp',
                 'src/frame_store.cpp', 'include/kaivuri/core.hpp', 'include/kaivuri/frame_store.hpp', 'CMakeLists.txt',
                 'src/util.cpp', 'include/kaivuri/util.hpp', 'src/gamepad.cpp', 'include/kaivuri/gamepad.hpp',
                 'src/pwm.cpp', 'include/kaivuri/pwm.hpp', 'tools/record_native.py', 'tools/native_sessions.py'):
        snapshots['native_stack/' + name] = (SOURCE / name).read_bytes()
    if heightmaps:
        for name in ('config/heightmap_pipeline.json', 'config/arm_model.npz',
                     'heightmaps/calibration.json', 'heightmaps/fastdem.yaml',
                     'heightmaps/fastdem_replay', 'heightmaps/log_heightmaps.py',
                     'heightmaps/mapper.py', 'heightmaps/excavator_map.hpp'):
            snapshots['native_stack/' + name] = (SOURCE / name).read_bytes()
    executable_hashes = {name: hashlib.sha256((args.build / name).read_bytes()).hexdigest()
                         for name in ('kaivuri-control', 'kaivuri-camera', 'kaivuri-record')}
    revision = subprocess.run(['git', '-C', str(PROJECT), 'rev-parse', 'HEAD'], capture_output=True, text=True)
    revision = revision.stdout.strip() if revision.returncode == 0 else 'uncommitted-deployment'
    if args.live_view and not args.view_python.exists():
        p.error('Rerun environment missing; install rerun-sdk==0.26.2 in .venv-rerun or use --view-python')
    if not 0 < args.view_fps <= 90:
        p.error('--view-fps must be in (0, 90]')
    session_root = args.session
    # A sibling lock keeps the original session immutable during validation, and
    # also serializes two launchers attempting to append to the same session.
    session_lock = (session_root.parent / f'.{session_root.name}.recording.lock').open('a+b')
    try:
        fcntl.flock(session_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        p.error('session is already recording or being backed up')
    depth_keys = {'both': ['cam1', 'cam2'], 'cam1': ['cam1'], 'cam2': ['cam2'], 'none': [], 'heightmaps': []}[args.depth]
    saved_episodes = 0
    if args.resume:
        if heightmaps or (session_root / 'provenance/native_stack/config/heightmap_pipeline.json').exists():
            first_run_maps = session_root / 'provenance/native_stack/config/heightmap_pipeline.json'
            if not heightmaps or not first_run_maps.is_file():
                p.error('resume requires the original heightmap capture mode')
        expected = {'fps': args.fps, 'enable_slew': args.enable_slew, 'enable_tracks': args.enable_tracks,
            'depth': depth_keys, 'live_pwm': live_pwm, 'simulated_imu': args.synthetic,
            'control_hz': args.control_hz, 'camera_order': specs,
            'camera_rotations_deg': [180 if args.rotate_camera1 else 0, 0], 'resolution': args.resolution,
            'calibration': {name: hashlib.sha256(data).hexdigest() for name, data in snapshots.items()
                if name == 'safety.yaml' or name.startswith(('configuration_files/profiles/', 'profile/'))}}
        try:
            saved_episodes = check_resume(session_root, expected)
        except (ValueError, KeyError, OSError) as error:
            p.error(f'cannot resume: {error}')
        # Each invocation keeps its own task, calibration and source provenance.
        # Earlier session.json/provenance and all original episodes are untouched.
        runs = session_root / 'recordings'
        last_run = max([1, *[int(path.name.split('-')[1]) for path in runs.glob('run-*')
                           if path.is_dir() and path.name.split('-')[1].isdigit()]])
        args.session = runs / f'run-{last_run + 1:06d}-{uuid.uuid4().hex[:8]}'
        args.session.parent.mkdir(exist_ok=True)
    elif session_root.exists():
        p.error('--session already exists; use --resume to append or choose a new directory')
    print(f'Session: {session_root}\nSaved episodes: {saved_episodes}; next ep {saved_episodes + 1}\n'
          f'Task for new takes: {args.task}', flush=True)
    processes = []
    viewer = None
    rc = 1

    def view(*argv):
        return subprocess.Popen([str(args.view_python), str(SOURCE / 'tools/view_native.py'), *argv,
                                 '--max-fps', str(args.view_fps), *(['--rotate-camera1'] if args.view_rotate_camera1 else [])],
                                start_new_session=True)
    try:
        with tempfile.TemporaryDirectory(prefix='kvr-') as tmp:
            runtime = Path(tmp)
            flags = [flag for flag, enabled in (('--enable-slew', args.enable_slew), ('--enable-tracks', args.enable_tracks)) if enabled]
            control_args = [str(args.build / 'kaivuri-control'), '--profile', str(args.profile), '--safety', str(args.safety),
                            '--socket', str(runtime / 'control.sock'), '--control-hz', str(args.control_hz), *flags]
            if args.bench_seconds is not None:
                # Each take also waits for arming and its disk flush.
                bench_total = (args.bench_seconds + 30) * args.bench_episodes + 30
                control_args += ['--duration-s', str(bench_total), '--timing-csv', str(runtime / 'control-timing.csv')]
            control_args += ['--simulate-imu'] if args.synthetic else ['--serial', args.serial]
            if live_pwm:
                control_args.append('--live-pwm')
            controller = subprocess.Popen(control_args, start_new_session=True)
            processes.append(controller)
            wait_for(runtime / 'control.sock', controller)
            camera_args = [str(args.build / 'kaivuri-camera'), '--camera', specs[0], '--camera', specs[1],
                           '--output-dir', str(runtime / 'cameras'), '--fps', str(args.fps),
                           '--width', args.resolution.split('x')[0], '--height', args.resolution.split('x')[1]]
            if args.rotate_camera1:
                camera_args += ['--rotate-180', parsed[0][0]]
            depth_cams = {'both': (0, 1), 'cam1': (0,), 'cam2': (1,), 'none': (), 'heightmaps': (0, 1)}[args.depth]
            shifts = (args.cam1_disparity_shift, args.cam2_disparity_shift)
            for k in depth_cams:
                camera_args += ['--depth', parsed[k][0], '--disparity-shift', f'{parsed[k][0]}:{shifts[k]}']
            if depth_cams:
                camera_args += ['--depth-units-um', str(args.depth_units_um),
                                '--depth-clamp-mm', str(args.depth_clamp_mm)]
            if args.synthetic:
                camera_args.append('--synthetic')
            if args.exposure_us is not None:
                camera_args += ['--exposure-us', str(args.exposure_us)]
            if args.gain is not None:
                camera_args += ['--gain', str(args.gain)]
            cameras = subprocess.Popen(camera_args, start_new_session=True)
            processes.append(cameras)
            files = [runtime / 'cameras' / f'{serial}-ir{index}.frame' for serial, index in parsed]
            depth_files = {k: runtime / 'cameras' / f'{parsed[k][0]}-depth.frame' for k in depth_cams}
            for path in [*files, *depth_files.values()]:
                wait_for(path, cameras)
            # USB streams start sequentially; allow exposure/callback timing to settle
            # before the recorder can arm or begin its first take.
            time.sleep(1)
            if cameras.poll() is not None:
                raise RuntimeError('camera service exited during warmup')
            recorder_args = [str(args.build / 'kaivuri-record'), '--socket', str(runtime / 'control.sock'),
                             '--root', str(args.session), '--task', args.task, '--revision', revision,
                             '--episode-offset', str(saved_episodes),
                             '--fps', str(args.fps), '--max-episode-s', str(args.max_episode_s),
                             '--max-pair-skew-ms', str(args.max_pair_skew_ms), *flags]
            for file in files:
                recorder_args += ['--camera-file', str(file)]
            logger = None
            if heightmaps:
                hm_ready = runtime / 'heightmap.ready'
                env = dict(os.environ, PYTHONPATH=str(SOURCE / 'tools'),
                           OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')
                logger = subprocess.Popen([sys.executable, str(hm_tools / 'log_heightmaps.py'),
                    '--root', str(args.session), '--frames', str(runtime / 'cameras'),
                    '--socket', str(runtime / 'control.sock'), '--library', str(args.build / 'libkaivuri_frames.so'),
                    '--profile', str(args.profile), '--calibration', str(hm_tools / 'calibration.json'),
                    '--fastdem', str(hm_tools / 'fastdem_replay'), '--config', str(hm_tools / 'fastdem.yaml'),
                    '--serials', parsed[1][0], parsed[0][0], '--ready', str(hm_ready)],
                    env=env, start_new_session=True)
                processes.append(logger)
                wait_for(hm_ready, logger)
            else:
                for k, file in depth_files.items():
                    recorder_args += [f'--cam{k + 1}-depth-file', str(file)]
            if args.bench_seconds is not None:
                recorder_args += ['--scripted', '--auto-record-s', str(args.bench_seconds),
                                  '--auto-episodes', str(args.bench_episodes)]
                if args.bench_sine:
                    recorder_args += ['--auto-sine', str(args.bench_sine)]
            else:
                recorder_args += ['--gamepad', args.gamepad]
            recorder = subprocess.Popen(recorder_args, stdin=subprocess.DEVNULL, start_new_session=True)
            processes.append(recorder)
            if args.live_view:
                viewer = view('--camera-file', str(files[0]), '--camera-file', str(files[1]),
                              '--socket', str(runtime / 'control.sock'), '--library', str(args.build / 'libkaivuri_frames.so'))
            try:
                while logger is not None and recorder.poll() is None:
                    if logger.poll() is not None:
                        recorder.send_signal(signal.SIGINT)
                        recorder.wait(timeout=20)
                        raise RuntimeError(f'heightmap logger exited ({logger.returncode})')
                    time.sleep(.05)
                rc = recorder.wait()
            except KeyboardInterrupt:
                recorder.send_signal(signal.SIGINT)
                rc = recorder.wait(timeout=20)
            finally:
                if logger is not None:
                    stop([logger])
                    if rc == 0 and (logger.returncode or any(
                            not (ep / 'heightmaps.npz').is_file() for ep in args.session.glob('episode-*.ready'))):
                        print('Incomplete heightmaps; native IR and telemetry retained.', file=sys.stderr)
                        rc = 1
                # Stop recorder before controller and cameras, including startup failures.
                for proc in reversed(processes):
                    stop([proc])
                if args.session.exists() and (runtime / 'control-timing.csv').exists():
                    (args.session / 'control-timing.csv').write_bytes((runtime / 'control-timing.csv').read_bytes())
                if viewer is not None and args.bench_seconds is not None and rc == 0:
                    if viewer.poll() is None:
                        viewer.terminate(); viewer.wait(timeout=10)
                    viewer = view(str(args.session))
                    print('Capture and hardware processes stopped. Rerun remains available; Ctrl+C closes it.', flush=True)
                    try:
                        viewer.wait()
                    except KeyboardInterrupt:
                        pass
    finally:
        if viewer is not None:
            stop([viewer])
        for proc in reversed(processes):
            stop([proc])
        if args.session.exists():
            provenance = args.session / 'provenance'
            provenance.mkdir(exist_ok=True)
            for name, data in snapshots.items():
                dest = provenance / name
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(data)
            (provenance / 'manifest.json').write_text(json.dumps({'revision': revision,
                'files': {name: hashlib.sha256(data).hexdigest() for name, data in snapshots.items()},
                'executables': executable_hashes, 'camera_order': specs, 'controller_arguments': control_args,
                'camera_arguments': camera_args, 'camera_rotations_deg': [180 if args.rotate_camera1 else 0, 0],
                'live_pwm': live_pwm, 'depth': args.depth, 'live_view': args.live_view, 'view_fps': args.view_fps if args.live_view else None,
                'view_camera1_rotation_deg': 180 if args.view_rotate_camera1 else 0}, indent=2) + '\n')
    if rc == 0:
        print(f'Native recording complete: {session_root}\nRun: {args.session}\n'
              'Export with export_episodes.py using the session directory after recording.')
    raise SystemExit(rc)


if __name__ == '__main__':
    main()
