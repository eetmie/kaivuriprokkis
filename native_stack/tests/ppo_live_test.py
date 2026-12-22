"""ppo_live.py against a simulated controller: the packaged bundle (verified at load) tracks a
circle and stick commands on an ideal plant, and the stops disarm. No devices."""
import math
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np

NATIVE = Path(sys.argv[1])
sys.path.insert(0, str(NATIVE / "tools"))
import client  # noqa: E402
import ppo_live  # noqa: E402
from ppo_policy import Bundle, joint_state  # noqa: E402
from vla_operator import ABS_RZ, ABS_X, BTN_A, BTN_X  # noqa: E402

BUNDLE = NATIVE / "ppo_bundles/controller_pivot"
HOME = np.array([-0.5498, 1.2549, -0.7540, 0.0])


class Plant:
    """kaivuri-control's client interface over joints that turn at valve x full-valve speed."""

    def __init__(self, bundle, response=1.0):
        self.sensors, self.limits, self.response = bundle.sensors, np.array(bundle.contract["joint_speed_limits_rad_s"]), response
        self.q, self.rate, self.valves, self.applied = HOME.copy(), np.zeros(3), np.zeros(3), np.zeros(3)
        self.state, self.ticks, self.armed_for, self.sent = "disarmed", 0, 0, []

    def send(self, op, steps=(), *, flags=0, **_):
        self.sent.append(op)
        if op == client.DISARM:
            self.state, self.valves = "disarmed", np.zeros(3)
        elif op == client.DRIVE:
            self.valves = np.array(steps[0][1:4])
            assert flags & client.DEADMAN and steps[0][0] == steps[0][4] == steps[0][5] == 0
            if flags & client.ARM and self.state != "armed":
                assert not self.valves.any()
                self.armed_for += 1
                self.state = "armed" if self.armed_for >= 25 else "arming"

    def status(self):
        self.ticks += 1
        self.applied = self.valves if self.state == "armed" else np.zeros(3)
        self.rate = self.response * self.applied * np.where(self.applied < 0, self.limits[:, 0], self.limits[:, 1])
        self.q[:3] += 0.01 * self.rate
        pitch = np.cumsum(np.r_[self.q[3] + self.sensors["carriage_pitch_zero_rad"], self.q[:3]]) + self.sensors["mount_pitch_rad"]
        link_rate = np.degrees(np.cumsum(np.r_[0, self.rate]))
        return {"state": self.state, "reason": "test", "control_hz": 100, "live_pwm": False, "imu_healthy": True,
                "ticks": self.ticks, "applied_action": [0, *self.applied, 0, 0],
                "imu_quat_wxyz": [[math.cos(p / 2), 0, math.sin(p / 2), 0] for p in pitch],
                "imu_gyro_dps": [[0, r, 0] for r in link_rate]}

    def close(self):
        pass


class Sticks:
    """Presses A once the run is ready, then holds the given axes; A again after `seconds`."""

    def __init__(self, axes, seconds):
        self.axes, self.polls, self.end = axes, 0, int(seconds * 100)

    def poll(self):
        self.polls += 1
        return [BTN_A] if self.polls in (150, 150 + self.end) else []

    def axis(self, code):
        return self.axes.get(code, 0.0)


def args(**changes):
    values = dict(bundle=str(BUNDLE), mode="circle", radius_mm=50, speed_mm_s=20, direction="ccw", cycles=1,
                  pitch_rate=0.2, max_error_mm=20, gamepad="none", out=None, socket=None, start_control=False, live=False, no_limits=False,
                  pid_gains=str(NATIVE / "config/pid_tuned.yaml"))
    return SimpleNamespace(**{**values, **changes})


bundle = Bundle(BUNDLE)
plant = Plant(bundle)
q, v = joint_state(plant.status()["imu_quat_wxyz"], [[0, 1, 0], [0, 3, 0], [0, 3, 0], [0, 7, 0]], bundle.sensors)
assert np.allclose(q, HOME, atol=1e-9) and np.allclose(v, np.radians([2, 0, 4, 1]))

plant = Plant(bundle)
result = ppo_live.run(args(), control=plant)
assert result["outcome"] == "finished" and result["tracking_max_mm"] < 10 and result["angle_max_deg"] < 3, result
assert plant.sent[-1] == client.DISARM and plant.state == "disarmed"

start = bundle.kin.pose_jacobian(HOME[None])[0][0]
plant = Plant(bundle)
result = ppo_live.run(args(mode="gamepad"), control=plant, pad=Sticks({ABS_X: -1.0, ABS_RZ: 1.0}, 3))
moved = bundle.kin.pose_jacobian(plant.q[None])[0][0] - start
assert result["outcome"] == "stopped by the operator", result
turned = math.atan2(math.sin(moved[2]), math.cos(moved[2]))
assert -0.07 < moved[0] < -0.03 and abs(moved[1]) < 0.01 and 0.3 < turned < 0.7, moved   # 20 mm/s in, 0.2 rad/s curl

class PidSticks(Sticks):
    """X a moment after A: the profile PID tracks the same stick target."""

    def poll(self):
        return super().poll() + ([BTN_X] if self.polls == 200 else [])


plant = Plant(bundle)
result = ppo_live.run(args(mode="gamepad"), control=plant, pad=PidSticks({ABS_X: -1.0}, 3))
moved = bundle.kin.pose_jacobian(plant.q[None])[0][0] - start
assert result["outcome"] == "stopped by the operator" and result["pid_s"] > 2, result
assert -0.07 < moved[0] < -0.03 and abs(moved[1]) < 0.01 and result["pid_rmse_mm"] < 20, (moved, result)

plant = Plant(bundle, response=0.0)   # valves that do nothing: the tracking-error stop must disarm
result = ppo_live.run(args(speed_mm_s=40, max_error_mm=10), control=plant)
assert result["outcome"].startswith("tracking error") and plant.sent[-1] == client.DISARM, result


class DyingPlant(Plant):
    """The controller goes away three seconds into the run."""

    def status(self):
        if self.ticks > 500:
            raise ConnectionError("the controller closed the connection")
        return super().status()


with tempfile.TemporaryDirectory() as tmp:   # the run so far is still written
    out = Path(tmp) / "run"
    result = ppo_live.run(args(out=str(out)), control=DyingPlant(bundle))
    assert result["outcome"] == "the controller closed the connection" and result["ticks"] > 100, result
    assert len((out / "ticks.csv").read_text().splitlines()) == result["ticks"] + 1

# start_control: a stand-in kaivuri-control that listens on the socket it is given.
FAKE = """#!/usr/bin/env python3
import socket, sys, time
s = socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET)
s.bind(sys.argv[sys.argv.index("--socket") + 1])
s.listen()
time.sleep(30)
"""
with tempfile.TemporaryDirectory() as tmp:
    exe, sock = Path(tmp) / "kaivuri-control", Path(tmp) / "run/control.sock"
    exe.write_text(FAKE)
    exe.chmod(0o755)
    options = SimpleNamespace(build=tmp, profile="p", safety="s", socket=str(sock), serial="tty", live=False)
    procs = []
    try:
        client.start_control(options, procs)
        assert len(procs) == 1 and "--live-pwm" not in procs[0].args
        try:   # a second one must not attach to the first, whose PWM may be live
            client.start_control(options, procs)
            raise AssertionError("attached to a running controller")
        except RuntimeError as error:
            assert "already running" in str(error) and len(procs) == 1
        procs[0].kill()
        procs[0].wait()
        assert sock.exists()   # left behind; the next start replaces it
        options.live = True
        client.start_control(options, procs)
        assert len(procs) == 2 and procs[1].poll() is None and "--live-pwm" in procs[1].args
    finally:
        client.stop(procs)
    sock.unlink()
    exe.write_text("#!/bin/sh\nexit 1\n")
    try:
        client.start_control(options, [])
        raise AssertionError("a controller that exits is an error")
    except RuntimeError as error:
        assert "did not start" in str(error)
for live, controller_live, message in ((False, True, "add --live"), (True, False, "controller is dry")):
    plant = Plant(bundle)
    status = plant.status
    plant.status = lambda: {**status(), "live_pwm": controller_live}
    assert message in ppo_live.run(args(live=live), control=plant)["outcome"]
print("ppo_live ok")

# Released sticks pull the target onto the measured pose; held sticks still move it.
class Sticks:
    def __init__(self, x): self.x = x
    def axis(self, code): return self.x if code == ppo_live.ABS_X else 0.0
pose, target = np.array([0.5, -0.2, 0.1]), np.array([0.51, -0.19, 0.15])
ppo_live.stick_reference(Sticks(0.0), target, pose, args(), 0.05)
assert np.array_equal(target, pose)
ppo_live.stick_reference(Sticks(1.0), target, pose, args(), 0.05)
assert target[0] > pose[0]
class Diag:
    def axis(self, code): return 1.0 if code in (ppo_live.ABS_X, ppo_live.ABS_Y) else 0.0
tw = ppo_live.stick_reference(Diag(), np.zeros(3), np.zeros(3), args(), 0.05)
assert abs(np.linalg.norm(tw[:2]) - 0.02) < 1e-9
