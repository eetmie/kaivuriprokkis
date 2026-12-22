"""valve_step.py against a simulated controller: each valve has its own dead time from a closed spool
(crossing the deadband) and a shorter one when already open, and the analysis must recover both for
every joint. The arm is positioned to mid range before the boom test, and an out-of-test joint
moving stops and disarms. No devices."""
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

NATIVE = Path(sys.argv[1])
sys.path.insert(0, str(NATIVE / "tools"))
import client  # noqa: E402
import valve_step  # noqa: E402
from ppo_policy import Bundle  # noqa: E402

BUNDLE = Bundle(NATIVE / "ppo_bundles/controller_pivot")
HOME = np.array([-0.5498, 1.2549, -0.7540, 0.0])
APPLY = 1                            # status shows the command this many ticks after it is sent
DEAD_REST = {0: 10, 1: 8, 2: 12}     # ticks from applied to motion with a closed spool
DEAD_MOVING = {0: 4, 1: 3, 2: 5}     # ... with the spool already open
SPEED = np.array([0.4, 0.6, 1.0])    # rad/s at full valve


class Controller:
    def __init__(self, drift_joint=None, swing_ticks=10**9):
        self.state, self.ticks, self.armed_for, self.sent = "disarmed", 0, 0, []
        self.q, self.rate = HOME.copy(), np.zeros(3)
        self.cmds, self.applied = [np.zeros(3)], [np.zeros(3)] * 20
        self.spool, self.closed_for = np.zeros(3), np.zeros(3, int)
        self.drift_joint, self.swing_ticks, self.random = drift_joint, swing_ticks, np.random.default_rng(0)

    def send(self, op, steps=(), *, flags=0, **_):
        self.sent.append(op)
        if op == client.DISARM:
            self.state = "disarmed"
        elif op == client.DRIVE:
            row = steps[0]
            assert flags & client.DEADMAN and row[0] == row[4] == row[5] == 0
            if flags & client.ARM and self.state != "armed":
                assert not any(row[1:4])
                self.armed_for += 1
                self.state = "armed" if self.armed_for >= 25 else "arming"
            self.cmds.append(np.array(row[1:4]) if self.state == "armed" else np.zeros(3))

    def status(self):
        self.ticks += 1
        self.applied.append(self.cmds[-1 - APPLY] if len(self.cmds) > APPLY else np.zeros(3))
        for j in range(3):
            moving_u = self.applied[-1 - DEAD_MOVING[j]][j]
            rest_window = [a[j] for a in self.applied[-1 - DEAD_REST[j]:]]
            if self.spool[j] != 0:
                self.spool[j] = moving_u if moving_u != 0 and np.sign(moving_u) == np.sign(self.spool[j]) else 0.0
            elif all(x != 0 and np.sign(x) == np.sign(rest_window[0]) for x in rest_window):
                self.spool[j] = rest_window[0]   # open for DEAD_REST ticks before flow
        self.rate += (SPEED * self.spool - self.rate) * 0.3
        if self.drift_joint is not None and 200 < self.ticks <= 200 + self.swing_ticks:
            self.rate[self.drift_joint] = 0.5
        self.q[:3] += 0.01 * self.rate
        s = BUNDLE.sensors
        pitch = np.cumsum(np.r_[self.q[3] + s["carriage_pitch_zero_rad"], self.q[:3]]) + s["mount_pitch_rad"]
        link = np.degrees(np.cumsum(np.r_[0, self.rate])) + self.random.normal(0, 0.05, 4)
        return {"state": self.state, "reason": "test", "control_hz": 100, "live_pwm": False, "imu_healthy": True,
                "ticks": self.ticks, "applied_action": [0, *self.applied[-1], 0, 0],
                "imu_quat_wxyz": [[math.cos(p / 2), 0, math.sin(p / 2), 0] for p in pitch],
                "imu_gyro_dps": [[0, r, 0] for r in link], "imu_sequence": 2 * self.ticks,
                "imu_device_us": 10000 * self.ticks}

    def close(self):
        pass


def args(**kw):
    base = dict(joints=["bucket", "arm", "boom"], amplitudes=[0.4], repeats=4, on_s=0.4, rest_s=1.0, base_s=0.5,
                moving_step=0.2, moving_from=[0.4], limit_deg=3, still_rad_s=0.25, bundle="", gamepad="none", out=None,
                socket="", start_control=False, live=False, build="", profile="", safety="", serial="")
    return SimpleNamespace(**{**base, **kw})


control = Controller()
result = valve_step.run(args(), control, bundle=BUNDLE)
assert result["outcome"] == "finished", result["outcome"]
assert control.sent[-1] == client.DISARM
mid = BUNDLE.kin.limits[:3].mean(1)
assert abs(control.q[1] - mid[1]) < math.radians(3) and abs(control.q[2] - mid[2]) < math.radians(3), \
    np.degrees(control.q[:3])   # arm and bucket parked mid range for the boom test
for j, name in enumerate(valve_step.JOINTS):
    for sign in "+-":
        rest = result["by_step"][f"{name:6s} rest   0.00->0.40 {sign}"]
        moving = result["by_step"][f"{name:6s} moving 0.40->0.60 {sign}"]
        assert rest["missed"] == moving["missed"] == 0, (name, rest, moving)
        assert rest["applied_ms"] == moving["applied_ms"] == (APPLY + 1) * 10, (name, rest)
        for s, dead in ((rest, DEAD_REST[j]), (moving, DEAD_MOVING[j])):
            expected = (APPLY + 1 + dead) * 10
            assert expected <= s["onset_ms"] <= expected + 30, (name, sign, s, expected)
assert set(result["imu_samples_per_tick"]) == {"2"}
assert {k.split()[0] + " " + k.split()[2] for k in result["by_step"]} == {f"{n} {v}" for n in valve_step.JOINTS for v in ("0.00->0.40", "0.40->0.60")}, result["by_step"].keys()

moving = Controller(drift_joint=0)
assert "boom moving" in valve_step.run(args(), moving, bundle=BUNDLE)["outcome"]
assert moving.sent[-1] == client.DISARM
swing = Controller(drift_joint=2, swing_ticks=8)   # a hanging bucket swinging for 80 ms during the arm test
assert valve_step.run(args(joints=["arm"]), swing, bundle=BUNDLE)["outcome"] == "finished"
# Every amplitude is stepped in both directions, also when their number is even.
both = valve_step.run(args(joints=["arm"], amplitudes=[0.3, 0.4], repeats=1, moving_from=[]), Controller(), bundle=BUNDLE)
assert {k: s["steps"] for k, s in both["by_step"].items()} == {
    f"arm    rest   0.00->{u:.2f} {sign}": 1 for u in (0.3, 0.4) for sign in "+-"}, both["by_step"].keys()
print("valve_step ok")
