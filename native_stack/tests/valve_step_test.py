"""valve_step.py against a simulated controller whose bucket responds a known 6 ticks after the command
(2 ticks to applied_action, 4 ticks of valve dead time, then a 50 ms lag) with gyro noise: the analysis
must recover it. Also checks that boom motion stops and disarms. No devices."""
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

NATIVE = Path(sys.argv[1])
sys.path.insert(0, str(NATIVE / "tools"))
import client  # noqa: E402
import valve_step  # noqa: E402

APPLY, DEAD = 2, 4


class Controller:
    def __init__(self, boom_drift=0.0):
        self.state, self.ticks, self.armed_for, self.sent = "disarmed", 0, 0, []
        self.cmds, self.applied, self.rate, self.angle = [0.0] * 20, [0.0] * 20, 0.0, 0.0
        self.boom_drift, self.random = boom_drift, np.random.default_rng(0)

    def send(self, op, steps=(), *, flags=0, **_):
        self.sent.append(op)
        if op == client.DISARM:
            self.state = "disarmed"
        elif op == client.DRIVE:
            row = steps[0]
            assert flags & client.DEADMAN and row[0] == row[1] == row[2] == row[4] == row[5] == 0
            self.cmds.append(row[3] if self.state == "armed" else 0.0)
            if flags & client.ARM and self.state != "armed":
                assert row[3] == 0
                self.armed_for += 1
                self.state = "armed" if self.armed_for >= 25 else "arming"

    def status(self):
        self.ticks += 1
        self.applied.append(self.cmds[-1 - APPLY] if len(self.cmds) > APPLY else 0.0)
        u = self.applied[-1 - DEAD]
        self.rate += (60.0 * u - self.rate) * 0.2   # deg/s, 50 ms lag
        self.angle += 0.01 * self.rate
        gyro = [[0, 0, 0], [0, self.boom_drift, 0], [0, self.boom_drift, 0],
                [0, self.boom_drift + self.rate + self.random.normal(0, 0.3), 0]]
        p = math.radians(self.angle)
        quats = [[1, 0, 0, 0]] * 3 + [[math.cos(p / 2), 0, math.sin(p / 2), 0]]
        return {"state": self.state, "reason": "test", "control_hz": 100, "live_pwm": False, "imu_healthy": True,
                "ticks": self.ticks, "applied_action": [0, 0, 0, self.applied[-1], 0, 0],
                "imu_quat_wxyz": quats, "imu_gyro_dps": gyro, "imu_age_s": 0.004, "imu_sequence": self.ticks}

    def close(self):
        pass


def args(**kw):
    base = dict(amplitudes=[0.3, 0.6], repeats=3, on_s=0.4, rest_s=1.0, still_rad_s=0.15, max_drift_deg=60,
                gamepad="none", out=None, socket="", start_control=False, live=False, build="", profile="",
                safety="", serial="")
    return SimpleNamespace(**{**base, **kw})


control = Controller()
result = valve_step.run(args(), control)
assert result["outcome"] == "finished", result["outcome"]
assert control.sent[-1] == client.DISARM
assert len(result["by_step"]) == 4 and all(s["steps"] == 3 and s["missed"] == 0 for s in result["by_step"].values())
for key, s in result["by_step"].items():
    # the controller loop answers the command one tick later, so applied shows APPLY + 1
    assert s["applied_ms"] == (APPLY + 1) * 10, (key, s)
    assert (APPLY + DEAD + 1) * 10 <= s["onset_ms"] <= (APPLY + DEAD + 3) * 10, (key, s)
    assert s["onset_ms"] <= s["t10_ms"] <= s["t50_ms"], (key, s)
assert abs(result["imu_age_ms"]["p50"] - 4) < 1e-6

moving = Controller(boom_drift=20.0)
assert "boom/arm moving" in valve_step.run(args(), moving)["outcome"]
assert moving.sent[-1] == client.DISARM
print("valve_step ok")
