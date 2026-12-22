#!/usr/bin/env python3
"""Policy collector in closed loop: a joint model that follows the intercepted valve pulses feeds the serial port."""
import argparse
import contextlib
import json
import math
import os
from pathlib import Path
import pty
import shutil
import struct
import subprocess
import tempfile
import threading
import time

import yaml

from mlp_lifecycle import check_neutral
from pid_integration import read_csv, send

JOINTS, CHANNELS = ("boom", "arm", "bucket"), ("lift", "tilt", "scoop")


class Machine:
    """Joints with the learned machine's rough valve curve: still below 17% opening, full speed above 52%."""

    def __init__(self, profile, controller, trace, q):
        description = json.loads((controller / "controller.json").read_text())
        self.speeds, sensors = description["governor"]["joint_speeds"], description["sensors"]
        self.mount, self.zero = sensors["mount_pitch_rad"], sensors["carriage_pitch_zero_rad"]
        self.mapping = yaml.safe_load((profile / "control_config.yaml").read_text())["imu"]["imu_mapping"]
        self.valves = yaml.safe_load((profile / "servo_config.yaml").read_text())["CHANNEL_CONFIGS"]
        self.trace, self.file, self.buffer = trace, None, b""
        self.q, self.rates, self.pending, self.held = list(q), [0.0] * 3, [[0.0] * 3] * 2, False

    def opening(self, name, count):
        c = self.valves[name]
        offset = count * 1e6 / 409500 - c["center"]
        if abs(offset) < 4:   # PWM resolution
            return 0.0
        band = c["deadband_us_pos" if offset > 0 else "deadband_us_neg"]
        travel = (c["pulse_max"] - c["center"] if offset > 0 else c["center"] - c["pulse_min"]) - band
        return math.copysign(min(max((abs(offset) - band) / travel, 0), 1), offset * c["direction"])

    def step(self):
        if self.file is None and self.trace.exists():
            self.file = self.trace.open("rb")
        self.buffer += self.file.read() if self.file else b""
        valves = self.pending[-1]
        while len(self.buffer) >= (37 if self.buffer[:1] == b"\x06" else 2):
            size = 37 if self.buffer[0] == 6 else 2
            if size == 37:
                counts = [struct.unpack_from("<H", self.buffer, 3 + 4 * i)[0] for i in range(9)]
                valves = [self.opening(j, counts[self.valves[j]["output_channel"]]) for j in JOINTS]
            self.buffer = self.buffer[size:]
        self.pending = [*self.pending[1:], valves]
        self.rates = [0.0 if self.held else self.speeds[i][u > 0] * math.copysign(min(max(abs(u) - .17, 0) / .35, 1), u)
                      for i, u in enumerate(self.pending[0])]
        self.q = [q + .01 * rate for q, rate in zip(self.q, self.rates)]

    def packet(self, timestamp):
        pitch, rate, rows = self.zero, 0.0, [None] * 4
        for i, role in enumerate(("base", *JOINTS)):
            if i:
                pitch, rate = pitch + self.q[i - 1], rate + self.rates[i - 1]
            half = (pitch + self.mount[i]) / 2
            rows[self.mapping[role]] = (math.cos(half), 0, math.sin(half), 0, 0, math.degrees(rate), 0, 0, 0, 1)
        body = struct.pack("<BBI", 4, 4, timestamp) + b"".join(struct.pack("<10f", *row) for row in rows)
        return b"\xaa\x55" + body + struct.pack("<H", sum(body) & 0xFFFF)


@contextlib.contextmanager
def collector(args, root, q, extra=()):
    root.mkdir()
    profile = root / "profile"
    shutil.copytree(args.profile, profile)
    servo = yaml.safe_load((profile / "servo_config.yaml").read_text())
    for channel in servo["CHANNEL_CONFIGS"].values():   # so that pulses can be read back as valve openings
        channel["dither_enable"] = channel["ramp_enable"] = False
        if channel.get("center") in (None, "None", "none"):
            channel["center"] = (channel["pulse_min"] + channel["pulse_max"]) / 2
    (profile / "servo_config.yaml").write_text(yaml.safe_dump(servo))
    master, slave = pty.openpty()
    os.set_blocking(master, False)
    machine, stop = Machine(profile, args.controller, root / "pwm.bin", q), threading.Event()
    preload = ":".join(filter(None, (os.environ.get("KAIVURI_TEST_ASAN_RUNTIME"), str(args.device))))
    process = subprocess.Popen(
        [str(args.binary), "--profile", str(profile), "--controller", str(args.controller), "--serial",
         os.ttyname(slave), "--out", str(root), "--scripted", "--record-on-start", "--duration-s", "60", *extra],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        env=dict(os.environ, LD_PRELOAD=preload, KAIVURI_TEST_PWM_TRACE=str(root / "pwm.bin")))

    def feed():
        index, deadline = 0, time.monotonic()
        while not stop.is_set():
            machine.step()
            with contextlib.suppress(OSError):
                os.write(master, machine.packet(1000000 + index * 10000) + machine.packet(1005000 + index * 10000))
            index, deadline = index + 1, deadline + .01
            stop.wait(max(0, deadline - time.monotonic()))

    thread = threading.Thread(target=feed)
    result = {}
    try:
        assert "PWM LIVE" in process.stdout.readline()
        thread.start()
        time.sleep(.8)   # fills the controller's 0.6 s history
        yield process, machine, result
        send(process, "quit")
        out, err = process.communicate(timeout=10)
        assert process.returncode == 0, (out, err)
        result["out"] = out
    finally:
        stop.set()
        if thread.is_alive():
            thread.join(timeout=2)
        if process.poll() is None:
            process.kill()
            process.communicate()
        os.close(master)
        os.close(slave)
    check_neutral(root / "pwm.bin")


def recordings(root):
    """Joined drive and controller rows of every committed recording."""
    rows = []
    for path in sorted(root.glob("session_*.json")):
        session = json.loads(path.read_text())
        assert session["complete"] and session["dropped"] == 0 and session["collector"] == "kaivuri-policy-collect"
        assert len(session["outputs"]) == 3 and len(session["attachments"]) == 1
        drive = read_csv(root / next(n for n in session["outputs"] if n.startswith("drive_log_")))
        control = read_csv(root / next(iter(session["attachments"])))
        assert len(drive) == len(control) == session["rows"] and session["raw_packets"] >= 1.9 * len(drive)
        for d, c in zip(drive, control):
            assert d["post_write_ns"] == c["post_write_ns"] and (c["active"] == "1") == (d["control_source"] == "controller")
            for channel in CHANNELS:
                parts = sum(float(d[f"{part}_cmd_{channel}"]) for part in ("manual", "assist", "constraint"))
                assert abs(parts - float(d[f"combined_cmd_{channel}"])) < 1e-9
        rows += [{**d, **c} for d, c in zip(drive, control)]
    assert rows and not list(root.glob("*.partial"))
    return rows


def error_mm(row):
    return 1000 * math.hypot(*(float(row[f"target_{a}"]) - float(row[f"edge_{a}"]) for a in "xz"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("binary", "profile", "device", "controller"):
        parser.add_argument(name, type=lambda value: Path(value).resolve())
    args = parser.parse_args()
    home = (-.35, 1.35, -.75)
    with tempfile.TemporaryDirectory(prefix="policy-collector-") as temporary:
        root = Path(temporary)
        with collector(args, root / "paths", home, ["--radius-mm", "20", "--line-mm", "40", "--laps", "1"]) as (p, _, seen):
            send(p, "control"); time.sleep(.1)   # refused: the pump is off
            send(p, "pump\nmotion circle\nspeed 50\ncontrol"); time.sleep(5)
            send(p, "motion line\ncontrol"); time.sleep(4.5)
            send(p, "pid\ncontrol"); time.sleep(1.5)
            send(p, "manual 0 .3 0 0"); time.sleep(.3)   # the sticks take over
            send(p, "manual 0 0 0 0"); time.sleep(.1)
        assert "Start needs" in seen["out"] and seen["out"].count("Controller off: done") == 2, seen["out"]
        assert "Controller off: sticks moved" in seen["out"], seen["out"]
        rows = recordings(root / "paths")
        for motion in ("circle", "line"):
            run = [r for r in rows if r["active"] == "1" and r["motion"] == motion and r["controller"] == "policy"]
            errors = list(map(error_mm, run))   # of this crude machine; the 30 mm stop bounds the largest
            assert len(run) > 200 and sum(errors) / len(errors) < 10, (motion, len(run), sum(errors) / len(errors))
        assert any(r["controller"] == "pid" and r["active"] == "1" for r in rows)
        assert any(r["control_source"] == "manual" and float(r["combined_cmd_lift"]) == .3 for r in rows)

        with collector(args, root / "sticks", home, ["--enable-slew"]) as (p, machine, seen):
            send(p, "pump\nmanual .4 0 0 0"); time.sleep(.2)
            send(p, "speed 60\ncontrol\nsticks 1 0 0"); time.sleep(.3)   # on with slew held: it must stop
            send(p, "manual 0 0 0 0"); time.sleep(.1)
            send(p, "manual .3 0 0 0"); time.sleep(.3)
            send(p, "manual 0 0 0 0"); time.sleep(10.5)   # out to the end of the reach
            stopped = list(machine.q)
            time.sleep(1)
            assert max(abs(a - b) for a, b in zip(stopped, machine.q)) < .01, "still moving at the edge of the range"
            send(p, "sticks -1 0 0"); time.sleep(1)   # and back in
            machine.held = True   # something holds the arm: the target waits for it
            time.sleep(1.5)
            machine.held = False
            send(p, "sticks 0 0 0\nmanual 0 .3 0 0"); time.sleep(.6)
            send(p, "control"); time.sleep(.4)   # off with a stick held: it must not drive the valve
            send(p, "manual 0 0 0 0"); time.sleep(.2)
            send(p, "manual 0 .2 0 0"); time.sleep(.3)
        assert "Edge of the arm's range" in seen["out"] and seen["out"].count("Controller off") == 1, seen["out"]
        rows = [r for r in recordings(root / "sticks") if r["imu_valid"] == "1"]
        limits = json.loads((args.controller / "controller.json").read_text())["geometry"]["limits"]
        for i, joint in enumerate(JOINTS):
            values = [float(r[f"q_{joint}"]) for r in rows]
            assert limits[i][0] < min(values) and max(values) < limits[i][1], (joint, min(values), max(values))
        assert sum(r["reason"] == "Start pressed" for r in rows) == 1
        slew = [{float(r["combined_cmd_rotate"]) for r in rows if r["active"] == active} for active in "01"]
        assert slew == [{0, .4}, {0, .3}], f"slew commands with the controller off, on: {slew}"
        lift = {float(r["combined_cmd_lift"]) for r in rows if r["active"] == "0"}
        assert lift == {0, .2}, f"held stick drove the valve after the controller stopped: {lift}"
        assert max(map(error_mm, rows)) < 30 and sum(r["clamped"] == "1" for r in rows) > 50
    print("policy collector ok")


if __name__ == "__main__":
    main()
