"""Bucket valve step test through kaivuri-control: how long from a valve command to bucket motion.

`run` holds boom and arm valves at zero and steps the bucket valve: rest, +u for --on-s, rest, -u, ...
for every amplitude and --repeats times per direction. It logs each 100 Hz controller tick (command
sent, applied_action, the bucket link gyro, imu_sequence and imu_device_us, the IMU reader's clock;
imu_age_s is ~0 by construction: the parser stamps samples with the reading tick). The bucket link gyro is the
bucket IMU's own rate, which with boom and arm still is the joint rate without the chain difference.
`analyze` reads a ticks.csv (from `run` or from a simulator writing the same columns) and reports,
per amplitude and direction, the delay from the command tick to the applied_action change and to
motion onset (gyro leaves the pre-step band) and to 10% / 50% of the step's peak rate.

    python3 -B tools/valve_step.py run --start-control --live --out results/valve_step_<date>
    python3 -B tools/valve_step.py analyze results/valve_step_<date>/ticks.csv

A on the pad arms and starts; A or B, Ctrl+C, a lost pad, a controller fault, IMU trouble, missed
ticks, boom/arm motion (--still-rad-s) or bucket drift (--max-drift-deg) stops and disarms. Bucket
end stops are allowed; a step that starts at an end stop shows no motion and is reported as missed.
Without --start-control, start kaivuri-control first; without --live it writes no PWM.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import subprocess
import time
from pathlib import Path

import numpy as np

import client
from vla_operator import BTN_A, BTN_B, Pad, find_pad

NATIVE = Path(__file__).resolve().parents[1]
FIELDS = ("t_s", "tick", "cmd_bucket", "applied_bucket", "rate_bucket_dps", "rate_boom_dps", "rate_arm_dps",
          "angle_bucket_deg", "imu_age_ms", "imu_sequence", "imu_device_us", "loop_ms")


class Stop(Exception):
    pass


def schedule(amplitudes, repeats, on_s, rest_s, dt=0.01):
    """Bucket command per tick: rest, then +u / rest / -u / rest for each repeat and amplitude."""
    rest, on = round(rest_s / dt), round(on_s / dt)
    u = [0.0] * rest
    for amp in amplitudes:
        for _ in range(repeats):
            for sign in (1, -1):
                u += [sign * amp] * on + [0.0] * rest
    return np.array(u)


def link_pitch(quat_wxyz):
    w, x, y, z = np.asarray(quat_wxyz, float) / np.linalg.norm(quat_wxyz)
    return math.atan2(-2 * (x * z - w * y), 1 - 2 * (x * x + y * y))


def run(a, control=None, pad=None):
    """One operator-started step sequence; returns the analysis. `control`/`pad` are injected by the test."""
    plan = schedule(a.amplitudes, a.repeats, a.on_s, a.rest_s)
    procs, rows, outcome = [], [], "error"
    try:
        if a.start_control:
            Path(a.socket).parent.mkdir(mode=0o700, exist_ok=True)
            procs.append(subprocess.Popen(
                [str(Path(a.build) / "kaivuri-control"), "--profile", a.profile, "--safety", a.safety, "--socket",
                 a.socket, "--serial", a.serial, *(["--live-pwm"] if a.live else [])], start_new_session=True))
            deadline = time.monotonic() + 10
            while not Path(a.socket).exists():
                if procs[0].poll() is not None or time.monotonic() > deadline:
                    raise Stop("kaivuri-control did not start")
                time.sleep(0.1)
        control = control or client.Client(a.socket)
        path = find_pad(a.gamepad)
        pad = pad or (Pad(path) if path else None)
        st = control.status()
        if st["state"] != "disarmed" or round(st["control_hz"]) != 100:
            raise Stop(f"controller must be disarmed at 100 Hz, is {st['state']} at {st['control_hz']} Hz")
        print(f"Controller: {'LIVE PWM' if st['live_pwm'] else 'dry, no PWM'}. {len(plan) / 100:.0f} s of bucket "
              f"steps, amplitudes {a.amplitudes}. " + ("A starts; A or B stops." if pad else "Starting."), flush=True)
        phase, last_tick, tick0, start_angle, u = "wait", None, None, None, 0.0
        while True:
            st = control.status()   # served on the controller's next tick
            began = time.perf_counter()
            if not st["imu_healthy"]:
                raise Stop("IMUs unhealthy")
            gap = 1 if last_tick is None else st["ticks"] - last_tick
            last_tick = st["ticks"]
            if phase == "run" and gap != 1:
                raise Stop(f"lost {gap - 1} controller ticks")   # the timing is the measurement
            gyro = np.asarray(st["imu_gyro_dps"], float)[:, 1]   # rows base, boom, arm, bucket; Y axes parallel
            rates = np.diff(gyro)                                 # boom, arm, bucket joint rates [deg/s]
            angle = math.degrees(link_pitch(st["imu_quat_wxyz"][3]) - link_pitch(st["imu_quat_wxyz"][2]))
            pressed = pad.poll() if pad else []
            if phase == "wait" and (BTN_A in pressed or not pad):
                phase, start_angle = "arming", angle
            elif phase != "wait" and (st["state"] == "fault" or (phase == "run" and st["state"] != "armed")):
                raise Stop(f"controller {st['state']}: {st['reason']}")
            elif phase == "arming" and st["state"] == "armed":
                phase, tick0 = "run", st["ticks"]
                print("Armed; stepping the bucket.", flush=True)
            if phase == "run":
                k = st["ticks"] - tick0
                if BTN_A in pressed or BTN_B in pressed:
                    outcome = "stopped by the operator"
                    break
                if k >= len(plan):
                    outcome = "finished"
                    break
                if np.abs(rates[:2]).max() > math.degrees(a.still_rad_s):
                    raise Stop(f"boom/arm moving at {np.abs(rates[:2]).max():.1f} deg/s")
                if abs(angle - start_angle) > a.max_drift_deg:
                    raise Stop(f"bucket drifted {angle - start_angle:+.0f} deg from the start")
                u = float(plan[k])
                if k % 100 == 0:
                    print(f"t {k / 100:5.1f} s  bucket {u:+.2f}  rate {gyro[3]:+6.1f} deg/s", flush=True)
            if phase != "wait":
                control.send(client.DRIVE, [(0.0, 0.0, 0.0, u if phase == "run" else 0.0, 0.0, 0.0)],
                             flags=client.DEADMAN | client.PUMP | (client.ARM if phase == "arming" else 0))
            if phase == "run":
                rows.append((k / 100, st["ticks"], u, st["applied_action"][3], gyro[3], rates[0], rates[1], angle,
                             st.get("imu_age_s", -1) * 1e3, st.get("imu_sequence", -1), st.get("imu_device_us", -1),
                             (time.perf_counter() - began) * 1e3))
    except Stop as stop:
        outcome = str(stop)
    except KeyboardInterrupt:
        outcome = "interrupted"
    finally:
        try:
            if control is not None:
                control.send(client.DISARM)
                control.close()
        finally:
            client.stop(procs)
    print(f"Outcome: {outcome}", flush=True)
    if a.out and rows:
        out = Path(a.out)
        out.mkdir(parents=True, exist_ok=False)
        write(out / "ticks.csv", rows)
        (out / "settings.json").write_text(json.dumps({"outcome": outcome, **{k: v for k, v in vars(a).items()
                                                                          if k != "command"}}, indent=2) + "\n")
    result = analyze_rows({f: np.array([r[i] for r in rows], float) for i, f in enumerate(FIELDS)}) if rows else {}
    report(result)
    return {"outcome": outcome, **result}


def write(path, rows):
    with open(path, "w", newline="") as stream:
        w = csv.writer(stream)
        w.writerow(FIELDS)
        w.writerows(rows)


def analyze_rows(c, band_sigma=5.0, band_min_dps=1.0, hold=3):
    """Per step (a tick where cmd_bucket leaves 0): delays [ms] to applied, onset, 10% and 50% of peak rate."""
    cmd, rate, t = c["cmd_bucket"], c["rate_bucket_dps"], c["t_s"]
    applied = c.get("applied_bucket")
    starts = np.flatnonzero((cmd[1:] != 0) & (cmd[:-1] == 0)) + 1
    steps = []
    for s in starts:
        end = s + np.argmax(cmd[s:] == 0) if (cmd[s:] == 0).any() else len(cmd)
        pre = rate[max(0, s - 30):s]
        if len(pre) < 10:
            continue
        sign, base = np.sign(cmd[s]), pre.mean()
        band = max(band_sigma * pre.std(), band_min_dps)
        win = sign * (rate[s:end + 30] - base)   # through the step and 0.3 s after it, positive along the command
        above = win > band
        held = np.convolve(above, np.ones(hold), "valid") == hold
        row = {"amplitude": abs(cmd[s]), "sign": int(sign), "t_s": float(t[s]), "noise_dps": float(pre.std()),
               "peak_dps": float(win.max())}
        row["onset_ms"] = float(np.argmax(held) * 10) if held.any() else math.nan
        for frac in (0.1, 0.5):
            hit = win >= frac * win.max()
            row[f"t{int(frac * 100)}_ms"] = float(np.argmax(hit) * 10) if held.any() else math.nan
        if applied is not None:
            moved = np.flatnonzero(applied[s:end] != applied[s - 1])
            row["applied_ms"] = float(moved[0] * 10) if len(moved) else math.nan
        steps.append(row)
    groups = {}
    for r in steps:
        groups.setdefault(f"{r['amplitude']:.2f} {'+' if r['sign'] > 0 else '-'}", []).append(r)
    summary = {}
    for key, rs in sorted(groups.items()):
        summary[key] = {"steps": len(rs), "missed": int(sum(math.isnan(r["onset_ms"]) for r in rs)),
                        **{f: float(np.nanmedian([r[f] for r in rs])) if any(np.isfinite(r[f]) for r in rs)
                           else math.nan for f in ("applied_ms", "onset_ms", "t10_ms", "t50_ms", "peak_dps",
                                                   "noise_dps") if f in rs[0]}}
    age = c.get("imu_age_ms")
    extra = {}
    if age is not None and (age >= 0).any():
        a = age[age >= 0]
        extra["imu_age_ms"] = {"p50": float(np.median(a)), "p99": float(np.percentile(a, 99)), "max": float(a.max())}
    return {"by_step": summary, **extra, "steps": steps}


def report(result):
    if not result:
        return
    print("amplitude dir  steps missed  applied  onset   t10   t50 ms   peak deg/s  noise deg/s")
    for key, s in result["by_step"].items():
        amp, d = key.split()
        print(f"{amp:>9} {d:>3} {s['steps']:6d} {s['missed']:6d} {s.get('applied_ms', math.nan):8.0f} "
              f"{s['onset_ms']:6.0f} {s['t10_ms']:5.0f} {s['t50_ms']:5.0f}   {s['peak_dps']:10.1f} {s['noise_dps']:12.2f}")
    if "imu_age_ms" in result:
        print("IMU sample age at each tick [ms]: " + ", ".join(f"{k} {v:.1f}" for k, v in result["imu_age_ms"].items()))


def analyze(a):
    with open(a.csv) as stream:
        rows = list(csv.DictReader(stream))
    c = {f: np.array([float(r[f]) for r in rows]) for f in rows[0]}
    result = analyze_rows(c)
    report(result)
    if a.json:
        Path(a.json).write_text(json.dumps(result, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    s = sub.add_parser("analyze")
    s.add_argument("csv")
    s.add_argument("--json", help="also write the per-step result here")
    s = sub.add_parser("run")
    s.add_argument("--amplitudes", type=lambda x: [float(v) for v in x.split(",")], default=[0.3, 0.4, 0.6],
                   help="bucket valve step sizes, comma separated (|u| <= 0.8)")
    s.add_argument("--repeats", type=int, default=8, help="steps per amplitude and direction")
    s.add_argument("--on-s", type=float, default=0.4, help="valve open time per step [s]")
    s.add_argument("--rest-s", type=float, default=1.5, help="zero-valve time between steps [s]")
    s.add_argument("--still-rad-s", type=float, default=0.15, help="stop if boom or arm turns faster")
    s.add_argument("--max-drift-deg", type=float, default=60, help="stop if the bucket drifts this far from the start")
    s.add_argument("--gamepad", default="auto", help="evdev path, 'auto' (first by-id joystick) or 'none'")
    s.add_argument("--out", help="new directory for ticks.csv and settings.json (default: nothing is written)")
    s.add_argument("--socket", default=client.DEFAULT_SOCKET)
    s.add_argument("--start-control", action="store_true", help="start kaivuri-control here, stop it at the end")
    s.add_argument("--live", action="store_true", help="with --start-control: live PWM")
    s.add_argument("--build", default=str(NATIVE / "build"))
    s.add_argument("--profile", default=str(NATIVE.parent / "configuration_files/profiles/jetson"))
    s.add_argument("--safety", default=str(NATIVE / "config/safety.yaml"))
    s.add_argument("--serial", default="/dev/ttyACM0")
    a = parser.parse_args()
    if a.command == "analyze":
        return analyze(a)
    if not (a.amplitudes and all(0 < x <= 0.8 for x in a.amplitudes) and 1 <= a.repeats <= 30
            and 0.1 <= a.on_s <= 1.5 and 0.5 <= a.rest_s <= 5):
        parser.error("bounds: amplitudes in (0, 0.8], 1..30 repeats, on 0.1..1.5 s, rest 0.5..5 s")
    raise SystemExit(0 if run(a)["outcome"] in ("finished", "stopped by the operator") else 1)


if __name__ == "__main__":
    main()
