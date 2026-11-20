"""Valve step test through kaivuri-control: how long from a valve command to joint motion, per joint,
direction and amplitude, from a closed valve (the spool crosses the deadband) and from an open one.

`run` tests the joints in --joints order (default bucket, arm, boom). Before each joint it bang-bang
parks the others: boom at its angle at the start of the run, arm and bucket at mid range. Each joint
waits for A. During a joint's test the other valves stay at zero and the joint gets, per amplitude u
and direction, --repeats steps of each kind:
  rest:   0 -> u for --on-s, then --rest-s at 0; directions alternate
  moving: u for --base-s, then u + --moving-step for --on-s, then --rest-s at 0; these travel far, so
          the joint is first driven to its low end and the steps sweep end to end
Every step's direction is checked against the room left before the joint limit (bundle limits and
full-valve speeds, 1.5x margin) and turned around when short. Motion is read from the moving link's
own gyro (the others are still), so the joint-chain difference adds no noise.

Each 100 Hz tick is logged: phase, commands, applied_action, link gyros, joint angles and rates,
imu_sequence and imu_device_us (the IMU reader's clock; the controller's imu_age_s is ~0 by
construction). `analyze` reports per step type the delay from the command tick to the applied_action
change, to motion onset (rate leaves the pre-step band), and to 10% / 50% of the step's rate change.
applied_action reads one tick late: the status is built before the tick writes the PWM.

    python3 -B tools/valve_step.py run --start-control --live --out results/valve_step_<date>
    python3 -B tools/valve_step.py analyze results/valve_step_<date>/ticks.csv

A or B, Ctrl+C, a lost pad, a controller fault, IMU trouble, missed ticks, another joint moving
(--still-rad-s for 0.15 s), boom/arm within --limit-deg of a joint limit, or a positioning move that runs away
or times out stops and disarms. Bucket end stops are allowed. Without --start-control, start
kaivuri-control first; without --live it writes no PWM.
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
JOINTS = ("boom", "arm", "bucket")
FIELDS = ("t_s", "tick", "phase", *(f"{n}_{j}" for n in ("cmd", "applied") for j in JOINTS),
          *(f"link_{j}_dps" for j in JOINTS), *(f"q_{j}_deg" for j in JOINTS), *(f"v_{j}_dps" for j in JOINTS),
          "imu_sequence", "imu_device_us", "loop_ms")
POSITION_U, POSITION_TOL_DEG, POSITION_TIMEOUT_S = 0.45, 2.0, 25.0
STILL_TICKS = 15


class Stop(Exception):
    pass


def events(amplitudes, repeats, on_s, rest_s, base_s, moving_step, moving_from, dt=0.01):
    """Unsigned valve profiles [ticks], 2 * repeats per amplitude: (rest steps, moving steps)."""
    on, rest, base = round(on_s / dt), round(rest_s / dt), round(base_s / dt)
    # amplitudes interleaved, so the moving sweeps give every amplitude both directions
    rests = [[u] * on + [0.0] * rest for _ in range(2 * repeats) for u in amplitudes]
    movings = [[u] * base + [u + moving_step] * on + [0.0] * rest
               for _ in range(2 * repeats) for u in moving_from]
    return rests, movings


class Tester:
    """Per tick: `step(q, v, t, pressed)` -> valves [3]; q, v in rad, rad/s (boom, arm, bucket). None when done.

    Per joint: park the others (boom at its start angle, arm and bucket mid range), wait for A, rest
    steps alternating in direction, then the joint to its low end and moving steps sweeping end to end.
    Every step's direction is checked against the room left before the joint's limit.
    """

    def __init__(self, a, q0, limits, speeds):
        self.a, self.limits, self.speeds = a, limits, speeds   # speeds [3, 2]: full-valve rad/s (-, +)
        park = {0: q0[0], 1: limits[1].mean(), 2: limits[2].mean()}
        self.room_margin = math.radians(a.limit_deg + 5)
        self.plan = []   # ("position", j, target) | ("wait", j, None) | ("test", j, (kind, profiles))
        for name in a.joints:
            j = JOINTS.index(name)
            rests, movings = events(a.amplitudes, a.repeats, a.on_s, a.rest_s, a.base_s, a.moving_step, a.moving_from)
            self.plan += [("position", k, park[k]) for k in range(3) if k != j]
            self.plan += [("wait", j, None), ("test", j, ("rest", rests))]
            if movings:
                self.plan += [("position", j, limits[j, 0] + self.room_margin + math.radians(5)),
                              ("test", j, ("moving", movings))]
        self.profile, self.sign, self.phase = [], -1.0, None

    def label(self):
        kind, j, _ = self.plan[0]
        return f"{kind}_{JOINTS[j]}"

    def direction(self, j, q, profile, preferred):
        lo, hi = self.limits[j]
        room = {1.0: hi - self.room_margin - q, -1.0: q - lo - self.room_margin}
        need = {s: 1.5 * 0.01 * sum(profile) * self.speeds[j, int(s > 0)] for s in (1.0, -1.0)}
        for s in (preferred, -preferred):
            if room[s] >= need[s]:
                return s
        raise Stop(f"{JOINTS[j]} has no room for the next step at {math.degrees(q):.0f} deg")

    def step(self, q, v, t, pressed):
        u = np.zeros(3)
        while self.plan:
            kind, j, data = self.plan[0]
            if self.phase is not self.plan[0]:
                self.phase, self.started, self.moved = self.plan[0], t, None
                if kind == "position":
                    print(f"Positioning {JOINTS[j]} to {math.degrees(data):.0f} deg "
                          f"(now {math.degrees(q[j]):.0f}).", flush=True)
                elif kind == "wait":
                    print(f"Ready to step the {JOINTS[j]} valve: A starts.", flush=True)
                else:
                    self.queue, self.profile = list(data[1]), [0.0] * round(self.a.rest_s / 0.01)   # quiet lead-in
                    self.sweep = 1.0
                    print(f"{JOINTS[j]}: {len(self.queue)} {data[0]} steps, "
                          f"{sum(map(len, self.queue)) / 100:.0f} s.", flush=True)
            if kind == "position":
                error = data - q[j]
                if abs(error) < math.radians(POSITION_TOL_DEG) and abs(v[j]) < 0.02:
                    self.plan.pop(0)
                    continue
                if t - self.started > POSITION_TIMEOUT_S:
                    raise Stop(f"{JOINTS[j]} did not reach {math.degrees(data):.0f} deg")
                if self.moved is None:
                    self.moved = (t, abs(error))
                elif t - self.moved[0] > 1.5 and abs(error) > self.moved[1] + math.radians(5):
                    raise Stop(f"{JOINTS[j]} moves away from its target: valve sign?")
                if abs(error) > math.radians(POSITION_TOL_DEG):
                    u[j] = math.copysign(POSITION_U if abs(error) > math.radians(8) else 0.38, error)
                return u
            if kind == "wait":
                if BTN_A in pressed or not self.a.pad:
                    self.plan.pop(0)
                    continue
                return u
            if not self.profile:
                if not self.queue:
                    self.plan.pop(0)
                    continue
                self.profile = list(self.queue.pop(0))
                # rest steps alternate; moving steps keep sweeping until the far end
                if data[0] == "rest":
                    self.sign = self.direction(j, q[j], self.profile, -self.sign)
                else:
                    self.sign = self.sweep = self.direction(j, q[j], self.profile, self.sweep)
            u[j] = self.sign * self.profile.pop(0)
            return u
        return None


def run(a, control=None, pad=None, bundle=None):
    """The whole operator-started test; returns the analysis. `control`/`pad`/`bundle` are injected by the test."""
    from ppo_policy import Bundle, joint_state

    bundle = bundle or Bundle(a.bundle)
    limits = np.asarray(bundle.kin.limits)[:3]
    speeds = np.asarray(bundle.contract["joint_speed_limits_rad_s"], float)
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
        path = find_pad(a.gamepad) if pad is None else None
        pad = pad or (Pad(path) if path else None)
        a.pad = pad is not None
        st = control.status()
        if st["state"] != "disarmed" or round(st["control_hz"]) != 100:
            raise Stop(f"controller must be disarmed at 100 Hz, is {st['state']} at {st['control_hz']} Hz")
        print(f"Controller: {'LIVE PWM' if st['live_pwm'] else 'dry, no PWM'}. Joints {', '.join(a.joints)}; "
              + ("A arms; A at each joint starts it; B stops." if pad else "Starting."), flush=True)
        phase, last_tick, tick0, tester, u = "wait", None, None, None, np.zeros(3)
        still_count = np.zeros(3, int)
        while True:
            st = control.status()   # served on the controller's next tick
            began = time.perf_counter()
            if not st["imu_healthy"]:
                raise Stop("IMUs unhealthy")
            gap = 1 if last_tick is None else st["ticks"] - last_tick
            last_tick = st["ticks"]
            if phase == "run" and gap != 1:
                raise Stop(f"lost {gap - 1} controller ticks")   # the timing is the measurement
            q, v = joint_state(st["imu_quat_wxyz"], st["imu_gyro_dps"], bundle.sensors)
            link = np.asarray(st["imu_gyro_dps"], float)[1:4, 1]   # boom, arm, bucket link Y rates [deg/s]
            pressed = pad.poll() if pad else []
            if phase == "wait" and (BTN_A in pressed or not pad):
                phase, pressed = "arming", []
            elif phase != "wait" and (st["state"] == "fault" or (phase == "run" and st["state"] != "armed")):
                raise Stop(f"controller {st['state']}: {st['reason']}")
            elif phase == "arming" and st["state"] == "armed":
                phase, tick0, tester = "run", st["ticks"], Tester(a, q[:3], limits, speeds)
                print("Armed.", flush=True)
            if phase == "run":
                k = st["ticks"] - tick0
                if BTN_B in pressed or (BTN_A in pressed and tester.plan and tester.plan[0][0] != "wait"):
                    outcome = "stopped by the operator"
                    break
                for j in range(2):
                    if (q[j] < limits[j, 0] + math.radians(a.limit_deg)
                            or q[j] > limits[j, 1] - math.radians(a.limit_deg)):
                        raise Stop(f"{JOINTS[j]} at {math.degrees(q[j]):.0f} deg, within {a.limit_deg} deg of its limit")
                active = tester.plan[0][1] if tester.plan else None
                others = [j for j in range(3) if j != active]
                # sustained only: a hanging bucket swings briefly when the arm stops
                fast = np.zeros(3, bool)
                fast[others] = np.abs(v[others]) > a.still_rad_s
                still_count = np.where(fast, still_count + 1, 0)
                if still_count.max() >= STILL_TICKS:
                    j = int(still_count.argmax())
                    raise Stop(f"{JOINTS[j]} moving at {math.degrees(v[j]):+.1f} deg/s for {STILL_TICKS * 10} ms")
                u = tester.step(q[:3], v[:3], k / 100, pressed)
                if u is None:
                    outcome = "finished"
                    break
                label = tester.label()   # after step: the phase that produced u
                if k % 100 == 0:
                    print(f"t {k / 100:5.1f} s  {label:14s} valves " + " ".join(f"{x:+.2f}" for x in u)
                          + "  q " + " ".join(f"{math.degrees(x):+5.0f}" for x in q[:3]), flush=True)
            if phase != "wait":
                cmd = u if phase == "run" else np.zeros(3)
                control.send(client.DRIVE, [(0.0, *map(float, cmd), 0.0, 0.0)],
                             flags=client.DEADMAN | client.PUMP | (client.ARM if phase == "arming" else 0))
            if phase == "run":
                rows.append((k / 100, st["ticks"], label, *u, *st["applied_action"][1:4], *link,
                             *np.degrees(q[:3]), *np.degrees(v[:3]), st.get("imu_sequence", -1),
                             st.get("imu_device_us", -1), (time.perf_counter() - began) * 1e3))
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
        (out / "settings.json").write_text(json.dumps(
            {"outcome": outcome, **{k: v for k, v in vars(a).items() if k not in ("command", "pad")}}, indent=2) + "\n")
    result = analyze_rows(columns(rows)) if rows else {}
    report(result)
    return {"outcome": outcome, **result}


def columns(rows):
    return {f: (np.array([r[i] for r in rows]) if f == "phase" else np.array([r[i] for r in rows], float))
            for i, f in enumerate(FIELDS)}


def write(path, rows):
    with open(path, "w", newline="") as stream:
        w = csv.writer(stream)
        w.writerow(FIELDS)
        w.writerows(rows)


def analyze_rows(c, band_sigma=5.0, band_min_dps=1.0, hold=3, pre=30):
    """Steps are ticks where a test phase's valve opens further (from 0: rest, else moving). Delays in ms."""
    steps = []
    for name in JOINTS:
        if f"cmd_{name}" not in c:
            continue
        test = np.asarray(c["phase"]) == f"test_{name}"
        cmd = np.where(test, c[f"cmd_{name}"], np.nan)
        rate, applied = c[f"link_{name}_dps"], c.get(f"applied_{name}")
        for s in range(pre, len(cmd)):
            prev, now = cmd[s - 1], cmd[s]
            if not (test[s] and abs(now) > abs(prev) and (prev == 0 or np.sign(prev) == np.sign(now))):
                continue
            if not (cmd[s - pre:s] == prev).all():
                continue
            change = np.flatnonzero(cmd[s + 1:] != now)
            end = s + 1 + (change[0] if len(change) else len(cmd) - s - 1)
            sign, base = np.sign(now), rate[s - pre:s].mean()
            band = max(band_sigma * rate[s - pre:s].std(), band_min_dps)
            win = sign * (rate[s:min(end + 30, len(cmd))] - base)
            held = np.convolve(win > band, np.ones(hold), "valid") == hold
            row = {"joint": name, "kind": "rest" if prev == 0 else "moving", "from": abs(prev), "to": abs(now),
                   "sign": int(sign), "t_s": float(c["t_s"][s]), "noise_dps": float(rate[s - pre:s].std()),
                   "rise_dps": float(win.max())}
            row["onset_ms"] = float(np.argmax(held) * 10) if held.any() else math.nan
            for frac in (0.1, 0.5):
                row[f"t{int(frac * 100)}_ms"] = float(np.argmax(win >= frac * win.max()) * 10) if held.any() else math.nan
            if applied is not None:
                moved = np.flatnonzero(applied[s:end] != applied[s - 1])
                row["applied_ms"] = float(moved[0] * 10) if len(moved) else math.nan
            steps.append(row)
    groups = {}
    for r in steps:
        key = f"{r['joint']:6s} {r['kind']:6s} {r['from']:.2f}->{r['to']:.2f} {'+' if r['sign'] > 0 else '-'}"
        groups.setdefault(key, []).append(r)
    fields = ("applied_ms", "onset_ms", "t10_ms", "t50_ms", "rise_dps", "noise_dps")
    summary = {key: {"steps": len(rs), "missed": int(sum(math.isnan(r["onset_ms"]) for r in rs)),
                     **{f: (float(np.nanmedian([r[f] for r in rs])) if any(np.isfinite(r[f]) for r in rs) else math.nan)
                        for f in fields if f in rs[0]}}
               for key, rs in groups.items()}
    extra = {}
    if "imu_sequence" in c and len(c["imu_sequence"]) > 1:
        per_tick = np.diff(c["imu_sequence"])
        extra["imu_samples_per_tick"] = {str(int(n)): int((per_tick == n).sum()) for n in np.unique(per_tick)}
    return {"by_step": summary, **extra, "steps": steps}


def report(result):
    if not result:
        return
    print("joint  kind   valve       dir steps missed applied onset   t10   t50 ms  rise deg/s  noise deg/s")
    for key, s in result["by_step"].items():
        print(f"{key[:-2]}  {key[-1]} {s['steps']:5d} {s['missed']:6d} {s.get('applied_ms', math.nan):7.0f} "
              f"{s['onset_ms']:5.0f} {s['t10_ms']:5.0f} {s['t50_ms']:5.0f}  {s['rise_dps']:10.1f} {s['noise_dps']:12.2f}")
    if "imu_samples_per_tick" in result:
        print("IMU samples per controller tick (count of ticks): " + str(result["imu_samples_per_tick"]))


def analyze(a):
    with open(a.csv) as stream:
        rows = list(csv.DictReader(stream))
    c = {f: (np.array([r[f] for r in rows]) if f == "phase" else np.array([float(r[f]) for r in rows])) for f in rows[0]}
    if "phase" not in c:   # the first, bucket-only format
        c["phase"], c["link_bucket_dps"] = np.full(len(rows), "test_bucket"), c["rate_bucket_dps"]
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
    s.add_argument("--joints", type=lambda x: x.split(","), default=["bucket", "arm", "boom"],
                   help="comma separated, tested in this order")
    s.add_argument("--amplitudes", type=lambda x: [float(v) for v in x.split(",")], default=[0.3, 0.4, 0.6],
                   help="valve step sizes, comma separated (|u| <= 0.8)")
    s.add_argument("--repeats", type=int, default=6, help="steps per amplitude, kind and direction")
    s.add_argument("--on-s", type=float, default=0.4, help="valve time per step [s]")
    s.add_argument("--rest-s", type=float, default=1.5, help="zero-valve time between steps [s]")
    s.add_argument("--base-s", type=float, default=0.5, help="moving steps: open time before the step [s]")
    s.add_argument("--moving-step", type=float, default=0.2, help="moving steps: valve increase")
    s.add_argument("--moving-from", type=lambda x: [float(v) for v in x.split(",")], default=[0.3, 0.4],
                   help="moving steps start from these openings (flow saturates above ~0.5)")
    s.add_argument("--limit-deg", type=float, default=3, help="stop when boom or arm is this close to a joint limit")
    s.add_argument("--still-rad-s", type=float, default=0.25, help="stop if a joint not under test turns faster for 0.15 s")
    s.add_argument("--bundle", default=str(NATIVE / "ppo_bundles/controller_pivot"), help="joint limits and IMU mounting")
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
    if not (a.joints and all(j in JOINTS for j in a.joints) and a.amplitudes
            and all(0 < x <= 0.8 for x in a.amplitudes) and 1 <= a.repeats <= 30 and 0.1 <= a.on_s <= 1.5
            and 0.5 <= a.rest_s <= 5 and 0.3 <= a.base_s <= 2 and 0 < a.moving_step <= 0.4
            and all(0 < x and x + a.moving_step <= 0.8 for x in a.moving_from)):
        parser.error("bounds: joints from boom,arm,bucket; amplitudes in (0, 0.8]; 1..30 repeats; on 0.1..1.5 s; "
                     "rest 0.5..5 s; base 0.3..2 s; moving step (0, 0.4]; moving from + step <= 0.8")
    raise SystemExit(0 if run(a)["outcome"] in ("finished", "stopped by the operator") else 1)


if __name__ == "__main__":
    main()
