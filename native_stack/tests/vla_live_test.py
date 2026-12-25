"""vla_live.py and its modules without hardware or GPU: GR00T raw-output gate, RTC prefix/feeds, frame history,
supervisor stops and cleanup, observation coherence, partial service start, pad drain before arming, the
pi0.5 and ACT adapters' checks and the CLI's model selection. In-memory fakes only.

    python tests/vla_live_test.py native_stack
"""
import os
from pathlib import Path
import stat
import sys
import tempfile
import threading
import time
from types import SimpleNamespace

import numpy as np

source = Path(sys.argv[1])
sys.path.insert(0, str(source / "tools"))
import vla_groot as vg  # noqa: E402
import vla_live as vl  # noqa: E402
import vla_observe as vob  # noqa: E402
import vla_operator as vo  # noqa: E402
import vla_act  # noqa: E402
import vla_pi05  # noqa: E402
import vla_record  # noqa: E402
import export_episodes  # noqa: E402

CONTRACT = {"embodiment": "new_embodiment", "clip_state": True,
            "state": {"joints": {"min": [-50.0, 44.0, -120.0], "max": [-10.0, 124.0, 19.0]}},
            "action": {"valves": {"min": [-0.89, -1.0, -1.0, -1.0], "max": [0.79, 0.547, 1.0, 1.0]}}}
H, D = 40, 132


def raises(fn, text):
    try:
        fn()
    except Exception as e:  # noqa: BLE001
        assert text in str(e), (text, e)
        return
    raise AssertionError(f"no error, expected {text!r}")


# ── policy boundary: raw output before clipping ──────────────────────────────

def policy(model_out, rtc_max=0):
    pol = object.__new__(vg.Policy)
    pol.boundary, pol.horizon, pol.width, pol.state_width = vg.Boundary(CONTRACT), H, D, 132
    pol.rtc, pol.rtc_max = ({"max_delay": rtc_max} if rtc_max else None), rtc_max
    pol.frames, pol.history, pol.lag_s = 1, None, 0.0
    pol.b = SimpleNamespace(preprocess=lambda f: np.zeros((3, 4, 4), np.float32))
    pol.engines = SimpleNamespace(run=None)
    pol.g17 = SimpleNamespace(encode_frames=lambda *a: [], infer=lambda *a, **k: model_out)
    return pol


frames, deg, noise = [np.zeros((4, 4, 3), np.uint8)] * 2, np.zeros(3, np.float32), np.zeros((1, H, D), np.float32)
ok = np.zeros((1, H, D), np.float32)
act, model = policy(ok).infer(frames, deg, noise)
assert act.shape == (H, 4) and np.isfinite(act).all()
for bad in (np.inf, -np.inf, np.nan):
    out = ok.copy()
    out[0, 5, 1] = bad
    raises(lambda: policy(out).infer(frames, deg, noise), "non-finite")
raises(lambda: policy(np.zeros((1, H, 4), np.float32)).infer(frames, deg, noise), "shape")
raises(lambda: policy(ok).infer(frames, deg, noise, rtc_delay=3, rtc_prefix=np.zeros((3, 4))), "no RTC")

# ── frame history (video_delta_indices [-k, 0]) ─────────────────────────────

assert vg.frame_slots({"frames": 1, "video_delta_indices": [0]}) == (1, 0.0)
assert vg.frame_slots({"frames": 2, "video_delta_indices": [-30, 0], "kaivuri": {"fps": 30}}) == (2, 1.0)
raises(lambda: vg.frame_slots({"frames": 2, "video_delta_indices": [-30, 0]}), "kaivuri.fps")
for bad in ([0, -30], [-30, -15], [-30, -15, 0]):
    raises(lambda: vg.frame_slots({"frames": len(bad), "video_delta_indices": bad, "kaivuri": {"fps": 30}}),
           "handles [0] and [-k, 0]")

MS = 1_000_000
hist = vg.History(1.0, 0.15)
assert hist.pick(0) is None
for k in range(0, 1300, 250):                                       # one encode every 250 ms
    hist.push(k * MS, f"e{k}")
hist.push(1250 * MS, "again")                                       # same frame twice: first encode kept
assert hist.pick(2000 * MS) == ("e1000", 1.0)
assert hist.pick(2100 * MS)[0] == "e1000" and hist.pick(2200 * MS)[0] == "e1250"
assert hist.pick(1300 * MS)[0] == "e250"
assert hist.pick(2500 * MS) is None                                 # nearest is 1.25 s old: outside 150 ms
hist.push(3000 * MS, "e3000")
assert [e for _, e in hist.entries] == ["e3000"]                    # everything older can never be picked


def two_frame_policy():
    pol = policy(ok)
    pol.frames, pol.lag_s = 2, 1.0
    pol.history = vg.History(1.0, 0.15)
    pol.b = SimpleNamespace(preprocess=lambda f: np.full((3, 4, 4), f[0, 0, 0], np.float32))
    pol.slots = []
    pol.g17 = SimpleNamespace(encode_frames=lambda b, run, pv: [int(pv[0, 0, 0, 0])],
                              infer=lambda b, run, slots, *a, **k: pol.slots.append(slots) or ok)
    return pol


def cams(v):
    return [np.full((4, 4, 3), v, np.uint8)] * 2


pol = two_frame_policy()
raises(lambda: pol.infer(cams(1), deg, noise), "capture time")
for k, ms in enumerate(range(0, 800, 100)):                         # start-up: stored, no plan
    raises(lambda: pol.infer(cams(k), deg, noise, capture_ns=ms * MS), "s old yet")
assert pol.slots == [] and len(pol.history.entries) == 8
t = {}
pol.infer(cams(50), deg, noise, t, capture_ns=1020 * MS)
assert pol.slots == [[[0], [50]]] and abs(t["history_age"] - 1020) < 1e-6   # oldest first: past, now
pol.remember(cams(60), 1100 * MS)                                    # manual mode keeps encoding
pol.infer(cams(70), deg, noise, capture_ns=2090 * MS)
assert pol.slots[-1] == [[60], [70]]
pol.infer(cams(3), deg, noise, past_rgb=cams(9))                     # parity: the fixture's past frames
assert pol.slots[-1] == [[9], [3]]
pol1 = policy(ok)
pol1.remember(cams(1), 0)                                            # one-frame bundles keep no history
assert pol1.history is None

# Valve <-> model units round-trip, and a clipped command maps to the bound.
b = vg.Boundary(CONTRACT)
u = np.array([[0.0, 0.0, 0.0, 0.0], [0.5, 0.3, -0.7, 0.9]], np.float32)
assert np.allclose(b.actions(b.model_actions(u)[None]), u, atol=1e-6)
assert np.isclose(b.actions(b.model_actions(np.array([[0, 1.0, 0, 0]]))[None])[0, 1], 0.547)

# ── RTC feeds and the committed prefix ───────────────────────────────────────

pol = policy(ok, rtc_max=12)
f1, f2 = pol.rtc_feeds(5, np.ones((5, 4), np.float32)), pol.rtc_feeds(5, np.ones((5, 4), np.float32))
assert f1["rtc_mask"] is not f2["rtc_mask"]                        # fresh arrays: Engines.run re-uploads
assert f1["rtc_mask"][0, :5].all() and not f1["rtc_mask"][0, 5:].any()
assert (f1["prefix"][0, :5, :4] == 1).all() and not f1["prefix"][0, 5:].any() and not f1["prefix"][0, :, 4:].any()
raises(lambda: pol.rtc_feeds(13, np.ones((13, 4))), "outside")
raises(lambda: pol.rtc_feeds(4, np.full((4, 4), np.nan)), "bad RTC prefix")

fps = 30.0
rows = np.zeros((H, 6), np.float32)
rows[:, :4] = np.linspace(-0.5, 0.5, H)[:, None] * [1, 0.5, -1, 0.25]
t0_old = 1_000_000_000
shift = 8.6
t0_new = t0_old + int(shift / fps * 1e9)
d, prefix, pid = vl.committed_rows(pol, (rows, t0_old, 7), t0_new, 10, fps)
assert d == 10 and pid == 7
want = vo.interp_rows(rows[:, :4], shift + np.arange(10))
assert np.allclose(b.actions(np.pad(prefix, ((0, H - 10), (0, D - 4)))[None])[:10], want, atol=1e-5)
d, _, _ = vl.committed_rows(pol, (rows, t0_old, 7), t0_old + int(33.5 / fps * 1e9), 10, fps)
assert d == 6, d                                                   # rows 33.5..38.5 lie inside the plan
assert vl.committed_rows(pol, None, t0_new, 10, fps)[0] == 0

delay = vl.RtcDelay(12, fps, 40)
assert delay.want() == 12
for ms in (250, 290, 270):
    delay.add(ms)
assert delay.want() == 10                                          # ceil((290 + 40) * 30 / 1000)
delay.add(900)
assert delay.want() == 12

# ── supervisor ───────────────────────────────────────────────────────────────


class FakeClient:
    instances = []
    state = "armed"

    def __init__(self, path):
        self.sends, self.sequence, self.closed = [], 0, False
        FakeClient.instances.append(self)

    def send(self, op, steps=(), **kw):
        self.sequence += 1
        self.sends.append((op, kw.get("flags")))

    def status(self):
        return {"state": FakeClient.state, "reason": "test", "applied_command_sequence": -1,
                "applied_host_monotonic_ns": 0, "applied_action": [0] * 6}

    def arm(self, pump=False):
        if FakeClient.state == "fault":
            raise RuntimeError("arm refused")

    def close(self):
        self.closed = True


client_mod = SimpleNamespace(Client=FakeClient, DEADMAN=1, PUMP=4, DRIVE=1, DISARM=2)


def supervisor(**kw):
    FakeClient.instances.clear()
    return vo.Supervisor(client_mod, "sock", fps, **kw)


# No first plan: bounded wait, then the run stops with kind "plan" and disarms.
FakeClient.state = "armed"
sup = supervisor(first_plan_s=0.1, pump=True)
sup.start()
sup.join(timeout=2)
assert not sup.is_alive() and sup.stop_kind == "plan", sup.stop_reason
c = FakeClient.instances[0]
assert c.sends[0] == (1, 5) and c.sends[-1][0] == 2 and c.closed   # pump held only inside the wait

# Arming fails before start(): shutdown still disarms and closes; join is never called.
FakeClient.state = "disarmed"
sup = supervisor()
FakeClient.state = "fault"
raises(sup.arm, "not disarmed")
assert sup.ident is None
sup.shutdown()
sup.shutdown()
c = FakeClient.instances[0]
assert [s[0] for s in c.sends] == [2] and c.closed

# Controller fault while armed -> kind "controller".
FakeClient.state = "fault"
sup = supervisor(first_plan_s=5)
sup.start()
sup.join(timeout=2)
assert sup.stop_kind == "controller"

# Handovers: a plan that continues the running one reports no jump; a different one does.
FakeClient.state = "armed"
sup = supervisor(first_plan_s=5, max_obs_age_s=10)
now = time.monotonic_ns()
assert sup.offer(rows, now, now)[0]
sup.start()
time.sleep(0.15)
t1 = now + int(3 / fps * 1e9)                                       # due before the send
cont = np.zeros_like(rows)
cont[:-3] = rows[3:]
cont[-3:] = rows[-1]
assert sup.offer(cont, t1, now + 1)[0]
time.sleep(0.15)
jump = cont.copy()
jump[:, 1] += 0.8
assert sup.offer(jump, t1, now + 2)[0]
time.sleep(0.15)
assert sup.offer(rows, t1, now + 2) == (False, "not newer than the running plan", None)
# A mode or prompt switch: the first plan after it follows the centred hold, so it is no handover
# (comparing it with the plan from before the switch reported 0.6-1.05 "jumps" live).
for switch in (sup.drop_plan, lambda: sup.set_mode("model")):
    switch()
    t2 = time.monotonic_ns()
    assert sup.offer(jump, t2, t2)[0]
    time.sleep(0.15)
assert sup.is_alive(), sup.stop_reason
sup.stop("done")
sup.join(timeout=2)
hand = [r for r in sup.dispatch if "jump" in r]
assert len(hand) == 2 and max(hand[0]["jump"]) < 1e-5 and abs(max(hand[1]["jump"]) - 0.8) < 1e-4, hand
assert len(sup.dispatch) == 5 and sup.running_plan()[2] == 5

# ── observation coherence ────────────────────────────────────────────────────


class Reader:
    def __init__(self):
        self.seq, self.offset_ns = 10, 0

    def read(self):
        self.seq += 1
        m = SimpleNamespace(sequence=self.seq, host_monotonic_ns=time.monotonic_ns() - self.offset_ns,
                            width=640, height=480, ir_index=2, pixel_bytes=640 * 480)
        return m, memoryview(bytearray(640 * 480))


class Status:
    imu_offset_ns = 0

    def status(self):
        return {"imu_healthy": True, "fk_valid": True,
                "imu_host_monotonic_ns": time.monotonic_ns() - self.imu_offset_ns}


args = SimpleNamespace(max_frame_age_ms=200, max_camera_skew_ms=50, max_state_skew_ms=100, max_imu_age_ms=50)
r1, r2, st = Reader(), Reader(), Status()
obs = vob.Observer([r1, r2], ["a-ir2.frame", "b-ir2.frame"], st, args)
frames, _, obs_ns, skew, src = obs()
assert len(frames) == 2 and skew < 50 and len(src["cameras"]) == 2
r2.offset_ns = 150_000_000                                          # both fresh, 150 ms apart
raises(obs, "camera skew")
r2.offset_ns = 0
st.imu_offset_ns = -20_000_000
raises(obs, "IMU from the future")
st.imu_offset_ns = 0
r1.seq = 0
raises(obs, "camera restarted")
obs()                                                               # recovers on the next snapshot
obs.ir = [1, 2]
raises(obs, "wrong camera stream")

# ── partial service start keeps ownership ───────────────────────────────────

with tempfile.TemporaryDirectory() as tmp:
    build, runtime = Path(tmp) / "build", Path(tmp) / "run"
    build.mkdir()
    runtime.mkdir()
    exe = build / "kaivuri-control"
    exe.write_text("#!/bin/sh\nexit 1\n")
    exe.chmod(exe.stat().st_mode | stat.S_IEXEC)
    a = SimpleNamespace(build=str(build), profile="p", safety="s", control_hz=200, serial="/dev/null",
                        live=False, enable_slew=False)
    procs = []
    raises(lambda: vob.start_services(a, runtime, procs), "did not start")
    assert len(procs) == 1
    vob.stop_services(procs)
    assert procs[0].poll() is not None

# ── pad: an overrun queued before arming is drained, one after it still stops ──

with tempfile.TemporaryDirectory() as tmp:
    fifo = Path(tmp) / "pad"
    os.mkfifo(fifo)
    pad = vo.Pad(str(fifo))
    writer = os.open(fifo, os.O_WRONLY)
    dropped = vo._EVENT.pack(0, 0, vo.EV_SYN, vo.SYN_DROPPED, 0)
    os.write(writer, dropped * 3)
    pad.drain()
    assert pad.poll() == []
    os.write(writer, dropped)
    raises(pad.poll, "overrun")
    os.close(writer)
    pad.close()

assert len(set(vl.EXIT.values())) == len(vl.EXIT) and vl.EXIT["finished"] == 0
# ── pi0.5 adapter: library errors surface, out-of-range commands clamp, non-finite stops ─

import ctypes  # noqa: E402


class FakePi05Lib:
    def __init__(self, robot, rc=0):
        self.robot, self.rc, self.calls, self.prefixes = np.asarray(robot, np.float64), rc, [], []

    def kvr_pi05_infer(self, h, task, angles, f0, f1, w, hgt, noise, rtc_rows, rtc_prefix, robot, deg,
                       timings, tokens, err, n):
        self.calls.append((task, w, hgt))
        if rtc_rows:   # what crosses the boundary: rtc_rows x robot_dim float32 at the pointer
            buf = (ctypes.c_float * (rtc_rows * 4)).from_address(rtc_prefix)
            self.prefixes.append((rtc_rows, np.frombuffer(buf, np.float32).reshape(rtc_rows, 4).copy()))
        else:
            assert rtc_prefix is None
            self.prefixes.append((0, None))
        if self.rc:
            ctypes.memmove(err, b"task has no token head\0", 23)
            return self.rc
        ctypes.memmove(robot, self.robot.ctypes.data, self.robot.nbytes)
        ctypes.memmove(deg, np.array([1, 2, 3], np.float32).ctypes.data, 12)
        ctypes.memmove(timings, np.arange(6, dtype=np.float64).ctypes.data, 48)
        tokens._obj.value = 31
        return 0


def pi05(robot, rc=0):
    m = object.__new__(vla_pi05.Model)
    m.lib, m.h, m.err = FakePi05Lib(robot, rc), 1, ctypes.create_string_buffer(vla_pi05._ERR)
    m.horizon, m.width, m.task = 3, 32, "scoop"
    m.info = {"robot_dim": 4, "state_dim": 3}
    m._tasks = ["scoop", "rock"]
    m.action_cols = [vo.JOINTS[n] for n in ("slew", "lift", "tilt", "scoop")]
    m.set_action_quantiles(Q01, Q99)
    return m


# The digging_complete_train action quantiles (slew, lift, tilt, scoop).
Q01 = [-0.906, -1.0, -1.0, -1.0]
Q99 = [0.761, 0.577, 1.0, 1.0]


def unnormalize(x, q01, q99):
    """The runtime's robot_chunk (pi05_policy.cpp unnormalize): float32 (x + 1) / 2, then float64."""
    half = ((np.asarray(x, np.float32) + np.float32(1)) / np.float32(2)).astype(np.float64)
    return half * (np.asarray(q99) - np.asarray(q01) + 1e-6) + np.asarray(q01)


y8 = [np.zeros((480, 640), np.uint8)] * 2
status = {"angles_rad": [0.0, 0.1, 0.2, 0.3]}
pnoise = np.zeros((3, 32), np.float32)
m = pi05([[0.5, -0.2, 1.4, 0.0], [0.1, 0.2, 0.3, 0.4], [-1.2, 0, 0, 0]])
t = {}
act, deg = m.step(y8, status, pnoise, t)
assert act.shape == (3, 4) and act.dtype == np.float32 and act[0, 2] == 1.0 and act[2, 0] == -1.0
assert t["clamped"] == 2 and t["total"] == 5.0 and m.task_tokens == 31 and deg.tolist() == [1, 2, 3]
assert m.lib.calls == [("scoop".encode(), 640, 480)]
raises(lambda: pi05([[np.nan, 0, 0, 0]] * 3).step(y8, status, pnoise, {}), "non-finite")
raises(lambda: pi05([[0] * 4] * 3, rc=1).step(y8, status, pnoise, {}), "task has no token head")
raises(lambda: m.step(y8, status, pnoise, {}, rtc_delay=3), "RTC")
raises(lambda: m.step(y8, {"angles_rad": [0, 0, 0]}, pnoise, {}), "four joints")
raises(lambda: m.step(y8, status, np.zeros(5, np.float32), {}), "noise")
raises(lambda: m.set_prompt("dig a hole"), "exported tasks")
assert m.set_prompt("rock") == 31 and m.task == "rock"
assert m.lib.prefixes[-1] == (0, None)                             # RTC off: no rows, NULL prefix

# kaivuri.action.zero_band: tiny commands become an exact 0, larger ones stay, no jump in between.
z = pi05([[0.019, -0.03, 0.04, -0.6], [-0.02, 0.0, 0.5, 1.4], [0, 0, 0, 0]])
assert np.allclose(z.step(y8, status, pnoise, {})[0][0], [0.019, -0.03, 0.04, -0.6])   # bundle without it: unchanged
z.zero_band = 0.02
assert np.allclose(z.step(y8, status, pnoise, {})[0][:2], [[0, -0.02, 0.04, -0.6], [0, 0, 0.5, 1.0]])

# ── pi0.5 Mode C: units across the prefix, limits, what reaches the runtime ──

# model_actions is the exact inverse of the runtime's unnormalize, beyond the quantiles too
# (training saw unclipped actions; a clamped -1 command is not the model's -1).
norm = np.array([[0.0, 0.0, 0.0, 0.0], [-1.0, 1.0, -1.0, 1.0], [0.37, -0.81, 0.05, -0.6],
                 [-1.3, 1.6, 0.9, -0.2]], np.float32)
assert np.allclose(m.model_actions(unnormalize(norm, Q01, Q99)), norm, atol=2e-7)
assert m.model_actions([[-1.0, 1.0, 1.0, 1.0]])[0, 1] > 1.0        # lift +1 lies past q99 = 0.577
raises(lambda: m.model_actions([[0.0, 0.0, 0.0]]), "expected")
raises(lambda: m.set_action_quantiles([0, 0, 0, 0], [1, 1, 1, 0]), "quantiles")

assert vla_pi05.Model.rtc is None and m.rtc is None and m.rtc_max == 0
r = pi05([[0.1, 0.2, 0.3, 0.4]] * 3)
r.rtc, r.rtc_max = {"row_time": True, "max_prefix": 20}, 20
pre = np.arange(24, dtype=np.float32).reshape(6, 4) / 10
r.step(y8, status, pnoise, {}, rtc_delay=5, rtc_prefix=pre)       # a longer prefix is cut to d rows
assert r.lib.prefixes[-1][0] == 5 and np.array_equal(r.lib.prefixes[-1][1], pre[:5])
rest, t = r.model_actions(np.zeros((6, 4))), {}                       # a standstill is not shown to the model
r.step(y8, status, pnoise, t, rtc_delay=5, rtc_prefix=rest)
assert r.lib.prefixes[-1] == (0, None) and t["standstill"] == 1
rest[4, 3] += 0.05                                                 # one row that moves: shown as usual
r.step(y8, status, pnoise, {}, rtc_delay=5, rtc_prefix=rest)
assert r.lib.prefixes[-1][0] == 5
r.step(y8, status, pnoise, {}, rtc_delay=20, rtc_prefix=np.zeros((20, 4)))
r.step(y8, status, pnoise, {}, rtc_delay=0, rtc_prefix=pre)       # d = 0: the prefix is ignored
assert r.lib.prefixes[-2][0] == 20 and r.lib.prefixes[-1] == (0, None)
raises(lambda: r.step(y8, status, pnoise, {}, rtc_delay=21, rtc_prefix=np.zeros((21, 4))), "outside")
raises(lambda: r.step(y8, status, pnoise, {}, rtc_delay=7, rtc_prefix=pre), "bad RTC prefix")
raises(lambda: r.step(y8, status, pnoise, {}, rtc_delay=2, rtc_prefix=None), "bad RTC prefix")
raises(lambda: r.step(y8, status, pnoise, {}, rtc_delay=2, rtc_prefix=np.zeros((2, 32))), "bad RTC prefix")
raises(lambda: r.step(y8, status, pnoise, {}, rtc_delay=2, rtc_prefix=[[np.nan] * 4] * 2), "bad RTC prefix")

# End to end through vla_live's committed_rows: a plan the runtime produced from normalized rows,
# executed by the controller, comes back as those normalized rows (the model's own continuation).
H50 = 50
chunk = np.stack([np.sin(np.linspace(0, 3, H50) + k) * [0.9, 1.2, 0.8, 1.1][k] for k in range(4)], -1)
plan = np.zeros((H50, 6), np.float32)
plan[:, r.action_cols] = np.clip(unnormalize(chunk, Q01, Q99), -1, 1)   # as vla_pi05.step returns it
t_old = 2_000_000_000
d, got, pid = vl.committed_rows(r, (plan, t_old, 3), t_old + int(12 / 30.0 * 1e9), 14, 30.0)
assert d == 14 and pid == 3 and got.shape == (14, 4) and got.dtype == np.float32
inside = np.abs(unnormalize(chunk, Q01, Q99))[12:26] <= 1            # rows the controller did not clamp
assert np.allclose(got[inside], chunk[12:26][inside], atol=1e-5)
assert np.allclose(unnormalize(got, Q01, Q99), plan[12:26, :4], atol=1e-6)   # what really ran
r.step(y8, status, pnoise, {}, rtc_delay=d, rtc_prefix=got)
assert np.array_equal(r.lib.prefixes[-1][1], got)

# ── ACT adapter: offsets, signs, camera order, clamping, output checks ──

ACT = {"images": {n: {"height": 240, "width": 320, "scale": 1 / 255} for n in ("cabin", "arm")}, "chunk": 5,
       "state": {"joints": ["lift", "tilt", "scoop"], "unit": "rad", "offset": [0.0, -0.02813, 0.00355]},
       "action": {"joints": ["slew", "lift", "tilt", "scoop"], "sign": [1, -1, -1, 1], "clip": 1.0}}


def act_model(out):
    m = object.__new__(vla_act.Model)
    m.boundary, m.fed = vla_act.Boundary(ACT), []
    m.engines = SimpleNamespace(run=lambda name, feeds: m.fed.append(feeds) or {"actions": np.asarray(out, np.float32)})
    return m


chunk = np.tile(np.array([0.5, 0.4, -0.3, 1.5], np.float32), (1, 5, 1))
m = act_model(chunk)
arm, cabin = np.full((480, 640), 51, np.uint8), np.full((480, 640), 255, np.uint8)
t = {}
valves, deg = m.step([arm, cabin], {"angles_rad": [9.0, -0.5, 1.0, -1.0]}, None, t)    # cam1 = arm, cam2 = cabin
fed = m.fed[0]
assert np.allclose(valves, [[0.5, -0.4, 0.3, 1.0]] * 5) and t["clamped"] == 5
assert np.allclose(fed["state"], [[-0.5, 1.0 - 0.02813, -1.0 + 0.00355]]) and fed["state"].dtype == np.float32
assert fed["arm"].shape == (1, 1, 240, 320) and np.allclose(fed["arm"], 0.2) and np.allclose(fed["cabin"], 1.0)
assert np.allclose(deg, np.rad2deg(fed["state"][0]), atol=1e-4)
raises(lambda: act_model(chunk * np.nan).step([arm, cabin], {"angles_rad": [0] * 4}, None, {}), "non-finite")
raises(lambda: act_model(chunk[:, :3]).step([arm, cabin], {"angles_rad": [0] * 4}, None, {}), "shape")
raises(lambda: m.step([arm, cabin], {"angles_rad": [0] * 3}, None, {}), "four finite")
raises(lambda: m.step([arm[:, :600], cabin], {"angles_rad": [0] * 4}, None, {}), "does not fit")
raises(lambda: vla_act.Boundary({**ACT, "state": {**ACT["state"], "joints": ["slew", "lift", "tilt"]}}), "lift, tilt")

# ── recording: a native take that the export accepts, with who drove in every sample ──


class FakeReader:
    """One camera: a new 4x2 frame every 1/30 s, its sequence number in every pixel."""

    def __init__(self, path, library):
        self.start = time.monotonic_ns()

    def read(self):
        n = int((time.monotonic_ns() - self.start) * 30 / 1e9) + 1
        m = vla_record.Metadata(sequence=n, host_monotonic_ns=self.start + int(n * 1e9 / 30), width=4, height=2,
                                stride=4, pixel_bytes=8)
        return m, memoryview(bytes([n % 256] * 8))

    def close(self):
        pass


state = {"state": "armed", "fk_valid": True, "imu_healthy": True, "applied_action": [0.0] * 6, "enable_slew": True,
         "enable_tracks": False, "live_pwm": False, "simulated_imu": False}
record_client = SimpleNamespace(Client=lambda path: SimpleNamespace(status=lambda: dict(state), close=lambda: None))
driver = object.__new__(vo.Supervisor)
driver.lock, driver.mode, driver.plan, driver.slew, driver.fps = threading.Lock(), "manual", None, True, 30.0
driver.control, driver.pad = SimpleNamespace(sequence=7), SimpleNamespace(action=lambda slew: (0.0, 0.25, 0, 0, 0, 0))
vla_record.FrameReader = FakeReader
with tempfile.TemporaryDirectory() as tmp:
    tasks = vo.TaskList(["dig", "level"], None)
    r = vla_record.Recorder(Path(tmp) / "rec", record_client, "sock", ["a", "b"], "lib", driver, tasks, bundle="b")
    r.start()
    time.sleep(0.4)
    driver.plan = (np.tile(np.float32([0, 0.5, 0, 0, 0, 0]), (50, 1)), time.monotonic_ns(), 0, 1)
    driver.mode = "model"
    tasks.step(1)
    time.sleep(0.4)
    state["state"] = "disarmed"                      # the take ends by itself here
    r.join(1)
    assert not r.is_alive()
    done = r.finish("Ctrl+C")
    session, (take,) = export_episodes.load_session(Path(tmp) / "rec")
    shape, count, hz = export_episodes.validate_episode(take, session)
    assert done == {"path": str(take), "frames": count} and 20 <= count <= 26 and session["task"] == "dig"
    rows = list(export_episodes.samples(take))
    assert [m for m in dict.fromkeys(row["mode"] for row in rows)] == ["manual", "model"]
    assert all(row["requested_action"][1] == {"manual": 0.25, "model": 0.5}[row["mode"]] for row in rows)
    assert list(dict.fromkeys(row["task"] for row in rows)) == ["dig", "level"]
    pixels = np.fromfile(take / "cam2.y8", np.uint8).reshape(count, 8)
    assert (pixels[:, 0] == [row["cam2"]["sequence"] for row in rows if "frame_index" in row]).all()
    assert len(rows) > 60

    state["state"] = "armed"
    r = vla_record.Recorder(Path(tmp) / "bad", record_client, "sock", ["a", "b"], "lib", driver, tasks)
    r.readers[0].read = lambda: 1 / 0                # a failure ends the recording only
    r.start()
    r.join(1)
    done = r.finish("x")
    assert "ZeroDivision" in done["error"] and done["path"].endswith(".partial")

# ── CLI: the bundle picks the model; model-specific flags are refused for the other one ──

with tempfile.TemporaryDirectory() as tmp:
    pb, gb, ab, other = Path(tmp) / "pi", Path(tmp) / "gr", Path(tmp) / "ac", Path(tmp) / "x"
    for d, b in ((ab, {"policy": "act_excavator"}),
                 (pb, {"policy": "pi05_openpi_state"}),
                 (gb, {"embodiment": "new_embodiment", "video_delta_indices": [0]}), (other, {"policy": "act"})):
        d.mkdir()
        (d / "bundle.json").write_text(__import__("json").dumps(b))
    assert vl.bundle_kind(pb) == "pi05" and vl.bundle_kind(gb) == "groot"
    raises(lambda: vl.bundle_kind(other), "not a pi05")
    assert vl.bundle_kind(ab) == "act"
    for argv, text in ((["run", "--bundle", str(gb), "--fixtures", tmp], "for pi0.5"),
                       (["parity", "--bundle", str(pb), "--contract", "c.json"], "for GR00T"),
                       (["run", "--bundle", str(ab), "--fixtures", tmp], "not for ACT"),
                       (["run", "--bundle", str(ab), "--log"], "needs --out"),
                       (["run", "--bundle", str(gb), "--max-abs", "0.5"], "parity gate"),
                       (["run", "--bundle", str(pb), "--fps", "-1"], "--fps > 0"),
                       (["run", "--bundle", str(gb), "--task", " "], "--task is empty")):
        sys.argv = ["vla_live.py", *argv]
        try:
            vl.main()
        except SystemExit:
            pass
        else:
            raise AssertionError(argv)

print("vla_live tests passed", flush=True)
os._exit(0)
