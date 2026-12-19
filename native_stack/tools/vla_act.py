"""ACT (LeRobot, trained in the excavator sim) adapter for vla_live.py.

The bundle comes from sim-scratchpad's training/export_act_bundle.py: one ONNX graph with the
normalization inside, and bundle.json with the boundary. The engine is built and run by
jetson-orin-nano-vla (`--vla-root`, imported read-only), as for GR00T. Loading runs every
reference chunk through the engine, from raw camera frames and the robot's own joint angles to
valve commands; any failure stops the load.

    cameras  native IR Y8 640x480 -> area-resized to the bundle's size -> [0, 1], one channel
    state    angles_rad[boom, arm, bucket] + the sim's joint offsets -> rad
    actions  sim commands * sign -> [slew, lift, tilt, scoop] valves, clamped to [-1, 1]

The policy plans from one observation without noise, prompts, RTC or frame history. The slew angle
is never an input.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np

from vla_operator import JOINTS

CAMERA_ORDER = ("arm", "cabin")  # vla_observe.py: cam1 is the arm's, cam2 the cabin's


class Boundary:
    """What lies between the robot's numbers and the graph's, from bundle.json."""

    def __init__(self, b: dict):
        self.images, self.horizon = b["images"], int(b["chunk"])
        if not set(self.images) <= set(CAMERA_ORDER):
            raise ValueError(f"cameras {sorted(self.images)}: this runtime has {CAMERA_ORDER}")
        s, a = b["state"], b["action"]
        if s["unit"] != "rad" or "slew" in s["joints"]:
            raise ValueError("the state must be lift, tilt and scoop angles in rad")
        self.state_cols = [JOINTS[n] for n in s["joints"]]
        self.offset = np.asarray(s["offset"], np.float64)
        self.action_cols = [JOINTS[n] for n in a["joints"]]
        self.sign, self.clip = np.asarray(a["sign"], np.float32), float(a["clip"])
        if len(self.offset) != len(self.state_cols) or len(self.sign) != len(self.action_cols) \
                or set(np.abs(self.sign)) != {1.0} or not 0 < self.clip <= 1:
            raise ValueError("bad state or action section in bundle.json")

    def image(self, name: str, y8: np.ndarray) -> np.ndarray:
        """Y8 frame -> uint8 at the training size, exactly the sim's policy_image."""
        import cv2
        spec = self.images[name]
        size = (spec["width"], spec["height"])
        if y8.ndim != 2 or y8.dtype != np.uint8 or y8.shape[0] * size[0] != y8.shape[1] * size[1]:
            raise ValueError(f"{name}: {y8.shape} {y8.dtype} does not fit {size}")
        return cv2.resize(y8, size, interpolation=cv2.INTER_AREA)

    def feeds(self, frames: dict[str, np.ndarray], angles_rad) -> dict[str, np.ndarray]:
        angles = np.asarray(angles_rad, np.float64)
        if angles.shape != (4,) or not np.isfinite(angles).all():
            raise ValueError("angles_rad must be four finite joint angles")
        out = {"state": (angles[self.state_cols] + self.offset).astype(np.float32)[None]}
        for name, spec in self.images.items():
            out[name] = (self.image(name, frames[name]).astype(np.float32) * np.float32(spec["scale"]))[None, None]
        return out

    def valves(self, actions: np.ndarray) -> tuple[np.ndarray, int]:
        """[1, H, A] sim commands -> ([H, A] valve commands, how many were clamped)."""
        if actions.shape != (1, self.horizon, len(self.sign)):
            raise RuntimeError(f"model chunk shape {actions.shape}")
        if not np.isfinite(actions).all():
            raise RuntimeError("non-finite model output")
        out = actions[0].astype(np.float32) * self.sign
        return np.clip(out, -self.clip, self.clip), int((np.abs(out) > self.clip).sum())


class _Graphs:
    """The bundle as jetson-orin-nano-vla's engine builder wants it."""

    def __init__(self, root: Path, b: dict):
        self.root, self.names = root, ["act"]
        self._file = b["graph"]

    def onnx_path(self, name: str) -> Path:
        return self.root / self._file


class Model:
    name = "ACT"
    rtc, rtc_max = None, 0
    history, lag_s = None, 0.0
    noise_shape = (1,)      # unused: the policy is deterministic

    def __init__(self, bundle: Path, cache: Path, vla_root: Path, max_abs: float | None = None):
        bundle, cache = Path(bundle).resolve(), Path(cache).expanduser().resolve()
        b = self.b = json.loads((bundle / "bundle.json").read_text())
        self.boundary = Boundary(b)
        self.action_cols, self.horizon = self.boundary.action_cols, self.boundary.horizon
        self.fps, self.replan_rows = float(b["fps"]), int(b["replan_rows"])
        self.task, self.task_tokens = b["task"], 0
        sys.path.insert(0, str(vla_root))
        os.chdir(vla_root)  # the engine builder runs `-c "from bench.vendor..."` subprocesses
        from bench.vendor import groot_trt
        t0 = time.time()
        graphs = _Graphs(bundle, b)
        if groot_trt._sha256(graphs.onnx_path("act")) != b["graph_sha256"]:
            raise ValueError("act.onnx is not the graph bundle.json describes (incomplete copy?)")
        self.built = groot_trt.prebuild_engines(graphs, cache)
        self.engines = groot_trt.Engines(graphs, cache)
        self.load_s = round(time.time() - t0, 1)
        self.fixture = self.check_fixture(bundle / b["fixture"]["file"], max_abs or float(b["fixture"]["max_abs"]))
        if self.fixture["status"] != "PASS":
            raise RuntimeError(f"bundle fixture gate failed: {self.fixture}")

    def infer(self, frames: dict[str, np.ndarray], angles_rad, timings: dict) -> np.ndarray:
        t0 = time.perf_counter()
        feeds = self.boundary.feeds(frames, angles_rad)
        t1 = time.perf_counter()
        out = self.engines.run("act", feeds)["actions"]
        t2 = time.perf_counter()
        valves, clamped = self.boundary.valves(out)
        timings.update(preprocess=(t1 - t0) * 1e3, engine=(t2 - t1) * 1e3, total=(time.perf_counter() - t0) * 1e3)
        if clamped:
            timings["clamped"] = clamped
        return valves

    def check_fixture(self, path: Path, max_abs: float) -> dict:
        """Raw frames + angles -> valves against the PyTorch policy, and the resize on its own."""
        fx, worst, pixels, ms = np.load(path), [], 0, []
        for i, angles in enumerate(fx["angles_rad"]):
            frames, t = {n: fx[f"raw_{n}"][i] for n in self.boundary.images}, {}
            worst.append(float(np.abs(self.infer(frames, angles, t) - fx["valves"][i]).max()))
            ms.append(t["total"])
            for n, f in frames.items():
                pixels = max(pixels, int(np.abs(self.boundary.image(n, f).astype(int) - fx[f"small_{n}"][i]).max()))
        ok = max(worst) <= max_abs and pixels <= 1
        return {"status": "PASS" if ok else "FAIL", "samples": len(worst), "max_abs": round(max(worst), 5),
                "limit_max_abs": max_abs, "resize_max_grey_levels": pixels, "ms_p50": round(float(np.median(ms)), 2)}

    # ── the model interface vla_live.py drives ──

    @property
    def tasks(self) -> list[str]:
        return [self.task]

    def check_prompt(self, text: str) -> int:
        if text != self.task:
            raise ValueError(f"an ACT bundle does one task and takes no prompt: {self.task!r}")
        return 0

    def prompt_note(self) -> str:
        return "ACT takes no prompt"

    def same_prompt(self, a: str, b: str) -> bool:
        return a == b

    def set_prompt(self, text: str) -> int:
        return self.check_prompt(text)

    def describe(self, rtc_on: bool, a) -> str:
        f = self.fixture
        return (f"[act] {self.b['name']}: engine ready in {self.load_s} s, {f['samples']} reference chunks PASS "
                f"(max {f['max_abs']:.4f} of full stick), {f['ms_p50']:.1f} ms per chunk")

    def model_actions(self, valves):
        raise NotImplementedError("ACT has no RTC")

    def step(self, frames_y8: list[np.ndarray], status: dict, noise, timings: dict, rtc_delay: int = 0,
             rtc_prefix=None, capture_ns=None) -> tuple[np.ndarray, np.ndarray]:
        """IR frames (arm, cabin) + controller status -> ([H, 4] valves, the model's joint angles in degrees)."""
        if rtc_delay:
            raise ValueError("ACT has no RTC")
        angles = np.asarray(status["angles_rad"], np.float64)
        valves = self.infer(dict(zip(CAMERA_ORDER, frames_y8, strict=True)), angles, timings)
        return valves, np.rad2deg(angles[self.boundary.state_cols] + self.boundary.offset)

    def keep_warm(self, frames_y8, capture_ns) -> None:
        pass


def parity(a) -> int:
    """Load = every reference chunk through the engine."""
    m = Model(Path(a.bundle), Path(a.cache), Path(a.vla_root), a.max_abs)
    summary = {**m.fixture, "model": "act", "bundle": m.b["name"], "load_s": m.load_s, "engines_built_s": m.built}
    if a.out:
        Path(a.out).write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary), flush=True)
    return 0
