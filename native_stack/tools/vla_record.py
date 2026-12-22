"""Records a vla_live.py run as one take in the native recorder's format (notes/RECORDING.md), so the
same tools view, pack and export it.

The take covers model and manual driving alike. Each sample also has "mode": who drove ("model",
"manual", or null without --live) and "task": the instruction then selected. `applied_action` in its status is what the machine was told.
"""
from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path

from frame_reader import FrameReader, Metadata

FPS, PERIOD_NS, MAX_SKEW_NS = 30, 10_000_000, 40_000_000   # as kaivuri-record


class Recorder(threading.Thread):
    """Reads the camera stores and the controller status on its own connections, never drives."""

    def __init__(self, session: Path, client_mod, socket_path, cam_files, library, sup, tasks, **about):
        super().__init__(daemon=True)
        self.sup, self.tasks, self.halt, self.error, self.frames = sup, tasks, threading.Event(), None, 0
        self.control = client_mod.Client(socket_path)
        self.readers = [FrameReader(f, library) for f in cam_files]
        first = self.control.status()
        self.state = first["state"]          # the take ends when the controller leaves it
        self.begin = time.monotonic_ns()
        self.path = session / f"episode-{self.begin}.partial"
        self.path.mkdir(parents=True)
        (session / "session.json").write_text(json.dumps({
            "format": "kaivuri-native-episode-v1", "fps": FPS, "enable_slew": first["enable_slew"],
            "enable_tracks": first["enable_tracks"], "live_pwm": first["live_pwm"],
            "simulated_imu": first["simulated_imu"], "camera_files": [str(f) for f in cam_files],
            "depth": [], "initial_status": first, "task": tasks.current()[1], **about}) + "\n")

    def run(self):
        try:
            with open(self.path / "samples.jsonl", "w") as rows, open(self.path / "cam1.y8", "wb") as cam1, \
                    open(self.path / "cam2.y8", "wb") as cam2:
                self._record(rows, (cam1, cam2))
                for f in (rows, cam1, cam2):
                    f.flush()
                    os.fsync(f.fileno())
        except Exception as e:  # noqa: BLE001
            self.error = e
            print(f"[rec] STOPPED, driving goes on: {e!r}", flush=True)

    def _record(self, rows, cams):
        last, due = None, time.monotonic_ns()
        while not self.halt.is_set():
            status = self.control.status()
            if status["state"] != self.state:
                break
            now = time.monotonic_ns()
            row = {"sample_ns": now, "episode_ns": now - self.begin, "teleop_lateness_ms": (now - due) / 1e6,
                   "requested_action": list(self.sup.requested(now)) if self.sup else [0.0] * 6,
                   "requested_sequence": self.sup.control.sequence if self.sup else 0,
                   "mode": self.sup.mode if self.sup else None,
                   "task": self.tasks.current()[1], "status": status}
            pair = [r.read() for r in self.readers]
            if all(pair):
                meta = [m for m, _ in pair]
                new = last is None or all(m.sequence != p.sequence for m, p in zip(meta, last))
                if new and abs(meta[0].host_monotonic_ns - meta[1].host_monotonic_ns) <= MAX_SKEW_NS:
                    for f, (_, pixels) in zip(cams, pair):
                        f.write(pixels)
                    row["frame_index"], last = self.frames, meta
                    for k, m in enumerate(meta, 1):
                        row[f"cam{k}"] = {name: getattr(m, name) for name, _ in Metadata._fields_}
                    self.frames += 1
            rows.write(json.dumps(row) + "\n")
            due = max(due + PERIOD_NS, time.monotonic_ns())
            self.halt.wait((due - time.monotonic_ns()) / 1e9)

    def finish(self, reason: str) -> dict:
        """Ends the take and commits it; an incomplete one stays .partial, which the tools skip."""
        self.halt.set()
        self.join()
        self.control.close()
        for r in self.readers:
            r.close()
        if self.error or not self.frames:
            return {"path": str(self.path), "frames": self.frames, "error": repr(self.error)}
        (self.path / "episode.json").write_text(json.dumps({
            "episode_number": 1, "frames": self.frames, "start_ns": self.begin, "end_ns": time.monotonic_ns(),
            "reason": reason, "depth": []}) + "\n")
        return {"path": str(self.path.rename(self.path.with_suffix(".ready"))), "frames": self.frames}
