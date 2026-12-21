# VLA live runner

`tools/vla_live.py` drives the excavator with a GR00T N1.7, pi0.5 or ACT bundle. The bundle
picks the model; the observation, operator, supervisor, logging and CLI are shared.

| File | Role |
| --- | --- |
| `tools/vla_live.py` | CLI (`parity`, `run`), the inference loop, RTC prefix, summary |
| `tools/vla_operator.py` | Xbox pad, task list, supervisor thread (arming, plan renewal, stop rules) |
| `tools/vla_record.py` | `--log`: the whole run as a take in the native recorder's format |
| `tools/vla_observe.py` | `--start-services`, coherent snapshot of both IR cameras + controller status |
| `tools/vla_groot.py` | GR00T adapter: jetson-orin-nano-vla engines, min-max boundary, runtime prompts, RTC, frame history |
| `tools/vla_pi05.py` | pi0.5 adapter: ctypes over `build/libkaivuri_pi05_runtime.so` (`src/pi05_capi.cpp`) |
| `tools/vla_act.py` | ACT adapter: one engine built by jetson-orin-nano-vla, joint offsets and command signs from the bundle |
| `src/pi05_runtime.cpp` | pi0.5 TensorRT runtime, shared by the library and `kaivuri-inference` |

## Run

```bash
cd native_stack/tools      # of the checkout you built (the defaults follow it)
PY=~/vla-clean-install-20261012/source/.venv-trt/bin/python

# GR00T: cache defaults to ~/.cache/kaivuri-groot/<bundle name>
$PY vla_live.py run --bundle ~/bundles/groot17-digging640_rtc12_fullft \
  --start-services --live --enable-slew --seconds 0 \
  --task "scoop the sand and dump it into the container" --out ~/groot-live/F0_$(date +%H%M%S)

# pi0.5: cache defaults to <bundle>.cache; --fixtures is required (checked at every load)
$PY vla_live.py run --bundle ~/bundles/pi05-excavator-smoke9 \
  --fixtures ~/bundles/smoke9-export-test-fixtures --max-abs 0.02 \
  --start-services --live --enable-slew --seconds 0 --out ~/groot-live/P0_$(date +%H%M%S)

# ACT: cache defaults to ~/.cache/kaivuri-act/<bundle name>; the reference chunks are inside the bundle
$PY vla_live.py run --bundle ~/bundles/act-v3_cabin_arm \
  --start-services --live --enable-slew --log --seconds 0 --out ~/act-live/A0_$(date +%H%M%S)

$PY vla_live.py parity --bundle BUNDLE [--fixtures PREPARED]
```

`--log` saves the run as one take in `OUT/recording`, in the format of [RECORDING.md](RECORDING.md): both IR
cameras at 30 FPS and the controller status at 100 Hz, from arming to Ctrl+C, model and manual driving alike
(no depth). Each sample's `mode` says who drove. It takes 1.1 GB a minute; `pack_ir.py OUT/recording` makes the
videos. The model's own plans are in `chunks.npy` and `chunks.jsonl`; their camera `seq` is the take's `sequence`.
A recording error is printed and never stops the drive.

Without `--live` nothing is sent to the controller (dry PWM with `--start-services`). With the pad
the run starts in manual mode: A = model/manual, X = pump, B = success marker, D-pad = task.
Defaults (`--build`, `--profile`, `--safety`) are this checkout's, so a worktree never runs
another checkout's binaries.

## Model interface

An adapter provides `name, fps, noise_shape, action_cols, tasks, task, task_tokens, rtc, rtc_max,
history, lag_s`, `describe(rtc_on, a)`, `check_prompt(text)`, `same_prompt(a, b)`,
`prompt_note()`, `set_prompt(text)`, `step(frames_y8, status, noise, timings, rtc_delay,
rtc_prefix, capture_ns) -> (commands [H, A] in [-1, 1], degrees)`, `keep_warm(frames_y8,
capture_ns)` and, for RTC, `model_actions(commands)`.

## ACT from the excavator sim

The checkpoint is exported on the PC by sim-scratchpad's `training/export_act_bundle.py`: one ONNX graph
(normalization inside), `bundle.json` (cameras, image size, joint offsets, command signs, pace) and
reference chunks of the PyTorch policy on raw frames of a real recording. The engine is built here on
first use (31 s) and must reproduce them within 0.005 of full stick at every load.

- Inputs: both IR cameras (320x240) and the lift, tilt and scoop angles. No slew angle, depth or maps.
- 50 rows at 30 per second, replanned every 15 rows (2 per second) as in its sim tests.
- It can press a full bucket onto the pit floor and stay there: A takes over.
- `act-v3_cabin_arm` on the Orin Nano (2026-12-20): 16.5 ms per chunk, 29 ms from camera frame to plan,
  largest difference from PyTorch 0.0019. Tested with dry PWM only; it has never driven the machine.

## Not yet

- pi0.5: RTC, typed prompts (no tokenizer on the board: only the exported tasks run).
- `kaivuri-inference` keeps its own C++ drive loop (`--live`); the operator features are only in
  `vla_live.py`.
- `tools/policy_probe.py` is the older observation-only GR00T scaffold.
