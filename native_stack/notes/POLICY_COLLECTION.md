# Driving with the trained controller

`kaivuri-policy-collect` drives boom, arm and bucket with the controller trained in Isaac-hydraulic-actuator, and
records everything on the way. It is the sibling of `kaivuri-mlp-collect` and `kaivuri-pid-collect`: same 100 Hz
loop, same valve output, same files. Its recordings go straight into the actuator dataset.

**PWM is live by default, and there is no arming step.** The physical servo/pump power switch is the cutoff.
Not driven on the real machine yet, so start slowly in free space.

```bash
cmake -S native_stack -B native_stack/build -DCMAKE_BUILD_TYPE=Release -DBUILD_CAMERA=OFF
cmake --build native_stack/build -j4 --target kaivuri-policy-collect

native_stack/build/kaivuri-policy-collect --check                      # opens no devices
native_stack/build/kaivuri-policy-collect --out ~/hydraulic-data/$(date +%F)
```

The gamepad and the IMU reader are found by themselves; `--gamepad` and `--serial` override that. `--dry` leaves the
valves alone.

| Button | |
| --- | --- |
| A | start a recording, save it (saving also stops the controller and the pump) |
| X | pump on/off |
| Start | controller on/off, needs a recording and the pump |
| D-pad up/down | motion: sticks, circle, line |
| D-pad right/left | faster/slower, 10 to 60 mm/s |
| B | trained controller or the profile's joint PID, for comparison |

With the controller off, the sticks drive the valves directly, like in `kaivuri-mlp-collect` (`--enable-slew` adds
slew on the left stick). The sticks change meaning when the controller starts or stops, so a stick you are holding then does
nothing on the valves until you have let go of it.
With it on:

- **sticks**: the left stick moves the bucket edge out/in and up/down, the triggers turn the bucket. With
  `--enable-slew` the right stick, sideways, drives the slew valve. The target stops at the edge of the arm's range and
  waits for an arm that is held back.
- **circle** and **line** start from the current pose. Every start takes the next direction that has room, so just
  press Start again for a different path. Moving a stick takes over. `--radius-mm`, `--line-mm` and `--laps` set the size.

The controller also stops when it falls 30 mm or 15 degrees behind, when the IMUs or the gamepad drop out, and when a
joint moves faster than 2 rad/s. After every run it prints the speed, how even it was, and the path error.

Digging? Record it separately, with `--suffix dig --max-error-mm 40`: a target that waits for the arm stays up to 30 mm
ahead, so the default stop would trip on every bump. Contact slows the arm in a way the valves do not show, so it does not
belong in the free-air model. It is useful for making the controller tougher.

## Files

The usual `drive_log`, `imu_raw`, `excitation` and `session` files ([MLP_RECORDING.md](MLP_RECORDING.md)), plus
`policy_control_*.csv` with one row per drive row: motion, speed, target and measured edge, reference rates, stick
positions and the valves the controller asked for. `control_source` tells who drove, `reason` why the controller stopped.

## Another controller

From Isaac-hydraulic-actuator (branch dev):

```bash
uv run --project ../.. python export_controller.py --out ../kaivuriprokkis/native_stack/controller
```

Every start replays 64 reference cases from the training code, and refuses to drive if the numbers differ.
