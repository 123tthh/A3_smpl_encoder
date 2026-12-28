# PICO 4 Ultra setup and MuJoCo demo

[简体中文](pico.md) · **English** · [Project home](../README.en.md) · [ONNX interface](../weights/README.en.md)

Use a PICO 4 Ultra, two controllers and two ankle trackers, and optionally a waist tracker. XRoboToolkit streams full-body poses to your computer. The program converts the poses to SMPL features and runs the step 32,000 ONNX policy on A3 Ultra 089 in MuJoCo. The viewer runs on the computer. This project controls only the simulation. Run all commands from the repository root.

## 1. Try the standalone example

Use Linux x86-64 with Git LFS, g++, Eigen 3, Python 3.11 with venv, and graphics drivers. First installation requires access to [sonic_for_a3](https://github.com/AgibotTech/sonic_for_a3) assets, Python packages and GitHub Release weights. Follow upstream licensing terms. The installer writes to the checkout and user directories.

```bash
./scripts/deploy.sh
./scripts/pico_demo.sh --example
```

The [installer](../scripts/deploy.sh) uses [pinned CPU dependencies](../configs/sim-cpu.txt). Start in a fresh clone if you already use a different environment. To select the interpreter, run `PYTHON=/path/to/python3.11 ./scripts/deploy.sh`. Launch scripts prefer `A3_PYTHON`, then `.venv/bin/python` in the repository, then `python3`. Run `unset A3_PYTHON` to clear an old override. Configure training separately.

The synthetic skeleton on the left raises its left arm, right arm and then both arms. Teal marks the person's left side and orange marks the right. Every 20 ms the robot on the right uses the reference and simulated feedback to compute a new action. You can run this example without a headset or a dataset. On a machine without a desktop, use `./scripts/pico_demo.sh --example --headless`. The final summary should show `"frames": 300` and `"sim_s": 6.0`.

## 2. Connect and calibrate

The installer targets Ubuntu 24.04 x86-64. Use the [XRoboToolkit client](https://github.com/XR-Robotics/XRoboToolkit-Unity-Client) on the headset. The [installer](../scripts/install_pico.sh) puts the SDK and any missing [PC Service](https://github.com/XR-Robotics/XRoboToolkit-PC-Service) in `~/.local/share/a3-pico/`. The launcher reuses a service already listening on port 60061.

```bash
./scripts/install_pico.sh
./scripts/pico_live.sh
```

1. Pair both ankle trackers in PICO Motion Tracker. For a third tracker, center it on the lower back and select rear placement. If pairing is limited to two trackers, increase the limit to 3 in Settings → Lab. Recalibrate the full body. Use both controllers and put the computer and headset on a mutually reachable LAN. The computer can use Ethernet.
2. Select the computer in XRoboToolkit under **PC Service**. For manual setup, run `./scripts/pico_live.sh --pc-address` in another terminal and enter the headset IPv4 address. Enter the resulting computer address under **Enter** without a port. The lookup uses local routing, sends no packets and cannot prove reachability. Once **WORKING** appears, enable **Head**, **Controller**, **Full Body** and **Send**. Enable **High Accuracy** if available. Start with Hand, the A-button pause switch, Remote Vision and headset recording off.

3. Face the desired forward direction and stand upright and still for about one second. Watch for `Waiting for Full Body` → `Calibrating` → `Buffering 180 ms` → `LIVE`. Raise each hand in turn to check the sides. Press **B** on the right controller to reset the simulation and recalibrate.
4. Add `--solo` for a robot-only view. Close the viewer or press Ctrl+C to stop. The launcher shuts down only the service it started.

### Check live status

Run `./scripts/pico_live.sh --status` in a second terminal. The receiver updates every two seconds. Check that `body` and `frames` advance. The `errors` counter covers gaps and error resets. `STALE` means no update in five seconds. `STOPPED` means no receiver from this version holds the lock. The launcher refuses duplicate starts by the same user. Close older SDK subscribers to avoid interrupting the stream.

Num on the headset usually displays the number of connected trackers. Full Body returns 24 fused joints. The computer can report zero independent trackers. Check all three connections and calibration on the headset. Pelvis motion alone cannot isolate the waist tracker's contribution.

## 3. Record, replay and export video

Recording is off by default. Close the first session before starting another one. Run the commands below in the same terminal with a fresh filename for each take. Wait for `LIVE`, perform the motion and close the viewer to save.

```bash
take="recordings/$(date +%Y%m%d-%H%M%S)"
./scripts/pico_live.sh --record "$take.npz" --summary "$take.json"
./scripts/pico_demo.sh --input "$take.npz"
MUJOCO_GL=egl ./scripts/pico_demo.sh --input "$take.npz" --video "$take.mp4"
```

Video export runs during offline replay. It requires EGL, FFmpeg with drawtext and libx264, and the DejaVu Sans Bold font. To test the workflow offline, replace `./scripts/pico_live.sh` on line two with `./scripts/pico_demo.sh --example`. The program refuses to overwrite files. It saves an NPZ only if it produced policy frames.

- Live captures include raw `xr_pose[N,24,7]`, device timestamps `xr_ns` and local monotonic timestamps `receive_ns`. These clocks are unsynchronized. Subtracting them does not measure latency. Offline captures have empty XR arrays. Keep personal recordings local.
- `windows[T,10,82]` holds the reference for each step, `reference_ns` gives its timestamp and `segment` identifies the reset interval. Replay reruns inference and physics. `action` stores clipped outputs, `qpos` stores simulated poses and `step_ms` measures compute time.
- You can also pass `--input episode_000000.parquet` for continuous 50 Hz data. Each row needs `timestamp` in seconds, `teleop.smpl_joints` with 72 root-local coordinates in meters, `teleop.body_quat_w` with four values in wxyz order, and `teleop.left_wrist_joints` and `teleop.right_wrist_joints` with roll, pitch and yaw in radians per side.

## 4. Troubleshooting and validation

| Symptom | What to check |
|---|---|
| `body` stays at 0 | Check the PC address, network isolation, tracker calibration, Full Body and Send. Check the existing receiver with `--status`. The simulator needs fresh body frames beyond the headset heartbeat. |
| `body` grows but `frames` stays at 0 | Stand upright and still, then press B. Look for timestamp, quaternion, hip width or tracking jump errors. |
| The viewer stops updating | Check `--status` first. Close the existing session before running `./scripts/pico_live.sh --headless --timeout 20` and watch `frames` and `gaps/errors`. If frames advance, check the desktop graphics setup. |
| Frequent resets | Gaps over 100 ms, backward timestamps and tracking jumps clear the buffer. Hold still to recalibrate. The 180 ms wait covers the reference window. Measure end-to-end latency separately. |

The [receiver](../a3_smpl/pico_live.py) reads XYZ and xyzw quaternions for 24 joints, runs forward kinematics, aligns heading and resamples to 50 Hz. [Feature conversion](../a3_smpl/pico.py) expands 82 values to 84 features per frame and packs ten frames by feature block. The [simulation loop](../a3_smpl/pico_sim.py) appends 930 history values, verifies the model hash and joint order, and runs the closed-chain solver and PD controller. Each update advances physics by twenty 1 ms steps.

A live demonstration used both controllers, both ankle trackers and a waist tracker. One continuous measurement covered 3,702 policy steps. A separate 30-second live screen capture reported no stream gaps. These observations come from a single setup. End-to-end latency remains unmeasured. The displayed skeleton follows the robot horizontally, so it cannot measure absolute travel or foot slip.

## 5. Reuse and verification

```bash
./scripts/pico_demo.sh --analyze "$take.npz"
.venv/bin/python -m pip install -r requirements-test.txt
./scripts/pico_demo.sh --analyze "$take.npz" --plot "$take.png"
.venv/bin/python -m pytest -q -rs
.venv/bin/python scripts/check_public.py
```

`--analyze` uses saved references and forward kinematics of recorded `qpos` to compare wrist heights relative to the pelvis, pelvis yaw and pitch, and height trends. Reference height uses the lower foot as its origin. A3 height uses the floor. Each reset starts a separate interval. The same-step Pearson coefficient `r` is `null` for fewer than three samples or near-constant signals. Correlation does not establish absolute accuracy or latency. `--plot` requires Matplotlib.

Set `A3_DATA_ROOT` to your read-only episode root. `--task toy` and `--task basket` select the first matching clip under `data/skill2*` and `data/skill3*` respectively. Alternatively use `--input` directly. Tests that need local episodes or a retargeting index skip when those inputs are absent.

The launcher hides IP addresses and device serials by default. Summaries use source types. `--pc-address` shows the actual address on the interactive terminal, so keep that terminal out of screenshots. Recordings may contain personal motion data. Keep them in `recordings/`. Before publishing, run `scripts/check_public.py` for the staging area and add `--history` for local Git history. The check flags common text identifiers. Review binaries and video frames separately.
