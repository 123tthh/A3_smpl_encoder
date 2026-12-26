# PICO 4 Ultra setup and MuJoCo demo

[简体中文](pico.md) · **English** · [Project home](../README.en.md) · [ONNX interface](../weights/README.en.md)

Use a PICO 4 Ultra, two controllers and two ankle trackers. XRoboToolkit streams full-body poses to your computer. The program converts the poses to SMPL features and runs the step 32,000 ONNX policy on A3 Ultra 089 in MuJoCo. The viewer runs on the computer. This project controls only the simulation. Run all commands from the repository root.

## 1. Try the standalone example

On Linux, install Python 3.11, Git LFS, g++, Eigen 3 and a graphics driver. The initial setup fetches simulation and human model assets from [sonic_for_a3](https://github.com/AgibotTech/sonic_for_a3). The launchers default to `python3`. Activate your Python environment and run the following commands.

```bash
export A3_PYTHON="$(command -v python)"
python -m pip install -r requirements-sim.txt
bash scripts/bootstrap.sh --sim-only
python weights/download.py onnx
./scripts/pico_demo.sh --example
```

The synthetic skeleton on the left raises its left arm, right arm and then both arms. Teal marks the person's left side and orange marks the right. Every 20 ms the robot on the right uses the reference and simulated feedback to compute a new action. You can run this example without a headset or a dataset. On a machine without a desktop, use `./scripts/pico_demo.sh --example --headless`. The final summary should show `"frames": 300` and `"sim_s": 6.0`.

## 2. Connect and calibrate

The installer targets Ubuntu 24.04 x86-64. Use the [XRoboToolkit client](https://github.com/XR-Robotics/XRoboToolkit-Unity-Client) on the headset. The [installer](../scripts/install_pico.sh) puts the SDK and any missing [PC Service](https://github.com/XR-Robotics/XRoboToolkit-PC-Service) in `~/.local/share/a3-pico/`. The launcher reuses a service already listening on port 60061.

```bash
./scripts/install_pico.sh
./scripts/pico_live.sh
```

1. Pair and calibrate both ankle trackers on the headset. Check both controllers. Connect the headset and computer to the same local network.
2. In XRoboToolkit, select the computer's local address printed in the terminal. Connect to PC Service, choose **Full Body** and enable **Send**. Set the tracker count to 2 if available.
3. Face the desired forward direction and stand upright and still for about one second. Watch for `Waiting for Full Body` → `Calibrating` → `Buffering 180 ms` → `LIVE`. Raise each hand in turn to check the sides. Press **B** on the right controller to reset the simulation and recalibrate.
4. Add `--solo` for a robot-only view. Close the viewer or press Ctrl+C to stop. The launcher shuts down only the service it started.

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
| `body` stays at 0 | Check the PC address, network isolation, tracker calibration, Full Body and Send. See the launcher log at `~/.cache/a3-pico/service.log`. The simulator needs fresh body frames beyond the headset heartbeat. |
| `body` grows but `frames` stays at 0 | Stand upright and still, then press B. Look for timestamp, quaternion, hip width or tracking jump errors. |
| The viewer stops updating | Run `./scripts/pico_live.sh --headless --timeout 20` and watch `frames` and `gaps/errors`. If frames advance, check the desktop graphics setup. |
| Frequent resets | Gaps over 100 ms, backward timestamps and tracking jumps clear the buffer. Hold still to recalibrate. The 180 ms wait covers the reference window. Measure end-to-end latency separately. |

The [receiver](../a3_smpl/pico_live.py) reads XYZ and xyzw quaternions for 24 joints, runs forward kinematics, aligns heading and resamples to 50 Hz. [Feature conversion](../a3_smpl/pico.py) expands 82 values to 84 features per frame and packs ten frames by feature block. The [simulation loop](../a3_smpl/pico_sim.py) appends 930 history values, verifies the model hash and joint order, and runs the closed-chain solver and PD controller. Each update advances physics by twenty 1 ms steps.

Testing covered recorded SMPL motion and simulated XR packets. Wearer testing still needs to cover standing, shallow and deep squats, bending and reaching low, with dropouts and latency measured. The displayed skeleton follows the robot horizontally, so its position cannot measure absolute travel or foot slip.
