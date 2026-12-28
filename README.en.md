# A3 Ultra · SMPL Encoder

[简体中文](README.md) · **English** · [MIT + NO CLAUDE (MITNC-1.0)](LICENSE)

Track SMPL human motion with a 29-dimensional action policy for A3 Ultra. The **step 32,000** ONNX policy runs in a **50 Hz** closed loop in MuJoCo. Replay recorded motion or connect a PICO 4 Ultra for full-body input.

[PICO setup and MuJoCo demo](docs/pico.en.md) · [Download models · Step 32,000](https://github.com/123tthh/A3_smpl_encoder/releases/tag/step-032000) · [ONNX interface](weights/README.en.md) · [Joint order and input layout](weights/interface.json) · [SHA-256](weights/SHA256SUMS)

[![A3 Ultra shadow boxing, squatting and turning in a hip-hop routine in Isaac Lab](docs/media/a3-motions.gif)](https://github.com/123tthh/A3_smpl_encoder/releases/download/step-032000/A3_32000_ONNX_demo.mp4)

## Demo videos

| Download MP4 · 50 fps | Simulation | Duration | Resolution |
|---|---|---:|---:|
| [14-motion showcase](https://github.com/123tthh/A3_smpl_encoder/releases/download/step-032000/A3_32000_ONNX_demo.mp4) | Isaac Lab · Closed-loop ONNX | 1 min 33 s | 1920 × 1080 |
| [Left-arm reach and turn](https://github.com/123tthh/A3_smpl_encoder/releases/download/step-032000/A3_32000_smpl_basket.mp4) | MuJoCo · SMPL alongside A3 | 15 s | 960 × 640 |
| [Right-hand reach](https://github.com/123tthh/A3_smpl_encoder/releases/download/step-032000/A3_32000_smpl_toy.mp4) | MuJoCo · SMPL alongside A3 | 17 s | 960 × 640 |

The three videos use prerecorded references. A separate live session used a PICO 4 Ultra, both controllers, two ankle trackers and a waist tracker. The demo controls the **089 rigid-foot model** in MuJoCo. Personal captures stay local. Physical robot deployment remains untested.

## Deploy MuJoCo and PICO

On Linux x86-64, install Python 3.11 with venv, Git LFS, g++, Eigen 3 and a graphics driver. These commands create a local `.venv`, fetch pinned upstream assets and four ONNX models, verify the weights and run 300 closed-loop steps.

```bash
git clone https://github.com/123tthh/A3_smpl_encoder.git
cd A3_smpl_encoder
./scripts/deploy.sh
./scripts/pico_demo.sh --example
```

On Ubuntu 24.04 x86-64, use `./scripts/deploy.sh --pico` to include the headset integration. Start `./scripts/pico_live.sh`, then use `./scripts/pico_live.sh --status` in another terminal to inspect the existing receiver. See [calibration, local address lookup, recording and analysis](docs/pico.en.md).

## Check ONNX without a simulator

Use Python 3.11 to run the checks on a CPU. The downloader fetches the models from GitHub Releases and verifies the SHA-256 of each file.

```bash
git clone https://github.com/123tthh/A3_smpl_encoder.git
cd A3_smpl_encoder
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install numpy onnxruntime
python weights/download.py onnx
python weights/check_onnx.py --batch 1
python weights/check_onnx.py --batch 32
```

Both checks should end with `PASS`. The script compares ONNX outputs against PyTorch reference outputs using 32 synthetic samples included in the repository. You can run it without a GPU, simulator or motion dataset.

## Motion tracking in MuJoCo

[![Recorded SMPL skeleton on the left and A3 Ultra following the turn in MuJoCo on the right](docs/media/smpl-tracking.gif)](https://github.com/123tthh/A3_smpl_encoder/releases/download/step-032000/A3_32000_smpl_basket.mp4)

The left panel shows the recorded SMPL reference. Teal marks the person’s left side and orange marks the right. On the right, the policy drives A3 Ultra using the reference motion and feedback from the simulated robot at each step.

### Standalone example

The synthetic skeleton raises its left arm, right arm and both arms over six seconds. The ONNX policy drives the simulated robot for 300 steps. For a terminal-only check, append `--headless`. See [setup, calibration, recording and troubleshooting](docs/pico.en.md).

### Replay a recording

Replace the path with your own recording.

```bash
./scripts/pico_demo.sh --input /path/to/episode_000000.parquet
```

Supply a 50 Hz Parquet recording with `timestamp`, `teleop.smpl_joints`, `teleop.body_quat_w`, `teleop.left_wrist_joints` and `teleop.right_wrist_joints`. See the [feature conversion code](a3_smpl/pico.py) for the expected layout.

- Add `--headless` to run without a viewer.
- Add `--record recordings/take.npz` to save the reference windows and simulated trajectory.
- Run `./scripts/pico_demo.sh --input recordings/take.npz` to run inference again on the saved references.

### Connect a PICO 4 Ultra

After setting up the simulator above, run these commands on Ubuntu 24.04 x86-64. The installer downloads the [XRoboToolkit](https://github.com/XR-Robotics/XRoboToolkit-Unity-Client) PC Service and SDK into your user directory as needed.

```bash
./scripts/install_pico.sh
./scripts/pico_live.sh
```

1. Pair and calibrate both ankle trackers. For an optional third waist tracker, select the wearing position and recalibrate. Use both controllers.
2. In the headset, connect to the PC Service on the same local network. Select **Full Body** and enable **Send**.
3. Stand still for one second to calibrate. Press **B** on the right controller to recalibrate.

The launcher hides network addresses by default. For manual PC Service setup run `./scripts/pico_live.sh --pc-address` and enter the headset LAN address at the prompt. The result appears only on the controlling terminal. Keep it out of screenshots.

### Policy inputs and timing

The combined policy accepts `obs_dict [B,1770]` and returns `action [B,29]`. Both are `float32`. See the [runnable Python example and feature layout](weights/README.en.md) and [joint order](weights/interface.json).

The combined model takes 840 SMPL features followed by 930 proprioceptive features. The reference spans the current frame and nine future frames. The history covers ten frames of simulated feedback. Live mode buffers 180 ms of reference data and resets after a gap longer than 100 ms. MuJoCo advances by twenty 1 ms physics steps per policy update.

**For simulation research only.** The 29 outputs require joint mapping, action scaling, default joint offsets and closed-chain solves for the ankles and waist. Never send raw policy outputs directly to motors.

## Weights

Run `python weights/download.py pt` for the PyTorch weights or `python weights/download.py` for all six models.

| File | Contents |
|---|---|
| [a3_step_032000_policy.pt](https://github.com/123tthh/A3_smpl_encoder/releases/download/step-032000/a3_step_032000_policy.pt) | PyTorch policy with robot and SMPL encoders and two decoders, 45 tensors |
| [a3_step_032000_value.pt](https://github.com/123tthh/A3_smpl_encoder/releases/download/step-032000/a3_step_032000_value.pt) | PyTorch value network, 17 tensors |
| [model_step_032000_smpl.onnx](https://github.com/123tthh/A3_smpl_encoder/releases/download/step-032000/model_step_032000_smpl.onnx) | Combined policy used by the MuJoCo demo, 1770 → 29 |
| [model_step_032000_smpl_encoder.onnx](https://github.com/123tthh/A3_smpl_encoder/releases/download/step-032000/model_step_032000_smpl_encoder.onnx) | SMPL encoder, 840 → 64 |
| [model_step_032000_decoder.onnx](https://github.com/123tthh/A3_smpl_encoder/releases/download/step-032000/model_step_032000_decoder.onnx) | Action decoder, 994 → 29 |
| [model_step_032000_kin_decoder.onnx](https://github.com/123tthh/A3_smpl_encoder/releases/download/step-032000/model_step_032000_kin_decoder.onnx) | Kinematic reconstruction, 64 → 640 |

Both PyTorch files preserve the training step. Each tensor was copied from the selected step 32,000 checkpoint and verified individually. The files omit optimizer state, runtime state and dataset indices, so they cannot resume the exact training run. The ONNX files retain their original exports and record the original training checkpoint hash in their metadata. The export script uses the public policy file.

```python
import torch

policy = torch.load("weights/models/a3_step_032000_policy.pt", map_location="cpu", weights_only=True)
value = torch.load("weights/models/a3_step_032000_value.pt", map_location="cpu", weights_only=True)
print(policy["global_step"], len(policy["policy_state_dict"]), len(value["value_state_dict"]))
```

With PyTorch and ONNX installed, export the models to a fresh directory.

```bash
python weights/export_models.py weights/models/a3_step_032000_policy.pt tmp/export
```

## Training and dependencies

- [Download](scripts/download_bones.py) and [pair](a3_smpl/select.py) motions from [BONES-SEED](https://huggingface.co/datasets/bones-studio/seed) with the corresponding SMPL data from [GEAR-SONIC](https://huggingface.co/nvidia/GEAR-SONIC). The repository excludes training data, personal recordings and third-party assets. Obtain the necessary access and follow the respective licenses.
- [Retargeting](scripts/retarget.sh) uses [NVIDIA soma-retargeter](https://github.com/NVIDIA/soma-retargeter). The [training script](scripts/train.sh) builds on [AgibotTech/sonic_for_a3](https://github.com/AgibotTech/sonic_for_a3) and [Isaac Lab](https://github.com/isaac-sim/IsaacLab). The [configuration generator](a3_smpl/configure.py) integrates this project with those dependencies.
- Install upstream training dependencies separately. Run `bash scripts/bootstrap.sh` to fetch source and assets. Set `ISAAC_PYTHON` and `SOMA_PYTHON` to the respective interpreters. The generator adjusts cache and lock directories in the local third-party checkouts. Once you have paired robot and human motion libraries, run `bash scripts/train.sh preflight data/library`.
- Use the [joint training configuration](configs/joint.yaml) to train from scratch. The [step 32,000 snapshot](configs/step_032000.yaml) records the network and training hyperparameters with relative paths. Historical diagnostics may need separate checkpoints, batch manifests or logs.

## License

The project's original code, documentation and PyTorch and ONNX weights are licensed under [MIT + NO CLAUDE (MITNC-1.0)](LICENSE). Section 2 excludes Anthropic, PBC, its affiliates and the other parties defined there. All other users may use, modify, distribute and sell the work subject to the license terms.

Include the copyright notice, permission notice and Section 2 in all copies or substantial portions. Section 2 continues to apply to redistributions, sublicenses and derivative works. Third-party code, datasets, models and assets retain their own terms.
