# A3 · SMPL ONNX interface

[简体中文](README.md) · **English** · [Project home](../README.en.md) · [PICO and MuJoCo](../docs/pico.en.md) · [MIT-NC · Non-commercial use only](../LICENSE)

Step 32,000 uses ONNX opset 17. Each model contains its own parameters and takes one rank-two `float32` tensor, returning one rank-two `float32` tensor. The batch size `B` is dynamic. For the 29-dimensional action alone, load **`models/model_step_032000_smpl.onnx`**.

## 1. Check the environment

From the repository root, run `python weights/download.py onnx` and then `cd weights`. CPU validation needs only NumPy and ONNX Runtime.

```bash
python -m pip install numpy onnxruntime
python check_onnx.py
```

A final `PASS` means that all 32 examples passed the model SHA-256, tensor name, dtype, shape and numerical checks. Use `python check_onnx.py --batch 1` for single-sample inference.

For an existing CUDA and cuDNN environment, install `onnxruntime-gpu` in place of the CPU package. Run `python check_onnx.py --device cuda`. The script sets `use_tf32=0` and verifies the execution provider. The bundled samples were retested on CPU with batch sizes 1 and 32.

## 2. Run one inference

Run this snippet inside `weights/`. It uses a preprocessed example. Replace both input blocks with features in the same layout for your own data.

```python
import numpy as np
import onnxruntime as ort

with np.load("validation/samples.npz", allow_pickle=False) as sample:
    smpl = sample["smpl"][:1]           # [1, 840]
    history = sample["proprio"][:1]      # [1, 930]
    reference = sample["action"][:1]    # [1, 29]

x = np.concatenate([smpl, history], axis=1).astype(np.float32)
policy = ort.InferenceSession(
    "models/model_step_032000_smpl.onnx",
    providers=["CPUExecutionProvider"],
)
action = policy.run(["action"], {"obs_dict": x})[0]
print(action.shape, np.max(np.abs(action - reference)))
```

## 3. Model inputs and outputs

See [interface.json](interface.json) for all fields, joint orders and default angles. The files below live in `models/`.

| File | Input | Output |
|---|---|---|
| `model_step_032000_smpl.onnx` | `obs_dict [B,1770]`, SMPL followed by history | `action [B,29]` |
| `model_step_032000_smpl_encoder.onnx` | `smpl_obs [B,840]` | `tokens [B,64]` |
| `model_step_032000_decoder.onnx` | `obs_dict [B,994]`, tokens followed by history | `action [B,29]` |
| `model_step_032000_kin_decoder.onnx` | `tokens [B,64]` | `reconstruction [B,640]` |

**Flatten each feature block independently in C order**, keeping the batch dimension, then concatenate along axis 1. All slices are zero-based with an exclusive upper bound. The ten frames are 20 ms apart. Raw SMPL axis angles and a directly flattened `[10,84]` array have the wrong layout.

### SMPL reference · `smpl_obs`

Use `0:840` of the combined input or feed this block to the encoder directly. Each feature runs from the current frame to the ninth future frame, covering 0 to 180 ms.

| Local slice | Shape without B | Meaning |
|---|---|---|
| `0:720` | 10 × 24 × 3 | XYZ coordinates in meters for 24 joints in SMPL order, expressed in each frame's reference root frame |
| `720:780` | 10 × 3 × 2 | Reference root orientation in the current robot pelvis frame, first two rotation matrix columns flattened row by row |
| `780:840` | 10 × 6 | Robot reference wrist angles in radians, alternating left and right for roll, then pitch, then yaw, at reference indices 23–28 |

For Y-up SMPL, use `R_ref = Rx(π/2) @ R_smpl @ R_base.T` with `R_base` from the unit quaternion `(0.5, 0.5, 0.5, 0.5)`. For a preprocessed joint column vector use `R_ref.T @ joint`, preserving the pelvis offset. Compute orientation with `(R_pelvis.T @ R_ref)[:, :2]`. Skip coordinate conversion for joints already in the reference root frame, as in the [demo](../a3_smpl/pico.py). Supply matching reference wrist angles as well.

### Proprioceptive history · `actor_obs`

Use `840:1770` in the combined model or `64:994` in the action decoder. The indices below are relative to the start of this block. Each feature runs from oldest to newest. The caller maintains the ten-frame history across steps.

| Local slice | Shape without B | Meaning |
|---|---|---|
| `0:30` | 10 × 3 | Base angular velocity in local coordinates, rad/s |
| `30:320` | 10 × 29 | Joint angles minus `actor_obs.default_joint_pos_rad`, rad |
| `320:610` | 10 × 29 | Joint velocities minus zero default velocities, rad/s |
| `610:900` | 10 × 29 | Previous policy actions before scaling, ending with the last output |
| `900:930` | 10 × 3 | World down unit vector in the pelvis frame |

### Outputs and split inference

- `tokens` contains two groups of 32 FSQ values with a quantization step of 1/16. Keep these floating-point values as returned. For split inference, run the encoder and feed `np.concatenate([tokens, history], axis=1)` to the action decoder.
- `action` is the deterministic policy output in `action.joint_order`. The [MuJoCo loop](../a3_smpl/pico_sim.py) clips to ±20, stores the clipped output in history, applies per-joint scales and default angles, maps actuator order and solves the closed chains. Never send the raw output to motors.
- `reconstruction` is optional. Reshape to `[B,10,64]`. The last dimension contains robot reference features at `0:58` and orientation at `58:64`. Select the first 58 values per row and flatten in C order to 580 values per batch item. The first 290 contain 10 × 29 joint positions and the remaining 290 contain velocities. This auxiliary target uses a 0.10 s reference interval.

## 4. Validation and error bounds

[make_samples.py](make_samples.py) generates the [32 synthetic samples](validation/samples.npz) with `smpl` and `proprio` inputs and PyTorch `tokens`, `action` and `kin` references. The checks require exact token equality and absolute errors up to 1e-4 per component for other outputs. Each decoder receives the same reference tokens. The test also compares split and combined policy outputs.

The [validation summary](validation/results.json) covers a separate 15,292-frame comparison with matched inputs. Only synthetic numerical examples ship here. Values below are maximum absolute errors against PyTorch FP32. TF32 was disabled on CUDA.

| ONNX Runtime | Frames with identical tokens | Action decoder | Kinematic decoder | Combined policy |
|---|---:|---:|---:|---:|
| CPU, batch 256 | 15,291 / 15,292 | 1.14e-5 | 5.53e-5 | 0.038102 |
| CUDA, batch 32 | 15,290 / 15,292 | 4.77e-6 | 5.15e-5 | 0.040207 |
| CUDA, batch 1 | 15,291 / 15,292 | 1.05e-5 | 4.29e-5 | 0.040207 |

Near FSQ rounding boundaries a one-level token difference can push the end-to-end action error above 1e-4. Passing the 32 samples does not guarantee identical outputs for all devices and inputs. These results cover offline inference only.
