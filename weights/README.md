# A3 · SMPL ONNX 推理接口

**简体中文** · [English](README.en.md) · [仓库首页](../README.md) · [PICO 与 MuJoCo](../docs/pico.md) · [MIT + NO CLAUDE (MITNC-1.0)](../LICENSE)

第 32,000 轮，ONNX opset 17。所有模型均为单输入、单输出，使用二维 `float32` 数组，批次大小 `B` 可变。只需要 29 维动作时，加载 **`models/model_step_032000_smpl.onnx`** 即可。模型参数均在各自的 ONNX 文件中。

## 1. 先验证环境

在仓库根目录执行 `python weights/download.py onnx` 后进入 `weights/`。CPU 复测只需 NumPy 和 ONNX Runtime，无需 PyTorch、仿真软件或原始权重。

```bash
python -m pip install numpy onnxruntime
python check_onnx.py
```

输出最后一行为 `PASS` 表示 32 组样例全部通过。脚本自动校验模型 SHA-256、输入输出名称、数据类型、形状和数值误差。单条推理可运行 `python check_onnx.py --batch 1`。

如已有匹配 CUDA 和 cuDNN 的 GPU 环境，使用 `onnxruntime-gpu` 代替 CPU 包，执行 `python check_onnx.py --device cuda`。脚本指定 `use_tf32=0`，并检查实际启用的执行器。本仓库的合成样例在 CPU 批次 1 和 32 上复测。

## 2. 最小推理示例

在 `weights/` 目录运行。第一条样例已完成特征预处理，实际使用时用同样布局的输入替换它。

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

## 3. 模型接口

完整字段、关节顺序和默认角度见 [interface.json](interface.json)。以下文件位于 `models/`。

| 模型文件 | 输入 | 输出 |
|---|---|---|
| `model_step_032000_smpl.onnx` | `obs_dict [B,1770]`，拼接 SMPL 与本体历史 | `action [B,29]` |
| `model_step_032000_smpl_encoder.onnx` | `smpl_obs [B,840]` | `tokens [B,64]` |
| `model_step_032000_decoder.onnx` | `obs_dict [B,994]`，拼接 tokens 与本体历史 | `action [B,29]` |
| `model_step_032000_kin_decoder.onnx` | `tokens [B,64]` | `reconstruction [B,640]` |

**输入按特征分块。** 每个块单独按 C 顺序展平，保留批次维，再沿列方向拼接。所有切片从 0 开始且不含右端。10 帧的间隔为 0.02 秒。不能把原始 SMPL 轴角或直接展平的 `[10,84]` 输入编码器。

### SMPL 参考块 `smpl_obs`

合并模型的 `0:840`，也可直接送入编码器。每个特征块按当前帧至未来第 9 帧的顺序排列，覆盖 0 至 0.18 秒。

| 块内切片 | 原形状（省略 B） | 含义 |
|---|---|---|
| `0:720` | 10 × 24 × 3 | SMPL 原序的 24 个关节 XYZ，单位 m。每帧用自身参考根旋转的逆旋转变换关节向量 |
| `720:780` | 10 × 3 × 2 | 当前机器人骨盆坐标系下的参考根朝向，取相对旋转矩阵的前两列，按行展平 |
| `780:840` | 10 × 6 | 机器人参考腕角，单位 rad，按左右 roll、左右 pitch、左右 yaw 排列，对应参考关节索引 23–28 |

若沿用原始 Y-up SMPL 坐标，参考根旋转按 `R_ref = Rx(π/2) @ R_smpl @ R_base.T` 计算，`R_base` 来自单位四元数 `(0.5, 0.5, 0.5, 0.5)`。对列向量，位置块使用 `R_ref.T @ joint`，其中 `joint` 为预处理后的 SMPL 关节向量。该步骤不再减去首关节。朝向块使用 `(R_pelvis.T @ R_ref)[:, :2]`。已转换坐标系的输入应避免重复旋转。原始人体动作还需要提供相应机器人参考腕角。

### 本体历史块 `actor_obs`

合并模型的 `840:1770`，动作解码器的 `64:994`。下表的下标都相对于本体历史块起点。各块内的 10 帧从最旧到最新排列。推理端维护历史，模型内部不缓存状态。

| 块内切片 | 原形状 | 含义 |
|---|---|---|
| `0:30` | 10 × 3 | 基座局部坐标下的角速度，rad/s |
| `30:320` | 10 × 29 | 关节角减去 `actor_obs.default_joint_pos_rad`，rad |
| `320:610` | 10 × 29 | 关节角速度减去默认角速度，默认值均为 0，rad/s |
| `610:900` | 10 × 29 | 缩放前的历史策略动作，最新项为上一次输出 |
| `900:930` | 10 × 3 | 世界向下单位向量在骨盆坐标系下的分量 |

### 输出与分拆调用

- `tokens` 为 2 × 32 个 FSQ 量化值依次展开，间隔为 1/16。保持浮点格式，无需二次量化。分拆推理时，先调用编码器，再把 `np.concatenate([tokens, history], axis=1)` 传给动作解码器。
- `action` 为 29 维确定性策略原始输出，按 `action.joint_order` 排列。[MuJoCo 闭环](../a3_smpl/pico_sim.py)先将动作限幅至 ±20，使用限幅后的动作更新历史，再应用逐关节缩放、默认角偏置、执行器顺序映射和闭链求解。请勿将模型原始输出直接发送给电机。
- `reconstruction` 是可选的辅助重建。先还原成 `[B,10,64]`，末维的 `0:58` 是机器人参考特征，`58:64` 是参考朝向。取前 58 维后按 C 顺序重新展平为 580 维，前 290 维对应 10 × 29 个参考关节位置，后 290 维对应速度。这一辅助目标的参考采样间隔为 0.10 秒。

## 4. 验证数据与误差

[样例](validation/samples.npz) 由 [make_samples.py](make_samples.py) 生成，含 32 组合成输入 `smpl`、`proprio` 和原始 PyTorch 参考输出 `tokens`、`action`、`kin`。编码按逐项相等检查，其余输出每个分量的绝对误差上限为 1e-4。两个解码器分别以相同参考编码验证。脚本同时检查分拆动作链与合并动作链。

[完整验证摘要](validation/results.json) 来自另一次 15,292 帧同输入对比，仓库仅附合成数值样例用于接口复测。以下为相对原始 PyTorch FP32 结果的最大绝对误差，CUDA 关闭 TF32。

| ONNX Runtime | 编码相同帧数 | 动作解码 | 运动学解码 | 合并动作 |
|---|---:|---:|---:|---:|
| CPU，批次 256 | 15,291 / 15,292 | 1.14e-5 | 5.53e-5 | 0.038102 |
| CUDA，批次 32 | 15,290 / 15,292 | 4.77e-6 | 5.15e-5 | 0.040207 |
| CUDA，批次 1 | 15,291 / 15,292 | 1.05e-5 | 4.29e-5 | 0.040207 |

少量输入接近 FSQ 舍入边界，编码可能相差一档，使端到端动作超出 1e-4。32 组样例通过不能保证所有设备和输入都逐项一致。上述验证只覆盖离线推理。
