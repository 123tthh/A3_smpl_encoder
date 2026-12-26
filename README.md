# A3 Ultra · SMPL Encoder

**简体中文** · [English](README.en.md) · [MIT + NO CLAUDE (MITNC-1.0)](LICENSE)

将 SMPL 人体动作转换为 A3 Ultra 的 29 维策略动作。第 **32,000** 轮 ONNX 策略以 **50 Hz** 在 MuJoCo 中闭环运行，支持回放已录制的动作，也可接入 PICO 4 Ultra 全身追踪。

[PICO 接入与 MuJoCo 演示](docs/pico.md) · [模型下载 · Step 32,000](https://github.com/123tthh/A3_smpl_encoder/releases/tag/step-032000) · [ONNX 接口](weights/README.md) · [关节顺序与输入布局](weights/interface.json) · [SHA-256](weights/SHA256SUMS)

[![A3 Ultra 在 Isaac Lab 中表演空拳、深蹲和街舞转身](docs/media/a3-motions.gif)](https://github.com/123tthh/A3_smpl_encoder/releases/download/step-032000/A3_32000_ONNX_demo.mp4)

## 演示视频

| 下载 MP4 · 50 fps | 仿真环境 | 时长 | 分辨率 |
|---|---|---:|---:|
| [14 段动作合集](https://github.com/123tthh/A3_smpl_encoder/releases/download/step-032000/A3_32000_ONNX_demo.mp4) | Isaac Lab · ONNX 闭环 | 1 分 33 秒 | 1920 × 1080 |
| [左臂前伸与转身](https://github.com/123tthh/A3_smpl_encoder/releases/download/step-032000/A3_32000_smpl_basket.mp4) | MuJoCo · SMPL 与 A3 对照 | 15 秒 | 960 × 640 |
| [右手前伸](https://github.com/123tthh/A3_smpl_encoder/releases/download/step-032000/A3_32000_smpl_toy.mp4) | MuJoCo · SMPL 与 A3 对照 | 17 秒 | 960 × 640 |

三段视频均使用离线动作参考，展示 **089 刚性脚模型**的仿真结果。PICO 实时佩戴效果和实体机器人运行效果尚未验证。

## 快速验证 ONNX

使用 Python 3.11 即可在 CPU 上验证。下载脚本从 GitHub Releases 获取模型，逐个核对 SHA-256。

```bash
git clone https://github.com/123tthh/A3_smpl_encoder.git
cd A3_smpl_encoder
python -m pip install numpy onnxruntime
python weights/download.py onnx
python weights/check_onnx.py --batch 1
python weights/check_onnx.py --batch 32
```

两次测试都应以 `PASS` 结束。脚本使用仓库中的 32 组合成样例，将 ONNX 输出与 PyTorch 参考结果对比，无需显卡、仿真环境或采集数据。

## MuJoCo 动作跟踪

[![左侧为录制的 SMPL 骨架，右侧为 A3 Ultra 在 MuJoCo 中跟随转身](docs/media/smpl-tracking.gif)](https://github.com/123tthh/A3_smpl_encoder/releases/download/step-032000/A3_32000_smpl_basket.mp4)

左侧是录制的 SMPL 参考骨架，青色表示人体左侧，橙色表示右侧。右侧是 A3 Ultra，策略根据参考动作和机器人的仿真反馈逐步计算动作。

### 运行独立示例（无需头显和采集数据）

在 Linux 上准备 Git LFS、g++、Eigen 3 和图形驱动。[bootstrap.sh](scripts/bootstrap.sh) 会按指定提交获取上游资产，请先配置上游要求的访问权限。

```bash
export A3_PYTHON="$(command -v python)"
python -m pip install -r requirements-sim.txt
bash scripts/bootstrap.sh --sim-only
python weights/download.py onnx
./scripts/pico_demo.sh --example
```

合成骨架在 6 秒内依次举起左臂、右臂和双臂，ONNX 策略闭环驱动仿真机器人 300 步。无桌面时可加 `--headless`。详见[环境配置、标定、录制与排障](docs/pico.md)。

### 离线回放

将示例路径换成自己的录制文件。

```bash
./scripts/pico_demo.sh --input /path/to/episode_000000.parquet
```

Parquet 需包含 50 Hz 的 `timestamp`、`teleop.smpl_joints`、`teleop.body_quat_w`、`teleop.left_wrist_joints` 和 `teleop.right_wrist_joints`。详见[特征转换](a3_smpl/pico.py)。

- 添加 `--headless` 可关闭图形窗口。
- 添加 `--record recordings/take.npz` 可保存参考窗口和仿真轨迹。
- 运行 `./scripts/pico_demo.sh --input recordings/take.npz` 可用录制的参考重新推理。

### 接入 PICO 4 Ultra

完成上面的仿真环境配置后，在 Ubuntu 24.04 x86-64 上执行以下命令。安装脚本按需下载 [XRoboToolkit](https://github.com/XR-Robotics/XRoboToolkit-Unity-Client) PC Service 和 SDK 到用户目录。

```bash
./scripts/install_pico.sh
./scripts/pico_live.sh
```

1. 戴好头显，使用双手柄和两枚已校准的脚踝追踪器。
2. 在头显中连接同一局域网内的 PC Service，选择 **Full Body**，打开 **Send**。
3. 站稳一秒完成初始标定。需要重新标定时，按右手柄 **B** 键。

已用实录 SMPL 文件和模拟 XR 数据包测试。实际佩戴时的追踪精度与端到端时延仍待测量。

### 策略输入与时序

合并策略的输入为 `obs_dict [B,1770]`，输出为 `action [B,29]`，均为 `float32`。详见[可运行的 Python 示例与特征布局](weights/README.md)和[关节顺序](weights/interface.json)。

合并模型按顺序接收 840 维 SMPL 参考和 930 维本体历史。前者包含当前帧与未来 9 帧，后者包含 10 帧仿真反馈。实时模式为此缓存 180 ms 的参考数据，断流超过 100 ms 时复位。每次策略更新对应 20 个 1 ms 的 MuJoCo 物理步。

**仅供仿真研究。** 29 维输出需要经过关节映射、动作缩放、默认角偏置和踝腰闭链求解。请勿将原始输出直接发送给电机。

## 权重

运行 `python weights/download.py pt` 下载 PyTorch 权重，或运行 `python weights/download.py` 下载全部六个模型。

| 文件 | 内容 |
|---|---|
| [a3_step_032000_policy.pt](https://github.com/123tthh/A3_smpl_encoder/releases/download/step-032000/a3_step_032000_policy.pt) | PyTorch 策略网络，含机器人和 SMPL 编码器及两个解码器，共 45 个张量 |
| [a3_step_032000_value.pt](https://github.com/123tthh/A3_smpl_encoder/releases/download/step-032000/a3_step_032000_value.pt) | PyTorch 价值网络，共 17 个张量 |
| [model_step_032000_smpl.onnx](https://github.com/123tthh/A3_smpl_encoder/releases/download/step-032000/model_step_032000_smpl.onnx) | 合并策略，1770 → 29，MuJoCo 演示使用此文件 |
| [model_step_032000_smpl_encoder.onnx](https://github.com/123tthh/A3_smpl_encoder/releases/download/step-032000/model_step_032000_smpl_encoder.onnx) | 人体编码，840 → 64 |
| [model_step_032000_decoder.onnx](https://github.com/123tthh/A3_smpl_encoder/releases/download/step-032000/model_step_032000_decoder.onnx) | 动作解码，994 → 29 |
| [model_step_032000_kin_decoder.onnx](https://github.com/123tthh/A3_smpl_encoder/releases/download/step-032000/model_step_032000_kin_decoder.onnx) | 运动学重建，64 → 640 |

两个 PT 文件的参数均从选定的第 32,000 轮检查点逐张量复制并校对，保留训练步数。优化器、运行状态和数据索引未包含，无法从这两个文件精确续训。ONNX 保留原始导出文件，元数据中的来源散列对应原训练检查点。重新导出脚本使用公开的策略文件。

```python
import torch

policy = torch.load("weights/models/a3_step_032000_policy.pt", map_location="cpu", weights_only=True)
value = torch.load("weights/models/a3_step_032000_value.pt", map_location="cpu", weights_only=True)
print(policy["global_step"], len(policy["policy_state_dict"]), len(value["value_state_dict"]))
```

安装 PyTorch 和 ONNX 后，可以重新导出至新目录。

```bash
python weights/export_models.py weights/models/a3_step_032000_policy.pt tmp/export
```

## 训练与依赖

- [数据下载](scripts/download_bones.py)与[数据配对](a3_smpl/select.py)面向 [BONES-SEED](https://huggingface.co/datasets/bones-studio/seed) 和 [GEAR-SONIC](https://huggingface.co/nvidia/GEAR-SONIC) 配套 SMPL。训练数据、个人采集数据和第三方资产均未随库发布。请自行获得所需的访问授权并遵守各自许可。
- [重定向](scripts/retarget.sh)使用 [NVIDIA soma-retargeter](https://github.com/NVIDIA/soma-retargeter)。[训练入口](scripts/train.sh)基于 [AgibotTech/sonic_for_a3](https://github.com/AgibotTech/sonic_for_a3) 和 [Isaac Lab](https://github.com/isaac-sim/IsaacLab)。本项目独立维护的代码通过 [配置生成器](a3_smpl/configure.py)接入这些依赖。
- 训练环境需要另行安装上游训练依赖。执行 `bash scripts/bootstrap.sh` 获取源码及资产。用 `ISAAC_PYTHON` 和 `SOMA_PYTHON` 指定对应解释器。配置生成器会调整本仓库第三方副本的缓存和锁目录。准备好配对的机器人和人体动作库后，可先运行 `bash scripts/train.sh preflight data/library`。
- [联合训练配置](configs/joint.yaml)用于从头训练。[32k 训练配置快照](configs/step_032000.yaml)用于核对网络和训练超参数，已改为相对路径。历史实验诊断脚本可能需要独立的检查点、批次清单或日志。

## 许可证

本项目的原创代码、文档及 PyTorch 和 ONNX 权重采用 [MIT + NO CLAUDE（MITNC-1.0）](LICENSE)。第 2 条所列的排除方（包括 Anthropic, PBC 及其关联方）不获授权。其他使用者可按许可条款使用、修改、分发和商用。

分发副本或实质性部分时，须保留版权声明、许可声明和第 2 条。再分发、再许可及衍生作品仍须遵守第 2 条。第三方代码、数据集、模型及资产仍适用各自的许可。
