# A3 Ultra · SMPL Encoder

[模型下载 · Step 32,000](https://github.com/123tthh/A3_smpl_encoder/releases/tag/step-032000) · [推理接口](weights/README.md) · [关节顺序与输入布局](weights/interface.json) · [SHA-256](weights/SHA256SUMS)

将人体 SMPL 动作转换为 A3 Ultra 的 29 维策略动作。仓库包含数据配对、重定向、SONIC 联合训练、模型导出、ONNX 验证，以及 PICO 4 Ultra 全身输入和 MuJoCo 闭环演示。模型面向 **089 刚性脚仿真**。仅供仿真研究，未在实体机器人上验证。

## 快速验证

使用 Python 3.11。在项目根目录运行下列命令。模型通过 GitHub Releases 分发，下载脚本逐个核对 SHA-256。

```bash
git clone https://github.com/123tthh/A3_smpl_encoder.git
cd A3_smpl_encoder
python -m pip install numpy onnxruntime
python weights/download.py
python weights/check_onnx.py --batch 1
python weights/check_onnx.py --batch 32
```

只需 ONNX 可以运行 `python weights/download.py onnx`，只需 PyTorch 可以运行 `python weights/download.py pt`。验证使用 32 组合成数值样例和 PyTorch 参考结果，不需要采集数据、仿真环境或显卡。

## 权重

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

安装 PyTorch 和 ONNX 后，可以执行以下命令重新导出至新目录。

```bash
python weights/export_models.py weights/models/a3_step_032000_policy.pt tmp/export
```

## MuJoCo 和 PICO

Linux 环境需要 Git LFS、g++、Eigen 3 及可用的图形驱动。上游资产由 [bootstrap.sh](scripts/bootstrap.sh) 按提交版本获取。按上游要求配置访问权限。

```bash
python -m pip install -r requirements-sim.txt
bash scripts/bootstrap.sh --sim-only
python weights/download.py onnx
./scripts/pico_demo.sh --input /path/to/episode_000000.parquet
```

Parquet 需包含 50 Hz 的 `timestamp`、`teleop.smpl_joints`、`teleop.body_quat_w`、`teleop.left_wrist_joints` 和 `teleop.right_wrist_joints`。详见[特征转换](a3_smpl/pico.py)。指定 `--headless` 可关闭图形窗口。使用 `--record recordings/take.npz` 保存参考窗口和仿真轨迹，随后以 `--input recordings/take.npz` 重新推理回放。

在 Ubuntu 24.04 x86-64 上接入 [XRoboToolkit](https://github.com/XR-Robotics/XRoboToolkit-Unity-Client) 时执行以下命令。安装脚本按需下载用户级 PC Service 与 SDK。

```bash
./scripts/install_pico.sh
./scripts/pico_live.sh
```

PICO 4 Ultra 需配双手柄、两枚已校准的脚踝追踪器。头显连接同一局域网内的 PC Service，选择 Full Body 并打开 Send，站稳一秒。右手柄 B 重新标定。窗口左侧为人体骨架，右侧为仿真机器人。实录 SMPL 文件和模拟 XR 数据包已验证，实际佩戴的追踪精度与端到端时延待验证。

控制频率为 50 Hz。输入包括当前及未来 9 帧参考和过去 10 帧仿真反馈，实时接收需要 180 ms 缓存。超过 100 ms 的断流会复位。每个策略步驱动 20 个 1 ms MuJoCo 物理步。策略原始输出必须经过关节映射、默认角和动作缩放及踝腰闭链求解。请勿直接用于电机控制。

## 训练与依赖

- [数据下载](scripts/download_bones.py)与[数据配对](a3_smpl/select.py)面向 [BONES-SEED](https://huggingface.co/datasets/bones-studio/seed) 和 [GEAR-SONIC](https://huggingface.co/nvidia/GEAR-SONIC) 配套 SMPL。训练数据、个人采集数据和第三方资产均未随库发布。请自行获得所需的访问授权并遵守各自许可。
- [重定向](scripts/retarget.sh)使用 [NVIDIA soma-retargeter](https://github.com/NVIDIA/soma-retargeter)。[训练入口](scripts/train.sh)基于 [AgibotTech/sonic_for_a3](https://github.com/AgibotTech/sonic_for_a3) 和 [Isaac Lab](https://github.com/isaac-sim/IsaacLab)。本项目独立维护的代码通过 [配置生成器](a3_smpl/configure.py)接入这些依赖。
- 训练环境需要另行安装上游训练依赖。执行 `bash scripts/bootstrap.sh` 获取源码及资产。用 `ISAAC_PYTHON` 和 `SOMA_PYTHON` 指定对应解释器。配置生成器会调整本仓库第三方副本的缓存和锁目录。准备好配对的机器人和人体动作库后，可先运行 `bash scripts/train.sh preflight data/library`。
- [联合训练配置](configs/joint.yaml)用于从头训练。[32k 训练配置快照](configs/step_032000.yaml)用于核对网络和训练超参数，已改为相对路径。历史实验诊断脚本可能需要独立的检查点、批次清单或日志。
