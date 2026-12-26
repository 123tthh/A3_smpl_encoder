# PICO 4 Ultra 接入与 MuJoCo 演示

**简体中文** · [English](pico.en.md) · [仓库首页](../README.md) · [ONNX 接口](../weights/README.md)

使用 PICO 4 Ultra、双手柄和两枚脚踝追踪器。XRoboToolkit 在电脑上提供全身姿态，程序把姿态转换为 SMPL 特征，再用第 32,000 轮 ONNX 策略控制 MuJoCo 中的 A3 Ultra 089。画面显示在电脑上。全程只做仿真。以下命令均从仓库根目录执行。

## 1. 先运行独立示例

在 Linux 上准备 Python 3.11、Git LFS、g++、Eigen 3 和图形驱动。首次需要从 [sonic_for_a3](https://github.com/AgibotTech/sonic_for_a3) 获取仿真及人体模型资产。启动脚本默认使用 `python3`。激活 Python 环境后，执行以下命令。

```bash
export A3_PYTHON="$(command -v python)"
python -m pip install -r requirements-sim.txt
bash scripts/bootstrap.sh --sim-only
python weights/download.py onnx
./scripts/pico_demo.sh --example
```

左侧合成骨架依次抬左臂、右臂、双臂。青色代表人体左侧，橙色代表右侧。右侧的机器人每 20 ms 根据参考动作和仿真反馈计算新动作。示例无需头显或用户数据。无桌面时运行 `./scripts/pico_demo.sh --example --headless`，正常结束会打印 `"frames": 300` 和 `"sim_s": 6.0`。

## 2. 连接和标定

下列安装命令面向 Ubuntu 24.04 x86-64。头显使用 [XRoboToolkit 客户端](https://github.com/XR-Robotics/XRoboToolkit-Unity-Client)。[安装脚本](../scripts/install_pico.sh)把 SDK 和缺少的 [PC Service](https://github.com/XR-Robotics/XRoboToolkit-PC-Service) 放入 `~/.local/share/a3-pico/`。已有 PC Service 时，启动脚本会复用监听端口 60061 的服务。

```bash
./scripts/install_pico.sh
./scripts/pico_live.sh
```

1. 在头显里配对并校准两枚脚踝追踪器，确认双手柄可用。让电脑和头显接入同一局域网。
2. 在 XRoboToolkit 里选择终端打印的电脑局域网地址。连接 PC Service，选择 **Full Body**，打开 **Send**。如果可以设置追踪器数量，选择 2。
3. 面朝希望设为正前方的方向，站直并保持静止约一秒。观察 `Waiting for Full Body` → `Calibrating` → `Buffering 180 ms` → `LIVE`。依次举左右手核对方向。按右手柄 **B** 会复位仿真并重新标定。
4. 加 `--solo` 可只看机器人。关窗或按 Ctrl+C 结束。启动器只会关闭本次由它启动的服务。

## 3. 录制、回放和导出视频

首次实时运行默认不录制。如需保存，请结束上一次运行，在同一个终端按顺序执行以下命令。每次录制使用新文件名。等待出现 `LIVE` 并完成动作后，正常关窗保存。

```bash
take="recordings/$(date +%Y%m%d-%H%M%S)"
./scripts/pico_live.sh --record "$take.npz" --summary "$take.json"
./scripts/pico_demo.sh --input "$take.npz"
MUJOCO_GL=egl ./scripts/pico_demo.sh --input "$take.npz" --video "$take.mp4"
```

视频在离线回放时生成，需要 EGL、FFmpeg 的 drawtext 和 libx264，以及 DejaVu Sans Bold 字体。要离线验证整套流程，可把第二行的 `./scripts/pico_live.sh` 换成 `./scripts/pico_demo.sh --example`。输出文件已存在时程序拒绝覆盖。没有有效策略帧时不会生成 NPZ。

- 实时录制包括原始 `xr_pose[N,24,7]`、设备时钟 `xr_ns` 和本机单调时钟 `receive_ns`。两种时钟未同步，不能直接相减计算延迟。离线录制的 XR 数组为空。请将个人录制文件保存在本地。
- `windows[T,10,82]` 保存每步参考，`reference_ns` 保存参考时间，`segment` 标识复位段。回放时程序重新运行 ONNX 和物理仿真。`action` 为限幅后的动作，`qpos` 为仿真位姿，`step_ms` 为计算耗时。
- 也可通过 `--input episode_000000.parquet` 读取连续 50 Hz 数据。每行含 `timestamp`（秒）、`teleop.smpl_joints`（72 个根局部坐标，米）、`teleop.body_quat_w`（4 个值，wxyz）以及 `teleop.left_wrist_joints` 和 `teleop.right_wrist_joints`（每侧 roll、pitch、yaw，弧度）。

## 4. 排查与验证

| 现象 | 检查方法 |
|---|---|
| `body` 一直为 0 | 检查 PC 地址、网络隔离、追踪器校准、Full Body 和 Send。查看启动器的 `~/.cache/a3-pico/service.log`。仅有头显心跳不足以驱动仿真。 |
| `body` 增长但 `frames` 为 0 | 站直静止，按 B 重试。检查终端是否报告时间戳、四元数、髋宽或追踪跳变错误。 |
| 窗口没有更新 | 运行 `./scripts/pico_live.sh --headless --timeout 20`，检查 `frames` 和 `gaps/errors`。若已有策略帧，再检查桌面图形环境。 |
| 频繁复位 | 断流超过 100 ms、时钟倒退或异常跳变会清空缓存。站稳后重新标定。180 ms 为参考窗口等待时间，端到端时延仍需单独测量。 |

[接收与标定](../a3_smpl/pico_live.py)读取 24 个关节的 XYZ 和 xyzw 四元数，经正向运动学和朝向标定后重采样到 50 Hz。[特征转换](../a3_smpl/pico.py)将每帧 82 个数转为 84 个特征，再按块拼接 10 帧。[仿真控制](../a3_smpl/pico_sim.py)拼入 930 维历史，校验模型散列与关节顺序，执行闭链求解和 PD 控制。每次更新运行 20 个 1 ms 的物理步。

实录 SMPL 回放和模拟 XR 包已测试。实际佩戴时仍需检查站立、浅蹲、深蹲、弯腰和低位伸手，并记录断流和延迟。画面中的骨架跟随机器人水平位置，不能据此量测全局位移或脚滑。
