# PICO 4 Ultra 接入与 MuJoCo 演示

**简体中文** · [English](pico.en.md) · [仓库首页](../README.md) · [ONNX 接口](../weights/README.md)

使用 PICO 4 Ultra、双手柄和两枚脚踝追踪器，可加第三枚腰部追踪器。XRoboToolkit 在电脑上提供全身姿态，程序把姿态转换为 SMPL 特征，再用第 32,000 轮 ONNX 策略控制 MuJoCo 中的 A3 Ultra 089。画面显示在电脑上。全程只做仿真。以下命令均从仓库根目录执行。

## 1. 先运行独立示例

在 Linux x86-64 上准备 Git LFS、g++、Eigen 3、Python 3.11（含 venv）和图形驱动。首次部署需要联网获取 [sonic_for_a3](https://github.com/AgibotTech/sonic_for_a3) 资产、Python 依赖和 GitHub Release 权重。请遵守上游许可。安装器只写入当前项目和用户目录。

```bash
./scripts/deploy.sh
./scripts/pico_demo.sh --example
```

[安装器](../scripts/deploy.sh)使用[固定的 CPU 依赖版本](../configs/sim-cpu.txt)。已有其他项目环境时请从新克隆的仓库开始。若解释器名称不同，可用 `PYTHON=/path/to/python3.11 ./scripts/deploy.sh`。运行脚本按 `A3_PYTHON`、仓库的 `.venv/bin/python`、系统 `python3` 的顺序选择解释器。可用 `unset A3_PYTHON` 取消旧设置。训练环境单独配置。

左侧合成骨架依次抬左臂、右臂、双臂。青色代表人体左侧，橙色代表右侧。右侧的机器人每 20 ms 根据参考动作和仿真反馈计算新动作。示例无需头显或用户数据。无桌面时运行 `./scripts/pico_demo.sh --example --headless`，正常结束会打印 `"frames": 300` 和 `"sim_s": 6.0`。

## 2. 连接和标定

下列安装命令面向 Ubuntu 24.04 x86-64。头显使用 [XRoboToolkit 客户端](https://github.com/XR-Robotics/XRoboToolkit-Unity-Client)。[安装脚本](../scripts/install_pico.sh)把 SDK 和缺少的 [PC Service](https://github.com/XR-Robotics/XRoboToolkit-PC-Service) 放入 `~/.local/share/a3-pico/`。已有 PC Service 时，启动脚本会复用监听端口 60061 的服务。

```bash
./scripts/install_pico.sh
./scripts/pico_live.sh
```

1. 在头显的 PICO 体感追踪器应用配对两枚脚踝追踪器。穿戴第三枚时，把它固定在后腰正中央，佩戴位置选择后腰。若系统限制为两枚，在设置的实验室中将配对上限调到 3。按提示重新完成全身校准。使用双手柄，确保电脑和头显在可互通的局域网内，有线电脑也可使用。
2. 在 XRoboToolkit 的 **PC Service** 选择电脑。若需手动连接，在另一终端运行 `./scripts/pico_live.sh --pc-address`，输入头显的 IPv4 地址。把本机路由选出的电脑地址填入 **Enter**，不附加端口。此查询不发送数据包，也不能证明设备互通。确认 **WORKING** 后开启 **Head**、**Controller**、**Full Body** 和 **Send**。如有 **High Accuracy** 可开启。使用手柄时关闭 Hand，先关闭右手 A 键暂停开关、Remote Vision 和头显本地录像。

3. 面朝希望设为正前方的方向，站直并保持静止约一秒。观察 `Waiting for Full Body` → `Calibrating` → `Buffering 180 ms` → `LIVE`。依次举左右手核对方向。按右手柄 **B** 会复位仿真并重新标定。
4. 加 `--solo` 可只看机器人。关窗或按 Ctrl+C 结束。启动器只会关闭本次由它启动的服务。

### 查看实时状态

在另一终端运行 `./scripts/pico_live.sh --status`。状态每两秒更新，连续检查时 `body` 和 `frames` 应增长，`errors` 统计断流和异常复位。`STALE` 表示最近 5 秒没有状态更新，`STOPPED` 表示没有本版本的接收器持锁。启动器会拒绝同一用户重复启动。外部 SDK 客户端可能抢占数据流，请先关闭旧的接收脚本。

头显中的 Num 通常显示已连接的追踪器数量。Full Body 返回融合的 24 个关节，电脑端的独立追踪器计数可能为零。请在头显中确认三枚已连接且校准。仅凭骨盆跟随不能量化腰部追踪器的独立贡献。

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
| `body` 一直为 0 | 检查 PC 地址、网络隔离、追踪器校准、Full Body 和 Send。用 `--status` 检查当前接收器。仅有头显心跳不足以驱动仿真。 |
| `body` 增长但 `frames` 为 0 | 站直静止，按 B 重试。检查终端是否报告时间戳、四元数、髋宽或追踪跳变错误。 |
| 窗口没有更新 | 先用 `--status`。如需无窗口测试，结束原会话后运行 `./scripts/pico_live.sh --headless --timeout 20`，检查 `frames` 和 `gaps/errors`。若已有策略帧，再检查桌面图形环境。 |
| 频繁复位 | 断流超过 100 ms、时钟倒退或异常跳变会清空缓存。站稳后重新标定。180 ms 为参考窗口等待时间，端到端时延仍需单独测量。 |

[接收与标定](../a3_smpl/pico_live.py)读取 24 个关节的 XYZ 和 xyzw 四元数，经正向运动学和朝向标定后重采样到 50 Hz。[特征转换](../a3_smpl/pico.py)将每帧 82 个数转为 84 个特征，再按块拼接 10 帧。[仿真控制](../a3_smpl/pico_sim.py)拼入 930 维历史，校验模型散列与关节顺序，执行闭链求解和 PD 控制。每次更新运行 20 个 1 ms 的物理步。

曾用双手柄、双脚踝及腰部追踪器完成现场演示。一次连续测量覆盖 3,702 个策略步，另外一次 30 秒实时录屏期间未报告断流。两次均为单机观察，尚未独立测量端到端时延。显示骨架会随机器人水平移动，不能据此量测全局位移或脚滑。

## 5. 复用与验证

```bash
./scripts/pico_demo.sh --analyze "$take.npz"
.venv/bin/python -m pip install -r requirements-test.txt
./scripts/pico_demo.sh --analyze "$take.npz" --plot "$take.png"
.venv/bin/python -m pytest -q -rs
.venv/bin/python scripts/check_public.py
```

`--analyze` 读取保存的参考和仿真 `qpos`，通过正向运动学重建左右腕相对骨盆的高度、骨盆偏航和俯仰，以及高度趋势。人体高度以较低的脚为基准，A3 以地面为基准。每次复位分段统计，`r` 是同一步的皮尔逊相关系数。少于三帧或信号几乎不变时返回 `null`。相关性不能代表绝对位置精度或延迟。`--plot` 需要 Matplotlib。

可用 `A3_DATA_ROOT` 指定只读数据根目录。`--task toy` 和 `--task basket` 分别选择 `data/skill2*` 和 `data/skill3*` 下的首个匹配片段。也可直接用 `--input`。不提供私人数据时，依赖本地数据集和重定向索引的测试会跳过。

默认启动器不打印 IP 或设备序列号，摘要只使用来源类型。`--pc-address` 会在交互终端显示实际地址，请勿共享该终端截图。原始 NPZ 和视频可能包含个人动作信息，请留在 `recordings/`。提交前运行 `scripts/check_public.py` 检查暂存区，追加 `--history` 检查本地 Git 历史。此检查针对常见文本标识，仍须单独审阅二进制文件和画面。
