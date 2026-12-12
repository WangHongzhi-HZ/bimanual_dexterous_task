# Bimanual Dexterous Tasks

双臂精细任务仿真与真机迁移项目，当前任务为双臂 USB 检测转运。
本项目将 USB 托盘资产、RGB 灯态感知、实测采集回放、接触动力学和独立验收组织为分层 Python 包。
原始数据、场景锁文件及当前任务产物保留原有路径。复制来源仍以不可变的 `README.txt`、
`COPY_MANIFEST.json`、`COPY_RECEIPT.json` 和 `VALIDATION.json` 为准。

## 结构和依赖

```text
bimanual_dexterous_tasks/
  start.sh      # 统一启动入口
  pyproject.toml
  common/       # Layer 0: 路径、后端契约和延迟加载的 GaP 调度
  assets/       # Layer 1: 资产查看与物理场景
  kinematics/   # Layer 1: TCP 刚体变换
  perception/   # Layer 1: 检测台 RGB 灯态
  calibration/  # Layer 1: 校准程序与校准结果
  replay/       # Layer 2: 回放程序与回放数据
  simulation/   # Layer 3: 仿真程序与当前任务结果
  evaluation/   # Layer 4: 独立审计及原始布局试验
  sim2real/     # Layer 4: 策略包、部署检查、离线参考与坐标系拟合
  configs/      # 配置
  inputs/       # 模型资产
  realData/     # 原始采集
  docs/         # 使用文档
```

程序代码直接位于项目根目录下的各功能目录中。
同层模块仅在同一子包内协作；层 1 各子包只依赖 common。
replay 依赖层 0–1，simulation 依赖 common/assets/perception/replay，
evaluation 依赖 common/assets/perception/replay/simulation，
sim2real 依赖 common/kinematics/simulation。
命令行调度入口负责组合运行与独立验收，可以调用 evaluation；物理环境本身
保持上述依赖方向。
`common.paths` 是根目录解析的唯一来源，支持 `BDT_ROOT`（兼容 `USB_TRAY_ROOT`）。

## 快速开始

项目目录：`/mnt/nas/personal/hongzhi/bimanual_dexterous_tasks`。
派生场景、回放及配置中的本项目绝对路径已同步到此目录。

```bash
./start.sh help
./start.sh check
./start.sh --dry-run vision-run
./start.sh assets
./start.sh replay right --camera head
```

入口可从任意目录使用绝对路径启动。默认使用 NVIDIA GPU；无 `DISPLAY` 时
自动选用本机 `:0` 的 NVIDIA GLFW 上下文。需要时显式指定
`--renderer software`。`--dry-run` 只打印命令，不运行任务或改写输出。
完整命令及硬件接入要求见 [文档索引](docs/README.md)。

## Python 环境

分析解释器为 `/home/ym-gpu-3/miniforge3/bin/python`，需要 NumPy、SciPy、
OpenCV、PyArrow、MuJoCo 3.3.7、glfw、PyOpenGL、absl-py 和 trimesh；
绘图报告还使用 Matplotlib。查看器解释器位于
`/home/ym-gpu-3/.local/share/usb-tray-viewer/venv/bin/python`，仅依赖其原有
MuJoCo/NumPy/glfw/PyOpenGL/absl-py 运行环境，不需要分析库。
启动器支持 `BDT_ANALYSIS_PYTHON` 和 `BDT_VIEWER_PYTHON` 覆盖，
兼容原有 `USB_TRAY_ANALYSIS_PYTHON` 和 `USB_TRAY_VIEWER_PYTHON`。

解释器路径可按主机覆盖。`scripts/setup_env.sh` 在宿主机创建或刷新独立
环境（默认 `~/.local/share/bimanual-dexterous-tasks/analysis-venv`），
按 `requirements/lock-py310.txt` 安装分析依赖，并安装
`requirements/real.txt` 中的 RealMan `Robotic-Arm==1.1.4` 与
`pyrealsense2==2.56.5.9235`。真机依赖不写入 `pyproject.toml`，因为该文件
属于策略源码哈希的一部分，改动会使已有策略包失效。
脚本首次运行会生成 `configs/env.local.sh`；`start.sh` 自动加载该文件，
并把它同时用于分析、查看器、GaP 和真机只读入口。该文件是主机本地配置，
不应复制到其他机器。`BDT_ENV_DIR` 可指定不同的环境目录。
`real-read-state`、`real-read-tools` 已用该环境完成只读验证。
`real-camera-check` 只读打开头部 D435i 和两路腕部 D405，保存一帧 RGB-D
证据；`real-backend-check` 离线校验参考回放真机后端。夹爪命令、三路相机
序列号和接触几何参考值已从 SLA 真机配置接入
`configs/usb_cycle_hardware.json`；控制授权仍为 `false`，USB/料盘实时
位姿服务、夹爪/插拔实测和真机试验尚未完成。`gap-*` 还依赖仓库外固定提交的
GaP 官方运行时；运行 `scripts/setup_gap_runtime.sh` 会按该提交安装到
`~/.local/share/bimanual-dexterous-tasks/gap-venv`，`env.local.sh` 检测到
该环境后会自动把 `BDT_GAP_PYTHON` 指向它。

## 当前任务入口

```bash
./start.sh vision-cycle
./start.sh raw-cycle --capture 20261109_143442
./start.sh raw-cycle --capture 20261116_214943
./start.sh raw-prepare
./start.sh real-prepare
```

## GaP 执行图

Graph-as-Policy 官方执行器已经通过自定义连接器接入当前 MuJoCo 场景。
执行图位于 `configs/gap_usb_cycle/workflow.json`，根据当前库存分支并循环执行。
检测台有 USB 时先由工作区右臂取走，否则由工作区左臂从左盘送检；
默认处理到 12 个 USB 全部位于右盘对应槽位。失败分支停止后续动作。
正常循环为左臂送检并退出、绿灯确认、右臂取出并放入对应右盘槽位、
右臂退出交接区后再处理下一颗。`wait_source_permission` 节点要求检测台为空，
且右臂全部碰撞几何（含夹爪）连续 0.2 秒处于检测台中心半径 150 mm 的
交接区外。当前逐颗串行执行，右臂完成放置并回位后才开始下一颗；
运行中持续检查另一只臂是否侵入，等待超过 4 秒或侵入则停止。

```bash
./start.sh gap-check
./start.sh gap-run
./start.sh gap-cycle
./start.sh gap-audit
```

每组左右同编号槽位固定对应一个 USB，初始在左槽或右槽中二选一；
若初始检测台占用，该 USB 的两侧对应槽位均为空。左右数量随机，
总数始终为 12，检测台最多一个。夹持运输期间的 USB 也计入总数。
`gap-audit` 从自由关节轨迹、接触冲量和 RGB 像素独立核对全部 12 颗。

```bash
# 每次重新随机
./start.sh gap-run

# 固定 seed 复现接近 +90° 的来源料盘，暖光条件
./start.sh gap-run --seed 70552 --left-count 1 \
  --initial-detector empty --lighting warm

# 初始左盘 1 个、右盘 10 个、检测台 1 个；先右臂，再左臂
./start.sh gap-run --seed 70371 --left-count 1 \
  --initial-detector occupied --lighting cool

# 检测台为空、左盘 2 个、右盘 10 个，暗光条件
./start.sh gap-run --seed 70172 --left-count 2 \
  --initial-detector empty --lighting dim
```

随机范围位于 `configs/gap_usb_cycle/randomization.json`。
默认在头部虚拟相机 `head_d435` 可见的桌面范围内随机摆放两盘，
世界坐标偏航角均匀采样于 −90° 到 +90°，保持与桌面贴合。
位置由实际相机视锥与桌面决定，不再使用固定的小范围 XY 扰动。
整个料盘及所有可能落座的 USB 包围盒均须位于画面内，距图像边界至少
20 像素；左盘留在检测台左侧、右盘留在右侧，两盘避开彼此、检测台、
废料盒及机械臂基座，保留至少 20 mm 间距。
采样还会检查每盘 12 个槽位在两种夹爪等效方向下的抓取和最小净空
IK 可达性，不可达位置会重采样，但世界偏航角仍覆盖 ±90°。
该端点检查不替代全程路径碰撞与动态遮挡检查。
几何与光照在每次任务初始化时采样，图像噪声逐帧变化。
这些约束不代表已经通过全视野内的动态遮挡验收；
此前 ±8° 小范围的成功记录不能作为新范围的通过证据。
运动技能会比较平行夹爪的 0°/180° 两种等效夹持方向，默认在 80–160 mm
范围内选择可达的抓取接近高度，在 80–140 mm 范围内选择放置净空高度。
选择前检查完整下降路径及携带 USB 的碰撞，实际运动沿用选定的关节姿态；
接触阶段保持直线接近，空中转运使用碰撞检查的关节路径，直连受阻时尝试
有界双向搜索。指令关节速度目标限值 1.2 rad/s，加速度目标限值
2.5 rad/s²。
任务启动前检查本次待处理槽位及最小竖直接近高度；未找到解时报告具体
USB、槽位与世界坐标，并在转运开始前停止。相机视野包含机械臂当前
向下夹持策略无法处理的位置，采样器不会为通过任务而改变输入布局。
随机光照包含环境光、主光和镜面光强度、光源位置与方向、
阴影，以及相机曝光增益、gamma、白平衡和噪声。预设还支持
`standard`、`dim`、`bright`、`warm`、`cool`、`backlit`、`random`。

默认输出为 `simulation/usb_cycle/gap/current/`，包含 `episode.json`、
全部物理状态、RGB 证据、任务报告及 `graph/dag_trace.json`。
相同输出目录会替换该目录中上次 GaP 运行结果；
需要保留某次运行时使用 `--directory`。省略 seed 时每次生成新 seed 并记录。
MuJoCo 交互回放重现物理光源；录制视频和 RGB 像素还包含相机响应扰动。

大角度整批验收位于 `simulation/usb_cycle/wide_layout/current/`：
两盘约 +89.59°、+68.31°，随机光照下完成 12/12，独立审计通过，
最大仿真最终位置误差约 0.0794 mm。查看该次结果：

```bash
./start.sh gap-cycle --directory simulation/usb_cycle/wide_layout/current
./start.sh gap-audit --directory simulation/usb_cycle/wide_layout/current
```

新送检 USB 仍要求本轮清晰灭灯后稳定绿灯、夹爪释放及来源臂退出。
只有初始库存明确位于检测台、原槽位身份可追溯的 USB，才允许以新采集的
稳定绿灯恢复交接；遮挡、冻结帧、过期帧及上一颗的许可不能放行。
释放后的机械臂沿预先逐点检查碰撞的关节路径返回等待位形，保持连续转运时
的姿态一致；物理步进中的接触限值仍为 10 N。

`--scenario registered --slot 2 2` 保留此前单颗转运模式；
`--capture 20261109_143442` 或 `--capture 20261116_214943`
用于原始采集布局的单颗复现，不使用随机成对库存。

官方运行时位于主机仓库外的
`~/.local/share/bimanual-dexterous-tasks/graph-as-policy-runtime/`，
固定提交 `e572392cce48475d1ca4ba0f564d306e437a69cc`；
独立环境为同目录下的 `gap-venv/`，复用现有分析依赖和 MuJoCo 3.3.7。
`scripts/setup_gap_runtime.sh` 按该固定提交安装运行时代码（`--no-deps`，
不拉取 LIBERO、cuRobo、torch 等重依赖）；`BDT_GAP_PYTHON` 可覆盖其解释器。
安装的是本连接器需要的官方运行时代码，不依赖模型权重或 LLM API 密钥。

当前使用编码 Agent 修改的 GaP v3 执行图。图级复验入口允许每轮更换执行图，
返回逐节点反馈；没有接入无人值守的语言模型自动改图循环。
执行图运行器位于 `common.task_graph`，通过 `TaskBackend.perform()` 调用技能，
MuJoCo 实现在 `simulation.gap_cycle.MujocoBackend`；真机参考回放实现在
`sim2real.real_backend.RealManBackend`，但尚未完成真机试验。
新增实时真机实现在 `sim2real.online_backend.OnlineBackend`，
读取实际场景与策略参数，支持 12 槽库存、独立输出校验和故障停止。
它仍需本工位测量与物理验收；仿真后端的抓取规划继续使用仿真物体位姿。
已有 `vision-*`、`raw-cycle-*` 入口继续复用相同物理技能。

## 执行图探索与迁移准备

目标是仿真中修改、复验执行图与技能，然后由真机后端执行同一份图。
四个技能参数的搜索仅是已有基线。图级入口支持下面的反馈循环：

```bash
./start.sh rehearse-check

# 执行训练场景，输出 FEEDBACK.md 和 feedback.json
./start.sh rehearse-run --split training \
  --policy simulation/usb_cycle/exploration/current/selected_policy.json \
  --keep-case source_warm

# 编码 Agent 依据训练反馈修改图；新版本必须使用新目录
./start.sh rehearse-run --workflow /绝对路径/新版本/workflow.json \
  --directory simulation/usb_cycle/rehearsal/revision_02

# 冻结后评估独立留出布局；使用相同的 --policy 和 --directory
./start.sh rehearse-run --split heldout \
  --policy simulation/usb_cycle/exploration/current/selected_policy.json

./start.sh rehearse-report
./start.sh policy-export
./start.sh policy-check
```

完整复验可一次执行，默认虚拟相机使用 GPU：

```bash
./start.sh rehearse-run --split all --workers 3 \
  --policy simulation/usb_cycle/exploration/current/selected_policy.json \
  --keep-case all_source_slots

./start.sh gap-cycle \
  --directory simulation/usb_cycle/rehearsal/current/episodes/all_source_slots
```

默认图把灯态等待显式拆成“检查 → 静止等待 0.2 秒 → 再检查”分支，
4 秒超时进入失败终点。初始占台优先右臂取走；正常送检后仍要求本轮视觉、
夹爪释放及全臂退出等原有条件。不会重试已经失败的物理动作。
首次观察与循环观察使用各自的明确前驱，避免依赖运行时的隐式跨子图值查找。

配置 `configs/gap_usb_cycle/rehearsal.json` 划分训练、留出和独立 12 槽位整批。
训练还包含遮挡、冻结帧的停止检查。`FEEDBACK.md` 只包含训练反馈；
`summary.json` 汇总覆盖率。图、参数、源码、资产或配置变化后必须新建版本目录，
不能把上一版的成功结果沿用为这一版的验收。完整瞬时轨迹在临时目录运行后清理，
只有 `--keep-case` 指定的任务实例保留供回放和独立审计。
训练反馈曾发现冷色光把空台误判为蓝灯；当前虚拟相机使用灯区域外的
中性表面估计三通道相对增益，保留实际亮度，补偿偏色后仍使用原来的
灯色阈值和时间门限。灯色还须与原始像素一致；颜色冲突、饱和歧义、
中性区域不足或太暗时返回未知。灰度外观匹配、遮挡及冻结帧检查继续生效。
该功能由相机配置 `normalize_neutral_context` 显式启用，实拍配置未擅自改变。
已暴露的冷光布局转入回归训练，留出 seed 已另换；简要迭代记录为
`simulation/usb_cycle/rehearsal/history.json`。

`policy-export` 导出 `workflow.json`、`skill_policy.json`、`manifest.json`。
允许导出尚未全部验收的草稿，清楚记录覆盖率和 `deployment_status=blocked`。
`policy-check` 只读检查，不连接硬件，部署缺项时返回非零退出码。
只有本图版本完成训练、留出和独立 12 槽位整批，才标记仿真发布验收通过。
它还不等于真机通过：USB/料盘定位、库存和抓取相对变换仍依赖仿真真值，
已有基座、移位后任务相机及装配 TCP 参数已接入当前硬件配置，
原标定文件的验收状态保留。实时头部/腕部相机取流和参考回放真机后端
`sim2real.real_backend.RealManBackend` 已实现，但后端只回放固定成功轨迹，
不注册当前场景；SLA 的 FoundationPose 服务地址已配置但未验证运行。
夹爪开合命令来自 SLA 参考值，夹爪夹持/释放、插拔力/滑移参数和真机任务
验收仍未完成。

当前两臂 IP 与只读工具配置在 `configs/usb_cycle_hardware.json`：
真实左侧供料臂为 `192.168.0.19`，真实右侧接收臂为 `192.168.0.18`。
真机参考使用控制器中保存的 `zhixin`（210 mm、零旋转）。
此前只读查询时两臂启用的是 `gripper`（100 mm、两臂朝向不同），
该记录作为历史快照保留；没有通过程序切换控制器设置。
`./start.sh real-align-tools` 使用已保存读数离线对齐，
`real-prepare` 默认导出 `zhixin` 工具参考，不发送动作。
仿真仍使用原来约 211.1 mm 的抓取 TCP，采集数据保留原 100 mm TCP；
转换只发生在真机参考导出阶段。
`./start_real_inference.sh`（或 `./start.sh real-infer`）默认离线预检，
添加 `--execute` 且现场测量、控制授权和部署绑定通过后，
执行实时真机后端。原始配置保持未授权，不能直接执行。
配置初始化、只读示教、原生 RGB-D 视觉及首次试验说明见
[`docs/real_online_execution.md`](docs/real_online_execution.md)。
`real-read-tools` 是显式联网的只读查询入口。具体定义和转换见
[`docs/cli_reference.md`](docs/cli_reference.md#离线真机参考)。

`./start.sh real-import-calibration` 只读本地原资产 `标定配置.json`、
移位后的头部相机结果、已保存的 100 mm TCP 拟合及夹爪机构参数，
接入基座/相机变换和标定装配链上的抓取点。导出控制器参考时会应用真实基座变换。
原文件的 `physical_real2sim_acceptance=false` 不会改写成已通过；
该接入不包含新实测、真机动作或相机取流。

`./start.sh real-camera-check` 只读打开三路 RealSense，默认采集一帧并写入
`simulation/usb_cycle/real_camera_check.json`；`--save-dir` 可保存 RGB 和
16 位深度图。头部 D435i 序列号为 `243222074701`，供料侧腕部 D405 为
`409122274564`，接收侧腕部 D405 为 `427622270438`，来自 SLA 真机配置。
`./start.sh real-backend-check` 校验参考轨迹到控制器 TCP 的转换、阶段覆盖、
相机和夹爪命令，不打开设备。`./start.sh real-run --execute` 才会打开设备
并发送动作，且要求 `hardware_control_authorized=true`；当前不允许。
参考回放后默认拒绝在缺少输出 USB 位姿验证时报告成功。

2026-12-09 冻结版本已完成 6 个训练场景（含 2 个应停止的相机故障场景）、
2 个新留出场景和独立 12 槽位整批，均通过对应验收。
整批完成 12/12 颗，耗时 623.20 仿真秒，最大最终位置误差 0.1524 mm；
这些数值仅来自仿真精确位姿条件下的接触动力学。
结果为 `simulation/usb_cycle/rehearsal/current/summary.json`，
完整整批证据为该目录的 `episodes/all_source_slots/`。
策略包保存在 `simulation/usb_cycle/policy/current/`，完整性检查通过，
真机就绪状态仍为 false。`policy-check` 返回 1 并列出真实输入与后端缺项。

## 仿真技能参数搜索基线

```bash
./start.sh explore-check
./start.sh explore-run --workers 2
./start.sh explore-report
./start.sh explore-cycle --camera free
```

默认比较基线与 3 个候选参数，搜索运动时长、下降/插入时长、抓取接近高度和
夹爪闭合量。每个候选在相同的 2 个随机场景执行真实接触动力学并独立审计。
仅根据搜索结果选出候选，冻结后再与基线比较 2 个独立留出场景，
最后执行另一组独立 seed 的 12 颗全槽位转运。
USB 总数、对应槽位、视觉授权、共享区互锁、接触限值和落座标准保持固定。

配置为 `configs/gap_usb_cycle/exploration.json`，结果位于
`simulation/usb_cycle/exploration/current/`。`study.json` 保存候选、场景和
代码/模型/校准输入哈希，`results.json` 保存各次评估，`summary.json`
保存排名与验收。通过留出和整批验收后才发布 `selected_policy.json`；
`best_episode/` 保留整批回放和审计证据，其余完整候选轨迹在临时目录中清理。

```bash
# 中断后复用已完成的物理评估继续
./start.sh explore-run --resume --workers 2

# 在新随机场景中使用验收通过的参数
./start.sh gap-run \
  --policy simulation/usb_cycle/exploration/current/selected_policy.json
```

省略 `--policy` 时保留原始技能参数。当前探索采用有界随机参数搜索，
使用仿真状态规划抓取，接触模型与参考仿真对齐，尚未完成真机验证。
修改候选范围、场景或代码后应新建探索目录并重新预留未使用的验收 seed。
完整选项见 `docs/cli_reference.md`。

物理抓取默认使用法兰局部 Z 约 211.1 mm 的 TCP。采集数据按 100 mm
虚拟 TCP 解释，通过完整刚体变换得到抓取点位姿。原始数据位于 realData/。
当前物理轨迹、视频、相机参考、校准和 TCP 转换结果保留；开发测试、
历史测试目录、日志和缓存已清理。
# bimanual_dexterous_task
