# 启动命令

项目目录为 `/mnt/nas/personal/hongzhi/bimanual_dexterous_tasks`。
在工作区中执行 `./start.sh`，或使用 start.sh 的绝对路径。图形入口默认 NVIDIA GPU。
未设置 `DISPLAY` 时，start.sh 会自动选用本机 `:0`（存在 X0 socket 时）并设置
NVIDIA GLFW，仿真渲染不会回落到软件渲染。

## 环境配置

```bash
./scripts/setup_env.sh          # 创建/刷新本机分析 + 真机环境
./scripts/setup_gap_runtime.sh  # 安装固定提交的 GaP 运行时
./start.sh check                # 验证分析、MuJoCo 和真机依赖
./start.sh gap-check            # 验证 GaP 执行图和运行时
```

`setup_env.sh` 按 `requirements/lock-py310.txt` 安装分析依赖与
`requirements/real.txt` 中的真机依赖（RealMan `Robotic-Arm`、
`pyrealsense2`）。真机依赖不写入 `pyproject.toml`，以免改变策略源码哈希。
默认环境位于
`~/.local/share/bimanual-dexterous-tasks/analysis-venv`，可用
`BDT_ENV_DIR` 覆盖；首次运行生成的 `configs/env.local.sh` 会被
`start.sh` 自动加载，用于 `BDT_ANALYSIS_PYTHON`、`BDT_VIEWER_PYTHON`
和 `BDT_GAP_PYTHON`。`setup_gap_runtime.sh` 按 README 的固定提交把
GaP 运行时以 `--no-deps` 安装到
`~/.local/share/bimanual-dexterous-tasks/gap-venv`
（可用 `BDT_GAP_ENV_DIR`、`BDT_GAP_RUNTIME_DIR` 覆盖），
`env.local.sh` 检测到该环境后会优先使用它。

## 完整入口

```text
Bimanual Dexterous Tasks — 双臂精细任务
用法：./start.sh [--dry-run] 命令 [选项]
完整说明见同目录「docs/cli_reference.md」。默认显示帮助。
所有查看/回放入口默认使用 NVIDIA GPU 渲染。

GaP 执行图驱动双臂转运：
  gap-check                   检查执行图、工具类型和随机初始配置
  gap-run                     随机库存、料盘和光照，运行整批物理转运
  gap-cycle                   GPU 查看最近一次 GaP 批量转运
  gap-audit                   独立复查总数、每颗 USB 槽位、视觉和接触
  explore-check               检查技能参数搜索、场景划分和固定约束
  explore-run                 搜索技能参数，执行留出与 12 颗整批验收
  explore-report              查看探索进度、基线比较和最终结果
  explore-cycle               GPU 回放探索优胜策略的整批验收
  rehearse-check              检查可编辑执行图、场景划分和反馈接口
  rehearse-run                对图版本执行仿真，产生节点级训练反馈
  rehearse-report             查看训练、留出和整批覆盖率
  policy-export               导出执行图、技能参数和输入哈希
  policy-check                离线检查策略包及真机迁移缺项

双臂视觉交接闭环（推荐，全程虚拟相机）：
  vision-cycle                 GPU 查看视觉闭环转运
  vision-run                   执行 RGB 灯态判断和完整物理转运
  vision-audit                 重读相机像素与状态，独立审计
  vision-report                汇总验收、诊断图和视频检查入口
  vision-prepare               生成虚拟相机灯态校准参考

完整双臂物理转运基线：
  cycle                        GPU 查看已算好的物理转运，默认循环
  cycle-run                    从重置状态执行完整接触动力学
  cycle-build                  重建物理场景和碰撞来源清单
  cycle-audit                  独立审计轨迹与生成接触诊断图
  cycle-video                  GPU 导出物理转运视频
  real-prepare                 导出离线末端参考和真机待验证项
  real-fit-frame               用实测配对点拟合坐标系，需 --pairs
  real-read-state              按当前硬件配置只读双臂状态
  real-read-tools              只读查询工具与工作坐标系，保存控制器读数
  real-align-tools             用已保存的工具读数离线更新坐标变换
  real-import-calibration      离线接入已有基座、相机和抓取装配标定
  real-camera-check            只读打开三路 RealSense 并保存一帧证据
  real-backend-check           离线校验参考回放真机后端和配置
  real-run                     参考回放真机执行；需 --execute 且配置授权
  real-infer                   12 槽真机策略；默认离线预检，动作需 --execute
  real-online-init             在 configs/ 外生成待实测的运行配置
  real-online-bind             绑定冻结策略、运行配置和真机代码
  real-online-check            离线检查部署绑定、实测证据和执行条件
  real-online-observe          只读 RGB-D 场景和库存检查
  real-online-empty-reference  只读采集现场空工作区深度参考
  real-online-teach            只读记录手动摆放的机械臂 TCP
  real-online-service-check    只读检查位姿服务和 CAD 模型哈希
  real-online-evidence-scope   离线计算实测验收对应的配置和代码哈希
  detector-replay              从用户数据集 RGB 识别检测台灯态
  detector-image               识别指定实拍图片，需 --image

当前数据布局回放（相机支架已修复，含检测台蓝/绿灯）：
  replay [left|right|both]       默认打开左右两个 GPU 循环回放窗口
  replay-left                  左臂 449：检测器 -> 目标料盘
  replay-right                 右臂 689：来源料盘 -> 检测器

资产查看和历史轨迹：
  assets                       查看 CAD 装配；可加 --show-collisions
  capture [轨迹名]             11 月 18 日重放，默认 contacts
  track [left|right]           LeRobot 末端 IK/执行器跟踪，默认左臂 449

重算：
  simulate [tracking|baseline|contacts|usb|inherited]
                               11 月 18 日动力学重算
  compute-lerobot [left|right]  重算单段 LeRobot 轨迹，可加 --episode
  ik [left|right]              只生成连续 IK

校准和布局：
  raw-prepare                  接入 11 月 9/16 日原始 RGB-D 与实测双臂状态
  raw-view                     GPU 查看单段实测状态，需 --capture 日期目录名
  raw-video                    GPU 导出两段实拍/仿真对照（USB 为静态初始布局）
  raw-cycle-run                按两份原始图像注册的布局重新执行完整接触任务
  raw-cycle                    GPU 看布局物理试验，需 --capture 日期目录名
  raw-cycle-audit              独立复查布局物理试验的 RGB 与接触证据
  calibrate-head               头部相机标定（默认 11 月 18 日采集）
  prepare-capture              原始 CSV 轨迹/TCP/夹爪/料盘校准
  prepare-lerobot              双臂跨日期相机与夹爪校准
  prepare-layout              按两段图像重建料盘和 USB 布局
  update-light                由 RGB 缓存更新检测台灯态，可加 --render
  fix-head-support            修复派生场景中的支架落座
  recover-gripper             从 SpaceMouse 恢复夹爪开合命令
  fit-usb                     从原始深度拟合 USB 初始候选
  seat-usb                    生成 CAD 落座初始位姿假设

报告、视频和环境：
  export-layout               导出当前布局实拍/仿真视频
  export-capture [轨迹名]      导出 11 月 18 日视频，默认 contacts
  report-capture              原片段误差图与汇总
  report-lerobot              双臂留出验证图与汇总
  diagnose-grip               分析原 USB 物理试验的夹持/滑脱
  check                       检查 Python 依赖、驱动和 GPU 图形上下文
  help                        显示本帮助

常用附加参数：
  --camera head               头部视角（默认 free）
  --speed 0.5                 半速回放
  --renderer software         使用软件渲染
  --episode 329               track/ik/compute-lerobot 选择已准备的片段
  --seed 42                   gap-run 复现同一随机配置，省略时每次不同
  --initial-detector occupied  初始检测台有一个 USB，右臂优先取出
  --left-count 4              固定初始左盘数量，右盘数量自动补足总数
  --lighting dim              暗光；也支持 bright/warm/cool/backlit/random
  --policy PATH               gap-run 加载探索得到的技能参数
  --workers 2                 explore-run 并行仿真进程数，支持 1–4
  --resume                    explore-run 从已保存的结果继续

示例：
  ./start.sh replay
  ./start.sh replay right --camera head
  ./start.sh assets --show-cameras
  ./start.sh capture usb_candidate --speed 0.5
  ./start.sh --dry-run simulate usb

回放窗口：空格暂停/继续，R 从头播放。
--dry-run 仅打印实际命令，不打开窗口、不重算或改写输出。
```

## GaP 执行图

```bash
./start.sh gap-check
./start.sh gap-run
./start.sh gap-cycle --camera free
./start.sh gap-audit
```

执行图为 `configs/gap_usb_cycle/workflow.json`，默认结果位于
`simulation/usb_cycle/gap/current/`。默认模式为随机整批转运：每组左右同编号
槽位固定对应一个 USB，初始位于左盘、右盘或检测台，总数始终为 12。
检测台最多占一个，该 USB 的左右对应槽位均为空。初始占台时先由工作区右臂
取走；否则由工作区左臂从左盘送检。每颗完成后重新观察库存，直至全部进入
右盘对应槽位。失败分支停止后续技能。
每次左臂取料前执行 `wait_source_permission`：检测台为空，并且右臂及夹爪
连续 0.2 秒完全退出检测台中心半径 150 mm 的交接区。右臂完成对应孔位
放置、释放和回位后才解除占区许可；超时或另一只臂侵入时停止。

```bash
# 省略 seed 时每次生成新配置
./start.sh gap-run

# 复现接近 +90° 的来源盘，暖光条件
./start.sh gap-run --seed 70552 --left-count 1 \
  --initial-detector empty --lighting warm

# 左盘 1 个、右盘 10 个、检测台 1 个，先右臂取走再左臂送检
./start.sh gap-run --seed 70371 --left-count 1 \
  --initial-detector occupied --lighting cool

# 左盘 2 个、右盘 10 个、检测台为空，使用暗光
./start.sh gap-run --seed 70172 --left-count 2 \
  --initial-detector empty --lighting dim
```

随机参数在 `configs/gap_usb_cycle/randomization.json` 中，使用
`--randomization-config PATH` 可指定配置。两盘位置在头部虚拟相机
`head_d435` 可见桌面内采样，世界偏航角范围为 [−90°, +90°]，
保持桌面高度。完整料盘及可能落座的 USB 须在画面内并保留 20 像素边距；
左盘和右盘分别留在检测台两侧，避开检测台、废料盒、机械臂基座和彼此，
最小物理间距为 20 mm。`tray_placement` 可调整边距、间距与拒绝采样次数，
`tray_yaw_half_range_deg` 控制角度范围。`gap-check` 和 `episode.json`
记录 `layout_constraints`，包括实际视野边界、料盘角度与投影范围。
`tray_placement.require_robot_reachability` 默认开启：采样时对每个料盘的
12 个槽位检查两种夹爪等效方向下的抓取位姿和最小净空位姿是否可达，
不可达位置会重新采样，但世界偏航角仍保持 [−90°, +90°]。该检查只覆盖
端点 IK，不覆盖全程动态遮挡或路径碰撞；这些仍由实际运动规划逐段检查。
新范围需在新目录重新验收，旧的小范围成功记录和策略包不会自动成为
新范围的验收结果。
大角度运动默认选择两种等效夹持方向和可达接近高度，预检完整接触下降，
并把选定的关节姿态用于实际接近。载物转运检查规划状态中的 USB 碰撞；
物理执行仍仅使用执行器控制，不写入真实仿真状态的载物位姿。
`report.json` 的 `grasp_plan_selected` 事件记录夹持方向、实际净空高度，
`phase_complete` 事件记录路径类型、检查次数及指令速度/加速度。
没有找到待处理槽位的向下夹持及最低竖直接近解时，程序在转运前返回失败；
头部视野内的位置不一定能被当前机械臂及夹持策略处理。
大角度 12 颗整批的已保存回放与独立审计使用：

```bash
./start.sh gap-cycle --directory simulation/usb_cycle/wide_layout/current
./start.sh gap-audit --directory simulation/usb_cycle/wide_layout/current
```

光照扰动包括环境光、主光、
镜面光、光源位置与方向、阴影，以及相机曝光增益、gamma、白平衡和噪声。
`--lighting` 支持 `random`、`standard`、`dim`、`bright`、`warm`、`cool`、
`backlit`。交互回放重现物理灯光，视频和 RGB 证据另含相机响应扰动。

`--left-count N` 固定左盘初始数量；其余数量自动补足，检测台为空时 N 为
0–12，占用时为 0–11。`--initial-detector` 支持 `random`、`empty`、
`occupied`；默认随机占用。`--left-count 12` 且检测台模式为 random 时强制
检测台为空。初始占台恢复交接也必须重新获得稳定绿灯及释放、退让证据。
后续每颗重新建立视觉许可，不能复用上一颗的绿灯记录。

`episode.json` 保存 seed、初始库存、料盘位姿和光照参数；`report.json`、
`trace.npz`、RGB 证据与 `graph/dag_trace.json` 保存整批执行结果。
`gap-audit` 独立核对总数、每颗槽位、接触支撑和视觉授权。
相同输出目录会替换其中上次 GaP 结果。使用 `--directory PATH` 保留指定
运行，查看和审计时传入同一路径；`--no-video` 仅关闭完整视频导出。

旧单颗模式与原始采集布局仍可复现：

```bash
./start.sh gap-run --scenario registered --slot 2 2
./start.sh gap-run --capture 20261116_214943 \
  --directory simulation/usb_cycle/gap/20261116_214943
./start.sh gap-cycle --directory simulation/usb_cycle/gap/20261116_214943
./start.sh gap-audit --directory simulation/usb_cycle/gap/20261116_214943
```

`--slot` 只用于 registered 单颗模式，行 0–2、列 0–3；采集布局槽位由配置
固定。GaP 使用仓库外的独立解释器，可通过 `BDT_GAP_PYTHON` 覆盖。
当前为人工编排图，库存和抓取位姿使用模拟器状态及已注册夹具；尚未实现
全视觉库存估计、语言生成、自学习或真机运动。灯态识别使用虚拟相机 RGB，
不读取主机相机，也不依赖检测台信号接口。

## 图级反馈与策略包

```bash
./start.sh rehearse-check
./start.sh rehearse-run --split training \
  --policy simulation/usb_cycle/exploration/current/selected_policy.json \
  --keep-case source_warm
./start.sh rehearse-run --split heldout \
  --policy simulation/usb_cycle/exploration/current/selected_policy.json
./start.sh rehearse-report
./start.sh policy-export
./start.sh policy-check
```

`rehearse-run` 运行指定图版本，`--workflow` 默认使用
`configs/gap_usb_cycle/workflow.json`。`--directory` 默认是
`simulation/usb_cycle/rehearsal/current`；同一目录只能运行一个进程。
源码、图、技能参数、配置和模型均冻结哈希，续跑只补齐未执行的场景。
图有修改时使用新目录；旧版本结果不会被复制为新版结果。
`--policy` 省略时使用原始技能参数，续跑必须与首次一致。

`--split training` 是默认值，生成只包含训练结果的 `FEEDBACK.md` 和
`feedback.json`，供编码 Agent 改图及技能。此入口不调用模型服务，也不自动改图。
`--split heldout` 在图冻结后评估独立布局；根据留出结果再修改策略时，应另留新 seed。
`--split batch` 另外执行独立 12 槽位整批；`--split all` 包含全部三部分。
`--case NAME` 可重复传入，缩小当前 split 内的执行范围；
部分场景通过不会被标记为全套验收通过。
`--keep-case NAME` 只保留指定任务实例的完整物理和相机证据，其余瞬时数据自动清理。
`--timeout` 为单个仿真/审计进程的秒数上限，默认 3600。
`--workers` 支持 1–4 个独立仿真进程，默认 2；每个进程由自身主线程执行
物理和渲染，检查点由父进程统一提交。中断或超时会停止子进程组。

```bash
# 冻结版本一次完成所有场景，保留完整 12 槽位整批
./start.sh rehearse-run --split all --workers 3 \
  --policy simulation/usb_cycle/exploration/current/selected_policy.json \
  --keep-case all_source_slots

# 回放明确保留的任务实例
./start.sh gap-cycle \
  --directory simulation/usb_cycle/rehearsal/current/episodes/all_source_slots

# 检查自有任务相机和实测机械臂配置；不打开任何设备
./start.sh policy-check --config /绝对路径/实测硬件配置.json
```

`policy-export --directory PATH --output PATH` 输出图、参数及部署清单，
不输出给真机执行的关节轨迹。默认从当前 rehearsal 目录导出至
`simulation/usb_cycle/policy/current`，输出须为空。
导出的草稿即使部分仿真通过，也明确标为阻止部署。
`policy-check --output PATH` 检查包内容、源码匹配和真机缺项；
条件不足返回 1，不发送控制指令。当前没有 `policy-real-run`：
共享接口已经拆分，但真实运动后端和真实视觉定位仍未实现。
本机接入的无关相机始终排除。

## 仿真技能参数搜索基线

```bash
./start.sh explore-check
./start.sh explore-run --workers 2
./start.sh explore-report
./start.sh explore-cycle --camera free
```

配置为 `configs/gap_usb_cycle/exploration.json`。默认比较原始基线与 3 个
按 seed 生成的候选，每个候选执行相同的 2 个搜索场景，共 8 次物理评估。
探索内容为运动时长、下降与插入时长、抓取接近高度和夹爪闭合量。
场景保持 12 个 USB，总数、槽位对应关系、视觉门控、共享区互锁、接触限值、
关节速度限值和落座验收阈值固定。每次成功执行还必须通过独立审计。

仅根据搜索场景选出候选，随后冻结参数。优胜者与基线分别执行 2 个不同 seed
的留出场景，覆盖两颗连续送检及初始检测台占用。优胜者须全部通过，且在
基线全部通过时不能产生平均节拍回退；随后再执行第三组独立 seed 的
12 颗全槽位任务。验收通过后才生成 `selected_policy.json`。
当前算法是有界随机参数搜索，执行图结构固定；没有训练神经网络策略。

默认目录为 `simulation/usb_cycle/exploration/current/`：

- `study.json`：候选、搜索/留出/整批场景、输入文件哈希及固定约束。
- `results.json`：每个已完成候选评估的成功、失败原因、节拍与审计结果。
- `summary.json`：排名、与基线比较、留出结果及最终状态。
- `selected_policy.json`：通过留出和整批验收的技能参数。
- `best_episode/`：整批验收的关节轨迹、RGB 灯态证据及独立审计，可 GPU 回放。

搜索过程不打开可见回放窗口，虚拟相机仍通过 NVIDIA GPU 渲染。
候选的完整证据在仓库外临时目录生成，读取结果后自动清理；整批证据保留。
默认关闭整幅视频，灯态像素和物理状态完整保留。
`--workers` 支持 1–4 个独立仿真进程；`--trial-timeout` 是单个执行或审计
进程的最长运行秒数，默认为 1800。

```bash
# 中途停止后，复用已完成评估继续
./start.sh explore-run --resume --workers 2

# 新建独立探索；原目录不自动覆盖
./start.sh explore-run --candidates 8 --search-seed 73 \
  --directory simulation/usb_cycle/exploration/run_02

# 加载验收通过的参数，运行新的随机场景
./start.sh gap-run \
  --policy simulation/usb_cycle/exploration/current/selected_policy.json

# 独立复查整批证据
./start.sh gap-audit \
  --directory simulation/usb_cycle/exploration/current/best_episode
```

`--config` 指定探索配置，`--randomization-config` 指定库存、料盘与光照配置。
续跑要求候选、场景、代码、物理模型和校准输入哈希一致；修改输入后须使用
新的输出目录。同一输出目录同时只运行一个探索进程。
根据留出结果再调参时，应重新预留未使用的验收 seed。
失败候选不会通过放宽约束获得推荐，留出或整批失败时不会发布策略文件。
`gap-run` 省略 `--policy` 时继续使用原始参数。
`--policy` 仅用于随机整批模式，不与 `--capture` 或 registered 单颗模式组合。

当前探索使用模拟器状态规划抓取，接触模型与参考仿真对齐，未验证真机运动。

## 当前双臂转运

```bash
./start.sh vision-cycle
./start.sh vision-run
./start.sh vision-audit
./start.sh vision-report
./start.sh raw-cycle --capture 20261109_143442
./start.sh raw-cycle --capture 20261116_214943
./start.sh raw-cycle-run
./start.sh raw-cycle-audit
```

`vision-run` 运行完整接触动力学，RGB 灯态允许右臂交接；`vision-cycle` 播放保存的结果。
`raw-cycle-run` 在两份原始数据各自的图像注册布局中重新规划完整任务，未拼接两段录制关节曲线。

## 数据、相机与 TCP

```bash
./start.sh raw-prepare
./start.sh raw-view --capture 20261109_143442 --camera head
./start.sh raw-view --capture 20261116_214943 --camera head
./start.sh raw-video
./start.sh calibrate-head
./start.sh fix-head-support
```

原始数据位于 `realData/`，派生结果位于 `calibration/raw_captures/`。
`raw-view` 展示实测关节回放和静态初始 USB 布局。完整接触任务使用 `raw-cycle`。
仿真抓取 TCP 约为法兰局部 Z 外 211.1 mm；采集位姿按 100 mm 虚拟 TCP 解释。
转换包含位置与朝向，结果保存在每段的 `tcp_frame_conversion.json` 和 `reference.npz`。

## 离线真机参考

真机推理启动入口：

```bash
./start_real_inference.sh
# 等效统一入口
./start.sh real-infer
```

该入口默认做离线部署预检；显式 `--execute` 且授权、实测证据、
部署绑定全部通过后，运行 `OnlineBackend` 的 12 槽实时库存任务。
当前原始配置仍未授权、未完成物理验收，因此仍会拒绝执行。
`--config PATH` 指定仓库 configs/ 外的运行配置，
`--package PATH` 指定冻结策略包，保留 `--output` 作为策略包参数别名。
`--commissioning` 只允许首次试验缺少后端试验记录，其他条件不豁免。
不会自动切换工具、修改授权或把模拟设备结果标成物理验收。
完整步骤、原生 RGB-D 感知条件和 HTTP 场景协议见
[12 槽真机执行](real_online_execution.md)。

### 实时相机与参考回放后端

```bash
# 只读取流：头部 D435i + 两路腕部 D405，保存一帧 RGB-D
./start.sh real-camera-check
./start.sh real-camera-check --save-dir /tmp/real_camera
# 离线校验：参考轨迹、TCP 转换、阶段覆盖、相机和夹爪命令
./start.sh real-backend-check
# 真正执行：仅显式 --execute，且配置必须授权控制
./start.sh real-run --execute
```

`perception.cameras` 使用 SLA 真机序列号：头部 `243222074701`，
供料侧腕部 `409122274564`，接收侧腕部 `427622270438`。SLA 的左右是物理侧，
因此 SLA `left`（`.19`）对应本项目的 `source_arm`/模型 `right`，SLA
`right`（`.18`）对应 `destination_arm`/模型 `left`。
`real-camera-check` 已验证三路都能取到 RGB-D，头部内参与配置中的
1280×720 内参一致；该入口不连接机械臂。

`real-backend-check` 将
`simulation/usb_cycle/development_0000/cartesian_reference.offline.jsonl`
中的 100 mm recorded TCP 位姿转换为配置的 `zhixin` 控制器 TCP，并按
`prepare/pick_source/place_detector/check_handoff/pick_detector/place_output/
verify_output` 映射为技能阶段。它验证参考模型基座、真实基座变换、阶段
完整性和机器人状态；不打开设备。当前 `ready_for_dry_run=true`，
`ready_to_execute=false`。

`real-run` 使用同一轨迹驱动双臂，逐步检查实测 TCP 和夹爪反馈，
`check_handoff` 还要求头部灯态和机械证据同时新鲜。它只回放固定成功轨迹，
不注册当前料盘/USB/槽位；`verify_output` 默认要求输出物体位姿验证，
未配置时在完成回放后以失败停止，不虚报任务成功。控制授权
`hardware_control_authorized` 仍为 `false`，因此当前不会发送动作。

`configs/usb_cycle_hardware.json` 还记录从 SLA 接入的夹爪命令
`open=85`、`close=1`（同一知行 CTAG2F90D 夹爪），并标记
`measured_on_this_workcell=false`；在真机确认夹持和释放前，
`policy-check` 继续报告 `*_gripper_command_unverified`。
`contact_measurements.contact_geometry` 记录 SLA 的
`contact_in_tcp_m`、220 mm 法兰 Z 接触中心和 `T_grasp_tcp`，
`force_sampling` 记录 SLA 的力采样规则；
`simulation_alignment` 记录参考场景的 MuJoCo 接触参数和场景哈希。
四个硬件实测字段不参与控制；当前按仿真对齐，四个字段仍为 `null`，
这表示接触行为是仿真对齐，不是本工作台的物理测量。
`real-infer` 的普通启动、移动、抓取和局部回退不读取六维力，也不执行
力或力矩超限停止。六维力只在 bundle 插入阶段建立零偏，并用于接触判断、
搜索和力位混合控制；竖直 `ΔFz` 与力矩超值不会触发保护停止。

```bash
./start.sh real-prepare --directory simulation/usb_cycle/raw_layouts/20261109_143442
./start.sh real-prepare --directory simulation/usb_cycle/raw_layouts/20261109_143442 --tcp-frame grasp
./start.sh real-fit-frame --pairs /绝对路径/measured_frame_points.csv
# 以下两条只操作本地文件，不连接机械臂
./start.sh real-align-tools
./start.sh real-prepare \
  --directory simulation/usb_cycle/wide_layout/multi_layout_20261209/seed_70172 \
  --tcp-frame controller
# 从原标定文件更新本地硬件配置，不连接机械臂
./start.sh real-import-calibration
```

`real-prepare` 默认将仿真参考转换为真机配置中的 `zhixin` TCP（210 mm）。
仿真抓取点仍使用原来约 211.1 mm 的定义，历史采集数据仍按 100 mm TCP 解释；
导出同时保留这两套原始参考。`--tcp-frame recorded` 显式导出采集 TCP，
`--tcp-frame grasp` 显式导出模型抓取点，均另存文件。
这里只转换离线参考，不改变仿真运动规划或控制器工具设置，不发送运动指令。

当前硬件配置统一为 `configs/usb_cycle_hardware.json`，供料臂为真实左臂
`192.168.0.19`（模型 `right`），接收臂为真实右臂
`192.168.0.18`（模型 `left`）。`policy-check`、`real-read-state` 和
控制器 TCP 离线导出均默认使用此文件；历史采集配置保留原样。

2026-12-09 只读查询发现：两臂保存的工具名均为 `zhixin`，没有 `zhixing`，
法兰相对位姿均为 `[0, 0, 0.210, 0, 0, 0]`，单位为米和弧度。
该次查询时两臂启用的工具均为 `gripper`，法兰 Z 偏移 100 mm；
供料臂旋转为 `[0, -1.57, 1.57]`，接收臂旋转为 `[-1.57, -1.57, 0]`。
该次查询的工作坐标系均为 `World`，其控制器位姿为零；
这不等于仿真世界和真机基座已经完成标定。
原始读数保存在 `calibration/real_tools/tool_frames.json`。

`real-read-tools` 会连接配置中的两台控制器，仅查询工具列表、指定工具、
当前工具和工作坐标系，然后断开；不会切换工具、配置 UDP 或执行动作。
刷新读数后，须运行 `real-align-tools` 重新绑定快照哈希及离线变换。
`real-align-tools` 本身不导入硬件 SDK，不访问控制器。

`--tcp-frame controller` 使用保存的 `zhixin` 定义导出 210 mm TCP 参考，
也是 `real-prepare` 的默认模式；输出另行记录历史工具查询结果，
不把过去的 `gripper` 读数当作本次新的在线状态。
位置和朝向按
`T_base_controller = T_base_model_grasp @ inverse(T_model_flange_grasp) @ T_flange_controller`
完成模型基座内的工具转换，再应用下述已导入的真实基座变换，不能只修改世界 Z。
法兰轴定义沿用现有运动学与装配标定；导出不代表新增物理抓取点实测。
仿真抓取点保持原来的约 211.1 mm；本次不修改模型或历史数据的 TCP 定义。
`policy-check` 根据保存的历史读数提示工具选择差异及其他迁移缺项，
不会自动查询当前控制器；
配置中的 `hardware_control_authorized` 保持 `false`。

`real-import-calibration` 将下列既有文件接入同一份硬件配置，
保留每个来源的路径、SHA-256、坐标约定和原始验收状态：

- 基座与装配：原资产包的
  `inputs/core_assets_candidate001_20261026/source/usb_core_assets/parameters/标定配置.json`。
  按模型侧名读取 `arms.*.T_world_base`，并用文件中的历史 IP 核对真实任务臂映射。
- 头部相机：`calibration/head_20261118_143128/camera_calibration.json`。
  使用移位后的 1280×720 RGB 内外参，不回退到原资产的旧 640×480 头部相机。
- 采集 TCP：`replay/20261118_143128/fit_report.json` 中保存的
  `tcp.*.T_flange_recorded_tcp`。
- 抓取点：原标定的法兰/工具链、`T_adapter_gripper_delta`、
  `parameters/夹爪机构.json` 的 CAD 安装面与现有 `cycle_grasp` 任务点联合计算，
  再与模型固定链核对；不是把控制器的 210 mm 定义直接当作模型抓取点。

导入后，控制器参考位姿按
`inverse(T_world_real_base) @ T_world_model_base @ T_model_base_controller`
转换到文件定义的真实基座；原始 recorded/grasp 参考仍保留模型基座坐标。
头部相机光学坐标使用 OpenCV 的 X 向右、Y 向下、Z 向前约定。
加载时校验来源哈希及矩阵绑定，来源变化后须重新导入。

已有文件中的 `image_alignment_accepted=false` 和
`physical_real2sim_acceptance=false` 原样保留；
基座、相机和装配 TCP 不再按未填写处理，原标定的验收状态仍未通过。
抓取点属于已标定装配链上的任务参考点，原文件没有独立抓取点实测结果。
此入口不重新拟合原始数据，不改动模型、历史标定或控制器。

已将 seed 70172 的完整 12 颗任务转换为 `zhixin` 参考，保存在
`simulation/usb_cycle/wide_layout/multi_layout_20261209/seed_70172/cartesian_reference.controller.offline.jsonl`，
对应说明为同目录的 `sim2real_readiness.controller.json`。
这是离线末端参考，时间和两臂位姿来自该次仿真轨迹，没有发送真机动作。

## 当前文件位置

- `simulation/usb_cycle/model.xml`：物理场景。
- `simulation/usb_cycle/development_0000/`：物理基线轨迹与视频。
- `simulation/usb_cycle/visual_loop/profile.json`：虚拟相机灯态参考配置。
- `simulation/usb_cycle/visual_loop/v2/development_0000/`：当前视觉闭环轨迹、像素与审计。
- `simulation/usb_cycle/raw_layouts/`：两套原始记录布局的完整接触任务。
- `calibration/raw_captures/`：原始记录校准、TCP 转换及实拍/回放对照。
- `replay/dataset_layout/`：LeRobot 图像注册布局与回放。

测试代码、历史测试目录和调试日志已清理。菜单仅列出当前保留的入口。
