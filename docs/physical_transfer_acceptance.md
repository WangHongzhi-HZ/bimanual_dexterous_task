# 双臂 USB 物理转运与真机验收

当前目标是 GaP 式反馈探索：编码 Agent 根据仿真反馈修改执行图和技能，
冻结后由真实观测驱动的机器人后端执行同一份图。继续使用 MuJoCo 3.3.7，
保留实测校准、场景扩展、独立留出和真机复测的验收步骤。
本项目已接入官方 GaP 执行器和本任务的图级复验，尚未配置独立的自动改图服务。
当前物体规划仍使用仿真精确位姿，真机技能后端、真实视觉定位和真机任务验收尚未完成。

## 直接启动

```bash
cd /mnt/nas/personal/hongzhi/bimanual_dexterous_tasks
./start.sh cycle
```

该命令默认使用 NVIDIA GPU 循环显示物理基线轨迹。空格暂停，R 重播。新增相机视觉交接闭环使用 `./start.sh vision-run` 和 `./start.sh vision-cycle`，详见 [visual_loop_acceptance.md](visual_loop_acceptance.md)。完整命令见 [cli_reference.md](cli_reference.md)。

## 任务语义

1. 工作区左侧的来源臂，从左盘的指定槽位取出 `usb_0`。
2. 放入中央检测台，松开夹爪并退出共享区域。
3. 检测台确认落座、有底板支撑、夹爪已释放、低速稳定保持 0.8 秒后亮绿灯。
4. 工作区右侧的目标臂进入检测台，夹住并取出同一颗 USB。
5. 放入右盘与来源相同的行、列，松开并退出，最终稳定至少 1.5 秒。

内部行号为 0–2、列号为 0–3。默认 `(2,2)` 即人习惯的第 3 行第 3 列。模型和原始数据的命名与工作区方向相反：`right` 对应来源臂，`left` 对应目标臂。角色映射保存在代码和每条报告的 `role_mapping` 中。

共享检测台只有来源臂退出后才交给目标臂。来源槽位信息一直绑定在 `usb_0` 上，不会在检测台重新编号。最终验收由实际物体位姿、支撑、释放和速度判定，不能仅靠末端到位。

## 物理模型与观测边界

- 保留已校准机器人运动学、TCP、头部相机及修复后的相机支架。
- 双臂、夹爪和双料盘使用交付的 guard119 碰撞近似。USB 使用 12×4.5×39 mm 包络和原 5 g 质量/惯量。
- 原包只有单盘的 82 个碰撞体，缺少检测台的原始 11 件碰撞模型。新检测台采用 9 件包络：底板、4 面直孔壁、4 面导向斜面。直孔 12.6×5.1 mm，顶口 14.29005×6.790049 mm，保留文档中的孔口和导向高度。
- 保留夹爪每个执行器 ±0.45 N·m 的原始力矩限制，没有为成功增大力矩或摩擦。
- 初始化后，实时仿真仅写执行器控制；USB 不绑焊、不施加外力、不按轨迹写位姿。IK 使用另一份 kinematic data，查看器按已保存状态显示。
- 重建两盘、12 颗 USB 的初始布局，来自 `right_000689` 的图像注册结果。目标槽保持空置；切换来源槽时，相应调整初始化占位。
- 当前控制器读取仿真精确的物体和夹具位姿。真实图像检测、位姿不确定性、摩擦、接触刚度、机构柔顺、控制时延尚未完成实测标定。

几何和动力学假设见 `simulation/usb_cycle/model_manifest.json`，不能把仿真中的亚毫米落座误差理解为真机精度。

## 当前任务结果

当前保留物理基线、视觉闭环和两份原始记录布局的任务轨迹、视频及独立复核。
目标为同一 USB 经检测台转交两臂后，放入右盘相同槽位。

| 路径 | 内容 |
|---|---|
| `simulation/usb_cycle/model.xml` | 可执行物理场景 |
| `simulation/usb_cycle/development_0000/` | 物理基线轨迹、视频和复核 |
| `simulation/usb_cycle/visual_loop/v2/development_0000/` | 视觉交接任务轨迹、RGB 和复核 |
| `simulation/usb_cycle/raw_layouts/20261109_143442/` | 第一份原始布局的完整物理任务 |
| `simulation/usb_cycle/raw_layouts/20261116_214943/` | 第二份原始布局的完整物理任务 |

历史测试代码、留出/负向测试目录、旧版归档及调试日志已删除。报告不再依赖这些历史目录。
保留的任务复核检查双指接触与提升、检测台支撑与释放、RGB 交接许可、同槽位放置及数值稳定性。

## 真机接入

已经提供以下可运行工具：

```bash
# 从成功仿真导出 50 Hz 离线末端参考和所缺实测项
./start.sh real-prepare

# 用实测配对点计算 T_world_base
./start.sh real-fit-frame --pairs /绝对路径/measured_frame_points.csv

# 仅读取双臂当前状态，不执行动作
./start.sh real-read-state --config /绝对路径/hardware.json

# 只读打开头部和两路腕部 RealSense，保存一帧 RGB-D
./start.sh real-camera-check

# 离线校验参考回放真机后端，不打开设备
./start.sh real-backend-check

# 参考回放执行；需显式 --execute，且配置必须授权控制
./start.sh real-run --execute
```

面向 GaP 的迁移产物使用 `./start.sh policy-export`：
它保存执行图、技能参数、来源哈希和仿真覆盖率，接口为
`common.task_graph.TaskBackend.perform()`。`./start.sh policy-check` 离线列出
真机后端、真实视觉、TCP/基座/任务相机及接触测量的缺项；不会打开设备。
参考回放真机后端 `sim2real.real_backend.RealManBackend` 已实现，
但只回放固定成功轨迹，不注册当前场景，且尚未完成真机试验；策略包仍阻止
真实运动。`real-camera-check` 已只读验证三路任务相机取流，`real-backend-check`
已验证参考阶段转换和配置。详细图级反馈命令见 [CLI 参考](cli_reference.md)。
仿真发布要求本图版本通过训练、留出及独立 12 槽位整批，
旧版参数搜索的整批成功不能冒充新版图的验收。

硬件配置模板为 `configs/usb_cycle_hardware.template.json`。IP、实测坐标系、TCP、夹爪命令与检测台接口留空，避免把其他项目的默认值当作本次设备配置。真机只读依赖为 RealMan `Robotic-Arm` 与 `pyrealsense2`，声明在 `requirements/real.txt`，由 `scripts/setup_env.sh` 按 `requirements/lock-py310.txt` 安装；`./start.sh check` 检查本机环境，`real-read-state` 与 `real-read-tools` 已完成只读连接验证。尚未完成真机运动或任务验收。

检测台采用用户实际执行方式：以视觉判断灯态，USB 插入后亮灯、空台时灭灯。此前将“USB 插入”理解为主机 USB 枚举事件的接入路线已退出本任务主流程，不再要求设备识别、VID/PID 绑定或内部传感器接口。内部压力传感器仍未实测，不增加假设的压力阈值。

`perception.detector_vision` 从用户提供的头部 RGB 识别灭灯、绿灯、蓝灯以及不可见状态，使用检测台外观模板防止将不相关区域误判为空台。`VisualHandoffGate` 要求本周期清晰灭灯后出现稳定绿灯，并要求同周期的落座、夹爪释放、来源臂退出等观测。初始绿灯、蓝灯、遮挡、丢帧和过期结果不会自动放行。信号由任务相机图像提供，不读取主机 USB 事件。

运行 `./start.sh detector-replay` 验证来源盘到检测台的录像，使用 `--folder replay/dataset_layout/left_000449` 验证取出片段。实拍识别结果位于 `simulation/usb_cycle/vision_detector/*_visual_report.json`。新增 `simulation.visual_cycle` 已将同类 RGB 灯态识别接入独立的 MuJoCo 转运环境，交接决定来自虚拟头部相机像素、夹爪反馈和机械臂 FK；物理灯态仍由环境的落座代理产生。真机执行器尚未接入，仿真视觉试验不能计为真机验收。

任务相机只使用配置中的三路 RealSense 序列号：头部 D435i
`243222074701`、供料侧腕部 D405 `409122274564`、接收侧腕部 D405
`427622270438`。`real-camera-check` 不枚举或使用其他主机相机。
这些序列号、分辨率和 85/1 夹爪命令来自 SLA 真机配置；头部内参与当前
工作区配置一致，但 USB/料盘位姿服务尚未验证，不能把相机取流等同于
场景注册完成。控制授权仍为 `false`，当前不会发送动作。

坐标系拟合 CSV 使用 `configs/frame_measurements.template.csv` 的表头，单位米，至少 4 个 `train` 与 3 个独立 `heldout` 配对点。测量必须覆盖一个面或三维空间；共线点会被拒绝。拟合只输出结果和留出残差，不会自动覆盖仿真校准。

导出的 `cartesian_reference.offline.jsonl` 是各模型基座下 `recorded_tcp` 的位置、四元数、外旋 xyz 欧拉角与夹爪开合意图。它是离线检查用参考，不能据此宣称已完成反馈控制接入。没有导出仿真冗余关节解作为真机动作。

用户已确认采集时配置为法兰 Z 外 **100 mm 虚拟 TCP**，实际夹爪抓取使用模型约 **211.1 mm 的 `cycle_grasp`**。两者是同一关节状态下的不同参考点。原始采集数据继续保留 100 mm 定义，`raw-prepare` 另存 `grasp_tcp`、`grasp_tcp_world` 和 `tcp_frame_conversion.json`；当前结果保存在每段的 `report.json`、`reference.npz` 和 `tcp_frame_conversion.json`。

完整转换为 `T_base_grasp = T_base_recorded × inverse(T_flange_recorded) × T_flange_grasp`。约 111.1 mm 的差值沿法兰局部坐标变换进入基座/世界坐标；采集 TCP 的轴向也有旋转，不能直接修改某个 Z 分量。若真机控制器继续配置 100 mm TCP，则物理抓取目标必须先反变换：`T_base_recorded_target = T_base_grasp_target × inverse(T_recorded_grasp)`。离线导出不修改任何真机工具设置。

`real-prepare` 默认仍选择 100 mm 采集 TCP，JSONL 中额外明确保存 `recorded_tcp` 与 `grasp_tcp` 两套位姿和 `tcp_frame` 标签。使用 `--tcp-frame grasp` 时选择抓取点，默认另写 `cartesian_reference.grasp.offline.jsonl`；也可用 `--output` 指定新文件。100 mm TCP/FK 一致性不能证明实际夹爪尖端的测量精度；211.1 mm 仍是模型定义，独立实测 TCP 标定待完成。

真正的真机验收还需要：

1. 核实双臂实际角色、地址、基座与 TCP 的实测变换。
2. 用新头部相机及腕部相机注册当前 USB、两盘和检测台，量化位姿误差。
3. 当前仿真阶段只要求接触模型与
   `simulation/usb_cycle/development_0000/scene.xml` 的 MuJoCo 参数对齐；
   `contact_measurements.simulation_alignment` 记录该对齐及场景哈希。
   四个硬件实测字段不参与控制，仍为 `null`。普通移动、抓取和回退不读取
   六维力；只有 bundle 插入阶段使用力做接触判断、搜索和力位混合控制，
   不执行力或力矩超限停止。真机物理验收可记录夹爪开度、负载电流/夹持力、
   滑移和检测台插拔的力—位移；SLA 只提供夹持中心几何、`contact_in_tcp_m`、
   `T_grasp_tcp` 和力采样规则，不能替代本工作台测量。
4. 由真实任务相机识别本轮检测台灭灯到绿灯的变化，并由真机控制器执行同一共享区交接逻辑；不要求未确认的检测台电信号接口。
5. 记录未参与调试布局下的完整真机视频和遥测，核实同一 USB、同槽位、真实检测结果及失败分母。

当前没有真机试验记录，所以总体验收中的“真机复现”仍未通过。后续真实测量应反馈到校准配置，再用新的未参与调试布局验证，保留此前的失败和版本记录。
