# USB 12 槽真机执行

`real-infer` 使用 `sim2real.online_backend.OnlineBackend` 执行冻结工作流，
读取 `skill_policy.json`，按实时库存逐颗完成源盘、检测台和输出盘转运。
任务状态来自实时观测，不回放 `development_0000`。
启用实时布局模式后，私有 MuJoCo 模型只用于关节运动学与碰撞检查，
模型中的夹具、USB 和关节状态均由现场观测填入，不作为物理成功证据。

此软件尚未在这套机器人上完成物理验收。模拟设备回归验证的是软件行为，
不构成坐标、夹持、视觉精度、运动路径或停止距离的实机验收。
默认配置保持未授权，缺少证据时执行入口会在连接设备前返回非零状态。

## 支持的工作区与限制

- 两臂串行运动，另一臂必须保持在已验收停车位。启动时两臂已在停车位，
  不会从任意初始姿态自动归位。
- 一共 12 个成对槽位，索引为 `[row, column]`，行 `0..2`、列 `0..3`。
  `usb_N` 的槽位身份固定为 `[N // 4, N % 4]`。
  支持部分 USB 已在输出盘、以及检测台初始有一颗身份已确认的 USB。
- 已有标定使用 `calibrated_rgbd`：复用夹具坐标、原标定图像和 USB CAD，
  自动投影 25 个检查区域。无需新增 ArUco 标记、手工 ROI 或空深度参考。
  当前夹具图像与标定不一致、区域遮挡、深度不足或姿态歧义会拒绝执行。
  此模式检查固定布局的一致性，不对任意移动后的夹具做在线六维重定位。
- 料盘移动时可启用 `registered_rgbd`，每帧重新测量两个料盘，
  再计算 24 个槽位目标与检查区域。检测台仍保持原标定位置并检查图像一致性。
- TCP 边界和实测高位通行点限制动作范围；控制器执行短段笛卡尔直线。
  这些边界不是全身碰撞规划器。必须实机验收两臂停车姿态以及全部
  12 个槽位的通行路径，包含夹爪、线缆、载荷和夹具的空间。
  路径中出现新障碍物后，应重新验收，不能依赖 TCP 边界避障。
- `registered_rgbd` 配套 `registered_kinematics` 路径检查：使用实测关节、
  控制器 TCP、两臂碰撞代理、原夹具 CAD 盒体、桌面、废料盒及 USB 代理，
  先完整检查一条直达或高位路径，再执行检查过的细分关节目标。
  它不自动扩大 TCP 运动范围，不包含未知障碍物、人员和未建模线缆。
- `calibrated_rgbd` 根据当前深度射线是否穿过 CAD 检查体积判断占用；
  空位必须有位于该体积后方的有效深度。旧 `rgbd_foundationpose` 模式
  仍可使用标记和实拍空参考。
  反光、细小 USB、手臂遮挡或相机噪声可能使它拒绝执行。
  不满足条件的工位可以接入完整场景 HTTP 服务，协议见下文。

## 在本机界面指定 USB 和下料孔

原命令继续按检测台优先、源槽行列递增的顺序运行。对 `registered_rgbd`
工位，在已绑定的 `real-infer --execute` 命令中添加 `--interactive`，
打开本机 `http://127.0.0.1:8766/`。可用 `--console-port` 更换端口。
启动后会先进行原有的停车、夹爪状态检查和场景观测，确认计划后才开始
本轮取件。独立运行的 `real-monitor` 仍然只读。

1. 在定位快照上依次点选上料盘 USB 和下料孔。编号为 0 到 11，
   橙色数字表示点击顺序。再次点击取消。料盘移动后可点“重新观测”。
2. 也可以在“本机规则”下输入 `3,1 → 7,2 仅选中`，或选择本机发现的
   模型并输入自然语言。点击“解析指令”查看对应关系。模型发现覆盖本机
   Magpie 和 Ollama 模型目录、Codex 和 Claude 默认配置、OpenCode 模型及
   OpenClaw 代理。可用性取决于各服务的登录状态、网络和资源。
   所选模型会收到指令、库存编号、执行阶段和故障摘要，部分后端使用云端
   推理。控制台不会把相机图像发给模型。“本机规则”无需模型服务。
3. 检测台已有 USB 时，首个下料孔留给它。已占用的下料孔不可选。
   勾选“继续其余 USB”会追加其他源槽，并优先保留可用的同号孔。
   只处理所选件时取消勾选。查看“预览顺序”后点击“确认执行”。
4. 需要到检测台再决定孔位时，勾选“下一件送到检测台后等我选孔”。
   放下并退回后，点“重选下料孔”，按新顺序指定并确认。运行中也可预约
   本件完成后重新排程。重排会保留已完成的 USB 和对应的物理孔。

以 `hardware.run.json` 为例，运行配置旁的 `hardware.run.output-mapping.json`
记录物理孔到源 USB 的对应关系，用于在部分批次重新启动时解释库存。
每次重排都要重新观测。完整新批次的 12 个 USB 都回到源盘时重置映射。
`evidence.jsonl` 中的 `operator_plan` 记录各次下发顺序。

交互模式在后台监控阶段变化。观测、灯态许可、已退回的空抓或松爪后的
验收失败时，先核对停车、空爪和运动监控状态，再重试失败阶段。
松开后只重新验收。硬件保护触发、持物状态不明和未确认退回时停止动作。

同一 USB、阶段和同类故障第 6 次失败时暂停。若所选模型给出有效的
恢复参数，运行目录中会生成 `recovery-*.patch`，仅针对该故障的重观测
等待和丢帧数。点击“从检查点重试一次”只在本次重试使用这些参数。
补丁不会自动写入真机执行源码。永久采用前需审查、回归测试并重新绑定。

## 生成独立运行配置

```bash
./start.sh real-online-init \
  --config configs/usb_cycle_hardware.json \
  --save-config ~/usb_cycle_real/hardware.run.json
```

命令创建新文件，不覆盖现有文件。`hardware_control_authorized` 保持 `false`，
所有新增验收记录保持 `false`，未知实测变换、路径和夹爪反馈范围待填写。
配置、灯态配置、空深度参考、验收记录和部署记录均应放在 `configs/` 外。

已有运行配置可直接接入随工位提供的标定：

```bash
./start.sh real-online-import-calibration \
  --config ~/usb_cycle_real/hardware.run.json
```

此命令只更新外部运行配置，保留控制授权和全部物理验收声明。
也可用 `--save-config NEW_PATH.json` 输出新文件。导入包括：

- 原文件的双臂基座和工具链、源盘／输出盘／检测台布局、相机参数；
- 由原 MJCF 支撑面和 USB CAD 坐标推导的 24 槽及检测台落座目标；
- 仿真 USB 体坐标到位姿服务原始 CAD 坐标的固定旋转，以及每臂控制器
  TCP 的补偿；检测台采用原标定位置，不套用演练中改过的检测台位置；
- 原记录中输出盘约 100 mm 的专属位移，用于转换历史参考图上的夹具外观；
- RM75-6FB URDF 关节范围、历史反馈读数拟合，以及候选运动／反馈参数。

所有自动字段保留输入文件哈希和推导依据。停车位、通行点和 TCP 范围
来自仿真参考，仅作为候选，仍需运动范围验收；不会据此宣称已实机验证。
改变候选停车位不会使静态标定失效，但会使绑定该运动配置的旧验收失效。
原标定里的 `source_acceptance` 是历史来源声明，不要求修改原文件。

历史夹爪拟合描述“实际反馈读数到模型关节角”。闭合命令和夹持后的读数
含义不同，程序不把这种拟合倒置成执行命令。原文件引用的
`B_夹爪映射.json` 及检测台接触分解未包含在资产交付包中；
它们保留为明确的历史引用。程序已经复用自包含 MJCF 的工装几何，
不会要求为了缺少旧接触分解文件重新测量整个夹具。

夹爪反馈按控制器当前协议读取。RM Plus 开启时，读取
`rm_get_rm_plus_state_info()` 的 `pos[0]`，与 SLA 实时 UDP 路径的
`plus_state_info.pos[0]` 对齐，不做单位缩放。协议关闭时才读取传统
`rm_get_gripper_state()` 的 `actpos`；RM Plus 读取失败或设备报错时拒绝
返回位置，不回退到传统接口。读取不切换协议、不配置 UDP，也不发送夹爪
预热命令。若控制器当前模式已为 `115200`，无需为只读检查重新开启协议。

`real-read-state` 的 `arms.<role>.gripper_feedback.position` 是按当前协议
选择的位置，`source` 标明来源，`state` 保留对应的原始反馈。原有
`gripper` 和 `gripper_return_code` 仍保留传统接口的原始诊断值；
在 RM Plus 工位中，传统 `gripper.actpos: 0` 不能代替 `pos[0]`。
在线控制器的 `ArmState.gripper` 使用同一个读取函数，
`gripper_source` 记录其来源。只读位置查询不证明实际夹持或释放通过验收。

操作者明确确认历史资料适用于当前同一工位时，可通过
`online_backend.gripper_history_reuse` 复用夹爪资料。该记录绑定原 SLA
命令文件、两臂历史反馈文件的 SHA-256，以及当前控制器 IP、端口、工具
定义、夹爪型号、命令和反馈范围。任一项变化都会使复用失效。
`new_physical_trial_performed` 必须保持 `false`；它不伪装成新试验。
有效复用满足夹爪资料要求，预检显示
`gripper_execution.acceptance_basis: operator_confirmed_same_workcell_history`。
它不替代视觉、运动范围、力停止和任务试验验收；运行时的夹爪反馈确认仍执行。

冻结策略包保持原样，原 manifest 的 `backend.real: null` 仍准确描述导出时的状态。
真机部署由单独的 `*.deployment.json` 绑定到新后端。
本次真机代码变更会使原策略的 `current_sources_match` 变为 `false`；
部署绑定会逐项记录这个差异，不修改原仿真验收或伪造重新训练记录。
绑定只允许 `sim2real/` 的来源差异；物理模型、仿真技能、工作流输入或原配置
发生变化时，需要重新演练、导出。

## 现场填写和测量

1. 确认角色映射：源臂 `192.168.0.19`，接收臂 `192.168.0.18`；
   以实际工位为准。两个控制器活动工具均为 `zhixin`，
   活动工作坐标系为零变换 `World`。
2. 按外部配置更新工具快照和离线坐标链：

   ```bash
   ./start.sh real-read-tools \
     --config ~/usb_cycle_real/hardware.run.json \
     --snapshot ~/usb_cycle_real/tool_frames.json
   ./start.sh real-align-tools \
     --config ~/usb_cycle_real/hardware.run.json \
     --snapshot ~/usb_cycle_real/tool_frames.json
   ```

3. 使用上面的导入命令复用已有基座、工具、相机和夹具标定。
   用 `real-online-observe` 只读核对当前场景。仅对实际变化或资料未覆盖的
   项目补测。夹爪实际控制验证完成后才更新 `measured_on_this_workcell`。
   正式任务的物理标定验收记录写入 `online_backend.acceptance.calibration`，
   不修改历史来源声明。
4. 手动把机器人移到所需停车位或通行点后，读取实际 TCP：

   ```bash
   ./start.sh real-online-teach \
     --config ~/usb_cycle_real/hardware.run.json \
     --role source_arm --target park \
     --save ~/usb_cycle_real/source_park.measurement.json
   ```

   `teach` 只读机械臂状态，断开时也不发送停止或其他动作命令；
   采集前后都会读取并检查实际工具和工作坐标系，不匹配时拒绝保存。
   保存结果包含读数时间和控制器坐标系，便于核对测量条件。
   不会把测量自动标成验收通过。分别把读数填入两臂的
   `online_backend.arms.*.park_world_tcp` 和 `transit_world_tcp`。
   通行点按“工作位置向停车位”的顺序填写；取料时逆序经过这些点。
5. 填写每臂的 `tcp_bounds_world_m`、七个 `joint_limits_deg`、
   `T_usb_controller_tcp` 和 `approach_height_offset_m`。
   所有 `T_parent_child` 都把 child 坐标变换到 parent，长度单位米。
   `T_usb_controller_tcp = inv(T_world_usb) @ T_world_controller_tcp`，
   必须来自同一物理抓取下的测量。
6. 夹爪只执行“张开、夹紧”两个动作。每臂配置
   `online_backend.arms.<role>.gripper_mode: "open_close"`，直接使用
   `arms.<role>.gripper_open_command` 和 `gripper_close_command`。
   当前运行配置的候选命令为张开 `85`、夹紧 `1`，现场确认后才标为实测。
   分别实测张开、夹住 USB 和释放时的反馈，填写 `open_feedback_range`、
   `grasp_feedback_range`。每次动作仍须反馈连续 0.2 秒落在对应范围内；
   超时则停止。`gripper_policy_map` 不再需要，仿真参数
   `gripper_close_rad` 保留在冻结策略中，但真机夹爪不使用该角度。
   此模式迁移抓放动作顺序，不复现仿真的连续夹爪角度或夹持力。
7. `approach_height_m` 加上每臂 `approach_height_offset_m` 得到控制器
   TCP 的世界 Z 接近高度；至少提供 35 mm 抬升。
   两个时间缩放参数映射为速度缩放，速度上限仍不超过配置值和 10%。
   这是经过实机约束的参数迁移，不承诺复制仿真的动力学时间。

## 复用标定的视觉配置

导入后 `online_backend.scene.kind` 为 `calibrated_rgbd`。该模式：

- 从同一份头部标定读取相机内外参，并核对当前实际内参及畸变参数；
- 自动投影夹具与 USB 检查体积，以历史参考图的有效特征核对固定布局，
  排除 USB 区域，拒绝匹配不足、集中在局部或明显位移的结果；
- 参考图中的输出盘按该次记录已有的位移转换到工位标定位置；
- 用实时深度判断 CAD 体积内的占用、后方可见的空位，以及前方遮挡；
- 当前目标和持物验证仍调用 FoundationPose；库存先验标为
  `pose_measured: false`，不能作为抓取、抬升或落座成功的证据。

日志保留 `fixture_pose_source`，明确说明夹具姿态来自固定标定及图像一致性
检查。这个检查不等于独立六维夹具测量，也不能替代亚毫米落座精度验收。
若当前布局变化，应提供对应的已知夹具位姿，或接入完整场景服务；
不能把新截图直接批准为标定。

## 料盘实时定位与随布局检查路径

已有外部运行配置导入标定后，启用：

```bash
./start.sh real-online-enable-registration \
  --config ~/usb_cycle_real/hardware.run.json

./start.sh real-online-localize \
  --config ~/usb_cycle_real/hardware.run.json \
  --save ~/usb_cycle_real/fixtures.live.json

./start.sh real-online-layout-check \
  --config ~/usb_cycle_real/hardware.run.json \
  --save ~/usb_cycle_real/layout.live.json
```

启用命令只修改外部运行配置，保留授权、夹爪两个动作及所有验收声明。
`localize` 只开头部相机，不连接机械臂或位姿服务；返回两个料盘的当前
六维位姿、24 槽目标、图像区域及各项几何检查结果，不声称库存已确认。
`layout-check` 另外读取双臂实际状态并检查完整库存、FK、全部槽位和检测台
目标的运动范围与 IK 可达性；只读连接关闭时不发送停止或其他动作。
单条路径的碰撞检查发生在执行之前；目标可达不等于整批路径已通过。

定位首先尝试原参考图的特征与实时深度；特征不足时，使用实时白色盘面、
CAD 尺寸、盘面深度平面和非正方对称的 3×4 孔/USB 图案建立当前位姿。
均匀白板、支持不足、角色区域重叠、多个不同位姿成立或夹具过近都会拒绝。
两盘身份由明确分离的世界坐标搜索范围确定，不由“哪个盘有 USB”猜测。
对称料盘转过半圈无法独立恢复原槽位编号，所以默认将相对原编号方向的
偏航变化限制在 ±80°；换区、翻转或重新定义槽位编号需单独处理。
图像和深度阈值是软件候选，实际定位精度仍需现场验收。

## 部分深度与 USB CAD 点云匹配

外部运行配置的 `online_backend.scene.pointcloud_occupancy` 可启用
`usb_cad_occupancy_icp_v1`。它绑定原 USB visual housing STL 及 SHA-256，
用当前有效深度反投影出的点与可见 CAD 表面进行有界局部配准。
该选项适用于 `calibrated_rgbd` 和 `registered_rgbd`。

原有 90% 有效深度要求继续用于空位判断。深度不足时，只有正占用可以使用
点云路径：至少 64 个内点、至少 80% 内点比例、至少 20% 可见模型覆盖，
内点 RMSE 不超过 1.5 mm，并检查点云空间分布。搜索位移上限不超过
10 mm，旋转不超过 0.12 rad，且都不能超过既有 USB 位姿先验。
前方遮挡仍拒绝；后方候选窗口按允许配准位移和旋转推导。
不补零深度，不用缺失点推断空位，不用局部配准结果更新抓取目标。
`pose_measured: false` 明确说明它仅提供占用支持；活动 USB 的独立位姿
估计仍由 FoundationPose 完成。

只打开头部相机、逐个报告 24 槽和检测台的占用与匹配质量：

```bash
./start.sh real-online-depth-check \
  --config ~/usb_cycle_real/hardware.run.json \
  --output-dir ~/usb_cycle_real/capture.depth_check.v1 \
  --save ~/usb_cycle_real/depth_check.v1.json
```

重分析已保存的 RGB-D，不连接机械臂、相机或位姿服务：

```bash
./start.sh real-online-depth-check \
  --config ~/usb_cycle_real/hardware.run.json \
  --capture ~/usb_cycle_real/capture.depth_check.v1 \
  --save ~/usb_cycle_real/depth_check.saved.v1.json
```

`--capture` 只允许用于 `depth-check`。保存帧保留原时间戳，
结果标记 `offline_reanalysis: true`，不能作为实时任务或库存验收。
实时检查仍受原捕获时效限制。输出包含每槽有效深度比例、匹配方法、
内点数量、模型覆盖率、RMSE 和局部配准位移，不会自动更新验收声明。

抓取目标为 `T_world_usb @ T_usb_controller_tcp`，放置目标由当前料盘位姿
乘以原 CAD 槽位变换得到。接近高度使用原策略的标称净空，并随目标高度
变化，并沿当前夹具的向上法向接近和撤离；原固定通行点由按当前布局检查
的路径替代，停车位仍为已验收固定姿态。
模型 FK 与控制器 TCP 不一致、目标超出运动范围、IK 无解、路径碰撞、
规划后起始关节变化、非运动臂移动或执行反馈超时都会拒绝或停止。
夹爪仍只有张开和夹紧两个动作。释放后的目标代理只用于撤手路径检查，
最终落座成功仍要求独立视觉验证。

后续观测发现料盘移动会中止任务；运动段中持续监控力与关节反馈，
不进行连续视觉重定位。允许的是启动时在角色范围内重新摆放并定位，
不支持机械臂正在运动时自动追随被移动的料盘。修改模式或代码后需重新绑定
部署，绑定命令不会覆盖旧记录；以新路径保存并通过 `--deployment` 指定。

下面的标记和空参考步骤仅用于可选的旧 `rgbd_foundationpose` 模式。

- 给 `source`、`output`、`detector` 各安装一个唯一标记。
  填写标记字典、ID、实际边长以及 `T_marker_fixture`。
  标记不能随夹爪或 USB 移动。
- 对两个料盘各填写 12 个 `T_fixture_usb_target`：
  它们表示 USB 在该槽位正确落座时的 CAD 原点姿态，而不是槽孔嘴的位置。
  检测台使用 `online_backend.T_detector_usb_target`。
- 在实际头部图像中测量每个源槽、输出槽和检测台的 `roi_xyxy`。
  区域要覆盖 USB 的可观测前景，同时避免相邻物体、夹爪和标记。
- 复制灯态配置到仓库外，校准实际分辨率、ROI 和实拍参考图，
  修改运行配置的 `detector.event_config`。
- 启动本工位已有的 FoundationPose 服务。其 `/estimate` 接口与
  SLA `examples/realman/usb_pose_server.py` 兼容，接收 RGB、米制深度、
  内参及物体掩码的 NPZ。原生适配器自己根据空参考提取前景掩码，
  不要求 SAM3 自动选择物体。
- `/health` 必须返回 `status: ok`、`backend: sam3_foundationpose`、
  对象集合 `usb/tray` 和实际 `models`。将 `models` 以
  `json.dumps(models, sort_keys=True, separators=(",", ":"), allow_nan=False)`
  编码后取 SHA-256，填写 `foundationpose_models_sha256`。
  该值绑定实际 CAD 模型；服务未启动或模型不同会拒绝执行。

本机已有的服务启动入口如下；在独立终端保持运行。它加载 CUDA 模型，
不连接机械臂或相机：

```bash
PYTHONDONTWRITEBYTECODE=1 \
  bash /data/ym/hongzhi/Spatial-Forcing/SLA/scripts/serve_usb_pose.sh
```

可直接读取服务返回的模型哈希，不连接机械臂或相机：

```bash
./start.sh real-online-service-check \
  --config ~/usb_cycle_real/hardware.run.json
```

清空两个料盘和检测台，确认相机、夹具、标记和机器人停车位均固定后采集：

```bash
./start.sh real-online-empty-reference \
  --config ~/usb_cycle_real/hardware.run.json \
  --save ~/usb_cycle_real/empty_reference.npz
```

把返回的路径和 SHA-256 填入 `empty_reference`、
`empty_reference_sha256`。采集本身不验证场景为空，也不自动批准参考；
需要现场确认。这份 NPZ 保留实际 BGR、深度、内参、相机序列号和夹具位姿。

恢复 12 颗 USB 后只读检查：

```bash
./start.sh real-online-observe \
  --config ~/usb_cycle_real/hardware.run.json \
  --usb-id usb_0
```

只有明确的有效深度空槽证据才被视为空；模糊区域不计为空。
未选中的库存对象使用已注册槽位的姿态先验，标记 `pose_measured: false`。
实际取料、抬升、落座验证要求对当前目标进行独立 CAD/深度配准；
不会使用姿态先验替代成功判据。检测台初始有 USB 时，还须提供其
`initial_detector_usb_id`，不能从外观相同的 USB 中猜身份。
省略 `--usb-id` 可先检查库存；指定它时也会对该物体执行独立姿态拟合。

## 完整场景 HTTP 服务

当原生视觉不适用时，将 `scene.kind` 设为 `http`，并配置服务 `url`。
该 URL 是 `/observe` 场景服务，不能直接填写 FoundationPose 的 `/estimate`。

客户端 POST `/observe`，内容为 `application/octet-stream` NPZ：

- `capture_id`：必须原样回传的请求标识；
- `context`：JSON，包括当前 USB ID、预期位置、是否要求配准当前物体、
  以及持物时按机械臂反馈预测的 ROI 选择中心；
- 各路 `<camera>_bgr`、`<camera>_depth`、`<camera>_metadata`。
  metadata 包含采集 Unix 时间、实际内参、深度尺度和畸变参数。
  只有头部深度默认对齐颜色，其他相机必须按各自配置处理。

服务返回 JSON：

```json
{
  "schema": "usb_workcell_observation_v1",
  "capture_id": "与请求相同",
  "frame": "world",
  "frame_id": "实际相机帧标识",
  "captured_at_unix_s": 0.0,
  "fixtures": {
    "source": {
      "observed": true,
      "confidence": 1.0,
      "T_world_fixture": [],
      "slots": [{
        "slot": [0, 0],
        "observed": true,
        "confidence": 1.0,
        "T_world_usb_target": [],
        "occupant": "usb_0"
      }]
    },
    "output": {},
    "detector": {
      "observed": true,
      "confidence": 1.0,
      "T_world_fixture": [],
      "occupant": null
    }
  },
  "objects": [{
    "id": "usb_0",
    "slot": [0, 0],
    "location": "source",
    "observed": true,
    "confidence": 1.0,
    "T_world_usb": [],
    "pose_measured": true
  }],
  "lamp": {"state": "off", "visible": true}
}
```

上面仅展示字段；实际矩阵必须是有效 4×4 SE(3)，两个料盘必须各有完整
12 槽，`objects` 必须有全部 12 个唯一 USB。
位置枚举是 `source/output/detector/source_arm/destination_arm`。
`occupant: null` 必须代表已观测到空，遮挡时应拒绝请求。
服务不能把 context 中的预期位置或预测姿态当作观测结果。
客户端拒绝陈旧帧、重复帧、未来时间、低置信度、库存丢失、重复物体、
身份与占用不一致的响应。相机与服务的 Unix 时间必须一致。

## 力的使用范围

`real-infer` 在启动、普通移动、抓取下降、夹持确认和局部回退阶段不读取
六维力，也不使用力或力矩超限停止。位置容差、关节限位、碰撞检查、夹爪
反馈超时、控制器通信和反馈超时保护保持不变。

六维力只在 `bundle_insert()` 开始时建立一次零偏，并在 bundle 插入阶段
用于接触判断、搜索和力位混合控制。竖直 `ΔFz` 可以驱动 bundle 状态，
但不会触发保护停止；横向力、竖直力或力矩出现大幅值也不会仅凭力传感器
中止插入。bundle 仍受路径边界、插入深度、超时、卡滞、夹爪开度、非活动臂
位移和控制器命令错误检查约束。部署验收不再包含独立的 `force_stop` 项目。

## 实测证据与首次试验

`online_backend.acceptance` 分别记录：

| 项目 | 实机证据 |
|---|---|
| `calibration` | 基座、相机、工具和实际抓取点误差 |
| `gripper_mapping` | 两臂张开/夹紧命令、实际夹持与释放、对应反馈范围 |
| `backend_trial` | 真机实际任务记录和输出独立校验结果 |

预检不要求 `scene_observation`、`motion_envelope` 或
`detector.event_config.live_ROI_validated`。这只删除离线验收阻塞，
不跳过执行时的场景观测、目标边界、路径检查或灯态事件。

除已绑定且经操作者确认的同工位夹爪历史复用外，
每项填 `accepted: true`、实际证据 JSON 的路径及 SHA-256。
证据必须使用 `usb_physical_acceptance_v1` schema，包含
`physical: true`、与运行配置一致的 `arm_endpoints`、`camera_serials`，
`measurement_scope_sha256`，以及 `checks.<项目>.passed: true` 和非空
的 `measurements`。完成配置和测量后，用以下命令读取对应范围哈希：

```bash
./start.sh real-online-evidence-scope \
  --config ~/usb_cycle_real/hardware.run.json
```

范围哈希包含机械臂和相机参数、在线运动与感知配置、外部参考文件和真机代码，
不包含控制授权和验收声明本身。因此只开启已授权控制不会使测量记录失效；
修改停车位、抓取变换、视觉配置或执行代码后，旧实测记录会被拒绝。
这些声明只能在现场测量通过后填写；模拟设备结果不满足这个 schema 的物理含义。

当前工位启动时使用 5 N 的补偿力绝对上限。启动后仍先记录每臂偏置，
运行监测使用偏置后的 10 N 力和 1 N·m 扭矩阈值。提高启动上限会允许
不超过该值的初始接触通过，现场需先确认两臂没有夹物或接触夹具。
停车及运动目标使用 5 mm 位置容差和 0.1 rad 姿态容差。

首次任务试验允许使用 `--commissioning`。它豁免 `backend_trial`；
使用有效的 `calibrated_rgbd` 导入时，可直接以来源绑定的现有标定作为
首次试验依据，无需先补一份新的标定验收 JSON 或修改历史验收标志。
正式执行仍要求实际标定验收证据。夹爪要求可由前述有效历史复用满足；
停止验收及控制授权在首次试验中仍全部保留。
任务结束也不会自动更新任何验收标志。

`gripper_mapping` 是保留的验收字段名称；在 `open_close` 模式下，
它只记录上述两个动作的实测结果，不要求连续角度映射表。

完成测量、明确授权后绑定部署：

```bash
./start.sh real-online-bind \
  --config ~/usb_cycle_real/hardware.run.json \
  --package simulation/usb_cycle/policy/20261209_plan

./start.sh real-online-check \
  --config ~/usb_cycle_real/hardware.run.json \
  --commissioning
```

`check` 会一次列出各项缺失字段的完整 JSON 路径。一个空矩阵不会阻止
后续槽位、灯态配置、依赖和参考文件检查。阻塞条数是检查项数，不是现场
工作步骤数；原来隐藏的缺项展开后，条数可能增加。
可以在补齐测量前保存离线检查结果：

```bash
./start.sh real-online-check \
  --config ~/usb_cycle_real/hardware.run.json \
  --commissioning \
  --save ~/usb_cycle_real/preflight.measurements.json
```

即使检查未通过，也会保存报告并返回非零状态。`--save` 要求目标文件不存在，
不会覆盖配置、旧报告或证据。该命令不连接设备或现场服务。
`--commissioning` 的标定复用规则见上文；它不生成物理测量数据，
也不会把已有标定或运动候选自动标为实机验收通过。
缺少空深度参考或其他资源时，应先完成采集，再生成证据范围哈希和部署绑定；
单独运行 `bind` 不能解决缺失测量。

只有 `ready_to_execute: true` 才会连接设备。首次执行：

```bash
./start.sh real-infer \
  --config ~/usb_cycle_real/hardware.run.json \
  --package simulation/usb_cycle/policy/20261209_plan \
  --commissioning \
  --execute
```

不带 `--execute` 的 `real-infer` 只做离线检查。正式执行省略 `--commissioning`，
因此要求 `backend_trial` 也通过。
运行配置、代码、策略、灯态参考或验收证据改变后必须重新绑定。
绑定文件不自动覆盖；可用 `--deployment` 指定新的版本，并在检查和运行时
传入同一文件。

## 录制头部相机演示视频

给 `real-infer` 执行命令加上 `--record-demo` 即可同步录制。默认关闭。
录像从相机预热完成后开始，覆盖本次工作流。正常结束、任务失败或按
`Ctrl+C` 时，程序先关闭硬件，再结束录像。仅做离线预检时不会录像。

视频默认保存在项目根目录的 `demos/head_demo_<UTC 时间戳>.mp4`。
可用 `--demo-dir` 单独指定录像目录。`--output-dir` 仍指定任务日志目录。
`run.json` 中的 `head_demo`
记录文件路径、送入编码器的帧数、首末帧采集时间和录制错误。

后台线程每秒最多采样 10 次头部相机的彩色缓存，保留原始分辨率，不叠加
监控标记。低优先级 FFmpeg 进程使用 `libx264` 编码。编码变慢时跳过旧帧，
播放时间按实际送帧时间记录。可用空间低于 1 GiB 或编码失败时停止录制，
推理继续运行。

## 停止与证据

后台监测独立于图执行和视觉 HTTP 请求；关节越界、控制器状态异常、
夹爪状态异常或反馈超时后拒绝后续动作并尝试停止两臂。
普通移动不读取六维力；bundle 插入阶段缺少所需力数据时由插入控制器拒绝。
它受 Python、SDK 和网络响应时间限制，不是安全认证的实时停止系统；
现场急停和控制器本身的保护必须保持有效。

交接要求插入前新鲜可见 OFF、随后稳定 GREEN、USB 落座、源夹爪打开和
源臂回到已验收停车位。4 秒交接期限从插入及退出后开始。
灯态和占用证据不得超过 250 ms。
落座验证保持 0.5 mm XY、0.6 mm Z、3°，线速度不超过 4 mm/s、
角速度不超过 0.15 rad/s；检测台和输出的持续时间分别至少 0.8 s、1.5 s。
当前目标的独立视觉配准采样间隔必须不超过 0.5 s。
如果视觉服务达不到所需精度或时延，应改善感知后再验收，不能放宽判据。

每次运行默认在外部配置同目录的 `usb_real_runs/<UTC时间>/` 创建新目录：
官方图 trace、逐条写入的 `evidence.jsonl`、最终 `run.json`。
失败、中断和初始化失败都保留结果；输出验证失败不会记为成功。
整个批次以当前完整库存已全部在对应输出槽作为结束条件。

## 离线回归

在已配置 GaP 运行环境后执行：

```bash
PYTHONDONTWRITEBYTECODE=1 \
  ~/.local/share/bimanual-dexterous-tasks/gap-venv/bin/python -B \
  -m unittest discover -s tests -v
```

测试使用模拟机械臂和独立对象状态，运行实际冻结工作流，
不打开机械臂、相机或现场服务。测试与临时 trace 写入系统临时目录并自动删除。
