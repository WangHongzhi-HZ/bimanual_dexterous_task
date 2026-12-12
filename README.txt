USB 料盘仿真资产完整副本
保存日期：2026-11-05
来源：/data/chainpray/usb_tray_relative

本包包含 5 个仿真资产目录、4 个场景版本锁和 2 份场景来源说明。所有复制的源文件保持原内容。

目录与入口：
1. inputs/core_assets_candidate001_20261026/：基础核心装配、U3 USB 原始模型、官方 R2 机器人模型、相机定义。
   完整基础装配入口：source/usb_core_assets/model/training.xml
   使用本地相对网格路径的机器人入口：robot_R2/RM75-6FB.urdf
2. inputs/scene/：早期单料盘场景。
3. inputs/scene_marked_v2/：带标记的早期料盘场景。
4. inputs/scene_candidate001_u3_r2/：U3 USB 与官方 R2 机器人，细碰撞场景。
5. inputs/scene_candidate001_u3_r2_guard119/：对应的优化碰撞场景。
   以上 2—5 项的入口均为目录内 model.xml。请保留相邻 assets/meshes 及相对目录结构。

这是 MuJoCo/URDF 仿真源资产包，不是已转换的 Isaac USD 包。未包含训练数据、策略和预训练权重、Python 环境、第三方算法仓库。
版本锁与来源记录中的历史绝对路径保持原样，用于追溯；模型 XML 的外部文件引用已验证均能在包内解析。
官方原始 URDF 保留 package://RM75-6FB 路径；普通本地加载优先使用 robot_R2/RM75-6FB.urdf。

校验：
COPY_MANIFEST.json：433 个复制源文件的 SHA-256 与大小。
COPY_RECEIPT.json：最终目标目录的逐文件哈希校验回执。
VALIDATION.json：5 个 XML 模型均成功离线加载，记录 MuJoCo 版本与模型数量。此检查没有执行物理仿真或验证任务成功。
