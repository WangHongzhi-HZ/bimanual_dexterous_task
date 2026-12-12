# Bimanual Dexterous Tasks 文档索引

- [CLI 参考](cli_reference.md)：当前 start.sh 命令及参数示例。
- [资产查看](asset_viewer.md)：查看器环境、模型选择与 geom 分组。
- [物理转运与真机验收](physical_transfer_acceptance.md)：物理基线和硬件边界。
- [12 槽真机执行](real_online_execution.md)：部署绑定、实时场景、实测配置与执行。
- [视觉闭环验收](visual_loop_acceptance.md)：RGB 灯态门控、GaP 执行图与独立审计。
- [原始候选动作比较](action_comparison_v13/)：COPY_MANIFEST 保护的原始文档。

当前任务数据保存在 calibration/、replay/、simulation/；
程序代码直接位于项目根目录下的各功能目录，统一通过 start.sh 启动。
正式真机回归测试保存在 tests/；临时验证数据写入系统临时目录。
