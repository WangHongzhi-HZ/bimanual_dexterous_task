# 装配资产查看

统一入口会选择已有的轻量查看器环境，并定位仓库数据目录：

```bash
./start.sh assets
./start.sh assets --show-collisions
```

在仓库根目录也可以直接启动模块：

```bash
/home/ym-gpu-3/.local/share/usb-tray-viewer/venv/bin/python \
  -m assets.viewer --renderer gpu
```

模型入口为 `inputs/core_assets_candidate001_20261026/source/usb_core_assets/model/training.xml`。
查看器默认使用相机已校准的 `training_head_20261118.xml`；加 `--original-camera` 可查看原始模型。
程序由 `common.paths` 统一查找根目录，可通过 `BDT_ROOT`（兼容 `USB_TRAY_ROOT`） 指定复制后的数据目录。

进料盘、出料盘、检测工位及部分夹爪位于 MuJoCo geom group 3。
查看器默认启用全部分组；直接打开 XML 时需在 Group enable 中勾选 Geom 3，
或在窗口中按数字键 3。此入口只显示装配，不推进物理仿真。

其他 `model.xml` 属于独立场景版本，不会自动合并。
完整命令见 [CLI 参考](cli_reference.md)。
