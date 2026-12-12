#!/usr/bin/env bash
# 本工作区统一入口；可从任意目录运行。
set -euo pipefail

WORKSPACE_DIR="$(
  cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P
)"
readonly WORKSPACE_DIR
# Optional host-local interpreter overrides; this file is machine specific and
# is not part of the shared workspace. See scripts/setup_env.sh.
BDT_ENV_FILE="${BDT_ENV_FILE:-${WORKSPACE_DIR}/configs/env.local.sh}"
if [[ -f "$BDT_ENV_FILE" ]]; then
  # shellcheck disable=SC1090
  source "$BDT_ENV_FILE"
fi
unset BDT_ENV_FILE
# MuJoCo defaults to GLFW, which needs an X display. When launched from a
# headless shell, select the local NVIDIA display so simulation rendering
# still uses the GPU instead of falling back to software.
if [[ -z "${DISPLAY:-}" && -S /tmp/.X11-unix/X0 ]]; then
  export DISPLAY=:0
fi
if [[ -z "${XAUTHORITY:-}" && -f "${HOME}/.Xauthority" ]]; then
  export XAUTHORITY="${HOME}/.Xauthority"
fi
export MUJOCO_GL="${MUJOCO_GL:-glfw}"
export __GLX_VENDOR_LIBRARY_NAME="${__GLX_VENDOR_LIBRARY_NAME:-nvidia}"
readonly DEFAULT_ANALYSIS_PYTHON=/home/ym-gpu-3/miniforge3/bin/python
ANALYSIS_PYTHON="${BDT_ANALYSIS_PYTHON:-${USB_TRAY_ANALYSIS_PYTHON:-${DEFAULT_ANALYSIS_PYTHON}}}"
readonly ANALYSIS_PYTHON
readonly DEFAULT_VIEWER_PYTHON="/home/ym-gpu-3/.local/share/""\
usb-tray-viewer/venv/bin/python"
readonly CAPTURE_REPLAY_DIR="${WORKSPACE_DIR}/replay/20261118_143128"
readonly VIEWER_PYTHON="${BDT_VIEWER_PYTHON:-${USB_TRAY_VIEWER_PYTHON:-${DEFAULT_VIEWER_PYTHON}}}"
readonly DEFAULT_GAP_PYTHON="${HOME}/.local/share/"\
"bimanual-dexterous-tasks/gap-venv/bin/python"
readonly GAP_PYTHON="${BDT_GAP_PYTHON:-${DEFAULT_GAP_PYTHON}}"
# Print the compatible command catalog and common usage examples.
help_text() {
  cat << 'USAGE'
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
  rehearse-report             查看该图版本的训练、留出和整批覆盖率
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
  real-online-import-calibration  复用已有标定、CAD、夹具布局和读数映射
  real-online-enable-registration  启用料盘实时定位和整条路径检查
  real-online-localize         只读定位当前料盘并重投影槽位
  real-online-layout-check     只读检查当前布局与整批目标可达性
  real-online-depth-check      只读逐槽检查深度和 USB CAD 点云占用
  real-online-bind             绑定冻结策略、运行配置和真机代码
  real-online-check            离线检查部署绑定、实测证据和执行条件
  real-online-observe          只读 RGB-D 场景和库存检查
  real-online-empty-reference  只读采集现场空工作区深度参考
  real-online-teach            只读记录手动摆放的机械臂 TCP
  real-online-service-check    只读检查位姿服务和 CAD 模型哈希
  real-online-evidence-scope   离线计算实测验收对应的配置和代码哈希
  real-monitor                 实时显示任务进度并标注腕部目标孔，只读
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
  --workers 2                 explore/rehearse-run 并行仿真进程数，支持 1–4
  --resume                    explore-run 从已保存的结果继续
  --workflow PATH             gap-run/rehearse-run 执行指定图版本
  --split heldout             rehearse-run 冻结后执行独立留出场景

示例：
  ./start.sh replay
  ./start.sh replay right --camera head
  ./start.sh assets --show-cameras
  ./start.sh capture usb_candidate --speed 0.5
  ./start.sh --dry-run simulate usb

回放窗口：空格暂停/继续，R 从头播放。
--dry-run 仅打印实际命令，不打开窗口、不重算或改写输出。
USAGE
}

# Print argv during a dry run, or replace the launcher with the command.
# Arguments: interpreter followed by its complete argument vector.
run_command() {
  if "$dry_run"; then
    printf '%q ' "$@"
    printf '\n'
  else
    if [[ ! -x "$1" ]]; then
      err "Python 不可执行或不存在：$1"
      exit 1
    fi
    exec "$@"
  fi
}

# Run an analysis module after rejecting unexpected command arguments.
# Arguments: absolute module name followed by user supplied arguments.
run_no_args() {
  local module="$1"
  shift
  if (($#)); then
    err "${command_name} 不接受附加参数。"
    exit 2
  fi
  run_command "$ANALYSIS_PYTHON" -u -m "$module"
}

# Start both replay windows and clean up only jobs owned by this launcher.
# Arguments: common viewer options forwarded to both arm replays.
start_pair() {
  if "$dry_run"; then
    run_command "$ANALYSIS_PYTHON" -u -m \
      replay.replay_dataset_layout \
      --view --side left --renderer gpu --loop "$@"
    run_command "$ANALYSIS_PYTHON" -u -m \
      replay.replay_dataset_layout \
      --view --side right --renderer gpu --loop "$@"
    return
  fi
  if [[ ! -x "$ANALYSIS_PYTHON" ]]; then
    err "Python 不可执行或不存在：${ANALYSIS_PYTHON}"
    exit 1
  fi
  # Terminate only running jobs owned by this launcher, avoiding stale PIDs.
  cleanup_pair() {
    local active_job
    while IFS= read -r active_job; do
      kill "$active_job" 2> /dev/null || true
    done < <(jobs -pr)
  }
  trap cleanup_pair EXIT
  trap 'exit 130' INT
  trap 'exit 143' TERM
  "$ANALYSIS_PYTHON" -u -m replay.replay_dataset_layout \
    --view --side left --renderer gpu --loop "$@" &
  local left_job=$!
  "$ANALYSIS_PYTHON" -u -m replay.replay_dataset_layout \
    --view --side right --renderer gpu --loop "$@" &
  local right_job=$!
  wait "$left_job"
  wait "$right_job"
}

# Print an error to standard error.
err() {
  printf '%s\n' "$*" >&2
}

# Dispatch a compatible command after setting the workspace import path.
main() {
  local dry_run command_name raw_action raw_cycle_action vision_action
  local cycle_action detector_action bridge_action replay_side capture_source
  local track_side track_episode track_action simulation_kind lerobot_action
  local layout_action gap_action exploration_action policy_action
  local backend_action online_action
  local -a cycle_args simulation_args
  export PYTHONPATH="${WORKSPACE_DIR}${PYTHONPATH:+:${PYTHONPATH}}"
  export PYTHONDONTWRITEBYTECODE=1
  dry_run=false
  if [[ "${1:-}" == "--dry-run" ]]; then
    dry_run=true
    shift
  fi
  command_name="${1:-help}"
  if (($# > 0)); then shift; fi
  cd -- "$WORKSPACE_DIR"

  case "$command_name" in
    help | -h | --help)
      help_text
      ;;
    gap-check | gap-run | gap-cycle | gap-audit)
      gap_action="${command_name#gap-}"
      if [[ "$gap_action" == cycle ]]; then
        gap_action=view
      fi
      run_command "$GAP_PYTHON" -u -m simulation.gap_cycle \
        "$gap_action" "$@"
      ;;
    explore-check | explore-run | explore-report | explore-cycle)
      exploration_action="${command_name#explore-}"
      if [[ "$exploration_action" == cycle ]]; then
        exploration_action=view
      fi
      run_command "$GAP_PYTHON" -u -m simulation.explore_policy \
        "$exploration_action" "$@"
      ;;
    rehearse-check | rehearse-run | rehearse-report)
      exploration_action="${command_name#rehearse-}"
      run_command "$GAP_PYTHON" -u -m simulation.rehearse_graph \
        "$exploration_action" "$@"
      ;;
    policy-export | policy-check)
      policy_action="${command_name#policy-}"
      run_command "$GAP_PYTHON" -u -m sim2real.graph_policy \
        "$policy_action" "$@"
      ;;
    raw-prepare | raw-view | raw-video)
      raw_action="${command_name#raw-}"
      if [[ "$raw_action" == prepare ]]; then
        run_command "$ANALYSIS_PYTHON" -u -m \
          replay.prepare_raw_captures prepare "$@"
      else
        run_command "$ANALYSIS_PYTHON" -u -m \
          replay.prepare_raw_captures \
          "$raw_action" --renderer gpu "$@"
      fi
      ;;
    raw-cycle | raw-cycle-run | raw-cycle-audit)
      raw_cycle_action=run
      if [[ "$command_name" == raw-cycle ]]; then
        raw_cycle_action=view
      elif [[ "$command_name" == raw-cycle-audit ]]; then
        raw_cycle_action=audit
      fi
      run_command "$ANALYSIS_PYTHON" -u -m \
        evaluation.raw_layout_cycle "$raw_cycle_action" "$@"
      ;;
    vision-cycle | vision-run | vision-prepare)
      vision_action="${command_name#vision-}"
      if [[ "$vision_action" == cycle ]]; then
        vision_action=view
      fi
      run_command "$ANALYSIS_PYTHON" -u -m simulation.visual_cycle \
        "$vision_action" "$@"
      ;;
    vision-audit)
      run_command "$ANALYSIS_PYTHON" -u -m \
        evaluation.audit_visual_cycle "$@"
      ;;
    vision-report)
      run_no_args evaluation.report_visual_cycle "$@"
      ;;
    cycle | cycle-run | cycle-build | cycle-video)
      cycle_action=view
      cycle_args=()
      case "$command_name" in
        cycle)
          cycle_args+=(--renderer gpu --loop)
          ;;
        cycle-run)
          cycle_action=run
          ;;
        cycle-build)
          cycle_action=build
          ;;
        cycle-video)
          cycle_action=video
          cycle_args+=(--renderer gpu)
          ;;
      esac
      run_command "$ANALYSIS_PYTHON" -u -m simulation.usb_cycle \
        "$cycle_action" "${cycle_args[@]}" "$@"
      ;;
    cycle-audit)
      run_command "$ANALYSIS_PYTHON" -u -m \
        evaluation.audit_usb_cycle "$@"
      ;;
    detector-replay | detector-image)
      detector_action="${command_name#detector-}"
      run_command "$ANALYSIS_PYTHON" -u -m \
        perception.detector_vision "$detector_action" "$@"
      ;;
    real-infer)
      run_command "$GAP_PYTHON" -u -m sim2real.real_runtime run "$@"
      ;;
    real-monitor | task-monitor)
      run_command "$GAP_PYTHON" -u -m sim2real.monitor_server "$@"
      ;;
    real-online-init | real-online-bind | real-online-check | \
        real-online-observe | real-online-empty-reference | real-online-teach | \
        real-online-service-check | real-online-evidence-scope | \
        real-online-import-calibration | real-online-enable-registration | \
        real-online-localize | real-online-layout-check | \
        real-online-depth-check)
      online_action="${command_name#real-online-}"
      run_command "$GAP_PYTHON" -u -m sim2real.real_runtime \
        "$online_action" "$@"
      ;;
    real-camera-check)
      run_command "$ANALYSIS_PYTHON" -u -m sim2real.camera check "$@"
      ;;
    real-backend-check | real-run)
      backend_action=check
      if [[ "$command_name" == "real-run" ]]; then
        backend_action=run
      fi
      run_command "$GAP_PYTHON" -u -m sim2real.real_backend \
        "$backend_action" "$@"
      ;;
    real-import-calibration)
      run_command "$ANALYSIS_PYTHON" -u -m calibration.hardware "$@"
      ;;
    real-read-tools | real-align-tools)
      bridge_action="${command_name#real-}"
      bridge_action="${bridge_action%-tools}"
      run_command "$ANALYSIS_PYTHON" -u -m sim2real.tool_frames \
        "$bridge_action" "$@"
      ;;
    real-prepare | real-fit-frame | real-read-state)
      bridge_action=prepare
      if [[ "$command_name" == real-fit-frame ]]; then
        bridge_action=fit-frame
      elif [[ "$command_name" == real-read-state ]]; then
        bridge_action=read-state
      fi
      run_command "$ANALYSIS_PYTHON" -u -m sim2real.bridge \
        "$bridge_action" "$@"
      ;;
    replay | replay-left | replay-right)
      replay_side=both
      if [[ "$command_name" == replay-left ]]; then
        replay_side=left
      elif [[ "$command_name" == replay-right ]]; then
        replay_side=right
      elif [[ "${1:-}" == left || "${1:-}" == right || "${1:-}" == both ]]; then
        replay_side="$1"
        shift
      fi
      if [[ "$replay_side" == both ]]; then
        start_pair "$@"
      else
        run_command "$ANALYSIS_PYTHON" -u -m \
          replay.replay_dataset_layout \
          --view --side "$replay_side" --renderer gpu --loop "$@"
      fi
      ;;
    assets)
      run_command "$VIEWER_PYTHON" -u -m assets.viewer --renderer \
        gpu "$@"
      ;;
    capture | export-capture)
      capture_source=contacts
      case "${1:-}" in
        measured | simulated | baseline | contacts | contacts_baseline | usb_candidate | inherited_objects)
          capture_source="$1"
          shift
          ;;
      esac
      if [[ "$command_name" == export-capture ]]; then
        case "$capture_source" in
          measured | simulated | contacts | usb_candidate) ;;
          *)
            err "视频导出不支持轨迹：${capture_source}"
            exit 2
            ;;
        esac
        run_command "$ANALYSIS_PYTHON" -u -m \
          replay.render_capture_comparison \
          --source "$capture_source" "$@"
      else
        run_command "$VIEWER_PYTHON" -u -m replay.replay_capture \
          --source "$capture_source" --renderer gpu --loop "$@"
      fi
      ;;
    track | ik | compute-lerobot)
      track_side=left
      if [[ "${1:-}" == left || "${1:-}" == right ]]; then
        track_side="$1"
        shift
      fi
      track_episode=449
      if [[ "$track_side" == right ]]; then
        track_episode=689
      fi
      track_action=--view
      if [[ "$command_name" == ik ]]; then
        track_action=--ik
      elif [[ "$command_name" == compute-lerobot ]]; then
        track_action=--compute
      fi
      run_command "$ANALYSIS_PYTHON" -u -m replay.lerobot_replay \
        "$track_action" --side "$track_side" --episode "$track_episode" \
        --renderer gpu --loop "$@"
      ;;
    simulate)
      simulation_kind=tracking
      if [[ -n "${1:-}" && "${1:-}" != --* ]]; then
        simulation_kind="$1"
        shift
      fi
      simulation_args=(--compute)
      case "$simulation_kind" in
        tracking) ;;
        baseline)
          simulation_args+=(--controller position)
          ;;
        contacts)
          simulation_args+=(--physics-scope contacts)
          ;;
        usb)
          simulation_args+=(--physics-scope contacts --object-contacts tracked
            --usb-pose
            "${CAPTURE_REPLAY_DIR}/usb_initial_pose_constrained.json")
          ;;
        inherited)
          simulation_args+=(--physics-scope contacts --object-contacts inherited)
          ;;
        *)
          err "未知物理模式：${simulation_kind}"
          exit 2
          ;;
      esac
      run_command "$VIEWER_PYTHON" -u -m replay.replay_capture \
        "${simulation_args[@]}" "$@"
      ;;
    calibrate-head)
      run_command "$ANALYSIS_PYTHON" -u -m calibration.head_camera \
        "$@"
      ;;
    prepare-lerobot)
      lerobot_action=--prepare
      run_command "$ANALYSIS_PYTHON" -u -m replay.lerobot_replay \
        "$lerobot_action" "$@"
      ;;
    prepare-layout | export-layout | update-light)
      layout_action=--prepare
      if [[ "$command_name" == export-layout ]]; then
        layout_action=--render
      elif [[ "$command_name" == update-light ]]; then
        layout_action=--update-indicator
      fi
      run_command "$ANALYSIS_PYTHON" -u -m \
        replay.replay_dataset_layout "$layout_action" "$@"
      ;;
    prepare-capture)
      run_no_args replay.fit_capture_replay "$@"
      ;;
    recover-gripper)
      run_no_args replay.recover_gripper_commands "$@"
      ;;
    fit-usb)
      run_no_args replay.fit_usb_initial_pose "$@"
      ;;
    seat-usb)
      run_no_args replay.constrain_usb_initial_pose "$@"
      ;;
    fix-head-support)
      run_no_args calibration.head_mount_support "$@"
      ;;
    report-capture)
      run_no_args replay.analyze_capture_replay "$@"
      ;;
    report-lerobot)
      run_no_args replay.report_lerobot_validation "$@"
      ;;
    diagnose-grip)
      run_no_args replay.diagnose_usb_grip "$@"
      ;;
    check)
      if (($#)); then
        err "check 不接受附加参数。"
        exit 2
      fi
      if "$dry_run"; then
        printf '检查解释器：%s、%s；依赖、nvidia-smi 和 NVIDIA GLFW 上下文。\n' \
          "$ANALYSIS_PYTHON" "$VIEWER_PYTHON"
      else
        [[ -x "$ANALYSIS_PYTHON" && -x "$VIEWER_PYTHON" ]] || {
          err "解释器不存在，请检查本脚本开头的环境路径。"
          exit 1
        }
        nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
        "$ANALYSIS_PYTHON" - "$VIEWER_PYTHON" << 'PY'
import importlib.metadata
import subprocess
import sys
import numpy
import scipy
import cv2
import pyarrow
from assets import viewer
print("分析环境：", sys.executable, flush=True)
print("依赖：NumPy、SciPy、OpenCV、PyArrow 可用", flush=True)
subprocess.run([sys.argv[1], "-c",
                "import mujoco\n"
                "print('MuJoCo：', mujoco.__version__, flush=True)"],
               check=True)
try:
    import Robotic_Arm
    import pyrealsense2
except ImportError as exc:
    print("真机依赖（可选）：未安装：", exc, flush=True)
else:
    print("真机依赖：Robotic_Arm",
          importlib.metadata.version("Robotic-Arm"),
          "；pyrealsense2",
          importlib.metadata.version("pyrealsense2"), flush=True)
viewer.configure_renderer("gpu")
PY
      fi
      ;;
    *)
      printf '未知命令：%s\n运行 ./start.sh help 查看全部入口。\n' "$command_name" >&2
      exit 2
      ;;
  esac

}

main "$@"
