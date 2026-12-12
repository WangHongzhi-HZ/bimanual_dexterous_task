#!/usr/bin/env bash
# Enter the measured-state USB runtime; execution requires explicit options.
set -euo pipefail

PROJECT_DIR="$(
  cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P
)"
readonly PROJECT_DIR

# Explain the current startup capability and the forwarded policy options.
usage() {
  cat << 'USAGE'
用法：./start_real_inference.sh --config PATH [--package PATH]
       [--deployment PATH] [--commissioning] [--execute]

默认只做离线部署预检。--execute 还要求配置中的硬件授权、
实测证据和部署绑定全部通过；不会自动切换工具或修改验收状态。
--commissioning 仅允许首次试验缺少 backend_trial 验收记录。
配置、观测协议和现场流程见 docs/real_online_execution.md。
USAGE
}

# Forward options to the same runtime used by start.sh real-infer.
main() {
  if [[ "${1:-}" == -h || "${1:-}" == --help ]]; then
    usage
    return
  fi
  exec "${PROJECT_DIR}/start.sh" real-infer "$@"
}

main "$@"
