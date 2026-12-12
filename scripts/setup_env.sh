#!/usr/bin/env bash
# Create or refresh the host-local Python environment for this workspace.
# Installs the locked analysis stack plus the real-arm SDK and RealSense
# bindings, then verifies every runtime import used by start.sh commands.
#
# Regenerate requirements/lock-py310.txt after dependency changes with:
#   uv pip compile pyproject.toml requirements/real.txt --extra analysis \
#     --constraint requirements/constraints.txt --python-version 3.10 \
#     --python-platform linux --no-header -o requirements/lock-py310.txt
set -euo pipefail

WORKSPACE_DIR="$(
  cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P
)"
readonly WORKSPACE_DIR
readonly VENV_DIR="${BDT_ENV_DIR:-${HOME}/.local/share/bimanual-dexterous-tasks/analysis-venv}"
readonly LOCK_FILE="${WORKSPACE_DIR}/requirements/lock-py310.txt"
readonly ENV_FILE="${WORKSPACE_DIR}/configs/env.local.sh"
readonly SETUP_PYTHON="${BDT_SETUP_PYTHON:-python3}"

if [[ ! -f "$LOCK_FILE" ]]; then
  printf '缺少依赖锁文件：%s\n' "$LOCK_FILE" >&2
  exit 1
fi

# Prefer uv for fast, reproducible installs; fall back to venv + pip.
if [[ ! -x "${VENV_DIR}/bin/python" ]]; then
  if command -v uv > /dev/null 2>&1; then
    if [[ -n "${BDT_SETUP_PYTHON:-}" ]]; then
      uv venv --python "$BDT_SETUP_PYTHON" "$VENV_DIR"
    else
      uv venv --python "${BDT_PYTHON_VERSION:-3.10}" "$VENV_DIR"
    fi
  else
    "$SETUP_PYTHON" -c 'import sys; raise SystemExit(sys.version_info < (3, 10))' || {
      printf '需要 Python >= 3.10，或用 BDT_SETUP_PYTHON 指定解释器。\n' >&2
      exit 1
    }
    "$SETUP_PYTHON" -m venv "$VENV_DIR"
  fi
  # Install pip only for the non-uv fallback.
  [[ -x "${VENV_DIR}/bin/pip" ]] || "$VENV_DIR/bin/python" -m ensurepip
fi

if command -v uv > /dev/null 2>&1; then
  uv pip install --python "${VENV_DIR}/bin/python" -r "$LOCK_FILE"
  uv pip install --python "${VENV_DIR}/bin/python" --no-deps -e "$WORKSPACE_DIR"
else
  "${VENV_DIR}/bin/python" -m pip install -r "$LOCK_FILE"
  "${VENV_DIR}/bin/python" -m pip install --no-deps -e "$WORKSPACE_DIR"
fi

"${VENV_DIR}/bin/python" - <<'PY'
import importlib
import importlib.metadata
import sys

required = (
    "numpy", "scipy", "cv2", "pyarrow", "mujoco", "glfw", "OpenGL",
    "absl", "trimesh", "matplotlib", "Robotic_Arm", "pyrealsense2",
)
missing = []
for name in required:
    try:
        importlib.import_module(name)
    except Exception as exc:  # noqa: BLE001 - report any import failure
        missing.append(f"{name}: {exc}")
if missing:
    print("环境校验失败：", file=sys.stderr)
    for item in missing:
        print("  " + item, file=sys.stderr)
    raise SystemExit(1)

versions = {
    dist: importlib.metadata.version(dist)
    for dist in ("mujoco", "numpy", "scipy", "opencv-python", "pyarrow",
                 "Robotic-Arm", "pyrealsense2")
}
print("解释器：", sys.executable)
print("版本：", ", ".join(f"{k}={v}" for k, v in versions.items()))
PY

if [[ ! -f "$ENV_FILE" ]]; then
  cat > "$ENV_FILE" <<EOF
# Machine-local interpreter paths for this workspace.
# start.sh sources this file automatically when it exists. The guards keep the
# file inert on other hosts that share this workspace over the network.
_BDT_VENV="${VENV_DIR}"
if [[ -x "\${_BDT_VENV}/bin/python" ]]; then
  export BDT_ANALYSIS_PYTHON="\${BDT_ANALYSIS_PYTHON:-\${_BDT_VENV}/bin/python}"
  export BDT_VIEWER_PYTHON="\${BDT_VIEWER_PYTHON:-\${BDT_ANALYSIS_PYTHON}}"
  _BDT_GAP="\${HOME}/.local/share/bimanual-dexterous-tasks/gap-venv/bin/python"
  if [[ -x "\$_BDT_GAP" ]]; then
    export BDT_GAP_PYTHON="\${BDT_GAP_PYTHON:-\${_BDT_GAP}}"
  else
    export BDT_GAP_PYTHON="\${BDT_GAP_PYTHON:-\${BDT_ANALYSIS_PYTHON}}"
  fi
  unset _BDT_GAP
fi
unset _BDT_VENV
EOF
  printf '已写入本机解释器配置：%s\n' "$ENV_FILE"
else
  printf '保留已有的本机解释器配置：%s\n' "$ENV_FILE"
fi

printf '环境已就绪：%s\n' "$VENV_DIR"
printf '验证：./start.sh check\n'
