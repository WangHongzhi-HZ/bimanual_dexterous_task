#!/usr/bin/env bash
# Install the pinned external Graph-as-Policy runtime into its own venv.
# The runtime is installed --no-deps so its LIBERO/cuRobo/torch dependency set
# is not pulled in; the workspace analysis stack and MuJoCo 3.3.7 are reused.
#
# Source: https://github.com/graph-robots/graph-as-policy.git
# Revision: e572392cce48475d1ca4ba0f564d306e437a69cc
set -euo pipefail

WORKSPACE_DIR="$(
  cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P
)"
readonly WORKSPACE_DIR
readonly RUNTIME_REPO="https://github.com/graph-robots/graph-as-policy.git"
readonly RUNTIME_REV="e572392cce48475d1ca4ba0f564d306e437a69cc"
readonly RUNTIME_DIR="${BDT_GAP_RUNTIME_DIR:-${HOME}/.local/share/bimanual-dexterous-tasks/graph-as-policy-runtime}"
readonly GAP_VENV="${BDT_GAP_ENV_DIR:-${HOME}/.local/share/bimanual-dexterous-tasks/gap-venv}"
readonly LOCK_FILE="${WORKSPACE_DIR}/requirements/lock-py310.txt"
readonly GAP_DEPS="${WORKSPACE_DIR}/requirements/gap-runtime.txt"
readonly SETUP_PYTHON="${BDT_SETUP_PYTHON:-python3}"

if [[ ! -f "$LOCK_FILE" || ! -f "$GAP_DEPS" ]]; then
  printf '缺少依赖文件：%s 或 %s\n' "$LOCK_FILE" "$GAP_DEPS" >&2
  exit 1
fi

# Clone or verify the exact runtime revision, never a moving branch.
if [[ ! -d "${RUNTIME_DIR}/.git" ]]; then
  mkdir -p "$(dirname -- "$RUNTIME_DIR")"
  git clone "$RUNTIME_REPO" "$RUNTIME_DIR"
fi
origin="$(git -C "$RUNTIME_DIR" remote get-url origin)"
if [[ "$origin" != "$RUNTIME_REPO" ]]; then
  printf '运行时来源不匹配：%s（期望 %s）\n' "$origin" "$RUNTIME_REPO" >&2
  exit 1
fi
if [[ "$(git -C "$RUNTIME_DIR" rev-parse HEAD)" != "$RUNTIME_REV" ]]; then
  git -C "$RUNTIME_DIR" fetch --depth 1 origin "$RUNTIME_REV"
  git -C "$RUNTIME_DIR" checkout --detach "$RUNTIME_REV"
fi
if [[ -n "$(git -C "$RUNTIME_DIR" status --porcelain)" ]]; then
  printf '运行时工作区有未提交修改，拒绝覆盖：%s\n' "$RUNTIME_DIR" >&2
  exit 1
fi

# Create the venv with uv when available, else a >=3.10 system interpreter.
if [[ ! -x "${GAP_VENV}/bin/python" ]]; then
  if command -v uv > /dev/null 2>&1; then
    if [[ -n "${BDT_SETUP_PYTHON:-}" ]]; then
      uv venv --python "$BDT_SETUP_PYTHON" "$GAP_VENV"
    else
      uv venv --python "${BDT_PYTHON_VERSION:-3.10}" "$GAP_VENV"
    fi
  else
    "$SETUP_PYTHON" -c 'import sys; raise SystemExit(sys.version_info < (3, 10))' || {
      printf '需要 Python >= 3.10，或用 BDT_SETUP_PYTHON 指定解释器。\n' >&2
      exit 1
    }
    "$SETUP_PYTHON" -m venv "$GAP_VENV"
  fi
  [[ -x "${GAP_VENV}/bin/pip" ]] || "$GAP_VENV/bin/python" -m ensurepip
fi

if command -v uv > /dev/null 2>&1; then
  uv pip install --python "${GAP_VENV}/bin/python" -r "$LOCK_FILE"
  uv pip install --python "${GAP_VENV}/bin/python" -r "$GAP_DEPS"
  uv pip install --python "${GAP_VENV}/bin/python" --no-deps -e "$RUNTIME_DIR"
  uv pip install --python "${GAP_VENV}/bin/python" --no-deps -e "$RUNTIME_DIR/gap-core"
  uv pip install --python "${GAP_VENV}/bin/python" --no-deps -e "$WORKSPACE_DIR"
else
  "${GAP_VENV}/bin/python" -m pip install -r "$LOCK_FILE"
  "${GAP_VENV}/bin/python" -m pip install -r "$GAP_DEPS"
  "${GAP_VENV}/bin/python" -m pip install --no-deps -e "$RUNTIME_DIR"
  "${GAP_VENV}/bin/python" -m pip install --no-deps -e "$RUNTIME_DIR/gap-core"
  "${GAP_VENV}/bin/python" -m pip install --no-deps -e "$WORKSPACE_DIR"
fi

"${GAP_VENV}/bin/python" - <<'PY'
import importlib.metadata
import sys

import gap
import gap_core
import mujoco
from gap.runtime import executor, validate, workflow
from gap_core import tools

if gap.__version__ != "0.1.0.dev0":
    raise SystemExit(f"Unexpected gap version: {gap.__version__}")
if mujoco.__version__ != "3.3.7":
    raise SystemExit(f"Unexpected MuJoCo version: {mujoco.__version__}")
print("解释器：", sys.executable)
print("gap：", gap.__version__, executor.__file__)
print("gap_core：", gap_core.__version__, gap_core.__file__)
print("MuJoCo：", mujoco.__version__)
print("工具注册表：", tools.ToolRegistry.__name__)
print("msgpack：", importlib.metadata.version("msgpack"),
      "；msgpack-numpy：", importlib.metadata.version("msgpack-numpy"))
PY

printf 'GaP 运行时已就绪：%s\n' "$RUNTIME_DIR"
printf '独立环境：%s\n' "$GAP_VENV"
printf '验证：./start.sh gap-check\n'
