#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

DEFAULT_ENV_NAME="object-detect-env"
ENV_TYPE="venv"
RUNTIME="gpu"
CONDA_ENV_NAME="${CONDA_ENV_NAME:-$DEFAULT_ENV_NAME}"
VENV_DIR="${VENV_DIR:-$DEFAULT_ENV_NAME}"
PYTHON_VERSION="${PYTHON_VERSION:-3.10}"
PYTHON_CMD="${PYTHON_CMD:-}"

usage() {
  cat <<'HELP'
Usage:
  ./setup.sh [venv|conda] [gpu|cpu]

Examples:
  ./setup.sh venv gpu
  ./setup.sh conda cpu
  ./setup.sh --env conda --runtime gpu --conda-env object-detect-env

Options:
  -e, --env <venv|conda>       Environment type (default: venv)
  -r, --runtime <gpu|cpu>      Runtime package variant (default: gpu)
  -n, --conda-env <name>       Conda environment name (default: object-detect-env)
  -v, --venv-dir <path>        venv directory path (default: object-detect-env)
  -p, --python-version <ver>   Python version for conda env (default: 3.10)
      --python-cmd <cmd>       Python command for venv creation (python3/python)
  -h, --help                   Show help and exit

Environment variables:
  CONDA_ENV_NAME, VENV_DIR, PYTHON_VERSION, PYTHON_CMD
HELP
}

log_info() {
  echo "[INFO] $*"
}

die() {
  echo "[ERROR] $*" >&2
  exit 1
}

has_cmd() {
  command -v "$1" >/dev/null 2>&1
}

parse_args() {
  local positional=()

  while [[ $# -gt 0 ]]; do
    case "$1" in
      -h|--help)
        usage
        exit 0
        ;;
      -e|--env)
        [[ $# -ge 2 ]] || die "Missing value for $1"
        ENV_TYPE="$2"
        shift 2
        ;;
      -r|--runtime)
        [[ $# -ge 2 ]] || die "Missing value for $1"
        RUNTIME="$2"
        shift 2
        ;;
      -n|--conda-env)
        [[ $# -ge 2 ]] || die "Missing value for $1"
        CONDA_ENV_NAME="$2"
        shift 2
        ;;
      -v|--venv-dir)
        [[ $# -ge 2 ]] || die "Missing value for $1"
        VENV_DIR="$2"
        shift 2
        ;;
      -p|--python-version)
        [[ $# -ge 2 ]] || die "Missing value for $1"
        PYTHON_VERSION="$2"
        shift 2
        ;;
      --python-cmd)
        [[ $# -ge 2 ]] || die "Missing value for $1"
        PYTHON_CMD="$2"
        shift 2
        ;;
      --)
        shift
        positional+=("$@")
        break
        ;;
      -*)
        die "Unknown option: $1"
        ;;
      *)
        positional+=("$1")
        shift
        ;;
    esac
  done

  if [[ ${#positional[@]} -gt 0 ]]; then
    ENV_TYPE="${positional[0]}"
  fi
  if [[ ${#positional[@]} -gt 1 ]]; then
    RUNTIME="${positional[1]}"
  fi
  if [[ ${#positional[@]} -gt 2 ]]; then
    die "Too many positional arguments."
  fi
}

validate_args() {
  [[ "$ENV_TYPE" == "venv" || "$ENV_TYPE" == "conda" ]] || die "Invalid env type: $ENV_TYPE"
  [[ "$RUNTIME" == "gpu" || "$RUNTIME" == "cpu" ]] || die "Invalid runtime: $RUNTIME"
  [[ -f requirements.txt ]] || die "requirements.txt not found in $ROOT_DIR"
}

resolve_python_cmd() {
  if [[ -n "$PYTHON_CMD" ]]; then
    has_cmd "$PYTHON_CMD" || die "PYTHON_CMD '$PYTHON_CMD' not found in PATH"
    echo "$PYTHON_CMD"
    return
  fi

  if has_cmd python3; then
    echo "python3"
  elif has_cmd python; then
    echo "python"
  else
    die "python3/python not found in PATH"
  fi
}

pip_install() {
  local python_exe="$1"
  shift
  "$python_exe" -m pip install "$@"
}

set_runtime_variant_python() {
  local python_exe="$1"

  if [[ "$RUNTIME" == "cpu" ]]; then
    log_info "Configuring CPU runtime (onnxruntime)"
    "$python_exe" -m pip uninstall -y onnxruntime-gpu >/dev/null 2>&1 || true
    pip_install "$python_exe" --upgrade onnxruntime
  else
    log_info "Configuring GPU runtime (onnxruntime-gpu)"
    "$python_exe" -m pip uninstall -y onnxruntime >/dev/null 2>&1 || true
    pip_install "$python_exe" --upgrade onnxruntime-gpu
  fi
}

install_common_python_packages() {
  local python_exe="$1"
  pip_install "$python_exe" --upgrade pip setuptools wheel
  pip_install "$python_exe" -r requirements.txt
}

setup_venv() {
  local python_cmd
  local venv_python

  python_cmd="$(resolve_python_cmd)"
  log_info "Using Python command: $python_cmd"

  if [[ -f "$VENV_DIR/pyvenv.cfg" ]]; then
    log_info "Reusing venv: $VENV_DIR"
  else
    log_info "Creating venv: $VENV_DIR"
    "$python_cmd" -m venv "$VENV_DIR"
  fi

  venv_python="$VENV_DIR/bin/python"
  [[ -x "$venv_python" ]] || die "Python executable not found at '$venv_python'"

  install_common_python_packages "$venv_python"
  set_runtime_variant_python "$venv_python"

  echo "[DONE] Environment ready (venv)."
  echo "Activate with: source $VENV_DIR/bin/activate"
}

setup_conda() {
  has_cmd conda || die "conda not found in PATH"

  if conda run -n "$CONDA_ENV_NAME" python -V >/dev/null 2>&1; then
    log_info "Reusing conda env: $CONDA_ENV_NAME"
  else
    log_info "Creating conda env: $CONDA_ENV_NAME (python=$PYTHON_VERSION)"
    conda create -n "$CONDA_ENV_NAME" "python=$PYTHON_VERSION" -y
  fi

  conda run -n "$CONDA_ENV_NAME" python -m pip install --upgrade pip setuptools wheel
  conda run -n "$CONDA_ENV_NAME" python -m pip install -r requirements.txt

  if [[ "$RUNTIME" == "cpu" ]]; then
    log_info "Configuring CPU runtime (onnxruntime)"
    conda run -n "$CONDA_ENV_NAME" python -m pip uninstall -y onnxruntime-gpu >/dev/null 2>&1 || true
    conda run -n "$CONDA_ENV_NAME" python -m pip install --upgrade onnxruntime
  else
    log_info "Configuring GPU runtime (onnxruntime-gpu)"
    conda run -n "$CONDA_ENV_NAME" python -m pip uninstall -y onnxruntime >/dev/null 2>&1 || true
    conda run -n "$CONDA_ENV_NAME" python -m pip install --upgrade onnxruntime-gpu
  fi

  echo "[DONE] Environment ready (conda)."
  echo "Activate with: conda activate $CONDA_ENV_NAME"
}

main() {
  parse_args "$@"
  validate_args

  if [[ "$ENV_TYPE" == "venv" ]]; then
    setup_venv
  else
    setup_conda
  fi
}

main "$@"
