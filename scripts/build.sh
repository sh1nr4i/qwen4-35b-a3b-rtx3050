#!/usr/bin/env bash
# Build the native Qwen4 CUDA engine (engines/tintero) and Python runtime dependencies.
# Usage:
#   ./scripts/build.sh                # build tintero + auto-setup .venv if jinja2/regex are missing
#   ./scripts/build.sh --venv         # force create/update .venv with jinja2/regex/numpy
#   ./scripts/build.sh --no-venv      # build C++/CUDA binary only
#   CUDA_ARCH=86-real ./scripts/build.sh
set -euo pipefail
. "$(dirname "$0")/common.sh"

SRC=${SRC:-$TINTERO_SRC}
BUILD=${BUILD:-$TINTERO_BUILD}
JOBS=${JOBS:-$(nproc 2>/dev/null || echo 6)}
CUDA_ARCH=${CUDA_ARCH:-native}
SETUP_VENV="auto"

for arg in "$@"; do
  case "$arg" in
    --venv) SETUP_VENV="1" ;;
    --no-venv) SETUP_VENV="0" ;;
    -h|--help)
      echo "Usage: $0 [--venv|--no-venv]"
      echo "Env: CUDA_ARCH=native|86-real|89-real  JOBS=$(nproc 2>/dev/null || echo 6)"
      exit 0
      ;;
    *)
      echo "Unknown argument: $arg (use --venv, --no-venv, or --help)" >&2
      exit 1
      ;;
  esac
done

for d in /usr/local/cuda/bin /opt/cuda/bin; do
  [ -d "$d" ] && export PATH="$d:$PATH"
done

if ! command -v nvcc >/dev/null 2>&1; then
  echo "ERROR: nvcc not found in PATH (/usr/local/cuda/bin or /opt/cuda/bin). Install CUDA Toolkit first." >&2
  exit 1
fi

GEN_ARGS=()
if command -v ninja >/dev/null 2>&1; then
  GEN_ARGS=( -G Ninja )
fi

cd "$SRC"
cmake -B "$BUILD" "${GEN_ARGS[@]}" \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES="$CUDA_ARCH"
cmake --build "$BUILD" --target tintero -j "$JOBS"
ls -lh "$BUILD/tintero"

if [ ! -x "$BUILD/tintero-vision" ]; then
  echo "NOTE: optional $BUILD/tintero-vision not built (launch.sh will run in text-only mode unless tintero-vision is present)."
fi

need_venv=0
if [ "$SETUP_VENV" = "1" ]; then
  need_venv=1
elif [ "$SETUP_VENV" = "auto" ] && [ ! -x "$QWEN4_REPO/.venv/bin/python" ]; then
  if ! python3 -c "import jinja2, regex" 2>/dev/null; then
    need_venv=1
  fi
fi

if [ "$need_venv" -eq 1 ]; then
  echo "Setting up Python virtual environment in $QWEN4_REPO/.venv ..."
  python3 -m venv "$QWEN4_REPO/.venv"
  "$QWEN4_REPO/.venv/bin/pip" install --upgrade pip
  "$QWEN4_REPO/.venv/bin/pip" install jinja2 regex numpy
fi
