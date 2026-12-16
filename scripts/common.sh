#!/usr/bin/env bash
# Shared portable paths for Qwen4-35B-A3B-Cyber on 6GB+ NVIDIA GPUs (tintero native CUDA engine).
_here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
QWEN4_REPO=$(cd "$_here/.." && pwd)
_caller_root="${QWEN4_ROOT:-}"
[ -f "$_here/local.sh" ] && . "$_here/local.sh"
[ -n "$_caller_root" ] && QWEN4_ROOT="$_caller_root"
QWEN4_ROOT=${QWEN4_ROOT:-$QWEN4_REPO/qwen4-data}
MODELS=${MODELS:-$QWEN4_ROOT/models}
TINTERO_SRC=${TINTERO_SRC:-$QWEN4_REPO/engines/tintero}
TINTERO_BUILD=${TINTERO_BUILD:-$TINTERO_SRC/build}
QUANT=${QUANT:-UD-Q3_K_XL}
if [ -z "${MODEL:-}" ]; then
  if [ -f "$MODELS/$QUANT/Qwen4-35B-A3B-$QUANT-00001-of-00002.gguf" ]; then
    MODEL="$MODELS/$QUANT/Qwen4-35B-A3B-$QUANT-00001-of-00002.gguf"
  else
    MODEL="$MODELS/$QUANT/Qwen4-35B-A3B-$QUANT.gguf"
  fi
fi
LOGS=${LOGS:-$QWEN4_ROOT/logs}

ensure_dirs() { mkdir -p "$LOGS" "$MODELS"; }
