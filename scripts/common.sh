#!/usr/bin/env bash
# Shared portable paths for Qwen4-35B-A3B-Cyber on 6GB+ NVIDIA GPUs (tintero native CUDA engine).
_here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
QWEN4_REPO=$(cd "$_here/.." && pwd)
[ -f "$_here/local.sh" ] && . "$_here/local.sh"
QWEN4_ROOT=${QWEN4_ROOT:-$QWEN4_REPO/qwen4-data}
MODELS=${MODELS:-$QWEN4_ROOT/models}
TINTERO_SRC=${TINTERO_SRC:-$QWEN4_REPO/engines/tintero}
TINTERO_BUILD=${TINTERO_BUILD:-$TINTERO_SRC/build}
QUANT=${QUANT:-Cyber-Q4_K_M}
MODEL=${MODEL:-$MODELS/$QUANT/Qwen4-35B-A3B-$QUANT.gguf}
LOGS=${LOGS:-$QWEN4_ROOT/logs}

ensure_dirs() { mkdir -p "$LOGS" "$MODELS"; }
