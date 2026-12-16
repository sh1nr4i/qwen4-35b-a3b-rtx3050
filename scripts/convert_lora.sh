#!/usr/bin/env bash
# Convert your own PEFT/Unsloth safetensors LoRA directory into native tintero GGUF LoRA.
# Usage:
#   ./scripts/convert_lora.sh /path/to/peft-dir                   # -> $MODELS/loras/qwen4-cyber-lora.gguf
#   ./scripts/convert_lora.sh /path/to/peft-dir my-custom-lora    # -> $MODELS/loras/my-custom-lora.gguf
#   ./scripts/convert_lora.sh /path/to/peft-dir /out/lora.gguf    # -> explicit path
set -euo pipefail
. "$(dirname "$0")/common.sh"
ensure_dirs

if [ "$#" -lt 1 ] || [ "$1" = "-h" ] || [ "$1" = "--help" ]; then
  sed -n '2,6p' "$0" | sed 's/^# \{0,1\}//'
  exit 0
fi

SRC_RAW="$1"
TARGET="${2:-qwen4-cyber-lora}"

if [ -d "$SRC_RAW" ]; then
  SRC="$SRC_RAW"
else
  echo "ERROR: PEFT LoRA directory not found: $SRC_RAW" >&2
  echo "Pass a directory containing adapter_config.json and adapter_model.safetensors (built locally, not community GGUF)." >&2
  exit 1
fi

LORA_DIR="${LORA_DIR:-$MODELS/loras}"
mkdir -p "$LORA_DIR"

if [[ "$TARGET" == */* ]] || [[ "$TARGET" == *.gguf ]]; then
  DST="$TARGET"
  [[ "$DST" != *.gguf ]] && DST="${DST}.gguf"
else
  DST="$LORA_DIR/${TARGET}.gguf"
fi

shopt -s nullglob
BASE_GGUF=""
for cand in \
  "$MODELS"/UD-Q3_K_XL/*-00001-of-*.gguf \
  "$MODELS"/UD-Q4_K_M/*-00001-of-*.gguf \
  "$MODELS"/UD-Q4_K_S/*-00001-of-*.gguf \
  "$MODELS"/UD-Q4_K_XL/*-00001-of-*.gguf \
  "$MODELS"/Cyber-Q4_K_M/*.gguf \
  "$MODELS"/Cyber-Q3_K_M/*.gguf \
  "$MODELS"/*/*.gguf; do
  if [ -f "$cand" ] && [[ "$cand" != *.aria2 ]]; then
    BASE_GGUF="$cand"
    break
  fi
done
shopt -u nullglob

BASE_ARGS=()
if [ -n "$BASE_GGUF" ]; then
  BASE_ARGS=( --base-gguf "$BASE_GGUF" )
fi

python3 "$QWEN4_REPO/scripts/convert_lora_gguf.py" "$SRC" "$DST" "${BASE_ARGS[@]}"
