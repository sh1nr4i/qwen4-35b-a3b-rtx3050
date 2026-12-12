#!/usr/bin/env bash
# Download Qwen4-35B-A3B-Cyber-GGUF + DFlash2 drafter (+ optional mmproj for Vision) into $MODELS.
# Usage:
#   ./scripts/download.sh                # Q4_K_M (30.6 GiB) + DFlash2 Q8_0
#   ./scripts/download.sh Q3_K_M         # Q3_K_M (smaller/faster) + DFlash2 Q8_0
#   ./scripts/download.sh Q4_K_M --mmproj  # also download mmproj-Q8_0 for Vision
set -euo pipefail
. "$(dirname "$0")/common.sh"
ensure_dirs

REV=${REV:-2632aa1e9d49e6f005868d53ce26115cf102750d}
QUANT_NAME="Q4_K_M"
WANT_MMPROJ=0

for arg in "$@"; do
  case "$arg" in
    --mmproj|--vision) WANT_MMPROJ=1 ;;
    -h|--help)
      echo "Usage: $0 [Q4_K_M|Q3_K_M|IQ4_XS] [--mmproj]"
      exit 0
      ;;
    *) QUANT_NAME="$arg" ;;
  esac
done

DEST="$MODELS/Cyber-$QUANT_NAME"
mkdir -p "$DEST" "$MODELS/DFlash2"

download_file() {
  local url="$1"
  local out="$2"
  if command -v aria2c >/dev/null 2>&1; then
    aria2c --disable-ipv6=true --async-dns=false -c -x 16 -s 16 -k 1M \
      --file-allocation=none --max-tries=0 --retry-wait=5 \
      -d "$(dirname "$out")" -o "$(basename "$out")" "$url"
  elif command -v curl >/dev/null 2>&1; then
    curl -fL --retry 5 -C - -o "$out" "$url"
  else
    echo "ERROR: install hf, aria2c, or curl to download models." >&2
    exit 1
  fi
}

HF_BASE="https://huggingface.co"
MODEL_FILE="Qwen4-35B-A3B-Cyber-${QUANT_NAME}.gguf"

if command -v hf >/dev/null 2>&1 && [ "${USE_ARIA2:-0}" != "1" ]; then
  HF_XET_HIGH_PERFORMANCE=1 hf download sergiogmn/Qwen4-35B-A3B-Cyber-GGUF \
    "$MODEL_FILE" SHA256SUMS --revision "$REV" --local-dir "$DEST"
  HF_XET_HIGH_PERFORMANCE=1 hf download foobarbif/Qwen4-35B-A3B-DFlash2-GGUF \
    dflash2-Qwen4-35B-A3B-Q8_0.gguf --local-dir "$MODELS/DFlash2"
else
  echo "Downloading $MODEL_FILE via aria2c/curl (set USE_ARIA2=0 and install 'hf' to use HuggingFace CLI)..."
  download_file "$HF_BASE/sergiogmn/Qwen4-35B-A3B-Cyber-GGUF/resolve/$REV/SHA256SUMS" "$DEST/SHA256SUMS"
  download_file "$HF_BASE/sergiogmn/Qwen4-35B-A3B-Cyber-GGUF/resolve/$REV/$MODEL_FILE" "$DEST/$MODEL_FILE"
  download_file "$HF_BASE/foobarbif/Qwen4-35B-A3B-DFlash2-GGUF/resolve/main/dflash2-Qwen4-35B-A3B-Q8_0.gguf" \
    "$MODELS/DFlash2/dflash2-Qwen4-35B-A3B-Q8_0.gguf"
fi

if [ "$WANT_MMPROJ" -eq 1 ]; then
  mkdir -p "$MODELS/mmproj"
  MMPROJ_REPO="${MMPROJ_REPO:-unsloth/Qwen3.5-35B-A3B-GGUF}"
  MMPROJ_FILE="${MMPROJ_FILE:-mmproj-F16.gguf}"
  echo "Downloading vision mmproj..."
  if [ -n "${MMPROJ_URL:-}" ]; then
    download_file "$MMPROJ_URL" "$MODELS/mmproj/Qwen4-35B-A3B-mmproj-Q8_0.gguf"
  else
    download_file "$HF_BASE/sergiogmn/Qwen4-35B-A3B-Cyber-GGUF/resolve/$REV/mmproj-Qwen4-35B-A3B-Q8_0.gguf" \
      "$MODELS/mmproj/Qwen4-35B-A3B-mmproj-Q8_0.gguf" || \
    echo "NOTE: If mmproj filename differs on HuggingFace, pass MMPROJ_URL=... ./scripts/download.sh $QUANT_NAME --mmproj" >&2
  fi
fi

if [ -f "$DEST/SHA256SUMS" ] && grep -q "$MODEL_FILE" "$DEST/SHA256SUMS"; then
  echo "Verifying SHA256..."
  (cd "$DEST" && grep "$MODEL_FILE" SHA256SUMS | sha256sum -c -)
fi

# Clean up HuggingFace download metadata caches left in local model folders.
rm -rf "$DEST/.cache" "$MODELS/DFlash2/.cache" "$MODELS/mmproj/.cache"
