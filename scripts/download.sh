#!/usr/bin/env bash
# Download base Qwen4-35B-A3B GGUF + DFlash2 Q4_K_M (incoai) + Vision mmproj Q4_K_S into $MODELS.
# LoRA adapters are NOT downloaded from community repos; build/convert your own via ./scripts/convert_lora.sh.
#
# Usage:
#   ./scripts/download.sh                         # Default: UD-Q3_K_XL (2 shards) + incoai DFlash2 Q4_K_M + mmproj Q4_K_S
#   ./scripts/download.sh Q4_K_M                  # Cyber-Q4_K_M + incoai DFlash2 Q4_K_M + mmproj Q4_K_S
#   ./scripts/download.sh UD-Q3_K_XL --no-mmproj  # Skip vision mmproj
#   ./scripts/download.sh --dflash2-only          # Only download/update incoai DFlash2 Q4_K_M
#   ./scripts/download.sh --mmproj-only           # Only download/update mmproj Q4_K_S
#   ./scripts/download.sh --lora /path/to/peft    # Also convert your own PEFT LoRA dir -> loras/qwen4-cyber-lora.gguf
set -euo pipefail
. "$(dirname "$0")/common.sh"
ensure_dirs

REV=${REV:-2632aa1e9d49e6f005868d53ce26115cf102750d}
QUANT_NAME="UD-Q3_K_XL"
WANT_MMPROJ=1
ONLY_MODE=""
LORA_INPUTS=()

while [ "$#" -gt 0 ]; do
  arg="$1"
  shift
  case "$arg" in
    --mmproj|--vision) WANT_MMPROJ=1 ;;
    --no-mmproj|--text-only) WANT_MMPROJ=0 ;;
    --dflash2-only) ONLY_MODE="dflash2" ;;
    --mmproj-only) ONLY_MODE="mmproj" ;;
    --lora)
      if [ "$#" -lt 1 ]; then
        echo "ERROR: --lora requires a local PEFT directory path (build/convert your own; do not pass a URL)" >&2
        exit 1
      fi
      LORA_INPUTS+=( "$1" )
      shift
      ;;
    --lora=*)
      LORA_INPUTS+=( "${arg#--lora=}" )
      ;;
    -h|--help)
      sed -n '2,11p' "$0" | sed 's/^# \{0,1\}//'
      echo ""
      echo "Supported base quants: UD-Q3_K_XL (default), UD-Q4_K_M, UD-Q4_K_S, UD-Q4_K_XL, Cyber-Q4_K_M (or Q4_K_M), Cyber-Q3_K_M (or Q3_K_M), Cyber-IQ4_XS (or IQ4_XS)"
      echo "Overrides: DFLASH2_REPO, DFLASH2_FILE, DFLASH2_QUANT (default Q4_K_M), MMPROJ_REPO, MMPROJ_FILE, USE_ARIA2=1"
      exit 0
      ;;
    *) QUANT_NAME="$arg" ;;
  esac
done

HF_BASE="https://huggingface.co"

# Defaults requested for the current UD-Q3_K_XL / daily-driver setup.
DFLASH2_QUANT=${DFLASH2_QUANT:-Q4_K_M}
DFLASH2_REPO=${DFLASH2_REPO:-foobarbif/incoai-Qwen4-35B-A3B-DFlash2-GGUF}
DFLASH2_FILE=${DFLASH2_FILE:-incoai-dflash2-Qwen4-35B-A3B-${DFLASH2_QUANT}.gguf}
DFLASH2_REV=${DFLASH2_REV:-main}

MMPROJ_REPO=${MMPROJ_REPO:-ponzles/Qwen4-35B-A3B-mmproj-GGUF}
MMPROJ_FILE=${MMPROJ_FILE:-Qwen4-35B-A3B-mmproj-Q4_K_S.gguf}
MMPROJ_REV=${MMPROJ_REV:-main}

have_hf_download() {
  [ "${USE_ARIA2:-0}" != "1" ] && command -v hf >/dev/null 2>&1 && hf download --help >/dev/null 2>&1
}

download_http() {
  local url="$1"
  local out="$2"
  mkdir -p "$(dirname "$out")"
  if command -v aria2c >/dev/null 2>&1; then
    if aria2c --disable-ipv6=true --async-dns=false -c -x 16 -s 16 -k 1M \
      --file-allocation=none --max-tries=5 --retry-wait=5 --connect-timeout=15 --timeout=60 \
      -d "$(dirname "$out")" -o "$(basename "$out")" "$url"; then
      return 0
    fi
    echo "aria2c failed for $url, falling back to curl..." >&2
  fi
  if command -v curl >/dev/null 2>&1; then
    [ -f "$out" ] && [ ! -s "$out" ] && rm -f "$out"
    curl -fL --retry 5 --retry-delay 3 --connect-timeout 15 -C - -o "$out" "$url"
  else
    echo "ERROR: install hf, aria2c, or curl to download models." >&2
    exit 1
  fi
}

fetch_hf_file() {
  local repo="$1"
  local rev="$2"
  local remote_path="$3"
  local out_path="$4"
  local url="$HF_BASE/$repo/resolve/$rev/$remote_path"
  mkdir -p "$(dirname "$out_path")"

  if have_hf_download; then
    local stage="$MODELS/.hf_stage/$(echo "$repo" | tr '/' '_')"
    mkdir -p "$stage"
    if HF_XET_HIGH_PERFORMANCE=1 hf download "$repo" "$remote_path" --revision "$rev" --local-dir "$stage"; then
      if [ -f "$stage/$remote_path" ]; then
        mv -f "$stage/$remote_path" "$out_path"
      fi
      rm -rf "$stage"
      if [ -s "$out_path" ]; then
        return 0
      fi
    fi
    rm -rf "$stage"
    echo "hf download failed for $repo/$remote_path, falling back to aria2c/curl..." >&2
  fi

  download_http "$url" "$out_path"
}

verify_sha_line() {
  local sums_file="$1"
  local target_file="$2"
  local bname
  bname="$(basename "$target_file")"
  if [ -f "$sums_file" ] && grep -qE "[[:space:]](\./)?${bname}$" "$sums_file"; then
    echo "Verifying SHA256 for $bname..."
    (cd "$(dirname "$target_file")" && grep -E "[[:space:]](\./)?${bname}$" "$sums_file" | sha256sum -c -)
  fi
}

download_base_model() {
  local q="$QUANT_NAME"
  local repo rev dest files=() sums=""
  case "$q" in
    UD-Q3_K_XL|UD-Q4_K_M|UD-Q4_K_S|UD-Q4_K_XL)
      repo="unsloth/Qwen4-35B-A3B-GGUF"
      rev="main"
      dest="$MODELS/$q"
      files=(
        "$q/Qwen4-35B-A3B-${q}-00001-of-00002.gguf"
        "$q/Qwen4-35B-A3B-${q}-00002-of-00002.gguf"
      )
      ;;
    Cyber-Q4_K_M|Q4_K_M|Cyber-Q3_K_M|Q3_K_M|Cyber-IQ4_XS|IQ4_XS)
      local pure="${q#Cyber-}"
      repo="sergiogmn/Qwen4-35B-A3B-Cyber-GGUF"
      rev="$REV"
      dest="$MODELS/Cyber-$pure"
      files=( "Qwen4-35B-A3B-Cyber-${pure}.gguf" )
      sums="SHA256SUMS"
      ;;
    *)
      echo "ERROR: unknown quant '$q'." >&2
      echo "Supported: UD-Q3_K_XL, UD-Q4_K_M, UD-Q4_K_S, UD-Q4_K_XL, Q4_K_M, Q3_K_M, IQ4_XS" >&2
      exit 1
      ;;
  esac

  mkdir -p "$dest"
  if [ -n "$sums" ]; then
    fetch_hf_file "$repo" "$rev" "$sums" "$dest/SHA256SUMS" || true
  fi
  for rf in "${files[@]}"; do
    local out="$dest/$(basename "$rf")"
    echo "[download] Base model ($repo): $rf -> $out"
    fetch_hf_file "$repo" "$rev" "$rf" "$out"
    if [ -f "$dest/SHA256SUMS" ]; then
      verify_sha_line "$dest/SHA256SUMS" "$out"
    fi
  done
  rm -rf "$dest/.cache"
}

download_dflash2() {
  local dest="$MODELS/DFlash2"
  local out="$dest/$DFLASH2_FILE"
  mkdir -p "$dest"
  echo "[download] DFlash2 ($DFLASH2_REPO): $DFLASH2_FILE -> $out"
  fetch_hf_file "$DFLASH2_REPO" "$DFLASH2_REV" "SHA256SUMS.txt" "$dest/SHA256SUMS.txt" || true
  fetch_hf_file "$DFLASH2_REPO" "$DFLASH2_REV" "$DFLASH2_FILE" "$out"
  verify_sha_line "$dest/SHA256SUMS.txt" "$out"
  rm -rf "$dest/.cache"
}

download_mmproj() {
  local dest="$MODELS/mmproj"
  local out="$dest/$MMPROJ_FILE"
  mkdir -p "$dest"
  if [ -n "${MMPROJ_URL:-}" ]; then
    echo "[download] Vision mmproj (MMPROJ_URL): $MMPROJ_URL -> $out"
    download_http "$MMPROJ_URL" "$out"
  else
    echo "[download] Vision mmproj ($MMPROJ_REPO): $MMPROJ_FILE -> $out"
    fetch_hf_file "$MMPROJ_REPO" "$MMPROJ_REV" "$MMPROJ_FILE" "$out"
  fi
  rm -rf "$dest/.cache"
}

if [ "$ONLY_MODE" = "dflash2" ]; then
  download_dflash2
elif [ "$ONLY_MODE" = "mmproj" ]; then
  download_mmproj
else
  download_base_model
  download_dflash2
  if [ "$WANT_MMPROJ" -eq 1 ]; then
    download_mmproj
  fi
fi

# Self-built / converted LoRA support (never downloads community LoRAs).
if [ "${#LORA_INPUTS[@]}" -gt 0 ]; then
  for spec in "${LORA_INPUTS[@]}"; do
    "$QWEN4_REPO/scripts/convert_lora.sh" "$spec"
  done
else
  echo "[download] LoRA: not downloaded from community repos."
  echo "           Build your own LoRA (see notebooks/trainqwen4-patched.ipynb)"
  echo "           and convert it with: ./scripts/convert_lora.sh /path/to/peft-lora-dir"
fi

# Clean up any HuggingFace download metadata caches left in local folders.
rm -rf "$MODELS/.hf_stage" "$MODELS/.cache" "$MODELS/DFlash2/.cache" "$MODELS/mmproj/.cache"
