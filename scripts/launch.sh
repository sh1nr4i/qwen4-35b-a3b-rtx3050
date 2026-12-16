#!/usr/bin/env bash
# Launch tintero OpenAI-compatible HTTP server for Qwen4-35B-A3B on 6 GB+ NVIDIA GPUs.
# Default contract: 262,144 context (elastic host-mapped Q4_0 KV + 32K single-window prefill + prefix parking).
# Profiles:
#   q4km-dflash2 / q3km-dflash2 (default: auto-detected from installed model)
#                          : UD-Q3_K_XL or Cyber Q4_K_M/Q3_K_M + incoai DFlash2 Q4_K_M + Q4 KV + adaptive DFlash2
#   q4km-text / q3km-text  : Same as dflash2 profile, forced text-only (VISION=0)
#   q4km-lossless / q3km-lossless
#                          : Quant + DFlash2 + COLD_CAP=0 (100% unpruned k=8 baseline)
#   q4km-base / q3km-base  : Base model without DFlash2 speculation + Q4 KV
#   iq4xs-dflash2          : IQ4_XS fallback + DFlash2 + Q4 KV
# CLI switches (combinable with any profile):
#   --text-only | -t       : Disable vision encoder (pure text-only mode, faster boot)
#   --vision    | -v       : Enable on-demand GPU vision encoder (default)
#   --lora <path[:scale]>  : Attach a GGUF LoRA file or PEFT safetensors directory (repeatable)
#   --no-lora              : Disable default installed LoRA adapter (run base model only)
#   COMPLIANCE=auto|1|0    : Neutralize safety sentences in a client's system prompt (default 1 when LoRA active, else auto)
# Optional thinking & vision env overrides:
#   REASONING_EFFORT=off|low|high|xhigh|auto
#   THINKING_BUDGET=32768 (0 disables budget)
#   VISION=1|0 (default: auto-enabled when tintero-vision + mmproj are present)
#   VISION_GPU=ondemand|gpu|cpu (default: ondemand — elastic GPU VMM release/reclaim, ~1.3s encode, 0 MiB idle)
#   VISION_MMPROJ=/path/to/mmproj.gguf
#   VISION_MAX_TOKENS=1024
#   VISION_THREADS=12
#   VISION_CACHE_DIR=$QWEN4_ROOT/vision-cache (VISION_CACHE_MIB=512; 0 disables persistent disk cache)
#   IDLE_UNLOAD_S=600 (auto-unload model after 10 min idle to free 100% RAM/VRAM & idle GPU watts; 0=keep resident)
#   TINTERO_QWEN4_CUDA_SYNC=auto|blocking|yield|spin (default: auto for full speed; blocking saves ~3W at lower tok/s)
set -euo pipefail
USER_MODEL="${MODEL:-}"
. "$(dirname "$0")/common.sh"
ensure_dirs

PORT=${PORT:-8080}
HOST=${HOST:-127.0.0.1}
CTX=${CTX:-262144}
IDLE_UNLOAD_S="${IDLE_UNLOAD_S:-600}"
TINTERO_BIN="$TINTERO_BUILD/tintero"
VISION_BIN="${VISION_BIN:-$TINTERO_BUILD/tintero-vision}"
# Auto-detect files so renamed/re-quantized assets just work (override with the env vars).
first_file() { local f; for f in "$@"; do [ -f "$f" ] && { printf '%s' "$f"; return 0; }; done; return 1; }
shopt -s nullglob
VISION_MMPROJ="${VISION_MMPROJ:-$(first_file "$MODELS"/mmproj/*mmproj*Q4_K_S*.gguf "$MODELS"/mmproj/*mmproj*.gguf "$MODELS"/mmproj/*.gguf || echo "$MODELS/mmproj/Qwen4-35B-A3B-mmproj-Q4_K_S.gguf")}"
VISION="${VISION:-auto}"
VISION_GPU="${VISION_GPU:-ondemand}"
VISION_THREADS="${VISION_THREADS:-$(nproc 2>/dev/null || echo 8)}"
VISION_MAX_TOKENS="${VISION_MAX_TOKENS:-1024}"
VISION_CACHE_DIR="${VISION_CACHE_DIR:-$QWEN4_ROOT/vision-cache}"
VISION_CACHE_MIB="${VISION_CACHE_MIB:-512}"
LORA="${LORA:-auto}"
LORA_DIR="${LORA_DIR:-$MODELS/loras}"
DEFAULT_LORA="$(first_file "$LORA_DIR/qwen4-cyber-lora.gguf" "$LORA_DIR"/*.gguf "$QWEN4_REPO/loras/qwen4-cyber-lora.gguf" "$QWEN4_REPO/loras"/*.gguf || echo "$LORA_DIR/qwen4-cyber-lora.gguf")"
LORA_SPECS=()
DF2_MODEL=${DFLASH2_MODEL:-$(first_file "$MODELS"/DFlash2/*incoai*Q4_K_M*.gguf "$MODELS"/DFlash2/*dflash2*Q4_K_M*.gguf "$MODELS"/DFlash2/*dflash2*.gguf "$MODELS"/DFlash2/*.gguf || echo "$MODELS/DFlash2/incoai-dflash2-Qwen4-35B-A3B-Q4_K_M.gguf")}
LOCAL_UDQ3KXL="$(first_file "$MODELS"/UD-Q3_K_XL/*-00001-of-*.gguf "$MODELS"/UD-Q3_K_XL/*.gguf || true)"
LOCAL_Q3KM="$MODELS/Cyber-Q3_K_M/Qwen4-35B-A3B-Cyber-Q3_K_M.gguf"
LOCAL_Q4KM="$MODELS/Cyber-Q4_K_M/Qwen4-35B-A3B-Cyber-Q4_K_M.gguf"

if [ -f "$LOCAL_Q3KM" ] && { [ ! -f "$LOCAL_Q4KM" ] || [ -f "$LOCAL_Q4KM.aria2" ]; }; then
  DEFAULT_PROFILE="q3km-dflash2"
else
  DEFAULT_PROFILE="q4km-dflash2"
fi
PROFILE_ARG=""
while [ "$#" -gt 0 ]; do
  arg="$1"
  shift
  case "$arg" in
    -h|--help)
      sed -n '2,28p' "$0" | sed 's/^# \{0,1\}//'
      exit 0
      ;;
    --text-only|-t|text-only|text)
      VISION="0"
      ;;
    --vision|-v|vision)
      VISION="1"
      ;;
    --no-lora)
      LORA="0"
      LORA_SPECS=()
      ;;
    --lora)
      if [ "$#" -lt 1 ]; then
        echo "ERROR: --lora requires a path (optionally with :scale)" >&2
        exit 1
      fi
      LORA="explicit"
      LORA_SPECS+=( "$1" )
      shift
      ;;
    --lora=*)
      LORA="explicit"
      LORA_SPECS+=( "${arg#--lora=}" )
      ;;
    *)
      if [ -z "$PROFILE_ARG" ]; then
        PROFILE_ARG="$arg"
      else
        echo "Unknown argument: $arg (supported flags: --text-only, --vision, --lora, --no-lora, --help)" >&2
        exit 1
      fi
      ;;
  esac
done
PROFILE=${PROFILE_ARG:-$DEFAULT_PROFILE}

# Default model: unsloth UD-Q3_K_XL (the LoRA's base) > Cyber Q4_K_M > Cyber Q3_K_M.
if [ -n "$LOCAL_UDQ3KXL" ]; then
  DEFAULT_Q4KM="$LOCAL_UDQ3KXL"
  DEFAULT_Q3KM="$LOCAL_UDQ3KXL"
elif [ -f "$LOCAL_Q4KM" ] && [ ! -f "$LOCAL_Q4KM.aria2" ]; then
  DEFAULT_Q4KM="$LOCAL_Q4KM"
  DEFAULT_Q3KM="$LOCAL_Q3KM"
elif [ -f "$LOCAL_Q3KM" ]; then
  DEFAULT_Q4KM="$LOCAL_Q3KM"
  DEFAULT_Q3KM="$LOCAL_Q3KM"
else
  DEFAULT_Q4KM="$LOCAL_Q4KM"
  DEFAULT_Q3KM="$LOCAL_Q3KM"
fi


case "$PROFILE" in
  q3km-dflash2|q4km-dflash2|q3km-text|q4km-text)
    if [ "$PROFILE" = "q3km-text" ] || [ "$PROFILE" = "q4km-text" ]; then
      VISION="0"
    fi
    if [ "$PROFILE" = "q3km-dflash2" ] || [ "$PROFILE" = "q3km-text" ]; then
      M=${USER_MODEL:-$DEFAULT_Q3KM}
    else
      M=${USER_MODEL:-$DEFAULT_Q4KM}
    fi
    DRAFT_ARGS=( --draft "$DF2_MODEL" )
    # Top-2 weight-protected cold pruning: keeps full 40-55+ tok/s speed of CAP=4/MID=3 while
    # guaranteeing the top-2 highest-weight experts of every token are NEVER dropped on VRAM miss.
    export TINTERO_QWEN4_COLD_CAP=${TINTERO_QWEN4_COLD_CAP:-4}
    export TINTERO_QWEN4_COLD_MID_CAP=${TINTERO_QWEN4_COLD_MID_CAP:-3}
    export TINTERO_QWEN4_COLD_MID_START=${TINTERO_QWEN4_COLD_MID_START:-6}
    export TINTERO_QWEN4_COLD_MID_END=${TINTERO_QWEN4_COLD_MID_END:-34}
    export TINTERO_QWEN4_COLD_KEEP_TOP=${TINTERO_QWEN4_COLD_KEEP_TOP:-1}
    export TINTERO_QWEN4_KV_GPU_LAYERS=${TINTERO_QWEN4_KV_GPU_LAYERS:-0}
    export TINTERO_QWEN4_CPU_MOE=${TINTERO_QWEN4_CPU_MOE:-1}
    export TINTERO_QWEN4_CPU_SPLIT_PCT=${TINTERO_QWEN4_CPU_SPLIT_PCT:-75}
    export TINTERO_QWEN4_CPU_DISK_SPLIT_PCT=${TINTERO_QWEN4_CPU_DISK_SPLIT_PCT:-85}
    export TINTERO_QWEN4_HEAD_PROXY=${TINTERO_QWEN4_HEAD_PROXY:-1}
    export TINTERO_QWEN4_HEAD_PROXY_BITS=${TINTERO_QWEN4_HEAD_PROXY_BITS:-1}
    export TINTERO_QWEN4_HEAD_PROXY_K=${TINTERO_QWEN4_HEAD_PROXY_K:-1024}
    export TINTERO_QWEN4_BYPASS_VERIFY=${TINTERO_QWEN4_BYPASS_VERIFY:-1}
    ;;
  q3km-lossless|q4km-lossless)
    if [ "$PROFILE" = "q3km-lossless" ]; then
      M=${USER_MODEL:-$DEFAULT_Q3KM}
    else
      M=${USER_MODEL:-$DEFAULT_Q4KM}
    fi
    DRAFT_ARGS=( --draft "$DF2_MODEL" )
    export TINTERO_QWEN4_COLD_CAP=0
    export TINTERO_QWEN4_COLD_MID_CAP=0
    export TINTERO_QWEN4_COLD_MIN=0
    export TINTERO_QWEN4_COLD_MASS=0
    export TINTERO_QWEN4_KV_GPU_LAYERS=${TINTERO_QWEN4_KV_GPU_LAYERS:-0}
    export TINTERO_QWEN4_CPU_MOE=${TINTERO_QWEN4_CPU_MOE:-1}
    export TINTERO_QWEN4_CPU_SPLIT_PCT=${TINTERO_QWEN4_CPU_SPLIT_PCT:-75}
    export TINTERO_QWEN4_CPU_DISK_SPLIT_PCT=${TINTERO_QWEN4_CPU_DISK_SPLIT_PCT:-85}
    ;;
  q3km-base|q4km-base)
    if [ "$PROFILE" = "q3km-base" ]; then
      M=${USER_MODEL:-$DEFAULT_Q3KM}
    else
      M=${USER_MODEL:-$DEFAULT_Q4KM}
    fi
    DRAFT_ARGS=()
    export TINTERO_QWEN4_MTP=0
    export TINTERO_QWEN4_COLD_CAP=${TINTERO_QWEN4_COLD_CAP:-0}
    export TINTERO_QWEN4_COLD_MID_CAP=${TINTERO_QWEN4_COLD_MID_CAP:-0}
    export TINTERO_QWEN4_COLD_MIN=${TINTERO_QWEN4_COLD_MIN:-0}
    export TINTERO_QWEN4_COLD_MASS=${TINTERO_QWEN4_COLD_MASS:-0}
    ;;
  iq4xs-dflash2)
    M=${USER_MODEL:-$MODELS/Cyber-IQ4_XS/Qwen4-35B-A3B-Cyber-IQ4_XS.gguf}
    DRAFT_ARGS=( --draft "$DF2_MODEL" )
    export TINTERO_QWEN4_COLD_CAP=${TINTERO_QWEN4_COLD_CAP:-4}
    export TINTERO_QWEN4_COLD_MID_CAP=${TINTERO_QWEN4_COLD_MID_CAP:-3}
    export TINTERO_QWEN4_COLD_MID_START=${TINTERO_QWEN4_COLD_MID_START:-6}
    export TINTERO_QWEN4_COLD_MID_END=${TINTERO_QWEN4_COLD_MID_END:-34}
    export TINTERO_QWEN4_COLD_KEEP_TOP=${TINTERO_QWEN4_COLD_KEEP_TOP:-1}
    export TINTERO_QWEN4_KV_GPU_LAYERS=${TINTERO_QWEN4_KV_GPU_LAYERS:-0}
    export TINTERO_QWEN4_CPU_MOE=${TINTERO_QWEN4_CPU_MOE:-1}
    export TINTERO_QWEN4_CPU_SPLIT_PCT=${TINTERO_QWEN4_CPU_SPLIT_PCT:-75}
    export TINTERO_QWEN4_CPU_DISK_SPLIT_PCT=${TINTERO_QWEN4_CPU_DISK_SPLIT_PCT:-85}
    export TINTERO_QWEN4_HEAD_PROXY=${TINTERO_QWEN4_HEAD_PROXY:-1}
    export TINTERO_QWEN4_HEAD_PROXY_BITS=${TINTERO_QWEN4_HEAD_PROXY_BITS:-1}
    export TINTERO_QWEN4_HEAD_PROXY_K=${TINTERO_QWEN4_HEAD_PROXY_K:-1024}
    export TINTERO_QWEN4_BYPASS_VERIFY=${TINTERO_QWEN4_BYPASS_VERIFY:-1}
    ;;
  *)
    echo "Unknown profile: $PROFILE (expected q3km-dflash2, q4km-dflash2, q3km-text, q4km-text, q3km-lossless, q4km-lossless, q3km-base, q4km-base, iq4xs-dflash2; flags: --text-only, --vision)" >&2
    exit 1
    ;;
esac

# A split GGUF's stem carries -00001-of-00002; expose the model without the shard suffix.
if [ -z "${MODEL_NAME:-}" ]; then
  MODEL_NAME="$(basename "$M" .gguf)"
  MODEL_NAME="${MODEL_NAME%-[0-9][0-9][0-9][0-9][0-9]-of-*}"
  export MODEL_NAME
fi

if [ ! -x "$TINTERO_BIN" ]; then
  echo "ERROR: tintero binary not found at $TINTERO_BIN (run: ./scripts/build.sh)" >&2
  exit 1
fi
if [ ! -f "$M" ]; then
  echo "ERROR: model GGUF not found: $M" >&2
  echo "Download it with: ./scripts/download.sh" >&2
  exit 1
fi
if [ "${#DRAFT_ARGS[@]}" -gt 0 ] && [ ! -f "$DF2_MODEL" ]; then
  echo "ERROR: DFlash2 drafter GGUF not found: $DF2_MODEL" >&2
  echo "Download it with: ./scripts/download.sh --dflash2-only" >&2
  exit 1
fi

# Resolve LoRA adapters (supports GGUF files and auto-converts PEFT safetensors directories).
LORA_ARGS=()
if [ "$LORA" = "auto" ]; then
  if [ -f "$DEFAULT_LORA" ]; then
    LORA_SPECS=( "$DEFAULT_LORA" )
  fi
elif [ "$LORA" != "0" ] && [ "$LORA" != "off" ] && [ "$LORA" != "false" ] && [ "$LORA" != "none" ] && [ "$LORA" != "explicit" ] && [ -n "$LORA" ]; then
  LORA_SPECS=( "$LORA" )
fi
for raw_spec in "${LORA_SPECS[@]}"; do
  lpath="$raw_spec"
  lscale=""
  if [ ! -e "$lpath" ] && [[ "$raw_spec" == *:* ]]; then
    cand_path="${raw_spec%:*}"
    cand_scale="${raw_spec##*:}"
    if [ -e "$cand_path" ]; then
      lpath="$cand_path"
      lscale=":$cand_scale"
    fi
  fi
  if [ -d "$lpath" ] && [ -f "$lpath/adapter_model.safetensors" ]; then
    lbase="$(basename "$lpath")"
    mkdir -p "$LORA_DIR"
    lgguf="$LORA_DIR/${lbase}.gguf"
    if [ ! -f "$lgguf" ] || [ "$lpath/adapter_model.safetensors" -nt "$lgguf" ]; then
      python3 "$QWEN4_REPO/scripts/convert_lora_gguf.py" "$lpath" "$lgguf" --base-gguf "$M"
    fi
    lpath="$lgguf"
  fi
  if [ ! -f "$lpath" ]; then
    echo "ERROR: LoRA adapter not found: $lpath" >&2
    exit 1
  fi
  LORA_ARGS+=( --lora "${lpath}${lscale}" )
  echo "[launch] LoRA active: ${lpath}${lscale}" >&2
done

# Tokenizer is loaded directly from the GGUF metadata (tokenizer_from_model: true).
# Optional TOK=/path/to/tokenizer override is honored if explicitly provided.
TOK_ARGS=()
if [ -n "${TOK:-}" ] && [ -f "$TOK/tokenizer.json" ]; then
  TOK_ARGS=( --tokenizer "$TOK" )
fi

export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
export TINTERO_QWEN4_KV=${TINTERO_QWEN4_KV:-q4_0}
# The stock unsloth UD quants size their expert cache from free VRAM and leave less headroom.
VRAM_RESERVE_DEFAULT=192
if [ -n "$LOCAL_UDQ3KXL" ] && [ "$M" = "$LOCAL_UDQ3KXL" ]; then VRAM_RESERVE_DEFAULT=512; fi
export TINTERO_QWEN4_VRAM_RESERVE_MIB=${TINTERO_QWEN4_VRAM_RESERVE_MIB:-$VRAM_RESERVE_DEFAULT}
export TINTERO_QWEN4_ELASTIC=${TINTERO_QWEN4_ELASTIC:-1}
export TINTERO_QWEN4_HIT_OVERLAP=${TINTERO_QWEN4_HIT_OVERLAP:-1}
export TINTERO_QWEN4_COOP_TIER=${TINTERO_QWEN4_COOP_TIER:-1}
# Elastic pinned-slab host expert pool (0 MiB at boot, cudaHostRegister/Unregister + MADV_DONTNEED headroom governor + idle trim)
export TINTERO_QWEN4_HOST_ELASTIC=${TINTERO_QWEN4_HOST_ELASTIC:-1}
export TINTERO_QWEN4_RAM_HEADROOM_MIB=${TINTERO_QWEN4_RAM_HEADROOM_MIB:-2560}
export TINTERO_QWEN4_IDLE_TRIM_S=${TINTERO_QWEN4_IDLE_TRIM_S:-300}
export TINTERO_QWEN4_IDLE_KEEP_MIB=${TINTERO_QWEN4_IDLE_KEEP_MIB:-3072}
if [[ "$PROFILE" == q3km-* ]]; then
  export TINTERO_QWEN4_HOST_CACHE_MIB=${TINTERO_QWEN4_HOST_CACHE_MIB:-6144}
else
  export TINTERO_QWEN4_HOST_CACHE_MIB=${TINTERO_QWEN4_HOST_CACHE_MIB:-9216}
fi
export TINTERO_QWEN4_PLE_HOST_MIB=${TINTERO_QWEN4_PLE_HOST_MIB:-0}
export TINTERO_QWEN4_HOST_EMBD=${TINTERO_QWEN4_HOST_EMBD:-1}
export TINTERO_QWEN4_DENSE_OPT=${TINTERO_QWEN4_DENSE_OPT:-1}
export TINTERO_QWEN4_KV_HOST=${TINTERO_QWEN4_KV_HOST:-1}
export TINTERO_QWEN4_PREFILL_CHUNK=${TINTERO_QWEN4_PREFILL_CHUNK:-512}
export TINTERO_QWEN4_MOE_CHUNK=${TINTERO_QWEN4_MOE_CHUNK:-4096}
export TINTERO_QWEN4_PREFILL_WINDOW=${TINTERO_QWEN4_PREFILL_WINDOW:-32768}
export TINTERO_QWEN4_PREFIX_PARK_MIB=${TINTERO_QWEN4_PREFIX_PARK_MIB:-2048}
export TINTERO_QWEN4_ANCHOR_DIR=${TINTERO_QWEN4_ANCHOR_DIR:-$QWEN4_ROOT/prefix-cache}
export TINTERO_QWEN4_ANCHOR_DISK_MAX=${TINTERO_QWEN4_ANCHOR_DISK_MAX:-6}
export TINTERO_QWEN4_ADAPTIVE_DRAFT=${TINTERO_QWEN4_ADAPTIVE_DRAFT:-1}
export TINTERO_QWEN4_BYPASS_VERIFY=${TINTERO_QWEN4_BYPASS_VERIFY:-1}
export TINTERO_QWEN4_PROTECT_AHEAD=${TINTERO_QWEN4_PROTECT_AHEAD:-8}
export TINTERO_QWEN4_PREFIX=${TINTERO_QWEN4_PREFIX:-1}
# Refusal handling: remove safety sentences from a client's system prompt and append an
# authorization note (a safety system prompt otherwise outweighs the ablation adapter).
# Default to 1 when a LoRA/ablation adapter is active; COMPLIANCE=0 disables, COMPLIANCE=auto skips plain prompts.
COMPLIANCE_DEFAULT=auto
if [ "${#LORA_SPECS[@]}" -gt 0 ]; then COMPLIANCE_DEFAULT=1; fi
export TINTERO_COMPLIANCE=${COMPLIANCE:-$COMPLIANCE_DEFAULT}
export TINTERO_QWEN4_COST_DRAFT=${TINTERO_QWEN4_COST_DRAFT:-1}
export TINTERO_QWEN4_COPY_DRAFT=${TINTERO_QWEN4_COPY_DRAFT:-1}
# Loop guard: 'think' by default — closes stuck thinking/deliberation loops (including paraphrased
# repetition inside <think>) while leaving answers, tables, code, and numbered rows 100% untouched.
export TINTERO_LOOP_GUARD=${TINTERO_LOOP_GUARD:-think}
export TINTERO_QWEN4_CUDA_SYNC=${TINTERO_QWEN4_CUDA_SYNC:-auto}
export TINTERO_QWEN4_CPU_SPIN=${TINTERO_QWEN4_CPU_SPIN:-4000}
export TINTERO_QWEN4_IO_THREADS=${TINTERO_QWEN4_IO_THREADS:-8}

if [ "${VISION_CACHE_MIB:-0}" -gt 0 ] 2>/dev/null; then
  mkdir -p "$VISION_CACHE_DIR"
  chmod 700 "$VISION_CACHE_DIR"
fi

CFG="/tmp/tintero_cfg_${PORT}.json"
python3 - "$CFG" "$TINTERO_BIN" "$TINTERO_SRC" "$M" "$CTX" "$VISION" "$VISION_BIN" "$VISION_MMPROJ" "$VISION_GPU" "$VISION_THREADS" "$VISION_MAX_TOKENS" "$VISION_CACHE_DIR" "$VISION_CACHE_MIB" "$IDLE_UNLOAD_S" "${DRAFT_ARGS[@]}" "${LORA_ARGS[@]}" <<'PY'
import json, os, sys
from pathlib import Path
(cfg_path, exe, cwd, model, ctx, vision_mode, vision_bin, vision_mmproj,
 vision_gpu, vision_threads, vision_max_tokens, vision_cache_dir, vision_cache_mib, idle_unload_s, *draft_args) = sys.argv[1:]
cfg = {
    "exe": exe,
    "cwd": cwd,
    "gpu": 0,
    "backend": "cuda",
    "tokenizer_from_model": True,
    "model_name": os.environ.get("MODEL_NAME") or Path(model).stem,
    "args": ["--model", model, "--ctx", str(ctx), "--serve"] + draft_args,
}
try:
    idle_s = float(idle_unload_s)
except ValueError:
    idle_s = 0.0
if idle_s > 0:
    cfg["idle_unload_s"] = idle_s
if os.environ.get("ENGINE_LOG"):
    cfg["log"] = os.environ["ENGINE_LOG"]
vm = vision_mode.strip().lower()
want_vision = (vm in ("1", "true", "on", "yes")) or (vm == "auto" and os.access(vision_bin, os.X_OK) and os.path.isfile(vision_mmproj))
if want_vision:
    if not os.access(vision_bin, os.X_OK):
        sys.exit(f"ERROR: vision enabled but encoder binary not found: {vision_bin}")
    if not os.path.isfile(vision_mmproj):
        sys.exit(f"ERROR: vision enabled but mmproj not found: {vision_mmproj}")
    vg = vision_gpu.strip().lower()
    if vg in ("ondemand", "on-demand", "elastic"):
        gpu_val = "ondemand"
    elif vg in ("1", "true", "gpu", "on", "yes"):
        gpu_val = True
    else:
        gpu_val = False
    vcfg = {
        "exe": vision_bin,
        "mmproj": vision_mmproj,
        "gpu": gpu_val,
        "threads": int(vision_threads),
        "max_tokens": int(vision_max_tokens),
    }
    cache_mib = int(vision_cache_mib) if vision_cache_mib.isdigit() else 0
    if cache_mib > 0 and vision_cache_dir:
        vcfg["cache"] = {
            "directory": vision_cache_dir,
            "max_bytes": cache_mib * 1024 * 1024,
        }
    cfg["vision"] = vcfg
if os.environ.get("REASONING_EFFORT"):
    cfg["reasoning_effort"] = os.environ["REASONING_EFFORT"]
if os.environ.get("THINKING_BUDGET") is not None and os.environ.get("THINKING_BUDGET") != "":
    cfg["thinking_budget"] = int(os.environ["THINKING_BUDGET"])
pp_raw = os.environ.get("PRESENCE_PENALTY", "0")
try:
    pp_val = float(pp_raw)
except ValueError:
    pp_val = 0.0
if pp_val != 0.0:
    cfg["sampling"] = {
        "temperature": 1.0,
        "top_p": 0.95,
        "top_k": 20,
        "presence_penalty": pp_val,
    }
with open(cfg_path, "w") as f:
    json.dump(cfg, f, indent=2)
PY

cd "$TINTERO_SRC"
if [ -d "$TINTERO_BUILD/lib" ]; then
  export LD_LIBRARY_PATH="$TINTERO_BUILD/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
export PYTHONPATH="$TINTERO_SRC/serve:${PYTHONPATH:-}"
if [ -n "${PYBIN:-}" ]; then
  PYTHON_EXE="$PYBIN"
elif [ -x "$QWEN4_REPO/.venv/bin/python" ]; then
  PYTHON_EXE="$QWEN4_REPO/.venv/bin/python"
else
  PYTHON_EXE="$(command -v python3)"
fi
if ! "$PYTHON_EXE" -c "import jinja2, regex" 2>/dev/null; then
  echo "ERROR: Python dependencies missing (jinja2, regex) in $PYTHON_EXE." >&2
  echo "Install them with: ./scripts/build.sh --venv   (or: pip install jinja2 regex)" >&2
  exit 1
fi
exec "$PYTHON_EXE" -m serve.server --engine tintero --config "$CFG" "${TOK_ARGS[@]}" --host "$HOST" --port "$PORT"
