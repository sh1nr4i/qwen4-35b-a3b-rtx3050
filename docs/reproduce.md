# Reproduction & Usage Guide

Works on any x86-64 Linux host with a `6 GB+` NVIDIA GPU (`CUDA Toolkit`, `CMake >= 3.24`, `Python >= 3.10`, fast NVMe SSD, `16–24 GB+` RAM).

## 1. Build Engine & Python Environment

```bash
./scripts/build.sh --venv         # Auto-detects GPU SM arch (CUDA_ARCH=native), AVX-VNNI, Ninja/Make, nproc
# Optional: CUDA_ARCH=86-real ./scripts/build.sh
```

## 2. Download Model, DFlash2 Q4_K_M & Vision mmproj Q4_K_S

By default, everything is stored inside `./qwen4-data/`. To place models and caches on a separate fast NVMe partition, create a gitignored `scripts/local.sh`:

```bash
echo 'QWEN4_ROOT="/path/to/fast-nvme/qwen4-data"' > scripts/local.sh
```

Then download the weights:

```bash
./scripts/download.sh                   # UD-Q3_K_XL (2 shards) + incoai DFlash2 Q4_K_M + mmproj Q4_K_S
# ./scripts/download.sh --no-mmproj     # Skip vision mmproj
# ./scripts/download.sh --dflash2-only  # Only update incoai DFlash2 Q4_K_M
# ./scripts/download.sh --mmproj-only   # Only update mmproj Q4_K_S
# ./scripts/download.sh Q4_K_M          # Optional single-file Cyber Q4_K_M quant
```

`download.sh` uses `hf` CLI when available, and automatically falls back to `aria2c` or `curl` (set `USE_ARIA2=1` to force `aria2c`). LoRA adapters are **not** downloaded from community repos; train/build your own ([`notebooks/trainqwen4-patched.ipynb`](../notebooks/trainqwen4-patched.ipynb)) or use the bundled `loras/qwen4-cyber-lora.gguf`, and convert local PEFT dirs with:

```bash
./scripts/convert_lora.sh /path/to/your-peft-lora
# Optional: bake rank-1 DWM refusal ablation locally into a single rank-33 GGUF LoRA:
.venv/bin/python scripts/ablate_lora.py --lora qwen4-data/models/loras/qwen4-cyber-lora.gguf --scale 3.0
```

## 3. Launch Profiles (`262,144` Context)

```bash
# Default Approx profile (UD-Q3_K_XL + incoai DFlash2 Q4_K_M + mmproj Q4_K_S + bundled LoRA, 262K ctx)
./scripts/launch.sh

# Pure text-only mode (disables vision encoder at startup)
./scripts/launch.sh --text-only

# Exact 100% unpruned k=8 (COLD_CAP=0, CPU_MOE=1)
./scripts/launch.sh q4km-lossless

# Pure base without DFlash2 speculation
./scripts/launch.sh q4km-base
```

The server exposes OpenAI-compatible (`/v1/chat/completions`, `/v1/responses`, `/v1/models`) and Anthropic (`/v1/messages`) endpoints on `http://127.0.0.1:8080`.

### Live Text-Only ↔ Vision Switching

When Vision is available (`tintero-vision` + `mmproj` present), you can toggle Vision without restarting the server:

```bash
curl -X POST http://127.0.0.1:8080/models/vision/off
curl -X POST http://127.0.0.1:8080/models/vision/on
curl http://127.0.0.1:8080/models/vision
```

Or select `<model>-text` directly in your client's model dropdown for text-only requests.

## 4. Tests, Benchmarks & Quality Gates

```bash
# Qwen4 thinking-effort & tag-leak unit tests
PYTHONPATH=engines/tintero .venv/bin/python -m unittest serve.test_qwen4_thinking

# Strict 3-trial suite on current default (UD-Q3_K_XL + incoai DFlash2 Q4_K_M + LoRA)
.venv/bin/python scripts/bench_workloads.py --workloads VERBATIM_EDIT REASONING_4K SUSTAINED_2K TOOL_CALLING AGENTIC_REAL --warmup-trials 1 --trials 3 --out benchmarks/run.json

# Tokenizer-exact 114,688-token 3-needle diverse-filler 128K test
.venv/bin/python scripts/bench_128k_exact.py --out benchmarks/128k_run.json

# 10-case quality + native logprobs perplexity check
.venv/bin/python scripts/quality_check.py --out benchmarks/quality_run.json
```
