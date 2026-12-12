# Reproduction & Usage Guide

Works on any x86-64 Linux host with a `6 GB+` NVIDIA GPU (`CUDA Toolkit`, `CMake >= 3.24`, `Python >= 3.10`, fast NVMe SSD, `16–24 GB+` RAM).

## 1. Build Engine & Python Environment

```bash
./scripts/build.sh --venv         # Auto-detects GPU SM arch (CUDA_ARCH=native), AVX-VNNI, Ninja/Make, nproc
# Optional: CUDA_ARCH=86-real ./scripts/build.sh
```

## 2. Download Model & DFlash2 Drafter

By default, everything is stored inside `./qwen4-data/`. To place models and caches on a separate fast NVMe partition, create a gitignored `scripts/local.sh`:

```bash
echo 'QWEN4_ROOT="/path/to/fast-nvme/qwen4-data"' > scripts/local.sh
```

Then download the weights:

```bash
./scripts/download.sh Q4_K_M            # Qwen4-35B-A3B-Cyber Q4_K_M (30.63 GiB) + DFlash2 Q8_0 + SHA-256 check
# ./scripts/download.sh Q3_K_M          # Smaller quant option
# ./scripts/download.sh IQ4_XS          # 29.70 GiB fallback
# ./scripts/download.sh Q4_K_M --mmproj # Also download mmproj for Vision
```

`download.sh` uses `hf` CLI when installed, or automatically falls back to `aria2c` / `curl` (set `USE_ARIA2=1` to force `aria2c`).

## 3. Launch Profiles (`262,144` Context)

```bash
# Default Approx profile (Q4_K_M + DFlash2, 262K ctx, persistent prefix anchor cache, idle auto-unload)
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
# Qwen4 thinking-effort & tag-leak unit tests (31 tests)
.venv/bin/python engines/tintero/serve/test_qwen4_thinking.py

# Strict 7-workload suite (rustc, Python AST, DAG 14+8, split prefill/decode SSD I/O)
.venv/bin/python scripts/bench_workloads.py --trials 5 --warmup-trials 1 --out benchmarks/run.json

# Tokenizer-exact 114,688-token 3-needle diverse-filler 128K test
.venv/bin/python scripts/bench_128k_exact.py --out benchmarks/128k_run.json

# 10-case quality + native logprobs perplexity check
.venv/bin/python scripts/quality_check.py --out benchmarks/quality_run.json
```
