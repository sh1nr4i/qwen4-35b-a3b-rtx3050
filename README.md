# Qwen4-35B-A3B-Cyber on RTX 3050 6 GB (Daily-Driver Fork)

Run the **`30.63 GiB` `Qwen4-35B-A3B-Cyber` sparse MoE** at **`262,144` context** on a **`6 GB VRAM` NVIDIA laptop** (`RTX 3050 Laptop`, `5,826 MiB` usable VRAM, `19 GiB` RAM, NVMe SSD) at **`30–58 tok/s`** decode with **`< 1.5 s`** cached multi-turn & New-Chat latency, on-demand GPU Vision, and **`~3 W P8`** idle power.

Built on a stripped, `CUDA` + `AVX2/AVX-VNNI` fork of [`GodGMN/tintero`](https://github.com/GodGMN/tintero) (`engines/tintero/`) and extended from the upstream [`LazyGreed/qwen4-35b-a3b-rtx3050`](https://github.com/LazyGreed/qwen4-35b-a3b-rtx3050) P15–P23 research baseline into a portable daily-driver OpenAI + Anthropic server.

[Architecture & Roofline](docs/architecture.md) · [Evidence Ledger](docs/benchmarking.md) · [Reproduction & Usage Guide](docs/reproduce.md)

---

## Highlights & Daily-Driver Upgrades

- **Full `262,144` Context on 6 GB VRAM**: Elastic host-mapped `Q4_0` KV cache (`0 MiB` VRAM KV overhead) + 1-layer VRAM KV staging (`192 MiB` cap) + **32K Single-Window Pinned-Host Prefill** (`h_win_res`, `0 MiB` extra VRAM, 100% bit-exact FP32 residuals — `+46%` faster cold prefill).
- **Persistent Disk System-Prompt Anchor Cache** (`qwen4-data/prefix-cache`): Automatically snapshots system-prompt prefixes (`128..32,768` tokens) with strict model/GGUF/layout compatibility signatures and exact token verification. Survives **New Chats**, **effort switches (`off`/`low`/`high`/`xhigh`)**, **auto-title calls**, **idle auto-unload**, and **full server restarts** at **94–99.9% cache hit** (`~1–3 s` vs `40–45 s`).
- **2048 MiB Tiered Prefix Parking + Raw Assistant Turn Replay**:
  - Long `100K–250K` conversations survive interleaved short side requests (e.g. chat UI auto-title) and chat switching without losing their KV+SSM state.
  - Exact raw assistant token replay eliminates Jinja `| trim` and tool-call whitespace mismatches, delivering **99.9% `GenEnd` cache hits** after `thinking=on` turns and multi-thousand-token tool calls (e.g. `write_file`).
- **On-Demand Elastic GPU Vision + Live Text-Only Switch**:
  - Releases/reclaims engine VRAM elastically (`VRAM_RELEASE` / `VRAM_RECLAIM`) for `~1.4 s` GPU image encoding with **`0 MiB` idle VRAM/RAM**, backed by a persistent disk vision cache (`0.00 s` repeat hit).
  - Switch between Vision and Text-Only via CLI (`--text-only` / `--vision`), HTTP (`POST /models/vision/off`, `POST /models/vision/on`), or model ID alias (`<model>` vs `<model>-text`).
- **Strict Qwen4 Thinking Controls**: Native `reasoning_effort` (`off`, `low`, `high`, `xhigh`, `auto`), `thinking_budget`, and zero `<think>` tag leakage (31/31 unit tests in [`test_qwen4_thinking.py`](engines/tintero/serve/test_qwen4_thinking.py)).
- **Idle Power Efficiency (No GPU Driver Hacks)**: Zero-wakeup idle telemetry drops the GPU naturally to **`~3.1 W P8`** while resident, and `IDLE_UNLOAD_S=600` automatically unloads the model after 10 minutes idle to free 100% RAM/VRAM (reloads in `~5–9 s` + instant disk anchor restore).

---

## Live Cache & Prefill Benchmarks (`Q4_K_M`, RTX 3050 6 GB)

Measured on `Qwen4-35B-A3B-Cyber-Q4_K_M` (`262,144` ctx, DFlash2 `Q8_0`, `HOST_CACHE_MIB=9216`):

| Scenario | Prompt | Cached (`%`) | Prefill Time | Decode Speed |
|---|---:|---:|---:|---:|
| Cold 17.2K prompt (`off`, 1-window sweep) | 17,194 | 0 (`0.0%`) | `44.8 s` (`383 tok/s`) | `34.7 tok/s` |
| Multi-turn after `prose + write_file` tool call (`GenEnd` hit) | 17,576 | **17,551 (`99.9%`)** | **`0.96 s`** | **`53.2 tok/s`** |
| Multi-turn with `thinking=low` (`GenEnd` hit) | 17,286 | **17,268 (`99.9%`)** | **`0.81 s`** | **`57.7 tok/s`** |
| Resume 22.9K chat after interleaved auto-title side call | 22,917 | **22,895 (`99.9%`)** | **`1.23 s`** | `30.1 tok/s` |
| **New Chat B / C** (reusable System-Prompt Anchor) | 17,175 | **17,152 (`99.9%`)** | **`1.08–1.24 s`** | `35.5–36.9 tok/s` |
| **Switch back to 23K Chat A** (stayed parked during B & C) | 23,002 | **22,984 (`99.9%`)** | **`1.01 s`** | `19.9 tok/s` |
| **After Full Server Restart** (`off`, cold RAM → SSD anchor) | 17,154 | **17,136 (`99.9%`)** | **`3.3 s`** (`13.3×` faster) | — |
| **After Full Server Restart** (switch `off` → `low`, SSD anchor) | 17,157 | **17,136 (`99.9%`)** | **`1.55 s`** (`25.8×` faster) | — |
| **After Full Server Restart** (auto-title, SSD anchor) | 288 | **271 (`94.1%`)** | **`1.20 s`** (`3.7×` faster) | — |

---

## Quick Start

### Requirements
- Linux x86-64 with an NVIDIA GPU (`6 GB+` VRAM, Ampere/Ada/Blackwell/Turing)
- CUDA Toolkit (`nvcc` in `/usr/local/cuda/bin` or `/opt/cuda/bin`), CMake `>= 3.24`, C++20 compiler, Python `>= 3.10`
- Fast NVMe SSD (`>= 35 GB` free for `Q4_K_M` + DFlash2 + caches) and `16–24 GB+` system RAM

### 1. Clone & Build

```bash
git clone https://github.com/sh1nr4i/qwen4-35b-a3b-rtx3050.git
cd qwen4-35b-a3b-rtx3050
./scripts/build.sh --venv
```

`scripts/build.sh` automatically detects your GPU SM architecture (`CUDA_ARCH=native`), CPU AVX-VNNI support, Ninja/Make, and CPU cores, and creates `.venv` with `jinja2`, `regex`, and `numpy`.

### 2. Download Model & DFlash2 Drafter

Models are stored in `./qwen4-data/models` by default (override with `QWEN4_ROOT=/path/to/data` or `scripts/local.sh`):

```bash
./scripts/download.sh Q4_K_M           # Primary: Q4_K_M (30.63 GiB) + DFlash2 Q8_0 + SHA-256 verify
# ./scripts/download.sh Q3_K_M         # Smaller/faster quant option
# ./scripts/download.sh Q4_K_M --mmproj  # Also download vision mmproj
```

Uses `hf` CLI when available, or automatically falls back to multi-connection `aria2c` / `curl`.

### 3. Launch the Server

```bash
./scripts/launch.sh                    # Default: Q4_K_M + DFlash2, 262,144 ctx, auto Vision if available
./scripts/launch.sh --text-only        # Force text-only mode (faster startup, 0 vision overhead)
./scripts/launch.sh q4km-lossless      # Exact 100% unpruned k=8 (COLD_CAP=0)
./scripts/launch.sh --help             # Show all profiles and flags
```

Server endpoints on `http://127.0.0.1:8080`:
- **OpenAI API**: `/v1/chat/completions`, `/v1/responses`, `/v1/models`
- **Anthropic API**: `/v1/messages`
- **Model & Vision Management**: `GET /health`, `GET /models/vision`, `POST /models/vision/on`, `POST /models/vision/off`, `POST /models/trim`, `POST /models/load`, `POST /models/unload`

---

## Configuration & Environment Overrides

| Variable | Default | Purpose |
|---|---|---|
| `QWEN4_ROOT` | `./qwen4-data` | Root directory for `models/`, `logs/`, `prefix-cache/`, `vision-cache/` |
| `PORT` / `HOST` | `8080` / `127.0.0.1` | HTTP bind address |
| `CTX` | `262144` | Context window size (`<= 262144`) |
| `IDLE_UNLOAD_S` | `600` | Seconds of inactivity before auto-unloading RAM/VRAM (`0` = stay loaded) |
| `REASONING_EFFORT` | `auto` | Default thinking level: `off`, `low`, `high`, `xhigh`, `auto` |
| `THINKING_BUDGET` | `32768` | Max thinking tokens before auto-closing `</think>` (`0` = unlimited) |
| `VISION` | `auto` | `auto`, `1` (force on), `0` (text-only) |
| `VISION_GPU` | `ondemand` | `ondemand` (elastic GPU VMM, 0 MiB idle), `gpu`, or `cpu` |
| `TINTERO_QWEN4_HOST_CACHE_MIB` | `9216` (`Q4_K_M`) / `6144` (`Q3_K_M`) | Max host-RAM expert cache ceiling |
| `TINTERO_QWEN4_HOST_ELASTIC` | `1` | On-demand CUDA-pinned slabs (`0 MiB` at boot, zero-copy DMA, `cudaHostUnregister` + `MADV_DONTNEED` shrink; `0` = static upfront `cudaHostAlloc`) |
| `TINTERO_QWEN4_RAM_HEADROOM_MIB` | `2560` | Minimum OS `MemAvailable` floor always kept free for other apps (prevents swap/OOM while letting the expert pool reach full `9 GiB` speed whenever RAM is available) |
| `TINTERO_QWEN4_IDLE_TRIM_S` | `300` | Seconds of inactivity before compacting hot experts and freeing cold slabs to OS (`0` = off) |
| `TINTERO_QWEN4_IDLE_KEEP_MIB` | `3072` | Hot expert core retained in RAM after idle trim |
| `TINTERO_LOOP_GUARD` | `0` | Server-side repetition loop guard (`0` = off so structured/repeating row blocks are never cut; `1` = on) |
| `TINTERO_QWEN4_COLD_KEEP_TOP` | `1` | Protect the top-K highest-weight experts per token from cold pruning (prevents multilingual/long-form degradation) |
| `PRESENCE_PENALTY` | `0` | Optional presence penalty override (`0` keeps GPU `HEAD_PROXY` top-20 fast path enabled) |
| `TINTERO_QWEN4_PREFIX_PARK_MIB` | `2048` | Lazy host-RAM budget for parked conversations & system anchors |
| `TINTERO_QWEN4_ANCHOR_DISK_MAX` | `6` | Max persistent SSD system-prompt anchor files (`0` = RAM only) |
| `TINTERO_QWEN4_PREFILL_WINDOW` | `32768` | Single-window prefill batch size (uses pinned host residual when `> VRAM`) |

To persist local overrides (e.g. a custom NVMe mount), create `scripts/local.sh` (gitignored):
```bash
QWEN4_ROOT="/path/to/fast-nvme/qwen4-data"
```

---

## Reference Hardware & Upstream Research Baseline

| Dimension | Reference Machine |
|---|---|
| **GPU** | `NVIDIA GeForce RTX 3050 Laptop 6 GB` (`sm_86`, `5,826 MiB` usable VRAM, `192 GB/s` GDDR6, PCIe 4.0 ×8) |
| **CPU / RAM** | `Intel Core i5-12450HX` (`4P+4E = 8C/12T`, `AVX2`, `FMA`, `AVX-VNNI`), `19.2 GiB DDR5` (`zram0`) |
| **Exclusive Model** | [`sergiogmn/Qwen4-35B-A3B-Cyber-GGUF`](https://huggingface.co/sergiogmn/Qwen4-35B-A3B-Cyber-GGUF) (rev `2632aa1e9d49e6f005868d53ce26115cf102750d`) |
| **Primary / Fallback** | `Q4_K_M` (`30.63 GiB`, SHA-256 `ec9f7bb8...6d4a`) / `IQ4_XS` (`29.70 GiB`, SHA-256 `c387a3c7...6dbf`) |

### Upstream P20–P21 Strict 3-Trial Medians (`HOST_CACHE_MIB=8192`, `warmup=1, trials=3`)

Exact (`COLD_CAP=0`, unpruned `k=8`) and Approximate (`COLD_CAP=4`, middle layers `[6..34)` at `COLD_MID_CAP=3` with L2-RMS renormalization):

| Workload | Exact P18 (5-trial ref) | **Exact P21-B+C** (`CAP=0`) | Approx P18 (5-trial ref) | **Approx P21-B+C** (`CAP=4/3`) | Exact Gain vs P18 |
|---|---:|---:|---:|---:|---:|
| `REASONING_4K` | 19.44 (`5/5`) | **23.60 tok/s** (`3/3`, peak `24.30`) | 33.35 (`5/5`) | **33.47 tok/s** (`2/3`, peak `37.68`) | **+21.4%** |
| `VERBATIM_EDIT` | 16.04 (`5/5`) | **22.41 tok/s** (`3/3`, peak `22.70`) | 41.71 (`5/5`) | **43.85 tok/s** (`3/3`, peak `43.90`) | **+39.7%** |
| `SUSTAINED_2K` | 15.87 (`5/5`) | **17.55 tok/s** (`3/3`, peak `18.02`) | 28.92 (`5/5`) | **30.37 tok/s** (`3/3`, peak `30.78`) | **+10.6%** |
| `TOOL_CALLING` | 16.43 (`5/5`) | **17.19 tok/s** (`3/3`, peak `17.33`) | 28.34 (`5/5`) | **28.17 tok/s** (`3/3`, peak `29.38`) | **+4.6%** |
| `AGENTIC_REAL` | 12.87 (`5/5`) | **15.31 tok/s** (`3/3`, peak `16.49`) | 27.34 (`5/5`) | **28.82 tok/s** (`3/3`, peak `29.21`) | **+19.0%** |

Full benchmark receipts, roofline math, and 128K needle-in-a-haystack verification are documented in [Architecture & Roofline](docs/architecture.md) and [Evidence Ledger](docs/benchmarking.md).
