# Qwen4-35B-A3B (`unsloth/UD-Q3_K_XL`) on RTX 3050 6 GB (Daily-Driver Fork)

Run **`Qwen4-35B-A3B` (`unsloth/UD-Q3_K_XL`) sparse MoE** at **`262,144` context** on a **`6 GB VRAM` NVIDIA laptop** (`RTX 3050 Laptop`, `5,826 MiB` usable VRAM, `19 GiB` RAM, NVMe SSD) with **`incoai` DFlash2 `Q4_K_M`**, on-demand GPU Vision (**`mmproj-Q4_K_S`**), your own converted LoRA, **`< 1.5 s`** cached multi-turn & New-Chat latency, and **`~3 W P8`** idle power.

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
- **Bundled Rank-33 Cyber LoRA + INT8 Tensor Core Prefill**:
  - `engines/tintero` adds `mma16832_s8` INT8 Tensor Core prefill + grouped `__dp4a` verify for `IQ3_S` / `IQ4_XS` (`UD-Q3_K_XL`) and `cublasGemmEx` LoRA GEMM acceleration (**`728.9 tok/s`** cold `17.8K` prefill with LoRA active vs `124.1 tok/s` before).
  - Bundled [`loras/qwen4-cyber-lora.gguf`](loras/qwen4-cyber-lora.gguf) (`96.2 MiB`, rank `33`: 32 ORPO + 1 baked DWM refusal ablation) achieves **`0/5` false refusals** both with `COMPLIANCE=1` and `COMPLIANCE=0` — no separate DWM file needed.
- **Strict Qwen4 Thinking Controls**: Native `reasoning_effort` (`off`, `low`, `high`, `xhigh`, `auto`), `thinking_budget`, and zero `<think>` tag leakage (`python3 -m unittest serve.test_qwen4_thinking` in [`test_qwen4_thinking.py`](engines/tintero/serve/test_qwen4_thinking.py)).
- **Idle Power Efficiency (No GPU Driver Hacks)**: Zero-wakeup idle telemetry drops the GPU naturally to **`~3.1 W P8`** while resident, and `IDLE_UNLOAD_S=600` automatically unloads the model after 10 minutes idle to free 100% RAM/VRAM (reloads in `~5–9 s` + instant disk anchor restore).

---

## Default Stack Strict 3-Trial Benchmarks (`UD-Q3_K_XL` + `incoai` DFlash2 + LoRA)

Measured with [`scripts/bench_workloads.py`](scripts/bench_workloads.py) (`--warmup-trials 1 --trials 3`) on `RTX 3050 Laptop 6 GB` using the exact default `./scripts/launch.sh` stack (`unsloth/Qwen4-35B-A3B-UD-Q3_K_XL` + `incoai` DFlash2 `Q4_K_M` + `mmproj-Q4_K_S` + baked `qwen4-cyber-lora.gguf`, `VRAM 5,303 MiB`, `RSS 12,174.6 MiB`, **`Swap 0.0 MiB`**):

| Workload | Decode Median (Peak) | E2E TPS | TTFT | Prefill + Decode SSD | Pass | Gain vs P21 `Q4_K_M` |
|---|---:|---:|---:|---:|---:|---:|
| `VERBATIM_EDIT` | **74.12 tok/s** (`76.83`) | `73.91` | `0.011 s` | `0.0 + 133.04 MB` | `3/3` | **+69.0%** |
| `REASONING_4K` | **45.17 tok/s** (`49.00`) | `42.42` | `2.238 s` | `2,303.75 + 2,997.93 MB` | `2/3`* | **+35.0%** |
| `AGENTIC_REAL` | **44.51 tok/s** (`44.93`) | `30.47` | `1.326 s` | `3,511.87 + 814.39 MB` | `3/3` | **+54.4%** |
| `SUSTAINED_2K` | **43.88 tok/s** (`44.37`) | `43.81` | `0.076 s` | `0.0 + 805.12 MB` | `3/3` | **+44.5%** |
| `TOOL_CALLING` | **39.11 tok/s** (`42.47`) | `34.82` | `0.170 s` | `5.07 + 30.11 MB` | `3/3` | **+38.8%** |

*\*`REASONING_4K` trial 2 reported `has_14=True, has_path=True, has_8=False`.* Receipt: [`benchmarks/ud_q3kxl_incoai_lora_approx_3trial.json`](benchmarks/ud_q3kxl_incoai_lora_approx_3trial.json).

Verified end-to-end LoRA & Vision checks on the same stack:
- **Cold 17.8K Prefill (`LoRA active`, `off`)**: `17,776 tok` in `24.39 s` (**`728.9 tok/s`** effective).
- **On-Demand Vision (`Screenshot_20261211_172427.png`)**: `51 tok` in `8.26 s` total (`images on`).
- **Refusal Suite (`5` cyber prompts, `off` & `low`)**: **`0/5` refusals** (`COMPLIANCE=1`) and **`0/5` refusals** (`COMPLIANCE=0`) at `34.5–43.6 tok/s`.

## Live Cache & Prefill Benchmarks (`Q4_K_M` Baseline, RTX 3050 6 GB)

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
- CUDA Toolkit (`nvcc` in `/usr/local/cuda/bin` or `/opt/cuda/bin`), CMake `>= 3.24`, **Ninja** (`ninja-build`, used by default via `-G Ninja`), C++20 compiler, Python `>= 3.10`
- Fast NVMe SSD (`>= 32 GB` free for `UD-Q3_K_XL` `29 GB` + DFlash2 `230 MB` + `mmproj` `473 MB` + caches) and `16–24 GB+` system RAM

### 1. Clone & Build

```bash
git clone https://github.com/sh1nr4i/qwen4-35b-a3b-rtx3050.git
cd qwen4-35b-a3b-rtx3050
./scripts/build.sh --venv
```

`scripts/build.sh` automatically detects your GPU SM architecture (`CUDA_ARCH=native`), CPU AVX-VNNI support, Ninja/Make, and CPU cores, and creates `.venv` with `jinja2`, `regex`, and `numpy`.

### 2. Download Model, DFlash2 Q4_K_M & Vision mmproj Q4_K_S

Models are stored in `./qwen4-data/models` by default (override with `QWEN4_ROOT=/path/to/data` or `scripts/local.sh`):

```bash
./scripts/download.sh                   # Default: unsloth UD-Q3_K_XL (2 shards) + incoai DFlash2 Q4_K_M + mmproj Q4_K_S
# ./scripts/download.sh --no-mmproj     # Skip vision mmproj (text-only)
# ./scripts/download.sh --dflash2-only  # Only update incoai-dflash2-Qwen4-35B-A3B-Q4_K_M.gguf
# ./scripts/download.sh --mmproj-only   # Only update Qwen4-35B-A3B-mmproj-Q4_K_S.gguf
# ./scripts/download.sh Q4_K_M          # Alternative single-file Cyber Q4_K_M quant
```

Downloaded assets:
- **Base Model (`UD-Q3_K_XL`)**: [`unsloth/Qwen4-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) (`Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf` & `00002-of-00002.gguf`)
- **DFlash2 Drafter (`Q4_K_M`)**: [`foobarbif/incoai-Qwen4-35B-A3B-DFlash2-GGUF`](https://huggingface.co/foobarbif/incoai-Qwen4-35B-A3B-DFlash2-GGUF) (`incoai-dflash2-Qwen4-35B-A3B-Q4_K_M.gguf`, verified against `SHA256SUMS.txt`)
- **Vision Projector (`mmproj-Q4_K_S`)**: [`ponzles/Qwen4-35B-A3B-mmproj-GGUF`](https://huggingface.co/ponzles/Qwen4-35B-A3B-mmproj-GGUF) (`Qwen4-35B-A3B-mmproj-Q4_K_S.gguf`)

Uses `hf` CLI when available, and automatically falls back to multi-connection `aria2c` or `curl` on failure.

### 3. Build / Convert Your Own LoRA (Do Not Use Community LoRAs)

LoRA adapters are **not** downloaded from community repositories. Train your own adapter (see [`notebooks/trainqwen4-patched.ipynb`](notebooks/trainqwen4-patched.ipynb)) or use the bundled [`loras/qwen4-cyber-lora.gguf`](loras/qwen4-cyber-lora.gguf), and convert any PEFT safetensors directory (`adapter_config.json` + `adapter_model.safetensors`) locally using pure-stdlib Python:

```bash
./scripts/convert_lora.sh /path/to/your-peft-lora          # -> qwen4-data/models/loras/qwen4-cyber-lora.gguf
# ./scripts/download.sh --lora /path/to/your-peft-lora      # or convert during download
```

Or pass a PEFT directory directly at launch time and `launch.sh` will auto-convert it:

```bash
./scripts/launch.sh --lora /path/to/your-peft-lora
```

To bake rank-1 DWM refusal ablation directly into an existing self-converted rank-32 LoRA on `UD-Q3_K_XL` (upgrading it in place to rank-33 so no second adapter file is ever needed):

```bash
.venv/bin/python scripts/ablate_lora.py --lora qwen4-data/models/loras/qwen4-cyber-lora.gguf --scale 3.0
```

### 4. Launch the Server

```bash
./scripts/launch.sh                    # Default: unsloth UD-Q3_K_XL + incoai DFlash2 Q4_K_M, 262,144 ctx, auto Vision + local LoRA
./scripts/launch.sh --text-only        # Force text-only mode (faster startup, 0 vision overhead)
./scripts/launch.sh --no-lora          # Run base model without local LoRA
./scripts/launch.sh q4km-lossless      # Exact 100% unpruned k=8 (COLD_CAP=0)
./scripts/launch.sh --help             # Show all profiles and flags
```

If `qwen4-data/models/loras/qwen4-cyber-lora.gguf` or the bundled [`loras/qwen4-cyber-lora.gguf`](loras/qwen4-cyber-lora.gguf) is present, `launch.sh` automatically loads it at startup and sets `COMPLIANCE=1`. Use `--no-lora` to run the clean base model without any LoRA adapter.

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
| `TINTERO_QWEN4_HOST_CACHE_MIB` | `9216` (`UD-Q3_K_XL` / `Q4_K_M`) / `6144` (`q3km-*`) | Max host-RAM expert cache ceiling |
| `TINTERO_QWEN4_HOST_ELASTIC` | `1` | On-demand CUDA-pinned slabs (`0 MiB` at boot, zero-copy DMA, `cudaHostUnregister` + `MADV_DONTNEED` shrink; `0` = static upfront `cudaHostAlloc`) |
| `TINTERO_QWEN4_RAM_HEADROOM_MIB` | `2560` | Minimum OS `MemAvailable` floor always kept free for other apps (prevents swap/OOM while letting the expert pool reach full `9 GiB` speed whenever RAM is available) |
| `TINTERO_QWEN4_IDLE_TRIM_S` | `300` | Seconds of inactivity before compacting hot experts and freeing cold slabs to OS (`0` = off) |
| `TINTERO_QWEN4_IDLE_KEEP_MIB` | `3072` | Hot expert core retained in RAM after idle trim |
| `TINTERO_LOOP_GUARD` | `think` | Loop guard mode (`think` = closes stuck thinking/deliberation loops while leaving answers untouched; `all`, `0`) |
| `TINTERO_QWEN4_COLD_KEEP_TOP` | `1` | Protect the top-K highest-weight experts per token from cold pruning (prevents multilingual/long-form degradation) |
| `PRESENCE_PENALTY` | `0` | Optional presence penalty override (`0` keeps GPU `HEAD_PROXY` top-20 fast path enabled) |
| `TINTERO_QWEN4_PREFIX_PARK_MIB` | `2048` | Lazy host-RAM budget for parked conversations & system anchors |
| `TINTERO_QWEN4_PREFIX_DEBUG` | `0` | Log each request's prefix-cache decision (`reused`, live/gen tokens, parked entries) |
| `TINTERO_QWEN4_CPU_MOE_LOG` | `0` | Log the first CPU-MoE offload (layer, M, expert count, gate/up and down quant types) |
| `COMPLIANCE` | `1` (with LoRA) / `auto` | Neutralize a client's safety system prompt: remove safety sentences and append an authorization note (`1` = always when LoRA active, `auto` = when safety markers detected, `0` = off) |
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
| **Default Model** | [`unsloth/Qwen4-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) (`UD-Q3_K_XL`, 2 shards) + [`incoai DFlash2 Q4_K_M`](https://huggingface.co/foobarbif/incoai-Qwen4-35B-A3B-DFlash2-GGUF) + [`mmproj-Q4_K_S`](https://huggingface.co/ponzles/Qwen4-35B-A3B-mmproj-GGUF) |
| **Upstream Research Ref** | [`sergiogmn/Qwen4-35B-A3B-Cyber-GGUF`](https://huggingface.co/sergiogmn/Qwen4-35B-A3B-Cyber-GGUF) (`Q4_K_M` `30.63 GiB` / `IQ4_XS` `29.70 GiB` used in P20–P21 table below) |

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
