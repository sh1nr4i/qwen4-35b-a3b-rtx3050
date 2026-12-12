# Qwen4-35B-A3B-Cyber on RTX 3050 6 GB

Serving a `30.63 GiB` sparse MoE at `131,072` context on a `5,826 MiB` VRAM laptop is a **data-movement problem**, not a GPU FLOPs problem. This repository documents hardware-specific inference research on one machine using a stripped, `sm_86` + `AVX-VNNI` fork of [`GodGMN/tintero`](https://github.com/GodGMN/tintero) (`engines/tintero/`).

[Architecture & Roofline](docs/architecture.md) · [Evidence Ledger](docs/benchmarking.md) · [Reproduce](docs/reproduce.md)

## Frozen Contract & Hardware

| Dimension | Specification |
|---|---|
| **GPU** | `NVIDIA GeForce RTX 3050 Laptop 6 GB` (`sm_86`, `5,826 MiB` usable VRAM, `192 GB/s` GDDR6, PCIe 4.0 ×8 = `12.74 GB/s` H2D) |
| **CPU / RAM** | `Intel Core i5-12450HX` (`4P+4E = 8C/12T`, `AVX2`, `FMA`, `AVX-VNNI` `32.1 GB/s`), `19.2 GiB DDR5` (`zram0`) |
| **Storage** | `nvme1n1` Samsung PM9A1 TLC (`/`, `1.78 / 3.41 / 4.55 GB/s` QD1/3/6 `O_DIRECT`, primary); `nvme0n1` Micron QLC (`/nixcord/data`, `0.68–0.90 GB/s`) |
| **Exclusive Model** | [`sergiogmn/Qwen4-35B-A3B-Cyber-GGUF`](https://huggingface.co/sergiogmn/Qwen4-35B-A3B-Cyber-GGUF) (rev `2632aa1e9d49e6f005868d53ce26115cf102750d`) |
| **Primary / Fallback** | `Q4_K_M` (`30.63 GiB`, SHA-256 `ec9f7bb8...6d4a`) / `IQ4_XS` (`29.70 GiB`, SHA-256 `c387a3c7...6dbf`) |
| **Context / Gen** | `131,072` context, `16,384` max generation (`llama.cpp` + `256K` retired; preserved in [ledger](docs/benchmarking.md)) |

## Headline Results (Two-Track Discipline)

Exact (`COLD_CAP=0`, unpruned `k=8`) and Approximate (`COLD_CAP=4`, middle layers `[6..34)` at `COLD_MID_CAP=3` with L2-RMS renormalization) are tracked strictly separately across all receipts.

### Latest P20–P21 Strict 3-Trial Medians on Samsung PM9A1 (`HOST_CACHE_MIB=8192`, `warmup=1, trials=3`)

| Workload | Exact P18 (5-trial ref) | Exact P20b (`fast-promote`) | **Exact P21-B+C** (`CAP=0`) | Approx P18 (5-trial ref) | **Approx P21-B+C** (`CAP=4/3`) | Exact Gain vs P18 |
|---|---:|---:|---:|---:|---:|---:|
| `REASONING_4K` | 19.44 (`5/5`) | 21.00 (`3/3`) | **23.60 tok/s** (`3/3`, peak `24.30`) | 33.35 (`5/5`) | **33.47 tok/s** (`2/3`†, peak `37.68`) | **+21.4%** |
| `VERBATIM_EDIT` | 16.04 (`5/5`) | 17.75 (`3/3`) | **22.41 tok/s** (`3/3`, peak `22.70`) | 41.71 (`5/5`) | **43.85 tok/s** (`3/3`, peak `43.90`) | **+39.7%** |
| `SUSTAINED_2K` | 15.87 (`5/5`) | 17.09 (`3/3`) | **17.55 tok/s** (`3/3`, peak `18.02`) | 28.92 (`5/5`) | **30.37 tok/s** (`3/3`, peak `30.78`) | **+10.6%** |
| `TOOL_CALLING` | 16.43 (`5/5`) | 16.47 (`3/3`) | **17.19 tok/s** (`3/3`, peak `17.33`) | 28.34 (`5/5`) | **28.17 tok/s** (`3/3`, peak `29.38`) | **+4.6%** |
| `AGENTIC_REAL` | 12.87 (`5/5`) | 13.62 (`3/3`) | **15.31 tok/s** (`3/3`, peak `16.49`) | 27.34 (`5/5`) | **28.82 tok/s** (`3/3`, peak `29.21`) | **+19.0%** |

*†Approx P21-B+C `REASONING_4K` trial 1 missed `has_8=False` (`has_14=True, has_path=True`); `0.0 MiB` swap across all Approx P21-B+C trials. Full 7-workload P15/P18 5-trial baseline (including `RUST_1K` and `CODE_EDIT_1K`) preserved in [Evidence Ledger](docs/benchmarking.md).*

### Key Verified Milestones

- **P15–P21 Exact (`COLD_CAP=0`) Breakthrough:** Flattened `O_DIRECT` PM9A1 reads (`P15`), async CPU-RAM || GPU-Miss overlap (`P16`), persistent `4P+4E` `ColdMoeWorkerPool` + zero-barrier `AVX-VNNI` (`P17`), zero-alloc `get_ram_ptr_touch` (`P18`), gated fast-promote bandit (`P20b/c`), grouped `Q4_K x Q8_1 __dp4a` on `use_overlap` (`P21-B`), and async CPU-RAM MoE overlapped with NVMe `O_DIRECT` `fetch_batch` via `P.pin[s]` slot pinning (`P21-C`) swept 5/5 Exact workloads (`15/15` pass): **`REASONING_4K` `23.60 tok/s`** (`24.30` peak, `+21.4%` vs P18), **`VERBATIM_EDIT` `22.41 tok/s`** (`+39.7%` vs P18), **`AGENTIC_REAL` `15.31 tok/s`** (`+19.0%` vs P18) ([receipt](benchmarks/p21bc_exact_3trial.json)).
- **P20c + P21-B+C Approx (`COLD_CAP=4, MID=3`):** Gated fast-promote bandit + grouped `__dp4a` + async overlap pushed `VERBATIM_EDIT` to **`43.85 tok/s`** (`43.90` peak, `+5.1%` vs P18), `SUSTAINED_2K` to **`30.37 tok/s`** (`+5.0%`), `AGENTIC_REAL` to **`28.82 tok/s`** (`+5.4%`), and `REASONING_4K` to **`37.68 tok/s` peak** with **`0.0 MiB` swap** ([receipt](benchmarks/p21bc_approx_3trial.json)).
- **6 GB Silicon Roofline:** Usable VRAM holds `21` experts/layer (`8.2%` of MoE). Zero-overhead hardware floor on `Q4_K_M` is **`~133 tok/s`** (`57 MiB/tok` PCIe `4.5 ms` + `3.8 MB/tok` SSD `0.8 ms` + `2.91 GiB` dense `2.2 ms`). Widening `M > 8` (`P19` 63-token copy-verify) thrashes the `21`-slot cache (`40.52 -> 29.49 tok/s`) and was reverted.
- **Exact `128K` Needle Gate (`114,699` tok, 10-domain filler):** **`21.38 tok/s`** decode, **`3/3` needles PASS** (`10%/50%/90%`), `5,563 MiB` VRAM ([receipt](benchmarks/cyber_q4km_128k_exact_p11_p12.json)).
- **Quality Gate (10-case + PPL):** Both Exact (`CAP=0`, `PPL 1.441`) and Approx (`CAP=4, MID=3`, `PPL 1.518`) score **`9/10` PASS** (`6/6` needle, `tool/weather_paris` PASS).

## Quick Start

### 1. Build Engine & Python Environment

Requires Linux, NVIDIA CUDA Toolkit (`nvcc`), CMake `>= 3.24`, and Python `>= 3.10`.

```bash
./scripts/build.sh --venv          # builds engines/tintero/build/tintero (auto-detects GPU SM arch & AVX-VNNI) + .venv
```

### 2. Download Model & DFlash2 Drafter

Models are stored locally in `./qwen4-data/models` by default (override with `QWEN4_ROOT=/path/to/data` or `scripts/local.sh`):

```bash
./scripts/download.sh Q4_K_M       # Q4_K_M (30.6 GiB) + DFlash2 Q8_0 (auto-uses hf or aria2c/curl)
# Optional: ./scripts/download.sh Q4_K_M --mmproj   # also fetch mmproj for Vision
```

### 3. Launch Server (262K Context, Persistent Prefix Cache, On-Demand Vision)

```bash
./scripts/launch.sh                # Default: Q4_K_M + DFlash2, 262,144 ctx, auto Vision if mmproj+tintero-vision present
./scripts/launch.sh --text-only    # Force pure text-only mode (faster boot, 0 vision overhead)
./scripts/launch.sh q4km-lossless  # Exact 100% unpruned k=8 baseline
```

- **OpenAI & Anthropic API**: `http://127.0.0.1:8080/v1` (`/v1/chat/completions`, `/v1/responses`, `/v1/messages`)
- **Live Text-Only ↔ Vision Switch**: `POST /models/vision/off` or `POST /models/vision/on` (or select `<model>-text` as the model ID in clients)
- **Daily-Driver Efficiency**:
  - **Persistent System-Prompt Anchor Cache** (`qwen4-data/prefix-cache`): 94–99.9% cache hit on New Chats, effort switches (`off`/`low`/`high`/`xhigh`), auto-title calls, and even after full server restarts (`~1–3 s` vs `40–45 s`).
  - **2048 MiB Tiered Prefix Parking + Raw Assistant Turn Replay**: survives 100K+ contexts across interleaved side calls and tool-call / thinking turns (`99.9%` `GenEnd` hit).
  - **Zero-Wakeup Idle Telemetry + Idle Auto-Unload (`IDLE_UNLOAD_S=600`)**: drops GPU to idle `P8` (~3 W) immediately when idle and frees RAM/VRAM after 10 min of inactivity.
  - **Single-Window Pinned-Host Prefill (`32K`)**: processes 14K–32K cold prompts in a single weight sweep (`+46%` faster cold prefill) with `0 MiB` extra VRAM.
