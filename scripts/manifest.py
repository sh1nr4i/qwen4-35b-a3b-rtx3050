#!/usr/bin/env python3
"""Record the machine this repository's numbers were measured on.

G00 of the evidence contract: capture the hardware, OS, toolchain and model
files once, so every benchmark artifact can point at a manifest instead of
re-describing the box. Reads only what an unprivileged user can; anything that
needs root is recorded as unavailable rather than silently skipped.

Usage: scripts/manifest.py [--hash]   (--hash also hashes the model shards)
Writes benchmarks/machine-manifest.json and prints a short summary.
"""
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "benchmarks", "machine-manifest.json")


def run(cmd):
    """stdout of a command, or None when it is missing or fails."""
    if shutil.which(cmd[0]) is None:
        return None
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    except (subprocess.TimeoutExpired, OSError):
        return None
    return p.stdout.strip() if p.returncode == 0 and p.stdout.strip() else None


def read(path):
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            return f.read().strip()
    except OSError:
        return None


def key_values(text):
    out = {}
    for line in (text or "").splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            out[k.strip()] = v.strip()
    return out


def meminfo():
    mi = key_values(read("/proc/meminfo"))
    return {k: mi.get(k) for k in ("MemTotal", "MemAvailable", "SwapTotal", "SwapFree", "Zswap")}


def swap():
    """Per-device swap, with its priority: zram outranks the disk swapfile here."""
    devs = []
    for line in (read("/proc/swaps") or "").splitlines()[1:]:
        f = line.split()
        devs.append({"device": f[0], "type": f[1], "size_kib": int(f[2]), "used_kib": int(f[3]), "priority": int(f[4])})
    zram = {}
    for line in (run(["zramctl", "--noheadings", "--bytes"]) or "").splitlines():
        f = line.split()
        if len(f) >= 6:
            zram[f[0]] = {"algorithm": f[1], "disksize": int(f[2]), "data": int(f[3]), "compressed": int(f[4]), "streams": f[5]}
    for d in devs:
        d.update(zram.get(d["device"], {}))
    return devs


def sysctls():
    keys = ["vm.swappiness", "vm.page-cluster", "vm.vfs_cache_pressure", "vm.min_free_kbytes",
            "vm.watermark_scale_factor", "vm.dirty_bytes", "kernel.sched_autogroup_enabled"]
    out = {}
    for k in keys:
        out[k] = (run(["sysctl", "-n", k]) or "").strip() or None
    return out


def cpu():
    info = key_values(read("/proc/cpuinfo"))
    lscpu = key_values(run(["lscpu"]))
    flags = set((info.get("flags") or "").split())
    return {
        "model": info.get("model name"),
        "microcode": info.get("microcode"),
        "vendor": info.get("vendor_id"),
        "sockets": lscpu.get("Socket(s)"),
        "cores": lscpu.get("Core(s) per socket"),
        "threads_per_core": lscpu.get("Thread(s) per core"),
        "logical_cpus": lscpu.get("CPU(s)"),
        "max_mhz": lscpu.get("CPU max MHz"),
        "min_mhz": lscpu.get("CPU min MHz"),
        "cache": {k: lscpu.get(k) for k in ("L1d cache", "L1i cache", "L2 cache", "L3 cache")},
        "instructions": sorted(flags & {"avx", "avx2", "fma", "f16c", "avx512f", "avx512_vnni",
                                        "avx_vnni", "amx_tile", "sha_ni", "sse4_2"}),
        "hybrid": bool(flags & {"hybrid"}),
        "numa_nodes": len([n for n in os.listdir("/sys/devices/system/node") if n.startswith("node")]) if os.path.isdir("/sys/devices/system/node") else None,
        "governor": read("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor"),
        "governor_all": sorted(set(
            read(f"/sys/devices/system/cpu/cpu{i}/cpufreq/scaling_governor") or ""
            for i in range(os.cpu_count() or 0))),
        "no_turbo": read("/sys/devices/system/cpu/intel_pstate/no_turbo"),
        "power_management": os.path.isdir("/sys/devices/system/cpu/intel_pstate"),
    }


def gpu():
    q = ["name", "memory.total", "memory.used", "driver_version", "clocks.current.graphics",
         "clocks.max.graphics", "clocks.current.memory", "clocks.max.memory", "power.limit",
         "enforced.power.limit", "temperature.gpu", "pcie.link.gen.current", "pcie.link.gen.max",
         "pcie.link.width.current", "pcie.link.width.max", "compute_cap", "persistence_mode"]
    out = run(["nvidia-smi", f"--query-gpu={','.join(q)}", "--format=csv,noheader"])
    if out is None:
        return None
    vals = [v.strip() for v in out.splitlines()[0].split(",")]
    return dict(zip(q, vals)) | {
        "clocks_locked": run(["nvidia-smi", "--query-gpu=clocks.applications.graphics", "--format=csv,noheader"]),
        "cuda_version": (re.search(r"CUDA (?:UMD )?Version: ([0-9.]+)", run(["nvidia-smi"]) or "") or [None, None])[1],
    }


def storage():
    lsblk = run(["lsblk", "-J", "-o", "NAME,SIZE,TYPE,MOUNTPOINT,MODEL,ROTA,SCHED,PHY-SEC,LOG-SEC,FSTYPE"])
    return {
        "lsblk": json.loads(lsblk) if lsblk else None,
        "mounts": run(["findmnt", "-o", "TARGET,SOURCE,FSTYPE,OPTIONS", "/home", "/boot", "/"]),
        "df": run(["df", "-hT", "/home", "/"]),
        "smart": run(["smartctl", "-a", "/dev/nvme0n1"]) is not None,  # needs root, recorded for honesty
    }


def engine():
    """The vendored llama.cpp engine: its CMake version and the commit this tree sits on."""
    rel = "engines/llama.cpp"
    cmake = read(os.path.join(ROOT, rel, "CMakeLists.txt")) or ""
    parts = dict(re.findall(r"set\(LLAMA_VERSION_(MAJOR|MINOR|PATCH)\s+(\d+)\)", cmake))
    return {
        "path": rel,
        "version": ".".join(parts[k] for k in ("MAJOR", "MINOR", "PATCH")) if len(parts) == 3 else None,
        "commit": run(["git", "-C", ROOT, "rev-parse", "HEAD"]),
        "dirty": bool(run(["git", "-C", ROOT, "status", "--porcelain", "--", rel])),
    }


def toolchain():
    return {
        "kernel": run(["uname", "-r"]),
        "os": (read("/etc/os-release") or "").splitlines(),
        "nvcc": run(["nvcc", "--version"]),
        "gcc": run(["gcc", "--version"]),
        "cmake": run(["cmake", "--version"]),
        "rustc": run(["rustc", "--version"]),
        "python": run(["python3", "--version"]),
        "llama_cpp_engine": engine(),
        "repo_head": run(["git", "-C", ROOT, "rev-parse", "HEAD"]),
        "repo_dirty": bool(run(["git", "-C", ROOT, "status", "--porcelain"])),
    }


def models(with_hash):
    # same roots as scripts/common.sh, so the manifest describes the files the
    # launch scripts actually serve
    root = os.environ.get("QWEN4_ROOT", os.path.expanduser("~/qwen4"))
    d = os.environ.get("MODELS", os.path.join(root, "models"))
    out = []
    if not os.path.isdir(d):
        return out
    for base, _, files in os.walk(d):
        for f in sorted(files):
            if not f.endswith(".gguf"):
                continue
            p = os.path.join(base, f)
            size = os.path.getsize(p)
            entry = {"path": os.path.relpath(p, d), "bytes": size}
            if with_hash:
                h = hashlib.sha256()
                with open(p, "rb") as fh:
                    for chunk in iter(lambda: fh.read(1 << 24), b""):
                        h.update(chunk)
                entry["sha256"] = h.hexdigest()
            out.append(entry)
    return out


def main():
    with_hash = "--hash" in sys.argv
    manifest = {
        "generated_by": "scripts/manifest.py",
        "cpu": cpu(),
        "memory": meminfo(),
        "swap": swap(),
        "sysctls": sysctls(),
        "gpu": gpu(),
        "storage": storage(),
        "toolchain": toolchain(),
        "models_root": os.environ.get("MODELS", os.path.join(os.environ.get("QWEN4_ROOT", os.path.expanduser("~/qwen4")), "models")),
        "models": models(with_hash),
        "notes": {
            "rootless": "clocks, power limits, SMART data and swap configuration need root; values here are what an unprivileged process sees.",
            "swap": "zram (priority 100) is used before the disk swapfile (priority -1), so anonymous pages compress in RAM first and only spill to NVMe when zram is full.",
        },
    }
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    tmp = OUT + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, sort_keys=False)
        f.write("\n")
    os.replace(tmp, OUT)

    g = manifest["gpu"] or {}
    print(f"wrote {os.path.relpath(OUT, ROOT)}")
    print(f"  {manifest['cpu']['model']} · {manifest['cpu']['logical_cpus']} threads · {manifest['memory']['MemTotal']}")
    print(f"  {g.get('name')} · {g.get('memory.total')} · driver {g.get('driver_version')} · CUDA {g.get('cuda_version')}")
    print(f"  swap: " + ", ".join(f"{s['device']} prio {s['priority']}" for s in manifest["swap"]))
    print(f"  vm.swappiness = {manifest['sysctls']['vm.swappiness']}")
    print(f"  models: {len(manifest['models'])} shards" + (" (hashed)" if with_hash else " (no hashes; pass --hash)"))


if __name__ == "__main__":
    main()
