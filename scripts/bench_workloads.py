#!/usr/bin/env python3
"""
Standardized workload benchmark suite for Qwen4-35B-A3B-Cyber-GGUF on RTX 3050 6GB.
Frozen contract: 131,072 context, 16,384 max generation.
Strict Section-6 validity:
  - Rejects missing/invalid SSE usage.completion_tokens (no silent chunk-count fallback).
  - Splits SSD read_bytes into prefill_ssd_mb vs decode_ssd_mb at first-token arrival.
  - Compiles RUST_1K output with rustc (--edition 2021 --test).
  - Checks Python AST syntax on CODE_EDIT_1K, VERBATIM_EDIT, and AGENTIC_REAL.
  - Verifies both part (a) shortest path = 14 (0->1->3->4->5) and part (b) 8 distinct paths on REASONING_4K.
"""
import argparse
import ast
import json
import os
import pathlib
import re
import shutil
import statistics
import subprocess
import tempfile
import time
import urllib.request

RUST_1K_PROMPT = (
    "Implement a lock-free single-producer single-consumer (SPSC) bounded ring buffer "
    "in Rust using std::sync::atomic (AtomicUsize, align(64) padding to prevent false "
    "sharing), MaybeUninit<T>, Send/Sync impls, try_push, try_pop, and unit tests. No external crates."
)

CODE_EDIT_1K_PROMPT = (
    "Refactor the following Python async LRU cache + telemetry collector to fix race "
    "conditions on concurrent evictions, add bounded memory watermarks, expose Prometheus-"
    "compatible histogram buckets, and provide full pytest unit tests:\n\n"
    "```python\nimport asyncio, time\nclass AsyncCache:\n"
    "    def __init__(self, cap=128):\n        self.cap = cap\n"
    "        self.data = {}\n        self.ts = {}\n"
    "    async def get(self, k):\n        if k in self.data:\n"
    "            self.ts[k] = time.time()\n            return self.data[k]\n"
    "        return None\n"
    "    async def put(self, k, v):\n        if len(self.data) >= self.cap:\n"
    "            oldest = min(self.ts, key=self.ts.get)\n"
    "            del self.data[oldest]\n            del self.ts[oldest]\n"
    "        self.data[k] = v\n        self.ts[k] = time.time()\n```"
)

VERBATIM_FILE = """\
import os, json, logging
from dataclasses import dataclass

@dataclass
class ServerConfig:
    host: str = "127.0.0.1"
    port: int = 8080
    workers: int = 4
    timeout_s: int = 30
    enable_metrics: bool = False

def load_config(path: str) -> ServerConfig:
    if not os.path.exists(path):
        return ServerConfig()
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    return ServerConfig(
        host=raw.get("host", "127.0.0.1"),
        port=int(raw.get("port", 8080)),
        workers=int(raw.get("workers", 4)),
        timeout_s=int(raw.get("timeout_s", 30)),
        enable_metrics=bool(raw.get("enable_metrics", False)),
    )

def validate_config(cfg: ServerConfig) -> None:
    if cfg.port < 1 or cfg.port > 65535:
        raise ValueError(f"invalid port: {cfg.port}")
    if cfg.workers < 1:
        raise ValueError("workers must be >= 1")
"""

VERBATIM_EDIT_PROMPT = (
    "Return the complete updated file verbatim with only these 3 changes:\n"
    "1) Change default `timeout_s` from `30` to `60`.\n"
    "2) Change default `enable_metrics` from `False` to `True`.\n"
    "3) In `validate_config`, also raise `ValueError` if `cfg.timeout_s <= 0`.\n\n"
    f"```python\n{VERBATIM_FILE}```"
)

SUSTAINED_2K_PROMPT = (
    "Write a comprehensive, production-grade technical design document and complete C++20 "
    "implementation of a zero-copy slab allocator with thread-local caches, size classes, "
    "epoch-based reclamation, and diagnostic memory counters."
)

SUSTAINED_16K_PROMPT = (
    "Write an exhaustive, complete textbook-length reference implementation and architectural "
    "walkthrough of a B+Tree storage engine in Rust with write-ahead logging (WAL), "
    "buffer pool manager (clock-sweep eviction), ARIES recovery, MVCC snapshot isolation, "
    "and full unit/property tests. Do not abbreviate or use placeholders."
)

REASONING_4K_PROMPT = (
    "A weighted DAG has 6 vertices (0..5) with directed edges: "
    "0->1 (4), 0->2 (2), 1->2 (1), 1->3 (5), 2->3 (8), 2->4 (10), 3->4 (2), 3->5 (6), 4->5 (3). "
    "Find: (a) the exact shortest path length from 0 to 5 and the path, and "
    "(b) the exact number of distinct simple paths from 0 to 5. Verify every path step by step."
)

TOOLS_SCHEMA = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a file slice from the repository.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "start_line": {"type": "integer"},
                    "end_line": {"type": "integer"},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_tests",
            "description": "Execute pytest on a test path.",
            "parameters": {
                "type": "object",
                "properties": {"target": {"type": "string"}},
                "required": ["target"],
            },
        },
    },
]


def find_tintero_pid():
    try:
        out = subprocess.check_output(["pgrep", "-x", "tintero"], text=True).strip()
        return int(out.splitlines()[0]) if out else None
    except Exception:
        return None


def read_io_bytes(pid):
    if not pid:
        return None
    try:
        for line in pathlib.Path(f"/proc/{pid}/io").read_text().splitlines():
            if line.startswith("read_bytes:"):
                return int(line.split(":", 1)[1].strip())
    except Exception:
        pass
    return None


def _parse_kb_mib(val):
    if not val:
        return None
    m = re.search(r"(\d+)", val)
    return round(int(m.group(1)) / 1024.0, 1) if m else None


def read_telemetry(pid):
    smi = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used,memory.free,temperature.gpu,power.draw", "--format=csv,noheader,nounits"],
        text=True,
    ).strip()
    vram_used = None
    try:
        vram_used = int(float(smi.split(",")[0].strip()))
    except Exception:
        pass
    proc_mem = {}
    if pid:
        try:
            for line in pathlib.Path(f"/proc/{pid}/status").read_text().splitlines():
                for k in ("RssAnon", "VmRSS", "VmSwap", "VmPin"):
                    if line.startswith(k + ":"):
                        proc_mem[k] = line.split(":", 1)[1].strip()
        except Exception:
            pass
    return {
        "nvidia_smi": smi,
        "vram_used_mib": vram_used,
        "rss_mib": _parse_kb_mib(proc_mem.get("VmRSS")),
        "swap_mib": _parse_kb_mib(proc_mem.get("VmSwap")),
        "proc": proc_mem,
        "io_read_bytes": read_io_bytes(pid),
    }


def extract_code_block(text, lang):
    pat = re.compile(rf"```{lang}\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
    matches = pat.findall(text)
    if not matches:
        matches = re.findall(r"```\w*\s*\n(.*?)```", text, re.DOTALL)
    if not matches:
        return None
    return max(matches, key=len)


def verify_rust_compile(text):
    code = extract_code_block(text, "rust")
    if not code:
        return False, "no rust code block"
    rustc = shutil.which("rustc") or os.path.expanduser("~/.cargo/bin/rustc")
    if not os.path.exists(rustc):
        return False, f"rustc not found at {rustc}"
    with tempfile.TemporaryDirectory(prefix="qwen4_rustc_") as td:
        src = os.path.join(td, "lib.rs")
        out_bin = os.path.join(td, "test_bin")
        pathlib.Path(src).write_text(code, encoding="utf-8")
        proc = subprocess.run(
            [rustc, "--edition", "2021", "--test", src, "-o", out_bin],
            capture_output=True,
            text=True,
            timeout=30,
        )
        if proc.returncode == 0:
            return True, ""
        err = (proc.stderr or proc.stdout).strip().splitlines()
        return False, " | ".join(err[:3])[:240]


def verify_python_ast(text):
    code = extract_code_block(text, "python")
    if not code:
        return False, "no python code block"
    try:
        ast.parse(code)
        return True, ""
    except SyntaxError as e:
        return False, f"SyntaxError line {e.lineno}: {e.msg}"


def verify_reasoning_dag(text):
    # Exact ground truth for DAG 0..5:
    # (a) shortest path length = 14 via 0->1->3->4->5
    # (b) exact number of distinct simple paths = 8
    has_14 = bool(re.search(r"\\boxed\{14\}|(?:shortest|length|weight|cost|distance|minimum|\(a\))[^\n]{0,120}\b14\b", text, re.IGNORECASE))
    has_path = bool(re.search(r"0\s*(?:->|→|,)\s*1\s*(?:->|→|,)\s*3\s*(?:->|→|,)\s*4\s*(?:->|→|,)\s*5", text))
    has_8 = bool(re.search(r"\\boxed\{8\}|(?:distinct|simple|total|number of|count|\(b\))[^\n]{0,120}\b8\b|\b8\s+(?:distinct|simple)?\s*paths\b", text, re.IGNORECASE))
    ok = has_14 and has_path and has_8
    detail = f"has_14={has_14},has_path={has_path},has_8={has_8}"
    return ok, detail


def chat_req(url, messages, max_tokens, thinking=False, tools=None, pid=None):
    body = {
        "model": "qwen4",
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": thinking},
    }
    if tools:
        body["tools"] = tools
        body["tool_choice"] = "auto"
    req = urllib.request.Request(
        f"{url}/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    io0 = read_io_bytes(pid)
    io_first = None
    t0 = time.perf_counter()
    ttft = None
    chunks, rchunks = [], []
    tool_calls = {}
    usage = {}
    with urllib.request.urlopen(req, timeout=1800) as resp:
        for raw in resp:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data: "):
                continue
            data = line[6:]
            if data == "[DONE]":
                break
            obj = json.loads(data)
            if obj.get("usage"):
                usage = obj["usage"]
            delta = (obj.get("choices") or [{}])[0].get("delta", {})
            c = delta.get("content")
            rc = delta.get("reasoning_content")
            if c or rc or delta.get("tool_calls"):
                if ttft is None:
                    ttft = time.perf_counter() - t0
                    io_first = read_io_bytes(pid)
            if c:
                chunks.append(c)
            if rc:
                rchunks.append(rc)
            for tc in delta.get("tool_calls") or []:
                idx = tc.get("index", 0)
                slot = tool_calls.setdefault(idx, {"name": "", "arguments": ""})
                fn = tc.get("function") or {}
                if fn.get("name"):
                    slot["name"] += fn["name"]
                if fn.get("arguments"):
                    slot["arguments"] += fn["arguments"]
    dt = time.perf_counter() - t0
    io1 = read_io_bytes(pid)

    ct = usage.get("completion_tokens")
    if not isinstance(ct, int) or ct <= 0:
        raise RuntimeError(f"missing or invalid usage.completion_tokens in SSE response: {usage!r}")

    gen_dt = max(1e-6, dt - (ttft or 0.0))
    prefill_ssd_mb = round((io_first - io0) / (1024 * 1024), 2) if (io0 is not None and io_first is not None) else None
    decode_ssd_mb = round((io1 - io_first) / (1024 * 1024), 2) if (io_first is not None and io1 is not None) else None
    total_ssd_mb = round((io1 - io0) / (1024 * 1024), 2) if (io0 is not None and io1 is not None) else None
    return {
        "prompt_tokens": usage.get("prompt_tokens"),
        "completion_tokens": ct,
        "ttft_s": round(ttft or dt, 3),
        "total_s": round(dt, 3),
        "tps": round(ct / gen_dt, 2),
        "prefill_ssd_mb": prefill_ssd_mb,
        "decode_ssd_mb": decode_ssd_mb,
        "ssd_read_mb": total_ssd_mb,
        "text": "".join(chunks),
        "reasoning": "".join(rchunks),
        "tool_calls": [tool_calls[k] for k in sorted(tool_calls)],
    }


def run_single_workload(url, pid, name):
    ok = False
    check_detail = {}
    if name == "RUST_1K":
        r = chat_req(url, [{"role": "user", "content": RUST_1K_PROMPT}], 2048, pid=pid)
        has_kw = ("AtomicUsize" in r["text"] and "MaybeUninit" in r["text"])
        rustc_ok, rustc_err = verify_rust_compile(r["text"])
        ok = has_kw and rustc_ok
        check_detail = {"has_kw": has_kw, "rustc_ok": rustc_ok, "rustc_err": rustc_err}
    elif name == "CODE_EDIT_1K":
        r = chat_req(url, [{"role": "user", "content": CODE_EDIT_1K_PROMPT}], 2048, pid=pid)
        has_kw = ("AsyncCache" in r["text"] and "asyncio" in r["text"])
        ast_ok, ast_err = verify_python_ast(r["text"])
        ok = has_kw and ast_ok
        check_detail = {"has_kw": has_kw, "py_ast_ok": ast_ok, "py_ast_err": ast_err}
    elif name == "VERBATIM_EDIT":
        r = chat_req(url, [{"role": "user", "content": VERBATIM_EDIT_PROMPT}], 1024, pid=pid)
        has_edits = (
            "timeout_s: int = 60" in r["text"]
            and "enable_metrics: bool = True" in r["text"]
            and "timeout_s <= 0" in r["text"]
        )
        ast_ok, ast_err = verify_python_ast(r["text"])
        ok = has_edits and ast_ok
        check_detail = {"has_edits": has_edits, "py_ast_ok": ast_ok, "py_ast_err": ast_err}
    elif name == "SUSTAINED_2K":
        r = chat_req(url, [{"role": "user", "content": SUSTAINED_2K_PROMPT}], 2048, pid=pid)
        ok = (r["completion_tokens"] >= 512)
    elif name == "SUSTAINED_16K":
        r = chat_req(url, [{"role": "user", "content": SUSTAINED_16K_PROMPT}], 16384, pid=pid)
        ok = (r["completion_tokens"] >= 2048)
    elif name == "REASONING_4K":
        r = chat_req(url, [{"role": "user", "content": REASONING_4K_PROMPT}], 4096, thinking=True, pid=pid)
        ok, detail = verify_reasoning_dag(r["text"])
        check_detail = {"dag_check": detail}
    elif name == "TOOL_CALLING":
        r = chat_req(
            url,
            [{"role": "user", "content": "Read lines 10 to 40 of src/cache.py and then tell me what it does."}],
            512,
            tools=TOOLS_SCHEMA,
            pid=pid,
        )
        ok = any(tc["name"] == "read_file" and "cache.py" in tc["arguments"] for tc in r["tool_calls"])
    elif name == "AGENTIC_REAL":
        msgs = [
            {"role": "user", "content": "Tests fail in tests/test_lru.py (`AssertionError: evicted active key`). Call read_file on src/lru.py lines 1-60 once, then directly provide the fixed LRUCache class without further tool calls."},
        ]
        r1 = chat_req(url, msgs, 512, tools=TOOLS_SCHEMA, pid=pid)
        tcalls = r1["tool_calls"][:1] or [{"name": "read_file", "arguments": '{"path":"src/lru.py","start_line":1,"end_line":60}'}]
        msgs.append({
            "role": "assistant",
            "content": r1["text"] or None,
            "tool_calls": [{"id": "call_1", "type": "function", "function": tcalls[0]}],
        })
        msgs.append({
            "role": "tool", "tool_call_id": "call_1",
            "content": (
                "class LRUCache:\n"
                "    def __init__(self, cap):\n"
                "        self.cap = cap\n"
                "        self.d = {}\n"
                "    def get(self, k):\n"
                "        return self.d.get(k)  # BUG: does not mark k as recently used\n"
                "    def put(self, k, v):\n"
                "        if k not in self.d and len(self.d) >= self.cap:\n"
                "            self.d.pop(next(iter(self.d)))\n"
                "        self.d[k] = v\n"
            ),
        })
        r2 = chat_req(url, msgs, 1024, pid=pid)
        dec_dt = max(1e-6, (r1["total_s"] - r1["ttft_s"]) + (r2["total_s"] - r2["ttft_s"]))
        tot_ct = r1["completion_tokens"] + r2["completion_tokens"]
        prefill_mb = None
        decode_mb = None
        total_mb = None
        if r1["prefill_ssd_mb"] is not None and r2["prefill_ssd_mb"] is not None:
            prefill_mb = round(r1["prefill_ssd_mb"] + r2["prefill_ssd_mb"], 2)
            decode_mb = round(r1["decode_ssd_mb"] + r2["decode_ssd_mb"], 2)
            total_mb = round(r1["ssd_read_mb"] + r2["ssd_read_mb"], 2)
        r = {
            "prompt_tokens": (r1["prompt_tokens"] or 0) + (r2["prompt_tokens"] or 0),
            "completion_tokens": tot_ct,
            "ttft_s": r1["ttft_s"],
            "turn2_ttft_s": r2["ttft_s"],
            "total_s": round(r1["total_s"] + r2["total_s"], 3),
            "tps": round(tot_ct / dec_dt, 2),
            "e2e_tps": round(tot_ct / max(1e-6, r1["total_s"] + r2["total_s"]), 2),
            "prefill_ssd_mb": prefill_mb,
            "decode_ssd_mb": decode_mb,
            "ssd_read_mb": total_mb,
        }
        has_tc = any(tc["name"] == "read_file" and "lru.py" in tc["arguments"] for tc in r1["tool_calls"])
        has_fix = ("OrderedDict" in r2["text"] or "move_to_end" in r2["text"] or "pop(" in r2["text"])
        ast_ok, ast_err = verify_python_ast(r2["text"])
        ok = has_tc and has_fix and ast_ok
        check_detail = {"has_tc": has_tc, "has_fix": has_fix, "py_ast_ok": ast_ok, "py_ast_err": ast_err}
    else:
        raise ValueError(f"Unknown workload: {name}")

    tel1 = read_telemetry(pid)
    e2e = r.get("e2e_tps", round(r["completion_tokens"] / max(1e-6, r["total_s"]), 2))
    out = {
        "workload": name,
        "tps": r["tps"],
        "e2e_tps": e2e,
        "ttft_s": r["ttft_s"],
        "total_s": r["total_s"],
        "prompt_tokens": r["prompt_tokens"],
        "completion_tokens": r["completion_tokens"],
        "prefill_ssd_mb": r.get("prefill_ssd_mb"),
        "decode_ssd_mb": r.get("decode_ssd_mb"),
        "ssd_read_mb": r.get("ssd_read_mb"),
        "vram_used_mib": tel1.get("vram_used_mib"),
        "rss_mib": tel1.get("rss_mib"),
        "swap_mib": tel1.get("swap_mib"),
        "ok": ok,
    }
    if check_detail:
        out["check"] = check_detail
    if "turn2_ttft_s" in r:
        out["turn2_ttft_s"] = r["turn2_ttft_s"]
    return out


ALL_WORKLOADS = [
    "RUST_1K", "CODE_EDIT_1K", "VERBATIM_EDIT", "SUSTAINED_2K",
    "AGENTIC_REAL", "REASONING_4K", "TOOL_CALLING",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--workloads", nargs="+", default=ALL_WORKLOADS)
    ap.add_argument("--trials", type=int, default=5)
    ap.add_argument("--warmup-trials", type=int, default=1)
    ap.add_argument("--out", default="benchmarks/cyber_workloads.json")
    args = ap.parse_args()

    pid = find_tintero_pid()
    chat_req(args.url, [{"role": "user", "content": "Say ok."}], 16, pid=pid)

    summary = {}
    traces = {}
    cold_traces = {}
    for w in args.workloads:
        for wt in range(args.warmup_trials):
            wrec = run_single_workload(args.url, pid, w)
            wrec["warmup_trial"] = wt
            cold_traces[w] = wrec
            print(
                f"{w}[warmup]: {wrec['tps']} tok/s (e2e {wrec['e2e_tps']}), TTFT={wrec['ttft_s']}s, "
                f"ssd={wrec['prefill_ssd_mb']}+{wrec['decode_ssd_mb']}MB, ok={wrec['ok']}",
                flush=True,
            )
        runs = []
        for t in range(args.trials):
            rec = run_single_workload(args.url, pid, w)
            rec["trial"] = t
            runs.append(rec)
            print(
                f"{w}[{t}]: {rec['tps']} tok/s (e2e {rec['e2e_tps']}), TTFT={rec['ttft_s']}s, "
                f"ssd={rec['prefill_ssd_mb']}+{rec['decode_ssd_mb']}MB, tok={rec['completion_tokens']}, ok={rec['ok']}",
                flush=True,
            )
        traces[w] = runs
        summary[w] = {
            "tps_median": round(statistics.median([x["tps"] for x in runs]), 2),
            "e2e_tps_median": round(statistics.median([x["e2e_tps"] for x in runs]), 2),
            "ttft_median_s": round(statistics.median([x["ttft_s"] for x in runs]), 3),
            "prefill_ssd_median_mb": round(statistics.median([x["prefill_ssd_mb"] for x in runs if x["prefill_ssd_mb"] is not None]), 2) if any(x["prefill_ssd_mb"] is not None for x in runs) else None,
            "decode_ssd_median_mb": round(statistics.median([x["decode_ssd_mb"] for x in runs if x["decode_ssd_mb"] is not None]), 2) if any(x["decode_ssd_mb"] is not None for x in runs) else None,
            "pass_rate": f"{sum(1 for x in runs if x['ok'])}/{len(runs)}",
        }

    out = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "trials": args.trials,
        "strict_v2": True,
        "summary": summary,
        "cold_traces": cold_traces,
        "traces": traces,
        "telemetry": read_telemetry(pid),
    }
    pathlib.Path(args.out).write_text(json.dumps(out, indent=2))
    print(f"SAVED {args.out}")


if __name__ == "__main__":
    main()
