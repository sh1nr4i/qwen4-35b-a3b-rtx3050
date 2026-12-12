#!/usr/bin/env python3
"""
Tokenizer-exact 128K (114,688 prompt + 16,384 gen headroom = 131,072) multi-needle
occupied-context benchmark with diverse non-repetitive technical/prose filler.
Splits prefill vs decode SSD I/O and validates 3 distinct needles at 10%, 50%, 90% depth.
"""
import argparse
import hashlib
import json
import os
import pathlib
import random
import sys
import time

_REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT / "engines" / "tintero"))
sys.path.insert(0, str(_REPO_ROOT / "scripts"))

from serve.strata_tokenizer import Tokenizer
from bench_workloads import chat_req, find_tintero_pid, read_telemetry

DOMAINS = [
    ("distributed_consensus", ["quorum", "raft_term", "paxos_ballot", "lease_epoch", "wal_segment", "snapshot_crc", "leader_heartbeat", "commit_index"]),
    ("compiler_codegen", ["ssa_block", "dominator_tree", "register_spill", "loop_unroll", "vector_lane", "alias_set", "inlining_budget", "phi_node"]),
    ("marine_ecology", ["thermocline", "pelagic_zone", "benthic_vent", "salinity_psu", "phytoplankton", "upwelling_flux", "abyssal_trench", "coral_calcification"]),
    ("cryptography", ["lattice_basis", "merkle_root", "nonce_reuse", "elliptic_curve", "sponge_rate", "zero_knowledge", "key_schedule", "side_channel"]),
    ("astrophysics", ["accretion_disk", "pulsar_timing", "redshift_z", "spectroscopy", "gravitational_lens", "coronal_mass", "neutrino_flux", "exoplanet_transit"]),
    ("structural_eng", ["cantilever_span", "shear_modulus", "buckling_load", "prestressed_beam", "seismic_damper", "fatigue_cycle", "truss_node", "thermal_expansion"]),
    ("acoustics", ["reverberation_rt60", "helmholtz_cavity", "standing_wave", "anechoic_wedge", "phase_coherence", "harmonic_overtone", "impedance_match", "diffraction_grating"]),
    ("cartography", ["mercator_warp", "geodetic_datum", "contour_interval", "azimuth_bearing", "triangulation_net", "bathymetry_grid", "orthophoto_tile", "loxodrome_arc"]),
    ("botany", ["xylem_tension", "stomatal_conductance", "mycorrhizal_web", "photoperiodism", "meristem_apex", "chlorophyll_peak", "rhizome_node", "pollination_vector"]),
    ("operating_systems", ["page_table_walk", "tlb_shootdown", "futex_waitqueue", "rcu_grace_period", "slab_freelist", "epoll_ready", "numa_node", "irq_affinity"]),
]

VERBS = [
    "measured", "calibrated", "diverged from", "stabilized across", "perturbed",
    "reconciled", "amplified", "attenuated", "interpolated", "partitioned",
    "validated against", "decoupled from", "synchronized with", "compressed into",
]

ADJECTIVES = [
    "transient", "asymptotic", "monotonic", "anisotropic", "deterministic",
    "stochastic", "orthogonal", "non-stationary", "hierarchical", "adaptive",
    "bounded", "sparse", "resonant", "differential",
]


def make_unique_paragraph(idx: int, rng: random.Random) -> str:
    domain, terms = DOMAINS[idx % len(DOMAINS)]
    t1, t2, t3, t4 = rng.sample(terms, 4)
    v1, v2 = rng.sample(VERBS, 2)
    a1, a2 = rng.sample(ADJECTIVES, 2)
    h = hashlib.sha256(f"sec-{idx}-{domain}-{t1}".encode()).hexdigest()[:10]
    val1 = round(rng.uniform(0.05, 999.95), 3)
    val2 = rng.randint(12, 98765)
    year = rng.randint(1974, 2026)
    month = rng.choice(["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"])
    return (
        f"[Log #{idx:05d} | {domain} | ref:{h} | {month}-{year}] "
        f"Field observation {val2} recorded that {a1} {t1} {v1} the baseline {t2} "
        f"at threshold {val1}, while secondary {a2} {t3} {v2} downstream {t4} "
        f"under controlled variance without violating invariant boundaries.\n"
    )


def build_exact_prompt(tok: Tokenizer, target_tokens: int, needles: list[tuple[float, str, str]]) -> tuple[str, int]:
    rng = random.Random(20261209)
    header = (
        "You are auditing a long multi-domain engineering archive. "
        "Read all entries carefully. Three audit vault keys are embedded at different depths. "
        "At the end, return all three vault keys exactly.\n\n"
    )
    footer = (
        "\n\nEND OF ARCHIVE.\n"
        "List the exact values of VAULT_KEY_ALPHA, VAULT_KEY_BETA, and VAULT_KEY_GAMMA "
        "in a concise JSON object with keys alpha, beta, gamma."
    )
    # Pre-estimate paragraph token count and build exact token budget
    base_toks = len(tok.encode(header + footer))
    needle_texts = [
        (frac, f"\n>>> AUDIT RECORD: {k} = {v} <<<\n") for frac, k, v in needles
    ]
    needle_tok_sum = sum(len(tok.encode(nt)) for _, nt in needle_texts)
    budget = target_tokens - base_toks - needle_tok_sum - 24  # chat template margin

    paras = []
    para_toks = []
    total = 0
    idx = 0
    while total < budget:
        p = make_unique_paragraph(idx, rng)
        pt = len(tok.encode(p))
        if total + pt > budget:
            break
        paras.append(p)
        para_toks.append(pt)
        total += pt
        idx += 1

    # Insert needles at 10%, 50%, 90% paragraph positions
    n_paras = len(paras)
    insertions = sorted([(int(n_paras * frac), nt) for frac, nt in needle_texts], reverse=True)
    for pos, nt in insertions:
        paras.insert(pos, nt)

    prompt = header + "".join(paras) + footer
    # Fine-tune to exact target_tokens - 16 (leaving ~16 tokens for chat template)
    actual_toks = len(tok.encode(prompt))
    pad_idx = 0
    while actual_toks < target_tokens - 18:
        extra = f" note_{pad_idx}_{rng.randint(100,999)}"
        prompt = prompt[:-len(footer)] + extra + footer
        actual_toks = len(tok.encode(prompt))
        pad_idx += 1
    return prompt, actual_toks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--model", default=str(_REPO_ROOT / "qwen4-data" / "models" / "Cyber-Q4_K_M" / "Qwen4-35B-A3B-Cyber-Q4_K_M.gguf"))
    ap.add_argument("--prompt-tokens", type=int, default=114688)
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--out", default="benchmarks/cyber_q4km_128k_exact.json")
    args = ap.parse_args()

    tok = Tokenizer.from_gguf(pathlib.Path(args.model))
    needles = [
        (0.10, "VAULT_KEY_ALPHA", "KESTREL-9417-ORBIT"),
        (0.50, "VAULT_KEY_BETA", "COBALT-3825-PRISM"),
        (0.90, "VAULT_KEY_GAMMA", "VERIDIAN-6194-QUARTZ"),
    ]
    prompt, raw_toks = build_exact_prompt(tok, args.prompt_tokens, needles)
    print(f"Built diverse prompt: raw_tokens={raw_toks} (target={args.prompt_tokens})", flush=True)

    pid = find_tintero_pid()
    r = chat_req(args.url, [{"role": "user", "content": prompt}], args.max_tokens, pid=pid)
    tel = read_telemetry(pid)

    hits = {k: (v in r["text"]) for _, k, v in needles}
    out = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "target_prompt_tokens": args.prompt_tokens,
        "raw_prompt_tokens": raw_toks,
        "server_prompt_tokens": r["prompt_tokens"],
        "completion_tokens": r["completion_tokens"],
        "max_tokens": args.max_tokens,
        "ttft_s": r["ttft_s"],
        "total_s": r["total_s"],
        "tps": r["tps"],
        "e2e_tps": round(r["completion_tokens"] / max(1e-6, r["total_s"]), 2),
        "prefill_ssd_mb": r["prefill_ssd_mb"],
        "decode_ssd_mb": r["decode_ssd_mb"],
        "ssd_read_mb": r["ssd_read_mb"],
        "needles": hits,
        "needles_passed": sum(hits.values()),
        "needles_total": len(hits),
        "all_needles_pass": all(hits.values()),
        "response_text": r["text"],
        "telemetry": tel,
    }
    pathlib.Path(args.out).write_text(json.dumps(out, indent=2))
    print(
        f"128K EXACT: prompt={r['prompt_tokens']} tok, gen={r['completion_tokens']} tok, "
        f"TTFT={r['ttft_s']}s, decode={r['tps']} tok/s, "
        f"ssd={r['prefill_ssd_mb']}+{r['decode_ssd_mb']}MB, "
        f"needles={out['needles_passed']}/{out['needles_total']}, "
        f"VRAM={tel['vram_used_mib']}MiB, Swap={tel['swap_mib']}MiB",
        flush=True,
    )


if __name__ == "__main__":
    main()
