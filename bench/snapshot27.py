#!/usr/bin/env python3
"""Phase 2.7 — pre-run settings snapshot.

Records the configuration of record *before* any arm runs, so that a later
reader can tell what was held fixed. No model load, no inference.
"""
import json, os, re, subprocess


def sh(cmd, timeout=120):
    p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return p.stdout.strip()


def main():
    os.makedirs("results/phase27", exist_ok=True)
    fl = sh("grep -m1 '^flags' /proc/cpuinfo")
    fl = fl.split(":", 1)[1].split() if ":" in fl else []
    binp = sh("find /tmp/prism -type f -name llama-server")
    binp = binp.split()[0] if binp else ""
    model = "/tmp/bonsai25_27b_pq2_0.gguf"
    rec = {
        "stage": "phase27_pre_run_settings",
        "purpose": "frozen record of everything the Phase 2.7 A/B holds constant",
        "target_model": {
            "path": model,
            "exists": os.path.exists(model),
            "bytes": os.path.getsize(model) if os.path.exists(model) else None,
            "expected_sha256": "103a11c94324029d8bae3f8152f30bba414730064cfb77438f8589db72e1aa85",
            "sha256": sh(f"sha256sum {model}", timeout=900).split()[0] if os.path.exists(model) else None},
        "runtime": {"binary": binp,
                    "build_string": sh(f"'{binp}' --version 2>&1 | head -3") if binp else None,
                    "release": "prism-b12303-ba8becb (same tarball as Phase 2.2-2.5)"},
        "settings_of_record": {
            "load_mode": "mapped, --no-repack",
            "ctx": 16384,
            "flash_attn": "on (required for quantised KV)",
            "n_parallel": 1,
            "threads": 4, "batch_threads": 4,
            "sampling": {"temperature": 0.0, "top_k": 1, "top_p": 1.0, "repeat_penalty": 1.0},
            "envelope": "systemd-run --scope -p MemoryMax=14G -p MemorySwapMax=0",
            "kv_arms": ["f16", "q8_0", "q4_0"]},
        "carried_from_prior_phases": {
            "phase22": "repack adds 6484.6 MiB anon -> always --no-repack",
            "phase24": "KV 64 KiB/token, 1024.00 MiB at 16K, ratio-to-theory 1.0000",
            "phase25": "thread plan is host-specific; memory invariant to thread/ubatch/poll"},
        "host": {"cpu_model": sh("grep -m1 'model name' /proc/cpuinfo | cut -d: -f2").strip(),
                 "nproc": sh("nproc"), "physical_cores": sh("lscpu | grep -m1 'Core(s) per socket' | awk '{print $NF}'"),
                 "sockets": sh("lscpu | grep -m1 'Socket(s)' | awk '{print $NF}'"),
                 "avx512f": "avx512f" in fl, "avx512_vnni": "avx512_vnni" in fl,
                 "memtotal_kB": sh("grep MemTotal /proc/meminfo")},
        "protected": {"corpus_touched": False, "tokenizer_touched": False,
                      "chimera_checkpoints_touched": False, "model_rewritten": False,
                      "supabase_touched": False},
        "out_of_scope": ["32K/64K context", "quality benchmarks beyond greedy text identity",
                         "any cross-host performance claim"]}
    json.dump(rec, open("results/phase27/pre_run_settings.json", "w"), indent=1)
    print(json.dumps({"written": "results/phase27/pre_run_settings.json",
                      "model_sha": rec["target_model"]["sha256"],
                      "nproc": rec["host"]["nproc"],
                      "runtime": rec["runtime"]["binary"]}, indent=1))


if __name__ == "__main__":
    main()
