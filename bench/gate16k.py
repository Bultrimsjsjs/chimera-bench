#!/usr/bin/env python3
"""Gate: may we proceed to 16K? Exits non-zero (aborting the job) if unsafe."""
import json, sys

CAP_BYTES = 15032385536           # 14 GiB envelope used in every stage
SAFETY_FRACTION = 0.90            # require >=10% of the envelope unused
EXTRA_FOR_16K_MiB = 512 + 64      # +512 MiB KV (8K->16K) + margin for buffers

try:
    load8 = json.load(open("results/ctx_8192_load.json"))
    inf8 = json.load(open("results/ctx_8192_infer.json"))
except Exception as e:
    print(f"GATE: cannot read 8K results ({e}) -> NOT proceeding to 16K")
    sys.exit(1)

verdict = {"gate": "8K -> 16K", "inputs": {
    "load8_rss_MiB": round((load8.get("status") or {}).get("VmRSS_kB", 0) / 1024, 1),
    "load8_anon_MiB": round(((load8.get("rollup") or {}).get("Pss_Anon", 0)) / 1024, 1),
    "load8_cgroup_peak_MiB": round(((load8.get("cgroup_at_load") or {}).get("memory.peak") or 0) / 2**20, 1),
    "inf8_peak_vm_hwm_MiB": (inf8.get("inference") or {}).get("peak_vm_hwm_MiB"),
    "inf8_cgroup_peak_MiB": round(((inf8.get("inference", {}).get("cgroup_after") or {})
                                   .get("memory.peak") or 0) / 2**20, 1),
    "inf8_events_max": (inf8.get("inference") or {}).get("events_max"),
    "inf8_decode_tps": (inf8.get("inference") or {}).get("decode_tps")}}

reasons = []
peak_bytes = (inf8.get("inference", {}).get("cgroup_after") or {}).get("memory.peak") or 0
if peak_bytes and peak_bytes > SAFETY_FRACTION * CAP_BYTES:
    reasons.append(f"8K cgroup peak {peak_bytes} exceeds {int(SAFETY_FRACTION*100)}% of cap {CAP_BYTES}")
if inf8.get("inference", {}).get("events_max"):
    reasons.append(f"8K hit the cgroup limit {inf8['inference']['events_max']} times")
hwm = (inf8.get("inference") or {}).get("peak_vm_hwm_MiB") or 0
if hwm and (hwm + EXTRA_FOR_16K_MiB) > (SAFETY_FRACTION * CAP_BYTES / 2**20):
    reasons.append(f"8K RSS {hwm} MiB + {EXTRA_FOR_16K_MiB} MiB estimated for 16K exceeds the safe envelope")
if not load8.get("no_repack_verified"):
    reasons.append("8K stage did not prove --no-repack was in effect")
if load8.get("kv_buffer_MiB") and load8.get("kv_theory_MiB") and abs(
        load8["kv_buffer_MiB"] / load8["kv_theory_MiB"] - 1.0) > 0.02:
    reasons.append(f"8K KV cache {load8['kv_buffer_MiB']} MiB deviates >2% from theory {load8['kv_theory_MiB']} MiB")

verdict["reasons"] = reasons
verdict["proceed_to_16k"] = (len(reasons) == 0)
json.dump(verdict, open("results/gate_16k.json", "w"), indent=1)
print(json.dumps(verdict, indent=1))
sys.exit(0 if verdict["proceed_to_16k"] else 1)
