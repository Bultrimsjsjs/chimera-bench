#!/usr/bin/env python3
"""Merge Phase 2.4 stages into one artifact. Missing stages are recorded as such (not invented)."""
import json, os

STAGES = ["8192_load", "8192_infer", "16384_load", "16384_infer"]
runs, missing = {}, []
for s in STAGES:
    p = f"results/ctx_{s}.json"
    if os.path.exists(p):
        runs[s] = json.load(open(p))
    else:
        missing.append(s)

def mib(kb): return round(kb / 1024, 1)
def mib_b(b): return round(b / 2**20, 1)

def summary(rec):
    if rec is None:
        return None
    r = rec.get("rollup") or {}
    inf = rec.get("inference") or {}
    rl_end = inf.get("rollup_at_end") or {}
    cg = (inf.get("cgroup_after") or rec.get("cgroup_at_load") or {})
    stat = (cg.get("memory.stat") or {})
    return {
        "ctx": rec.get("ctx"), "phase": rec.get("phase"), "outcome": rec.get("outcome"),
        "load_s": rec.get("load_seconds"),
        "no_repack_verified": rec.get("no_repack_verified"),
        "ctx_lines": rec.get("ctx_lines"),
        "kv_buffer_MiB": rec.get("kv_buffer_MiB"), "kv_theory_MiB": rec.get("kv_theory_MiB"),
        "kv_ratio": rec.get("kv_theory_vs_actual_ratio"),
        "buffer_lines": rec.get("buffer_lines"),
        "VmRSS_MiB": mib((rec.get("status") or {}).get("VmRSS_kB", 0)),
        "VmHWM_MiB": mib((rec.get("status") or {}).get("VmHWM_kB", 0)),
        "Pss_MiB": mib(r.get("Pss", 0)), "Pss_Anon_MiB": mib(r.get("Pss_Anon", 0)),
        "Pss_File_MiB": mib(r.get("Pss_File", 0)),
        "Private_Dirty_MiB": mib(r.get("Private_Dirty", 0)),
        "Shared_Clean_MiB": mib(r.get("Shared_Clean", 0)),
        "smaps_buckets_kB": rec.get("smaps_buckets_kB"),
        "cgroup_current_MiB": mib_b(cg.get("memory.current") or 0),
        "cgroup_peak_MiB": mib_b(cg.get("memory.peak") or 0),
        "cgroup_stat_anon_MiB": mib_b(stat.get("anon") or 0),
        "cgroup_stat_file_MiB": mib_b(stat.get("file") or 0),
        "cgroup_stat_shmem_MiB": mib_b(stat.get("shmem") or 0),
        "events": cg.get("memory.events"), "events_local": cg.get("memory.events.local"),
        "inference": {k: inf.get(k) for k in ("wall_s", "ttft_ms", "prompt_n", "prompt_tps",
                                              "predicted_n", "decode_tps", "stop_type",
                                              "peak_vm_hwm_MiB", "cgroup_peak_pct_of_cap",
                                              "events_max", "events_local_max", "text_len")} if inf else None,
        "infer_rollup_end": {"Pss_Anon_MiB": mib(rl_end.get("Pss_Anon", 0)),
                             "Pss_File_MiB": mib(rl_end.get("Pss_File", 0)),
                             "Private_Dirty_MiB": mib(rl_end.get("Private_Dirty", 0))} if rl_end else None,
    }

out = {"stage": "phase24_context_scaling", "stages_present": list(runs), "stages_missing": missing,
       "per_stage": {s: summary(runs.get(s)) for s in STAGES},
       "gate": json.load(open("results/gate_16k.json")) if os.path.exists("results/gate_16k.json") else None,
       "ram_target": {"silicon_GiB": 15.61,
                      "cap_used_GiB": 14.0,
                      "note": "runner MemTotal was 15,983 MiB in preflight; the test envelope was 14 GiB"},
       "raw": runs}
json.dump(out, open("results/phase24_context_scaling.json", "w"), indent=1)
print(json.dumps({s: {k: (v or {}).get(k) for k in ("outcome", "VmRSS_MiB", "Pss_Anon_MiB",
                                                    "kv_buffer_MiB", "kv_theory_MiB", "cgroup_peak_MiB")}
                  for s, v in out["per_stage"].items()}, indent=1))
