#!/usr/bin/env python3
"""Merge Phase 2.3 A/B into one artifact with the comparison stats."""
import json, statistics as st

A = json.load(open("results/perf_A.json"))
B = json.load(open("results/perf_B.json"))
out = {"stage": "phase23_repack_performance", "A_repack_on": A, "B_no_repack": B, "comparison": {}}

def series(rec, key):
    return [r[key] for r in rec["requests"] if r.get(key) is not None]

def stat(rec, key):
    v = series(rec, key)
    if not v:
        return {"n": 0}
    return {"n": len(v), "mean": round(st.mean(v), 3), "min": round(min(v), 3),
            "max": round(max(v), 3), "stdev": round(st.stdev(v), 3) if len(v) > 1 else 0.0}

keys = ["decode_tps", "prompt_tps", "ttft_ms", "wall_s", "predicted_n",
        "cpu_core_equiv", "cpu_percent"]
cmp_ = {}
for k in keys:
    cmp_[k] = {"repack": stat(A, k), "norepack": stat(B, k)}
ma = cmp_["decode_tps"]["repack"].get("mean"); mb = cmp_["decode_tps"]["norepack"].get("mean")
cmp_["decode_speed_ratio_repack_over_norepack"] = round(ma / mb, 3) if (ma and mb) else None
cmp_["decode_speed_pct"] = round(100.0 * (ma - mb) / mb, 1) if (ma and mb) else None

def mem(rec):
    rs = rec["requests"]
    if not rs:
        return {}
    last = rs[-1]
    return {"VmRSS_MiB": round((last["status"] or {}).get("VmRSS_kB", 0) / 1024, 1),
            "VmHWM_MiB": round((last["status"] or {}).get("VmHWM_kB", 0) / 1024, 1),
            "Pss_MiB": round((last["rollup"] or {}).get("Pss", 0) / 1024, 1),
            "Pss_Anon_MiB": round((last["rollup"] or {}).get("Pss_Anon", 0) / 1024, 1),
            "Pss_File_MiB": round((last["rollup"] or {}).get("Pss_File", 0) / 1024, 1),
            "cgroup_current_MiB": round((last["cgroup"] or {}).get("memory.current", 0) / 2**20, 1),
            "cgroup_peak_MiB": round((last["cgroup"] or {}).get("memory.peak", 0) / 2**20, 1),
            "cgroup_stat_file_MiB": round((last["cgroup_stat"] or {}).get("file", 0) / 2**20, 1),
            "cgroup_stat_anon_MiB": round((last["cgroup_stat"] or {}).get("anon", 0) / 2**20, 1),
            "cgroup_events_max": (last["cgroup_events"] or {}).get("max"),
            "cgroup_events_local_max": (last["cgroup_events_local"] or {}).get("max")}
cmp_["memory"] = {"repack": mem(A), "norepack": mem(B)}
outputs = {"repack": [r["text"] for r in A["requests"]],
           "norepack": [r["text"] for r in B["requests"]]}
cmp_["output_identity"] = {
    "repack_runs_identical": len(set(outputs["repack"])) == 1,
    "norepack_runs_identical": len(set(outputs["norepack"])) == 1,
    "repack_equals_norepack": outputs["repack"][:1] == outputs["norepack"][:1] if outputs["repack"] and outputs["norepack"] else None,
    "repack_first_120": outputs["repack"][0][:120] if outputs["repack"] else None,
    "norepack_first_120": outputs["norepack"][0][:120] if outputs["norepack"] else None}
cmp_["hosts"] = {"A": A.get("host"), "B": B.get("host"),
                 "same_host": (A.get("host", {}).get("hostname") == B.get("host", {}).get("hostname")),
                 "same_cpu_model": A.get("host", {}).get("cpu_model") == B.get("host", {}).get("cpu_model")}
cmp_["warmup"] = {"repack": {k: (A.get("warmup") or {}).get(k) for k in ("decode_tps", "ttft_ms", "wall_s", "predicted_n")},
                  "norepack": {k: (B.get("warmup") or {}).get(k) for k in ("decode_tps", "ttft_ms", "wall_s", "predicted_n")}}
out["comparison"] = cmp_
json.dump(out, open("results/phase23_performance.json", "w"), indent=1)
print(json.dumps(cmp_, indent=1)[:3500])
