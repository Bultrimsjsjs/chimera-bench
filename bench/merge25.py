#!/usr/bin/env python3
"""Aggregate Phase 2.5 runs into one artifact and answer the questions from data."""
import glob, json, os, statistics as st

def load(pat):
    out = {}
    for f in sorted(glob.glob(f"results/tune_{pat}*.json")):
        j = json.load(open(f))
        out[j["tag"]] = j
    return out

def agg(rec):
    d = rec.get("decode_runs", [])
    p = rec.get("prefill_runs", [])
    def m(rows, k):
        v = [r[k] for r in rows if r.get(k) is not None]
        return {"n": len(v), "mean": round(st.mean(v), 3),
                "min": round(min(v), 3), "max": round(max(v), 3),
                "stdev": round(st.stdev(v), 4) if len(v) > 1 else 0.0} if v else {"n": 0}
    last = (d[-1] if d else (p[-1] if p else None))
    return {
        "tag": rec["tag"], "stage": rec.get("stage"), "threads": rec.get("threads"),
        "tb": rec.get("tb"), "ub": rec.get("ub"), "poll": rec.get("poll"),
        "host": rec.get("host"), "load_seconds": rec.get("load_seconds"),
        "no_repack_verified": rec.get("no_repack_verified"),
        "decode_tps": m(d, "decode_tps"), "ttft_ms": m(d, "ttft_ms"),
        "wall_s": m(d, "wall_s"), "predicted_n": m(d, "predicted_n"),
        "cpu_core_equiv": m(d, "cpu_core_equiv"),
        "prefill_tps": m(p, "prompt_tps"), "prefill_prompt_n": m(p, "prompt_n"),
        "prefill_wall_s": m(p, "wall_s"),
        "stop_types": sorted({r.get("stop_type") for r in d}),
        "rss_MiB": round((last["status"]["VmRSS_kB"] / 1024), 1) if last and last.get("status") else None,
        "anon_MiB": round((last["rollup"]["Pss_Anon"] / 1024), 1) if last and last.get("rollup") else None,
        "cgroup_peak_MiB": round((last["cgroup"]["peak"] or 0) / 2**20, 1) if last and last.get("cgroup") else None,
        "cgroup_events_max": ((last or {}).get("cgroup_events") or {}).get("max"),
        "cpu_throttled_usec": ((last or {}).get("cpu_stat") or {}).get("throttled_usec"),
        "cpu_nr_throttled": ((last or {}).get("cpu_stat") or {}).get("nr_throttled"),
        "thread_lines": rec.get("thread_lines"),
        "buffer_lines": rec.get("buffer_lines"),
        "warmup": {k: (rec.get("warmup") or {}).get(k) for k in ("decode_tps", "ttft_ms", "wall_s", "predicted_n")},
        "errors": rec.get("errors"),
    }

runs = {}
for stage, pat in (("B_baseline", "B"), ("C_threads", "C"), ("D_batchthreads", "D"),
                   ("E_ubatch", "E"), ("F_poll", "F")):
    runs[stage] = {t: agg(v) for t, v in load(pat).items()}

env = json.load(open("results/env25.json")) if os.path.exists("results/env25.json") else None
out = {"stage": "phase25_cpu_tuning", "env_audit": env, "stages": runs}

def best(stage, key):
    cands = [(t, v[key]["mean"]) for t, v in runs[stage].items() if v.get(key, {}).get("n")]
    if not cands:
        return None, None
    t, m = max(cands, key=lambda x: x[1])
    return t, m

b_t, b_dec = best("B_baseline", "decode_tps")
out["summary"] = {}
# selection
c_t, c_dec = best("C_threads", "decode_tps")
d_t, d_dec = best("D_batchthreads", "decode_tps")
e_t, e_pp = best("E_ubatch", "prefill_tps")
f_t, f_dec = best("F_poll", "decode_tps")
out["summary"]["best_thread_setting"] = {"tag": c_t, "decode_tps": c_dec}
out["summary"]["best_tb_setting"] = {"tag": d_t, "decode_tps": d_dec}
out["summary"]["best_ubatch_by_prefill"] = {"tag": e_t, "prefill_tps": e_pp}
out["summary"]["best_poll"] = {"tag": f_t, "decode_tps": f_dec}
out["summary"]["baseline"] = {"tag": b_t, "decode_tps": b_dec,
                              "prefill_tps": runs["B_baseline"].get(b_t, {}).get("prefill_tps")}
# final best across everything measured (decode)
allr = []
for stage in runs:
    for t, v in runs[stage].items():
        if v["decode_tps"].get("n"):
            allr.append((t, stage, v))
if allr:
    t, stage, v = max(allr, key=lambda x: x[2]["decode_tps"]["mean"])
    out["summary"]["best_overall_decode"] = {"tag": t, "stage": stage,
                                             "decode_tps": v["decode_tps"]["mean"],
                                             "threads": v["threads"], "tb": v["tb"],
                                             "ub": v["ub"], "poll": v["poll"],
                                             "prefill_tps": v["prefill_tps"].get("mean"),
                                             "rss_MiB": v["rss_MiB"], "anon_MiB": v["anon_MiB"]}
    if b_dec:
        out["summary"]["decode_gain_vs_baseline_pct"] = round(
            100.0 * (v["decode_tps"]["mean"] - b_dec) / b_dec, 1)
json.dump(out, open("results/phase25_cpu_tuning.json", "w"), indent=1)
print(json.dumps(out["summary"], indent=1))
