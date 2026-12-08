#!/usr/bin/env python3
"""Phase 2.7 — merge KV-quant arms into one artifact + gate."""
import glob, json, os, statistics as st

ARM_ORDER = ["f16", "q8_0", "q4_0"]


def load():
    out = []
    for f in sorted(glob.glob("results/kvq_*.json")):
        out.append(json.load(open(f)))
    return out


def m(rows, k):
    v = [r[k] for r in rows if r.get(k) is not None]
    if not v:
        return {"n": 0}
    return {"n": len(v), "mean": round(st.mean(v), 3), "min": round(min(v), 3),
            "max": round(max(v), 3), "stdev": round(st.stdev(v), 4) if len(v) > 1 else 0.0}


def agg(rec):
    d = rec.get("decode_runs") or []
    p = rec.get("prefill_runs") or []
    s = rec.get("stability_runs") or []
    last = d[-1] if d else (p[-1] if p else None)
    st_last = s[-1] if s else None
    rss = (last or {}).get("status") or {}
    roll = (last or {}).get("rollup") or {}
    cg = (last or {}).get("cgroup") or {}
    ev = (last or {}).get("cgroup_events") or {}
    cpu = (last or {}).get("cpu_stat") or {}
    return {
        "tag": rec.get("tag"), "kv_type": rec.get("kv_type"),
        "threads": rec.get("threads"), "tb": rec.get("tb"), "ctx": rec.get("ctx"),
        "outcome": rec.get("outcome"), "host": rec.get("host"),
        "model_sha_match": rec.get("model_sha_match"),
        "no_repack_verified": rec.get("no_repack_verified"),
        "kv_buffer_reported_MiB": rec.get("kv_buffer_reported_MiB"),
        "kv_type_lines": rec.get("kv_type_lines"),
        "buffer_lines": rec.get("buffer_lines"),
        "load_seconds": rec.get("load_seconds"),
        "decode_tps": m(d, "decode_tps"), "predicted_n": m(d, "predicted_n"),
        "ttft_ms": m(d, "ttft_ms"), "dec_wall_s": m(d, "wall_s"),
        "cpu_core_equiv": m(d, "cpu_core_equiv"),
        "prefill_tps": m(p, "prompt_tps"), "prefill_prompt_n": m(p, "prompt_n"),
        "prefill_ms": m(p, "prompt_ms"),
        "text_sha256": [r.get("text_sha256") for r in d],
        "text_len": [r.get("text_len") for r in d],
        "text_sample": (d[0].get("text")[:400] if d else None),
        "stop_types": sorted({r.get("stop_type") for r in d if r.get("stop_type")}),
        "stability": ([{"prompt_n": st_last.get("prompt_n"), "decode_tps": st_last.get("decode_tps"),
                        "ttft_ms": st_last.get("ttft_ms"), "stop_type": st_last.get("stop_type"),
                        "wall_s": st_last.get("wall_s"), "text_len": st_last.get("text_len"),
                        "text_sha256": st_last.get("text_sha256"),
                        "rss_MiB": round(((st_last.get("status") or {}).get("VmRSS_kB") or 0) / 1024, 1),
                        "anon_MiB": round(((st_last.get("rollup") or {}).get("Pss_Anon") or 0) / 1024, 1),
                        "cgroup_peak_MiB": round(((st_last.get("cgroup") or {}).get("peak") or 0) / 2 ** 20, 1)}
                       for st_last in s] or None),
        "mem": {"rss_MiB": round((rss.get("VmRSS_kB") or 0) / 1024, 1),
                "hwm_MiB": round((rss.get("VmHWM_kB") or 0) / 1024, 1),
                "swap_kB": rss.get("VmSwap_kB"),
                "pss_MiB": round((roll.get("Pss") or 0) / 1024, 1),
                "anon_MiB": round((roll.get("Pss_Anon") or 0) / 1024, 1),
                "file_MiB": round((roll.get("Pss_File") or 0) / 1024, 1),
                "cgroup_peak_MiB": round((cg.get("peak") or 0) / 2 ** 20, 1),
                "cgroup_events_max": ev.get("max"),
                "cpu_nr_throttled": cpu.get("nr_throttled"),
                "cpu_throttled_usec": cpu.get("throttled_usec")},
        "errors": rec.get("errors")}


recs = load()
per_arm = {}
for rec in recs:
    per_arm.setdefault(rec.get("kv_type"), []).append(agg(rec))

out = {"stage": "phase27_kv_quant", "question":
       "Does quantising the KV cache buy enough memory on a 16 GB box to be worth the speed/quality cost, "
       "and is the CPU path even supported for PQ2_0?",
       "design": {"arms": ARM_ORDER, "ctx": 16384, "reps_per_request": 3, "n_predict": 128,
                  "order": "interleaved f16, q8_0, q4_0, then repeat in reverse",
                  "invariant": "identical model, ctx, threads, tb, --no-repack, -fa on, greedy sampling; only -ctk/-ctv changes",
                  "stability": "one ~1,800-token prompt per arm with 32 decode tokens, to exercise a populated KV cache"},
       "per_arm": {}, "deltas_vs_f16": {}, "raw_runs": [agg(r) for r in recs]}

def mean_of(rows, key):
    vals = [r[key]["mean"] for r in rows if r.get(key, {}).get("n")]
    return round(st.mean(vals), 3) if vals else None

summary = {}
for arm, rows in per_arm.items():
    ok = [r for r in rows if r.get("outcome") == "loaded"]
    summary[arm] = {
        "n_invocations": len(rows), "n_loaded": len(ok),
        "kv_buffer_reported_MiB": [r["kv_buffer_reported_MiB"] for r in rows],
        "decode_tps": mean_of(ok, "decode_tps"), "ttft_ms": mean_of(ok, "ttft_ms"),
        "prefill_tps": mean_of(ok, "prefill_tps"),
        "prefill_prompt_n": [r["prefill_prompt_n"].get("mean") for r in ok],
        "anon_MiB": [r["mem"]["anon_MiB"] for r in rows],
        "rss_MiB": [r["mem"]["rss_MiB"] for r in rows],
        "hwm_MiB": [r["mem"]["hwm_MiB"] for r in rows],
        "file_MiB": [r["mem"]["file_MiB"] for r in rows],
        "cgroup_peak_MiB": [r["mem"]["cgroup_peak_MiB"] for r in rows],
        "cgroup_events_max": [r["mem"]["cgroup_events_max"] for r in rows],
        "load_seconds": [r["load_seconds"] for r in rows],
        "throttled": [[r["mem"]["cpu_nr_throttled"], r["mem"]["cpu_throttled_usec"]] for r in rows],
        "text_sha256_unique": len({s for r in rows for s in (r["text_sha256"] or [])}),
        "text_sha256": [r["text_sha256"] for r in rows],
        "stability": [r["stability"] for r in rows],
        "outcomes": [r.get("outcome") for r in rows],
        "errors": [r["errors"] for r in rows]}
out["per_arm"] = summary

base = summary.get("f16") or {}
for arm in ("q8_0", "q4_0"):
    s = summary.get(arm) or {}
    d = {}
    for k, label in (("decode_tps", "decode_tps"), ("prefill_tps", "prefill_tps"), ("ttft_ms", "ttft_ms")):
        if base.get(k) and s.get(k):
            d[label + "_pct"] = round((s[k] - base[k]) / base[k] * 100, 1)
    if base.get("kv_buffer_reported_MiB") and s.get("kv_buffer_reported_MiB"):
        b = base["kv_buffer_reported_MiB"][0]
        a = s["kv_buffer_reported_MiB"][0]
        if b and a:
            d["kv_buffer_delta_MiB"] = round(a - b, 2)
            d["kv_buffer_delta_pct"] = round((a - b) / b * 100, 1)
    if base.get("anon_MiB") and s.get("anon_MiB"):
        b = base["anon_MiB"][0]
        a = s["anon_MiB"][0]
        if b and a:
            d["anon_delta_MiB"] = round(a - b, 1)
    # output agreement against f16
    btxt = [tuple(t) for t in (base.get("text_sha256") or [])]
    atxt = [tuple(t) for t in (s.get("text_sha256") or [])]
    if btxt and atxt:
        d["greedy_text_identical_to_f16"] = btxt[0] == atxt[0]
        d["text_sha_f16"] = btxt[0][:2] if btxt[0] else None
        d["text_sha_arm"] = atxt[0][:2] if atxt[0] else None
    out["deltas_vs_f16"][arm] = d

# gate
reasons = []
for arm in ARM_ORDER:
    s = summary.get(arm) or {}
    if s.get("n_invocations") and s.get("n_loaded") == 0:
        reasons.append(f"{arm}: no successful load (arm unsupported or broken)")
    crashes = [o for o in (s.get("outcomes") or []) if o == "harness_crash"]
    if crashes:
        reasons.append(f"{arm}: {len(crashes)} harness crash(es) - see raw_runs[].error")
    for errs in (s.get("errors") or []):
        if errs:
            reasons.append(f"{arm}: request errors {errs[:2]}")
    if s.get("n_loaded") and not s.get("kv_buffer_reported_MiB"):
        reasons.append(f"{arm}: KV buffer size not found in log")
if summary.get("f16", {}).get("n_loaded") == 0:
    reasons.append("baseline f16 arm did not load - nothing to compare against")
if any(v is None for v in (summary.get("f16", {}).get("decode_tps"),)):
    reasons.append("baseline f16 has no decode measurement")
peak = max([max(x or [0]) for x in [summary.get(a, {}).get("cgroup_peak_MiB") or [0] for a in ARM_ORDER]] or [0])
out["gate"] = {"peak_cgroup_MiB_across_arms": peak,
               "env_cap_MiB": 14336,
               "pct_of_cap": round(peak / 14336 * 100, 1) if peak else None,
               "passed": not reasons, "reasons": reasons}

out["honesty"] = {
    "not_established": [
        "quality impact beyond greedy text identity on two prompts - no perplexity, no task eval",
        "any claim that quantised KV is faster or slower in general; this is one host, one model, one ctx",
        "32K/64K behaviour",
        "cross-host portability of the tok/s numbers"],
    "known_confounds": [
        "arm order is not fully randomised; interleaving is the mitigation, not a fix",
        "page-cache state before each arm differs (model loaded once per invocation)",
        "8 bit vs 4 bit KV changes the memory *layout* llama.cpp allocates, which can shift alignment-sensitive kernels"]}
json.dump(out, open("results/bonsai27b_phase27_kv_quant.json", "w"), indent=1)
print(json.dumps({"gate": out["gate"], "summary": {a: {"kv": summary.get(a, {}).get("kv_buffer_reported_MiB"),
                                                      "decode": summary.get(a, {}).get("decode_tps"),
                                                      "anon": summary.get(a, {}).get("anon_MiB"),
                                                      "loaded": summary.get(a, {}).get("n_loaded")}
                                                 for a in ARM_ORDER},
                  "deltas": out["deltas_vs_f16"]}, indent=1))
