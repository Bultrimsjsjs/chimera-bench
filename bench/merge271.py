#!/usr/bin/env python3
"""Phase 2.7.1 — merge natural-text divergence arms + evidence-based q4_0 verdict."""
import glob, json, os, statistics as st

LABELS = ["tr_short_reason", "en_coding", "tr_long_form", "en_reasoning",
          "tr_creative", "en_instruction", "long_natural"]


def load():
    out = {}
    for f in sorted(glob.glob("results/nat271_*.json")):
        j = json.load(open(f))
        out.setdefault(j.get("kv_type"), []).append(j)
    return out


out = {"stage": "phase271_natural_divergence",
       "question": "On natural text, does q4_0 diverge from f16/q8_0, where, and is q4_0 practically usable?",
       "design": {"prompts": "6 natural TR/EN prompts (varied register) + 1 coherent long natural prompt",
                  "sampling": "greedy, identical across arms",
                  "reference": "first arm run (f16) writes a reference-hash file; later arms diff against it",
                  "invariants": "same model SHA, same ctx/threads/tb, --no-repack per arm"},
       "per_arm": {}, "divergence_map": {}, "raw": {}}

arms = load()
# normalise: pick each arm's request list by label (last invocation wins for duplicates)
norm = {}
for kv, runs in arms.items():
    r = runs[-1]
    norm[kv] = {q["label"]: q for q in r.get("requests", [])}
    out["raw"][kv] = {"tag": r.get("tag"), "invocations": len(runs),
                      "outcome": [x.get("outcome") for x in runs],
                      "no_repack_verified": [x.get("no_repack_verified") for x in runs],
                      "model_sha_match": [x.get("model_sha_match") for x in runs],
                      "errors": [x.get("errors") for x in runs]}

# divergence map vs reference (f16 runs first in the workflow)
ref = norm.get("f16", {})
for kv in ("q8_0", "q4_0"):
    rows = []
    for label in LABELS:
        a, b = ref.get(label), norm.get(kv, {}).get(label)
        if not a or not b:
            rows.append({"label": label, "status": "missing"})
            continue
        same = a["text_sha256"] == b["text_sha256"]
        row = {"label": label, "identical": same,
               "len_ref": a["text_len"], "len_arm": b["text_len"]}
        if not same:
            i = 0
            while i < min(a["text_len"], b["text_len"]) and a["text"][i] == b["text"][i]:
                i += 1
            row["first_char_diff"] = i
            row["frac_before_divergence"] = round(i / max(a["text_len"], 1), 3)
        rows.append(row)
    out["divergence_map"][kv] = rows

for kv, runs in arms.items():
    r = runs[-1]
    reqs = r.get("requests", [])
    long = next((q for q in reqs if q["label"] == "long_natural"), None)
    d = {"invocations": len(runs), "outcome": r.get("outcome"),
         "no_repack_verified": r.get("no_repack_verified"),
         "model_sha_match": r.get("model_sha_match"),
         "n_requests": len(reqs),
         "predicted_n": [q.get("predicted_n") for q in reqs],
         "stop_types": sorted({q.get("stop_type") for q in reqs}),
         "decode_tps_mean": round(st.mean([q["decode_tps"] for q in reqs if q.get("decode_tps")]), 3)
         if any(q.get("decode_tps") for q in reqs) else None,
         "errors": r.get("errors")}
    if long:
        d["long_natural"] = {"prompt_n": long.get("prompt_n"),
                             "ttft_ms": long.get("ttft_ms"),
                             "predicted_n": long.get("predicted_n"),
                             "text_len": long.get("text_len"),
                             "text_sha256": long.get("text_sha256"),
                             "stop_type": long.get("stop_type"),
                             "rss_MiB": round(((long.get("status") or {}).get("VmRSS_kB") or 0) / 1024, 1),
                             "hwm_MiB": round(((long.get("status") or {}).get("VmHWM_kB") or 0) / 1024, 1),
                             "anon_MiB": round(((long.get("rollup") or {}).get("Pss_Anon") or 0) / 1024, 1),
                             "cgroup_peak_MiB": round(((long.get("cgroup") or {}).get("peak") or 0) / 2 ** 20, 1),
                             "events_max": ((long.get("cgroup_events") or {}).get("max")),
                             "swap_kB": (long.get("status") or {}).get("VmSwap_kB")}
    out["per_arm"][kv] = d

# ---- evidence-based verdict on q4_0 ----
dmap = out["divergence_map"].get("q4_0", [])
q4 = out["per_arm"].get("q4_0", {})
q8 = out["per_arm"].get("q8_0", {})
n_diff = sum(1 for r in dmap if r.get("identical") is False)
n_same = sum(1 for r in dmap if r.get("identical") is True)
n_long_diff = any(r["label"] == "long_natural" and r.get("identical") is False for r in dmap)
worst_frac = min([r.get("frac_before_divergence", 1.0) for r in dmap if r.get("identical") is False] or [1.0])
reasons = []
if q4.get("outcome") != "loaded":
    reasons.append("q4_0 arm did not load")
if n_diff == 0:
    reasons.append("no divergence observed on this prompt set - cannot claim quality risk, but also cannot rule it out beyond these 7 prompts")
else:
    reasons.append(f"q4_0 output differs from f16 on {n_diff}/{n_diff + n_same} natural prompts (greedy)")
if q4.get("long_natural", {}).get("events_max", 0) not in (0, None):
    reasons.append("memory limit events observed in the q4_0 long run")
out["q4_0_verdict"] = {
    "identical_prompts": n_same, "diverged_prompts": n_diff,
    "long_natural_diverged": n_long_diff,
    "min_fraction_of_output_before_divergence": worst_frac,
    "decision_rule": "usable-by-default if byte-identical or divergence confined to long-form only with "
                     "identical semantic content; experimental if divergence appears on short natural prompts too",
    "reasons": reasons,
    "evidence_only": "this verdict covers 6 short natural prompts + 1 long natural prompt, greedy, one host"}
out["gate"] = {"passed": all(a.get("outcome") == "loaded" for a in out["per_arm"].values())
               and not any(a.get("errors") for a in out["per_arm"].values()),
               "peak_cgroup_MiB": max([a.get("long_natural", {}).get("cgroup_peak_MiB", 0) or 0
                                        for a in out["per_arm"].values()] or [0]),
               "env_cap_MiB": 14336}
json.dump(out, open("results/bonsai27b_phase271_natural_divergence.json", "w"), indent=1)
print(json.dumps({"gate": out["gate"], "per_arm_keys": list(out["per_arm"]),
                  "divergence": out["divergence_map"], "verdict": out["q4_0_verdict"]}, indent=1))
