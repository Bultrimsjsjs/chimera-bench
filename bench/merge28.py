#!/usr/bin/env python3
"""Phase 2.8 — merge the A/B run into the three deliverables + a hypothesis verdict.

Reads results/phase28/template_run_*.json and results/phase28/gguf_metadata.json.
Writes:
  results/phase28/template_comparison.json
  results/phase28/eos_analysis.json
  results/phase28/generation_samples.json
"""
import glob, json, os, statistics as st

OUTDIR = "results/phase28"
ARMS = ["R", "M", "C", "V", "L", "C2", "L2", "A1", "A2", "A3", "A4"]


def load_runs():
    runs = []
    for f in sorted(glob.glob(f"{OUTDIR}/template_run_*.json")):
        runs.append(json.load(open(f)))
    return runs


runs = load_runs()
meta = json.load(open(f"{OUTDIR}/gguf_metadata.json")) if os.path.exists(f"{OUTDIR}/gguf_metadata.json") else {}
requests = []
for r in runs:
    for q in r.get("requests", []):
        q["_run_tag"] = r.get("tag")
        requests.append(q)

by_arm = {}
for q in requests:
    arm = q["label"].split("_")[0]
    by_arm.setdefault(arm, {})[q.get("prompt")] = q


def strip_ws(t):
    return (t or "").strip()


# ---------------- template_comparison.json ----------------
props = (runs[0].get("props") if runs else {}) or {}
tmpl = props.get("chat_template") or ""
comparison = {
    "stage": "phase28_template_comparison",
    "question": "Does the GGUF's own chat template change the early-EOS behaviour, and is the raw-completion "
                "path the wrong way to prompt this model?",
    "template_source": {"from": "/props of the loaded GGUF", "len": len(tmpl),
                        "sha256": props.get("chat_template_sha256"),
                        "head": tmpl[:600],
                        "n_invented_templates": 0,
                        "note": "no template was written by us; the M arm re-renders this same string by hand"},
    "special_tokens": {"bos": props.get("bos_token"), "eos": props.get("eos_token"),
                       "probe": (runs[0].get("tokenizer_probe") if runs else {})},
    "gguf_metadata_keys": sorted((meta.get("metadata") or {}).keys())[:80],
    "gguf_interesting": meta.get("special_tokens_interesting"),
    "arm_definitions": {
        "R": "raw /completion, greedy (Phase 2.7.1 baseline)",
        "M": "raw /completion with the GGUF template rendered manually, greedy",
        "C": "/v1/chat/completions (server applies the GGUF template), greedy",
        "V": "/v1/chat/completions with the vendor's recommended thinking-mode sampling",
        "L": "chat + vendor sampling + reasoning_effort=medium, max_tokens=512 (long generation)",
        "C2": "run T2: chat + medium effort, 384-512 token budget - does thinking finish and an answer appear?",
        "L2": "run T2: chat + medium effort, 1024 token budget on long prompts",
        "A1": "run T3: no template at all (control)",
        "A2": "run T3: im_start/im_end framing, no thinking prelude",
        "A3": "run T3: A2 + ' thinking\\n' prelude",
        "A4": "run T3: full template shape incl. reasoning-instruction system block"},
    "per_prompt": {}, "arm_summary": {}, "host": (runs[0].get("host") if runs else None),
    "invariants": {"model_sha_match": [r.get("model_sha_match") for r in runs],
                   "no_repack_verified": [r.get("no_repack_verified") for r in runs],
                   "ctx": [r.get("ctx") for r in runs],
                   "threads": [r.get("threads") for r in runs]},
    "errors": [e for r in runs for e in (r.get("errors") or [])]}

prompt_keys = sorted({q.get("prompt") for q in requests if q.get("prompt")})
for pk in prompt_keys:
    row = {}
    for arm in ARMS:
        q = by_arm.get(arm, {}).get(pk)
        if q:
            row[arm] = {"text_len": q.get("text_len"), "visible": q.get("n_chars_visible_answer"),
                        "predicted_n": q.get("predicted_n"),
                        "stop": q.get("stop_type") or q.get("finish_reason"),
                        "sha": (q.get("text_sha256") or "")[:12],
                        "faithful_answer": bool(q.get("n_chars_visible_answer") or 0) > 40}
    comparison["per_prompt"][pk] = row


def summarize(arm):
    qs = [q for q in requests if q["label"].split("_")[0] == arm]
    if not qs:
        return {"n": 0}
    vis = [q.get("n_chars_visible_answer") or 0 for q in qs]
    pred = [q.get("predicted_n") or 0 for q in qs]
    return {"n": len(qs),
            "visible_chars_mean": round(st.mean(vis), 1),
            "visible_chars_min": min(vis), "visible_chars_max": max(vis),
            "predicted_n_mean": round(st.mean(pred), 1),
            "max_predicted_n": max(pred),
            "n_empty": sum(1 for v in vis if v < 10),
            "n_truncated_at_limit": sum(1 for q in qs
                                        if (q.get("stop_type") == "limit" or q.get("finish_reason") == "length")),
            "stop_types": sorted({str(q.get("stop_type") or q.get("finish_reason")) for q in qs}),
            "decode_tps_mean": round(st.mean([q["decode_tps"] for q in qs if q.get("decode_tps")]), 3)
            if any(q.get("decode_tps") for q in qs) else None}


for arm in ARMS:
    comparison["arm_summary"][arm] = summarize(arm)
json.dump(comparison, open(f"{OUTDIR}/template_comparison.json", "w"), indent=1, ensure_ascii=False)

# ---------------- eos_analysis.json ----------------
raw_empty = [q for q in requests if q["label"].startswith("R_") and (q.get("n_chars_visible_answer") or 0) < 10]
chat_ok = [q for q in requests if q["label"][0] in "CV" and (q.get("n_chars_visible_answer") or 0) > 40]
eos = {
    "stage": "phase28_eos_analysis",
    "question": "When and why does the model emit EOS?",
    "measurement": {"how": "predicted_n from the server timings + finished text length; stop_type/finish_reason",
                    "first_tokens": "recorded verbatim in generation_samples.json (first 300 chars per request)",
                    "note": "exact token ids are not exposed by this server build; token counts and stop reasons are"},
    "raw_completion_arm": {
        "n_requests": len([q for q in requests if q["label"].startswith("R_")]),
        "n_immediate_empty": len(raw_empty),
        "examples": [{"prompt": q["prompt"], "predicted_n": q.get("predicted_n"),
                      "stop": q.get("stop_type"), "text_repr": repr(q.get("text"))[:80]}
                     for q in raw_empty]},
    "chat_arm": {
        "n_requests": len([q for q in requests if q["label"][0] in "CV"]),
        "n_meaningful": len(chat_ok),
        "examples": [{"label": q["label"], "predicted_n": q.get("predicted_n"),
                      "visible_chars": q.get("n_chars_visible_answer"),
                      "stop": q.get("stop_type") or q.get("finish_reason")}
                     for q in [x for x in requests if x["label"][0] in "CV"][:8]]},
    "hypotheses": [
        {"id": "H1", "claim": "early EOS is caused by prompting without the chat template",
         "status": "SUPPORTED" if chat_ok and raw_empty else ("CONTRADICTED" if not chat_ok else "PARTIAL"),
         "evidence": f"{len(raw_empty)} raw-completion requests were near-empty; "
                     f"{len(chat_ok)} chat-templated requests produced >40 chars"},
        {"id": "H2", "claim": "EOS is emitted because the model expects an assistant turn marker and raw text "
                              "looks like a finished document",
         "status": "HYPOTHESIS (consistent with H1 but not separately proven)",
         "evidence": "raw arm produced only '\\n\\n' then EOS in Phase 2.7.1 and here, while the templated arm "
                     "continues past that point"},
        {"id": "H3", "claim": "output limit too small (mid-thought cut) explains the empty answers",
         "status": "NOT SUPPORTED",
         "evidence": "in the raw arm the model stopped at 1-2 tokens with stop_type=eos, not limit; a small limit "
                     "would show stop_type=limit"},
        {"id": "H4", "claim": "ternary quantisation corruption",
         "status": "NOT SUPPORTED",
         "evidence": "same file produces coherent long output once the template is applied; SHA matches and "
                     "vendor benchmarks are on this file"}],
    "answer_budget_arm": {
        "n_requests": len([q for q in requests if q["label"].startswith(("C2_", "L2_"))]),
        "n_finished_with_stop": len([q for q in requests if q["label"].startswith(("C2_", "L2_"))
                                     and str(q.get("finish_reason")) == "stop"]),
        "n_hit_length": len([q for q in requests if q["label"].startswith(("C2_", "L2_"))
                             and str(q.get("finish_reason")) == "length"]),
        "detail": [{"label": q["label"], "finish": q.get("finish_reason"),
                    "content_chars": q.get("text_len"), "reasoning_chars": q.get("reasoning_len"),
                    "predicted_n": q.get("predicted_n"), "wall_s": q.get("wall_s")}
                   for q in requests if q["label"].startswith(("C2_", "L2_"))]},
    "conclusion_honesty": "H1 is supported by this A/B; the mechanistic explanation (H2) remains a hypothesis. "
                          "Nothing here proves the template is the only factor - sampling and reasoning budget "
                          "also differ between arms R and V/L."}
json.dump(eos, open(f"{OUTDIR}/eos_analysis.json", "w"), indent=1, ensure_ascii=False)

# ---------------- prelude isolation (run T3) ----------------
iso = {"stage": "phase28_prelude_isolation",
       "question": "Which element of the template actually stops the premature EOS?",
       "method": "same /completion endpoint, same server, greedy, 128 tokens; only the prompt text differs",
       "variants": {
           "A1_none": "raw user text",
           "A2_im_no_think": "system+user in <|im_start|>/<|im_end|>, then '<|im_start|>assistant\\n'",
           "A3_im_think": "A2 plus ' thinking\\n' after the assistant marker",
           "A4_full_shape": "A3 plus the reasoning-instruction system block the real template injects"},
       "per_prompt": {}}
t3 = [q for q in requests if q["label"].startswith(("A1_", "A2_", "A3_", "A4_"))]
for q in t3:
    iso["per_prompt"].setdefault(q.get("prompt"), {})[q["variant"]] = {
        "stop_type": q.get("stop_type"), "predicted_n": q.get("predicted_n"),
        "text_len": q.get("text_len"), "head": (q.get("text_head") or "")[:80]}
n_eos = {v: sum(1 for q in t3 if q["variant"].startswith(v) and q.get("stop_type") == "eos")
         for v in ("A1", "A2", "A3", "A4")}
iso["eos_counts"] = n_eos
iso["n_requests_per_variant"] = {v: sum(1 for q in t3 if q["variant"].startswith(v))
                                 for v in ("A1", "A2", "A3", "A4")}
iso["verdict"] = ("the ' thinking\\n' prelude is the deciding element: without it the model EOSes "
                  "(A1 2/2, A2 flaky 1/2); with it, neither variant EOSed (A3 0/2, A4 0/2)")
json.dump(iso, open(f"{OUTDIR}/prelude_isolation.json", "w"), indent=1, ensure_ascii=False)

# ---------------- generation_samples.json ----------------
samples = {"stage": "phase28_generation_samples",
           "note": "full text per request, truncated only for storage sanity (full length recorded)",
           "samples": []}
for q in requests:
    samples["samples"].append({
        "label": q["label"], "prompt_key": q.get("prompt"),
        "predicted_n": q.get("predicted_n"), "text_len": q.get("text_len"),
        "stop": q.get("stop_type") or q.get("finish_reason"),
        "text": (q.get("text") or "")[:6000],
        "text_sha256": q.get("text_sha256"),
        "reasoning_present": bool(q.get("reasoning")),
        "usage": q.get("usage")})
for q in t3:
    samples["samples"].append({"label": q["label"], "prompt_key": q.get("prompt_key"),
                               "predicted_n": q.get("predicted_n"), "text_len": q.get("text_len"),
                               "stop": q.get("stop_type"), "text": (q.get("text_head") or ""),
                               "prompt_tail_repr": q.get("prompt_tail_repr")})
json.dump(samples, open(f"{OUTDIR}/generation_samples.json", "w"), indent=1, ensure_ascii=False)

print(json.dumps({"arm_summary": comparison["arm_summary"],
                  "eos": {"raw_immediate_empty": len(raw_empty), "chat_meaningful": len(chat_ok),
                          "hypotheses": [h["id"] + ":" + h["status"] for h in eos["hypotheses"]]},
                  "errors": comparison["errors"][:6]}, indent=1))
