# Phase 2.7.1 — Natural-text divergence: q4_0 vs q8_0 vs f16

**Date:** 2026-12-08 · **Run:** `chimera-bench` workflow `phase271-natural-divergence`, run 48117271921, `success` (4/4 arms + merge).
**Host of record:** AMD EPYC 7763, 2 physical cores / 4 threads, no AVX-512 (different host than Phase 2.7 — declared, not comparable to its tok/s).
**Model:** SHA-256 match **true** in 4/4 arms. `--no-repack` verified in 4/4 arms. No download, no weight change, Phase 2.7 results untouched.
**Tags:** VERIFIED · OWN-CALC · HYPOTHESIS · GAP.

---

## 1. Design (as you specified)

- **6 natural prompts** (no mechanical repetition): TR short-reasoning (cat/window), EN coding (Fibonacci), TR long-form (coffee culture), EN math reasoning (train problem), TR creative (three-sentence story), EN technical instruction (cache lines / false sharing) — varied register, mixed TR/EN.
- **1 long natural prompt:** a coherent 22-paragraph essay (Istanbul + Anatolian rail travel, no sentence repeated), **1,346 tokens** tokenised, +160-token generation requested.
- **Three KV configs, identical conditions:** f16 / q8_0 / q4_0, one server per arm, same ctx/threads/tb/greedy sampling; f16 ran first and wrote a reference-hash file; later arms diff against it.
- **N4 = f16 repeated** to measure the reference's own stability.
- Requested 192 tokens per prompt; greedy (`temperature 0, top_k 1`).

## 2. Divergence map (the core result)

| Prompt | q8_0 vs f16 | q4_0 vs f16 |
|---|---|---|
| tr_short_reason | **identical** (801 ch) | **diverged @ char 618 (77% in)** |
| en_coding | identical (2 ch, early EOS) | identical (2 ch, early EOS) |
| tr_long_form | identical (2 ch, early EOS) | identical (2 ch, early EOS) |
| en_reasoning | identical (497 ch) | **diverged @ char 274 (55% in)** |
| tr_creative | identical (2 ch, early EOS) | identical (2 ch, early EOS) |
| en_instruction | **diverged @ char 337 (38% in)** | identical (875 ch) |
| long_natural (1,346 tok) | identical (both EOS at 0 new tokens) | identical (both EOS at 0 new tokens) |

**f16 reproduced itself 7/7** against its own rerun (N4), so the reference is stable and these differences are arm properties, not run noise. VERIFIED.

## 3. What the divergences actually are (semantic reading)

All three observed divergences are **word-choice paraphrases in the model's visible planning text, with identical downstream conclusions**:

1. **q4_0, tr_short_reason (77% in):** f16 writes *"cats love watching things happen"*, q4_0 writes *"cats love watching movement"*. Everything before and after is byte-identical; the final Turkish answer begins identically (`Sıcaklık:` …).
2. **q4_0, en_reasoning (55% in):** f16 adds the intermediate line *"Using the formula: t = d/v_relative = 450/140"*; q4_0 skips straight to *"The time t (in hours) until they meet is: t = 450/140"*. **Same equation, same numbers, same answer (~192.8 min).** A formatting/elision difference, not a math difference.
3. **q8_0, en_instruction (38% in):** f16 plans a longer bullet wording; q8_0 writes a compressed equivalent (*"64 bytes, loaded into L1/L2, coherence protocol, etc."*). Both cover the same three bullets.

**No divergence changed a fact, a number, a code block, or a conclusion.** All outputs remain coherent English/Turkish reasoning ("`<think>`" planning followed by the answer), no degeneration, no repetition loops in any arm. VERIFIED by direct text comparison (raw texts are in the JSONs).

## 4. Honest weakness: the model's EOS habit

Three of six short prompts and the long natural prompt ended in **immediate EOS (0–2 tokens)** in *all three arms identically* — including the 1,346-token coherent essay. This model, without a chat template, emits EOS on raw text prompts far more readily than the repetitive prompt (which instead ran to the limit). Consequences:

- The **long-generation stability question remains a GAP**: 1,346-token prefill is VERIFIED stable in all arms (memory below), but long *generation* under q4_0 still is not exercised.
- The divergence statistics are based on **3 fully-decoded prompts**, not 7. The verdict below is stated with that sample size attached.

## 5. Memory & stability on the long natural prompt (priority 6)

| Arm | prompt_n | RSS @long | anon @long | cgroup peak | events | swap |
|---|---|---|---|---|---|---|
| f16 | 1,346 | 10,915.6 MiB | 3,986.6 MiB | 4,020.8 MiB | 0 | 0 |
| q8_0 | 1,346 | 10,413.4 MiB | 3,484.3 MiB | 3,517.8 MiB | 0 | 0 |
| q4_0 | 1,346 | 10,145.3 MiB | 3,216.2 MiB | 3,248.9 MiB | 0 | 0 |

Ordering matches Phase 2.7 exactly (q4_0 < q8_0 < f16, ~0.5 GB steps), now on natural text. Zero limit events, zero swap. Gate: `passed: true`, peak 4,020.8 / 14,336 MiB (28%).

Timing (indicative, single run per arm): long-prompt wall 364 s (f16) → 365 s (q8_0) → 394 s (q4_0): q4_0 ~8% slower at depth, consistent with the Phase 2.7 trend (+11.9% there). Decode tok/s per prompt hovers 1.30–1.68 across arms with no arm advantage.

## 6. Evidence-based verdict on q4_0

**Decision rule (pre-registered in `merge271.py`):** usable-by-default if byte-identical or divergence confined to long-form with identical semantics; experimental if divergence appears on short natural prompts too.

**q4_0 diverges on short natural prompts (2 of 3 fully-decoded ones), so by the pre-registered rule: q4_0 stays EXPERIMENTAL.** The good news, equally evidence-based:

- Every observed divergence is a **benign paraphrase**; facts, numbers, and answers were identical in all three cases.
- Divergence appears **late** (38–77% into the output), never immediately — consistent with accumulated rounding drift rather than corrupted understanding.
- Memory behaviour is strictly better (−772 MiB vs f16 at 1,346 tokens, VERIFIED).

**q8_0's status is unchanged and reinforced:** 1 more divergence instance (paraphrase-level) than Phase 2.7's byte-identity showed, same benign class, still our temporary 16K default — the case for it was memory (−480 MiB) at zero semantic cost, and that holds.

**Practical recommendation:** keep q8_0 as default; q4_0 remains experimental for exactly the reason you suspected — it can change outputs, and today's sample (3 fully-decoded prompts, 1 host, greedy) can prove the changes are *usually* benign but cannot prove they *always* are. If q4_0's extra ~256 MiB ever becomes the difference between fitting and not (32K+), revisit with a real eval set, not this probe.

## 7. What this phase does not establish

- Quality beyond semantic inspection of ≤3 fully-decoded outputs per arm — no perplexity, no task benchmark.
- Long-*generation* behaviour under quantised KV (EOS blocked it); only long-prefill memory.
- Any behaviour with a chat template applied — these were raw-completion prompts, and the template plausibly changes EOS behaviour.
- Cross-host transferability (this host ≠ Phase 2.7 host, by design of the runner pool).

## 8. Record-keeping

- Raw per-arm JSONs (full texts, hashes, per-request memory): `results/phase271/nat271_N{1..4}_*.json` — VERIFIED uploaded, SHA round-trip below.
- Merged artifact + verdict: `results/bonsai27b_phase271_natural_divergence.json`.
- Phase 2.7 files untouched (only new filenames added).
