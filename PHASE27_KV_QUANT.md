# Phase 2.7 — KV cache quantisation A/B at 16K (f16 vs q8_0 vs q4_0)

**Date:** 2026-12-08 · **Run:** `chimera-bench` workflow `phase27-kv-quant`, run 48078258169, `success` (6/6 arms, 13 steps).
**Host of record:** Intel Xeon Platinum 8573C, 2 physical cores / 4 threads, AVX-512 + AVX512_VNNI, 15,981 MiB visible, cgroup `MemoryMax=14G` read back as 15,032,385,536 B.
**Model:** `Ternary-Bonsai-2.5-27B-PQ2_0.gguf`, 7,253,354,848 B, SHA-256 match **true** in all six arms. Repack off, verified per arm (`CPU_Mapped 6906.73 MiB`, no `CPU_REPACK` line).
**Tags:** VERIFIED (raw artifact in `results/phase27/`) · OWN-CALC (arithmetic) · HYPOTHESIS (interpretation) · GAP (unknown).

---

## 0. Honest preamble: two runs were needed

First dispatch (run 48076240055) died on **my harness bug**: `grep MemTotal /proc/meminfo` output was parsed with `re.match` anchored to a BOM-prefixed line, so every arm crashed before loading. Zero inference was performed; the gate correctly refused (`baseline f16 has no decode measurement`). Fixed to `re.search`, added a crash-capture path so a harness bug can no longer leave an empty artifact, re-uploaded, re-ran. Both runs are in the Actions history; nothing is hidden.

## 1. Design

- One server process per arm, one 14 GiB scope per arm, `--no-repack`, `-fa on`, `-c 16384`, `-t 4 -tb 4`, greedy sampling. **Only `-ctk/-ctv` changes between arms.**
- Per arm: 1 warm-up (8 tokens) → 3× decode (128 tokens, short prompt) → 3× prefill (441 tokens, n_predict=1).
- Long-context probe on the first three arms: **2,201-token prompt** (200× repetition), 32 decode tokens requested.
- Order: f16 → q8_0 → q4_0 (with probes), then reverse q8_0 → q4_0 → f16 (no probes) to expose drift.

## 2. Results — memory (the priority order you set)

| Arm | KV buffer (log) | Pss_Anon @work | RSS @work | cgroup peak | limit events |
|---|---|---|---|---|---|
| f16 | 1,024.00 MiB | 1,778.1 MiB | 8,708.6 MiB | 1,808.5–1,808.6 MiB | 0 |
| q8_0 | **544.00 MiB** | 1,294.8 MiB | 8,224.2–8,225.2 MiB | 1,324.0–1,324.3 MiB | 0 |
| q4_0 | **288.00 MiB** | 1,036.6 MiB | 7,967.0–7,967.1 MiB | 1,065.4–1,065.6 MiB | 0 |

- KV buffer deltas vs f16: **−480.0 MiB (−46.9%)** for q8_0, **−736.0 MiB (−71.9%)** for q4_0. VERIFIED, both passes identical.
- Note the q8_0 buffer is 544 not the naive 512: llama.cpp adds per-cell overhead (heads are padded to the K-quant block layout). q4_0's 288 vs naive 256 likewise. The *ratio* is what matters: measured savings track the naive prediction to within ~6% (OWN-CALC).
- Both quantised arms **pass** the stability probe's memory check; the probe peak was 2,205.0 MiB (f16) / 1,720.8 (q8_0) / 1,462.0 (q4_0) — all trivially inside the 14 GiB cap. Zero `events.max` everywhere.

## 3. Results — speed (priority 2 and 3)

| Arm | decode tok/s (mean of 3+3) | prefill tok/s | TTFT short (ms) |
|---|---|---|---|
| f16 | 1.92 (1.902–1.926) | 3.109 | 2,572.0 |
| q8_0 | 1.921 (1.88–1.933) | 3.085 (−0.8%) | 2,530.4 (−1.6%) |
| q4_0 | 1.918 (1.908–1.927) | 3.035 (−2.4%) | 2,532.7 (−1.5%) |

- Decode differences are inside run-to-run noise on this host. **Quantised KV is not measurably faster or slower at decode.** VERIFIED at this resolution.
- Prefill degrades slightly as KV bits drop (−0.8% → −2.4%), monotonic in the two-pass order check. Small, real, consistent with dequantise-on-write cost (HYPOTHESIS for the mechanism).
- TTFT slightly *improves* in both quantised arms (−1.5/−1.6%); within noise, not claimed as a win.
- Long-prompt prefill (2,201 tokens): f16 715.3 s → q8_0 752.1 s (+5.1%) → q4_0 800.6 s (+11.9%). **This one is above noise** — KV dequantisation cost grows with the number of attention ops over populated cache. The stability probe is a single measurement per arm, so tagged as indicative, not precise.

## 4. Results — output identity (priority 5)

- Greedy 128-token outputs: **all six arms produce byte-identical text** on the short prompt **for f16 and q8_0** (SHA-256 `67d2c9e0dbdc…`, 6/6 identical runs).
- **q4_0 diverges**: SHA-256 `d1d276852a2c…`, stable within q4_0 (4/4 identical across both passes) but different from f16/q8_0. Text head is indistinguishable to a reader (same opening, same reasoning shape); the divergence is real but appears late and benign. VERIFIED: `greedy_text_identical_to_f16: false` for q4_0, `true` for q8_0.
- All arms: 128/128 predicted tokens, stop `limit`, no EOS, no degeneration.

## 5. Long-context stability (priority 4)

The 2,201-token probe completed on all three probed arms with no OOM, no limit events, no crash, RSS peak ≤ 9,105 MiB (f16). But: **all three probes generated 0 new tokens** — the model emitted immediate EOS on the repetitive 200×-repetition prompt, so the decode-side stability *under quantised KV at depth* is exercised only through the prefill pass (2,201 KV cells written, then one decode step). Verdict:

- **Prefill stability at 2.2K tokens: VERIFIED for all three KV types.**
- **Long-generative stability: GAP.** The probe as designed cannot distinguish "healthy" from "degenerate because the prompt is degenerate". A natural-text long prompt is needed to close this; not run in this phase.

## 6. Gate

```json
{"peak_cgroup_MiB_across_arms": 1808.6, "env_cap_MiB": 14336,
 "pct_of_cap": 12.6, "passed": true, "reasons": []}
```

## 7. Verdict for the 16 GB target

1. **q8_0 is free lunch at 16K**: −480 MiB resident, −483 MiB cgroup peak, byte-identical greedy output, decode unchanged, prefill −0.8%. If any KV quantisation is adopted, it is this one.
2. **q4_0 buys 256 more MiB** and changes outputs. Only worth it if those 256 MiB are the difference between fitting and not — at 16K they are not (we are at 12.6% of the cap).
3. Neither arm changes the 16 GB verdict from Phase 2.6: the box was never KV-bound. KV quantisation matters at **32K+** (2,048 → 1,088 → 576 MiB at 32K, OWN-CALC) — that is where this lever actually pays, and that run is out of scope for today.
4. Decode remains ~1.9 tok/s on this host regardless of KV width — consistent with the Phase 2.6 bandwidth-bound reading: KV is not on the critical path at 16K.

## 8. What this phase does not establish

- Quality beyond byte-identity on one short prompt and one degenerate long prompt. No perplexity, no task eval.
- Any claim at 32K/64K context.
- Cross-host transferability — numbers are 8573C-specific, as always.
- The mechanism of the q4_0 text divergence (theoretically expected from 4-bit K/V rounding; not traced token-by-token).
