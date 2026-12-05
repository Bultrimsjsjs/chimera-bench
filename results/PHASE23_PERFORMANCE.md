# Phase 2.3 — repack ON vs `--no-repack`: real inference A/B

**Date:** 2026-12-05 · **Public bench repo:** `Bultrimsjsjs/chimera-bench` · **Run:** `47568639402`
Same host for both modes (`runnervm5g69j`, **INTEL XEON PLATINUM 8573C**, 4 vCPU, `avx512f`+`avx512_vnni` = repack gate open). Model reused from cache, SHA-256 re-verified in both runs. No new download, no PTQ1_0, no 8K/16K.

## Answer to the question
**6.3 GiB of RAM saved costs 7.4% of decode speed** — 2.230 → 2.065 tok/s. In exchange it *improves* time-to-first-token by 181 ms (2,576 → 2,395 ms) and cuts load from 7.03 s to 2.39 s. So: the memory saving is nearly free; the only real loss is a sub-10% decode penalty.

## Setup (identical for A and B)
`-c 4096 -t 4 -np 1 -fa on`, `n_predict` target 256, greedy sampling (temp 0, top_k 1, top_p 1.0, repeat_penalty 1.0, `cache_prompt` false), prompt `"Merhaba. Tek cumleyle kendini tanit."`, binary `prism-b12303-ba8becb`, each mode in its own `systemd-run --scope -p MemoryMax=14G -p MemorySwapMax=0`. **1 warm-up request per mode, recorded separately and excluded from the stats**, then 3 measured repeats.

## Results (mean of 3 measured repeats, stdev in brackets)

| metric | A: repack ON | B: `--no-repack` | Δ |
|---|---|---|---|
| **decode** | **2.230 tok/s** (0.02) | **2.065 tok/s** (0.003) | **−7.4%** |
| TTFT | 2,576.0 ms (76.2) | 2,395.3 ms (54.8) | −181 ms (−7.0%) |
| total wall | 63.63 s (0.50) | 68.33 s (0.15) | +4.70 s for B |
| prompt tps* | 4.661 (0.14) | 5.011 (0.11) | +7.5% for B |
| generated tokens | 137 (0.0) | 137 (0.0) | 0 |
| CPU used | 3.887 cores (0.006) | 3.923 cores (0.006) | +0.9% for B |
| load to /health | 7.03 s | 2.39 s | −4.64 s |

`*` prompt_n is only **12 tokens**, so "prompt tps" here is dominated by fixed per-request cost and must not be quoted as a prefill rate. TTFT is the honest number.

Memory during inference (last measured request of each mode):

| metric | A: repack ON | B: `--no-repack` | Δ |
|---|---|---|---|
| VmRSS / VmHWM | **14,104.0 MiB** | **7,941.2 MiB** | **−6,162.8 MiB** |
| Pss | 14,096.0 MiB | 7,933.2 MiB | −6,162.8 MiB |
| **Pss_Anon** | **7,495.6 MiB** | **1,010.7 MiB** | **−6,484.9 MiB** |
| Pss_File | 6,600.4 MiB | 6,922.5 MiB | +322.1 MiB |
| cgroup `memory.current` | 7,536.4 MiB | 1,113.7 MiB | −6,422.7 MiB |
| cgroup `memory.peak` | 7,536.4 MiB | 1,113.9 MiB | — |
| cgroup `events.max` / `.local.max` | 0 / 0 | 0 / 0 | no ceiling pressure |
| runtime's declared buffer | `CPU_REPACK 6484.57 MiB` | `CPU_Mapped 6906.73 MiB` | — |

The anon delta measured under **real inference** (−6,484.9 MiB) is byte-identical to the load-only Phase 2.2 figure (−6,484.9 MiB). Independent confirmation of the same effect under a different workload.

## Output consistency
All three repeats within each mode produced **byte-identical** text, and the two modes produced **the same text** (137 tokens, 512 chars), greedy decoding. That is consistency evidence for this prompt, not a general numerical-equivalence claim.

```
</think>The user is asking me to introduce myself in one sentence, in Turkish. Let me craft a brief, natural self-intr…
```
(both modes, verbatim prefix; the model spends its budget thinking — it hit EOS at 137 tokens, so the 256-token target was never reached in either mode, equally.)

## Warm-up, kept separate
| | warm-up | measured range |
|---|---|---|
| A decode | 2.244 tok/s | 2.208 – 2.246 |
| B decode | 2.061 tok/s | 2.061 – 2.067 |
No systematic warm-up effect appeared, but the warm-up value is excluded from all statistics anyway.

## Scope, page cache, and why cgroup ≠ RSS
In both modes the model file was restored from the Actions cache **before** the cgroup existed, so its page cache is charged elsewhere (`memory.stat file` = 0.2 MiB for A, 74.3 MiB for B). The process still maps and counts those pages, hence RSS 14.1 GiB vs cgroup 7.5 GiB in A. **The Phase 2 cgroup numbers are therefore not comparable with these** — there the file was downloaded inside the scope and its 6.9 GiB of cache was charged to it, which is what produced the 14.00 GiB ceiling.

## What this run does not say
- **Absolute speed is host-dependent.** Here: 2.23 tok/s on an Intel Xeon 8573C. Phase 2 measured 3.53 tok/s on an EPYC host with the same model. Only the A/B *within this host* is valid; the absolute number is not portable.
- **One prompt, one configuration.** Stdev is tiny (≤0.02 tok/s) but the sample is narrow.
- 256-token target not reached (EOS at 137); equal in both modes so the comparison holds.
- ARM is untested: there the repack gate is NEON-based, so the 6.5 GiB figure should not be assumed.

## Practical read
On a 16 GB machine at ctx 4096: repack ON sits at **14.1 GiB RSS** — effectively the ceiling, with no room. `--no-repack` sits at **7.9 GiB** for a **7.4% decode penalty**, which also opens the door to 8K (+0.25 GiB KV) and 16K (+0.75 GiB) — not tested here. Either way, **2.2 tok/s at 4K context is not interactive**; that is the headline problem, not the repack trade-off.

## Constraints honoured
No model download, no PTQ1_0, no 8K/16K, no phone/codespace/paid resource. Memory ceiling checked after every request; highest cgroup peak 7,536 MiB ≈ 52% of 14 GiB, so no run was aborted. Zero failed runs in this stage; the earlier instrumentation-incomplete attempt remains documented in the Phase 2.2 report. Corpus V2 / tokenizer / checkpoints untouched; no previous report overwritten.
