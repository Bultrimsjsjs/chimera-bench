# Phase 2.4 — 8K / 16K context scaling with `--no-repack`

**Date:** 2026-12-05 · **Public bench repo:** `Bultrimsjsjs/chimera-bench` · **Run:** `47584504415`
One VM for all four stages: **Intel Xeon 6975P-C**, 4 vCPU, `avx512f`+`avx512_vnni`, host `ip-10-0-143-238`. Model reused from cache (SHA-256 verified in every stage). `--no-repack` in every stage, proven from the logs. Envelope: `MemoryMax=14G`, `MemorySwapMax=0`, per-stage `systemd` scope.

## Answers to the six questions
1. **Does 8K actually work?** **Yes.** `n_ctx = 8192`, `n_ctx_slot = 8192` in the runtime log; load 2.21 s; inference produced 128/128 tokens in 74.36 s.
2. **Does 16K actually work?** **Yes** — and only after the 8K gate passed with zero objections. `n_ctx = 16384`; 128/128 tokens in 78.10 s.
3. **Real KV consumption?** **512.00 MiB at 8K, 1,024.00 MiB at 16K.** Theory from the verified config (16 full-attention layers × 2 × 4 KV heads × 256 head_dim × 2 B = **64 KiB/token**) gives exactly the same two numbers — **ratio 1.0000 at both levels**. The anonymous set also grows by exactly +512 MiB between the levels, independently confirming it.
4. **Maximum memory?** **8,396.6 MiB peak RSS** during 16K inference (8,229.9 MiB at load). cgroup `memory.peak` for that stage: **1,495.5 MiB of the 14 GiB cap (10.4%)**, with **zero** limit events (`events.max = 0`, `.local.max = 0`) at every stage.
5. **How does speed change?** decode **1.759 → 1.670 tok/s** (−5.1%) from 8K to 16K; TTFT 2,153.0 → 2,049.5 ms (12-token prompt, difference within host noise).
6. **Headroom against 16 GB?** Against 15,983 MiB of silicon: **7,586.4 MiB free (47.5%)**. Of the 8,396.6 MiB peak, **6,923.0 MiB is reclaimable page cache** holding the model file; only **1,465.7 MiB is anonymous and non-droppable**.

## Stage table

| stage | ctx | load | KV reported | KV theory | RSS | Pss_Anon | Pss_File | compute | cgroup peak | events |
|---|---|---|---|---|---|---|---|---|---|---|
| 8192 load | 8192 | 2.21 s | 512.00 MiB | 512.00 | 7,717.9 | 787.0 | 6,923.0 | 160.02 | 815.5 (5.4%) | 0 |
| 8192 infer | 8192 | 2.21 s | 512.00 MiB | 512.00 | 7,717.8 / peak 7,884.5 | 787.0 → 953.7 | 6,923.0 | 160.02 | 982.2 (6.5%) | 0 |
| 16384 load | 16384 | 2.81 s | 1,024.00 MiB | 1,024.00 | 8,229.9 | 1,299.0 | 6,922.9 | 168.02 | 1,328.3 (8.8%) | 0 |
| 16384 infer | 16384 | 2.81 s | 1,024.00 MiB | 1,024.00 | 8,229.9 / peak 8,396.6 | 1,299.0 → 1,465.7 | 6,923.1 | 168.02 | 1,495.5 (10.4%) | 0 |

(MiB. `→` = value at load vs at inference end.)

Buffers, identical structure in all stages: `CPU_Mapped model 6906.73 MiB`, `output 0.95 MiB`, `KV 512.00↑1024.00 MiB`, `RS (recurrent state) 149.62 MiB`, `compute 160.02↑168.02 MiB`. **No `CPU_REPACK` line anywhere** → `--no-repack` verified.

## The 8K → 16K gate
Machine-checked before 16K was allowed to start (`bench/gate16k.py`, non-zero exit would have aborted the job):

```json
{"inputs": {"load8_rss_MiB": 7717.9, "load8_anon_MiB": 787.0, "load8_cgroup_peak_MiB": 815.5,
            "inf8_peak_vm_hwm_MiB": 7884.5, "inf8_cgroup_peak_MiB": 982.2, "inf8_events_max": 0,
            "inf8_decode_tps": 1.759},
 "reasons": [], "proceed_to_16k": true}
```
Criteria: 8K peak must stay under 90% of the 14 GiB envelope, no limit events, `--no-repack` proven, and the KV figure must match theory within 2%. All passed.

## Page cache vs RSS vs cgroup — kept apart
The model file is restored from the Actions cache **before** the cgroup exists, so its pages are charged elsewhere: cgroup `memory.stat file` reads 0.0–0.3 MiB while the process carries **6,922.9 MiB of Pss_File**. Therefore:
- **Process RSS 8,229.9 MiB** (16K) is mostly *reclaimable* mapping of a file that already sits in the page cache.
- **cgroup `memory.current` 1,495.5 MiB** is what this process actually costs the memory envelope.
Neither is "physical RAM consumed by the model"; both are reported and not mixed.

## Consistency check
Both context sizes produced a **byte-identical 483-character output** with greedy decoding, `stop_type = "limit"` (128 tokens requested, reached — **no EOS** at either level). Longer context did not perturb the computation for a 12-token prompt. That is a sanity signal, not a general equivalence claim.

## Failures, kept on the record
The first dispatch (`47573930530`) **failed in STAGE 2** with `KeyError: 'vm_hwm_kb'` — my sampler used lowercase keys while `/proc/pid/status` returns `VmHWM_kB`/`VmSwap_kB`. Stage 1 (8K load-only) had completed correctly and is preserved; stages 3–4 never ran because the job aborted, which is exactly the intended gate behaviour. Fixed and re-dispatched; the rerun is `47584504415`. No stage of the rerun failed.

## What is NOT verified here
- **MemTotal of this exact VM** was not sampled in this run; the 15,983 MiB figure comes from the earlier preflight probe on the same runner class. Representative, not measured here.
- Host-level swap behaviour was not tracked; process `VmSwap` was 0 in every sample and `memory.swap.max = 0`.
- **Cross-phase speed comparison is invalid**: Phase 2.3 ran on an Intel 8573C machine (`runnervm5g69j`), this phase on an Intel 6975P-C (`ip-10-0-143-238`). The hostname field alone is not a host identity — a different VM reused it earlier. Only within-phase A/B is meaningful.
- >16K contexts, other prompts, other thread counts: untested.

## Practical read
With `--no-repack`, Bonsai 2.5 27B PQ2_0 at 16K context costs **~8.2 GiB RSS of which ~1.43 GiB is anonymous**, leaving **~7.4 GiB of headroom on a 16 GB box**. The memory wall that forced the Phase 2 stop was the repack copy, not the context. The remaining problem is speed: **1.67 tok/s at 16K** is not interactive, and it is not a memory issue.

## Constraints honoured
No model download, no PTQ1_0, no paid resource, no phone/codespace. Context levels run in the requested order with a machine gate in between; memory envelope never approached (max 10.4% of cap, zero limit events). Previous benchmark files untouched; all new files are new names. Corpus V2, tokenizer and checkpoints untouched.
