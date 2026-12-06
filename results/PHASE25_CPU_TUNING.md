# Phase 2.5 — CPU profiling & inference tuning

**Date:** 2026-12-05 → 06 · **Public bench repo:** `Bultrimsjsjs/chimera-bench` · **Run:** `47577420875` (`completed success`)
**One VM, all 12 runs:** AMD EPYC 7763, **2 physical cores × 2 SMT = 4 logical**, 1 NUMA node, **no AVX512 / no VNNI**. Model reused from cache (SHA-256 checked in every run), `--no-repack` verified from logs in all 12 runs, ctx 16384, `-fa on`, `np 1`, 3 measured repeats + 1 discarded warm-up per run.

---

## A — Environment audit (before any benchmark)
| item | value |
|---|---|
| CPU model | AMD EPYC 7763 64-Core (VM slice) |
| logical CPUs | 4 (`online 0-3`), `nproc --all` = 4 |
| **physical topology** | **cpu0/cpu1 = core 0, cpu2/cpu3 = core 1** → **2 physical cores, 2 threads each** |
| flags | `avx2`, `f16c`, `fma`, `sha_ni` present; **`avx512f` = false, `avx512_vnni` = false, `amx_*` = false** |
| cgroup CPU quota | `cpu.max` **absent** → no bandwidth cap; cpuset effective `0-3` |
| throttling counters | `nr_periods=0`, `nr_throttled=0`, `throttled_usec=0` |
| cpu.pressure | some avg10 ≈ 2.73%, **full 0.00** |
| cpufreq / governor | **not exposed** by the VM (files empty) → frequency UNVERIFIED |
| NUMA | 1 node, cpus 0–3, 15,983 MB |
| MemTotal / MemAvailable | 15,983 MiB / 14,726 MiB |
| binary | `0.7.0-dev (build 12303, commit ba8becbe8)`, **llama-server = 17,864 bytes** (thin launcher + shared libs) |
| profiling tools | `perf`, `taskset`, `numactl`, `strace` present; `perf_event_paranoid=4` |
| compile flags | **not recoverable** from a prebuilt release archive; `--build-info` is rejected by this build → UNVERIFIED |

**Correction of an earlier claim of mine:** in Phase 2.1 I flagged a 17,864-byte `llama-server` as impossible and discarded a byte scan as unreliable. The audit now shows 17,864 bytes **is** the real binary size — it is a launcher that loads `libggml`/`libllama` shared objects. The size was genuine; the scan simply searched the wrong object.

**4 vCPU is not 4 cores.** It is 2 physical cores with SMT, and that single fact explains the whole thread result below.

## B — Baseline (Phase 2.4 settings, `-t 4 -tb 4`)
decode **1.430 ± 0.012 tok/s** · prefill **3.872 tok/s** on a 441-token prompt · TTFT **3,329.7 ms** · RSS 8,707.1 MiB · anon 1,778.1 MiB · cgroup peak 1,808.5 MiB.

## C — Thread sweep (`-t/-tb` together, 3 reps each)
| config | decode tok/s | prefill tok/s | TTFT ms | cores used |
|---|---|---|---|---|
| t1/tb1 | **0.824** ±0.001 | 1.928 | 6,058.9 | 1.00 |
| t2/tb2 | **1.558** ±0.002 | 3.791 | 3,373.5 | 2.00 |
| t4/tb4 | 1.437 ±0.011 | 3.874 | 3,256.4 | 3.81 |

## D — Batch-thread sweep (`-t 2` fixed)
| config | decode | prefill | TTFT ms |
|---|---|---|---|
| tb1 | 1.560 | **1.999** | **6,071.8** |
| tb2 | **1.563** | 3.810 | 3,283.8 |
| tb4 | 1.560 | 3.808 | 3,289.1 |

## E — ubatch sweep (`-t 2 -tb 2`)
| ubatch | decode | prefill | TTFT ms | RSS MiB | anon MiB |
|---|---|---|---|---|---|
| 128 | 1.552 | **3.880** | 3,260.3 | 8,704.8 | 1,775.8 |
| 256 | 1.557 | 3.826 | 3,257.2 | 8,705.4 | 1,776.4 |
| 512 | 1.557 | 3.863 | 3,296.5 | 8,706.5 | 1,777.5 |

## F — poll A/B (`-t 2 -tb 2`)
| poll | decode | prefill | TTFT ms |
|---|---|---|---|
| 0 | 1.558 | 3.888 | 3,238.7 |
| 50 | 1.560 | 3.816 | 3,268.2 |

---

## Answers
1. **Is 4 threads best?** **No.** 2 threads decode **+8.4%** faster than 4 (1.558 vs 1.437).
2. **Does lowering threads speed decode?** Down to 2, yes; below that, no — 1 thread collapses to 0.824 tok/s (−42.4%). Optimum at 2. Consistent with SMT oversubscription: 4 threads consume 3.81 logical CPUs for *less* throughput than 2 threads on 2.00.
3. **Batch threads and prompt processing?** Big, one-sided effect: `tb=1` **halves** prefill (1.999 vs 3.810 tok/s, −47.5%) and **doubles** TTFT (6,072 vs 3,284 ms). `tb=2` vs `tb=4` are identical within noise — prefill needs ≥2 batch threads, gains nothing beyond.
4. **ubatch gains?** **None measurable** at a 441-token prompt: prefill spread 3.826–3.880 (1.4%, inside noise), decode 1.552–1.557, RSS/anon unchanged. Compute-buffer effects did not surface at this prompt length.
5. **poll effect?** **None measurable**: decode 1.558 vs 1.560, prefill 3.888 vs 3.816, TTFT 3,238.7 vs 3,268.2 ms. Default left alone.
6. **Throttling or bandwidth bottleneck?** **No throttling whatsoever** — `nr_periods=0`, `nr_throttled=0`, `throttled_usec=0` in all 12 runs, `cpu.pressure full = 0.00`. The limiter is compute: prefill at **3.87 tok/s ≈ 115 ms per prompt token** even with 4 batch threads. That is the generic non-AVX512 kernel path on a 2-core slice. Observation, not a proven diagnosis.
7. **Best configuration?** **`-t 2 -tb 2`**, ubatch and poll at defaults. decode **1.563 tok/s**, prefill 3.810, TTFT 3,283.8 ms.
8. **Gain vs default?** **+9.3% decode** (1.430 → 1.563). Prefill −1.6% and TTFT −1.4%, both inside noise — the entire gain is decode-side.
9. **Is 16K memory safety preserved?** Yes, and **unchanged by every tuning**: RSS 8,704.8–8,707.2 MiB, `Pss_Anon` 1,775.8–1,778.2 MiB, `Pss_File` 6,921.3–6,921.4 MiB, cgroup peak 1,806.0–1,808.5 MiB = **12.0% of the 14 GiB envelope**, `memory.events.max = 0` in all runs.

## Final decision
Best measured: **`-t 2 -tb 2`** at ctx 16384 with `--no-repack`. **Not applied permanently** — this is a report, and the optimum is a property of *this* host's 2-core/4-SMT shape. A machine with more real cores must run its own sweep.

## Caveats
- **Absolute speed is not portable.** This phase: 1.43 tok/s baseline on EPYC 7763 (no AVX512). Phase 2.4: 1.67 tok/s on Intel 6975P-C. Only within-phase comparisons are valid.
- This host's missing AVX512/VNNI means these numbers are the **worst-case generic path**; a VNNI host may show different thread scaling.
- All repeats ran back-to-back in one job on one host; between-window host noise is not sampled.
- `cpufreq`/governor unavailable → frequency scaling cannot be excluded. **UNVERIFIED.**
- Warm-up stored per run, excluded from statistics; no systematic warm-up effect visible.
- Every run reached `stop_type = "limit"` at 128 tokens — no EOS anywhere, so all runs are token-for-token comparable.

## Constraints honoured
No model download, no quantization change, no PTQ1_0, repack never re-enabled, context never changed from 16384, same binary everywhere, no cross-VM absolute comparisons, ≥3 measured repeats per setting, warm-ups kept separate, no memory ceiling approach (12% of envelope), full job log retained. Corpus V2 / tokenizer / checkpoints untouched; no previous report overwritten.
