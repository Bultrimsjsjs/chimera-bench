# Phase 2.2 — CPU_REPACK validation, measured

**Date:** 2026-12-05 · **Public bench repo:** `Bultrimsjsjs/chimera-bench` · **Runs:** `47566802030` (instrumentation-incomplete attempt) and `47567057544` (the instrumented A/B below)
**Load-only. Zero tokens generated. No model download** (existing Actions cache), no PTQ1_0, no 8K/16K, no 18 GiB envelope, no phone, no codespace, no paid resource.

## The answer, in one line
**Yes.** Repacking moves the weights out of the file mapping into a private anonymous copy: the runtime reports `CPU_REPACK model buffer size = 6484.57 MiB`, and `--no-repack` removes exactly that — measured anonymous memory fell by **6,484.9 MiB (6.33 GiB)** and total RSS by **6,162.9 MiB (6.02 GiB)**. The runtime's own buffer figure and my measured anonymous delta agree to **0.5 MiB**. **VERIFIED.**

## The log lines that settle it
Repack **on** (default), run A1:
```
load_tensors: loading model tensors, this can take a while... (load_mode = mmap)
load_tensors:   CPU_Mapped model buffer size =   322.09 MiB
load_tensors:   CPU_Mapped model buffer size =     2.05 MiB        (x ~50 small fragments)
load_tensors:   CPU_REPACK model buffer size =  6484.57 MiB
load_tensors_hadamard: loaded 402 Hadamard-folded weight(s) (1 inverse-lookup) using 1 rotation(s) and 3 sign vector(s)
```
Repack **off** (`--no-repack`), run B1:
```
load_tensors: loading model tensors, this can take a while... (load_mode = mmap)
load_tensors:   CPU_Mapped model buffer size =  6906.73 MiB
load_tensors_hadamard: loaded 402 Hadamard-folded weight(s) (1 inverse-lookup) using 1 rotation(s) and 3 sign vector(s)
```
No `CPU_REPACK` line exists in the `--no-repack` runs. With repack on, only 322 MiB + small fragments stay mapped and the bulk of the weights live in the anonymous repack buffer.

Context buffers are **identical in both modes**, as they should be: `output 0.95 MiB`, `KV 256.00 MiB`, `RS (recurrent state) 149.62 MiB`, `compute 156.02 MiB`.

## Measured comparison (2 runs per condition; spread ≤ 0.4 MiB on every memory figure)

| metric | repack ON (mean A1,A2) | `--no-repack` (mean B1,B2) | Δ (A−B) |
|---|---|---|---|
| load to /health | 6.70 s | **2.30 s** | +4.40 s |
| VmRSS (Rss) | 13,623.8 MiB | **7,460.9 MiB** | **+6,162.9 MiB** |
| Pss | 13,615.8 MiB | 7,452.9 MiB | +6,162.9 MiB |
| **Pss_Anon** | **7,015.6 MiB** | **530.7 MiB** | **+6,484.9 MiB** |
| Pss_File | 6,600.2 MiB | 6,922.2 MiB | −322.0 MiB |
| Private_Dirty | 7,015.6 MiB | 530.7 MiB | +6,484.9 MiB |
| Private_Clean | 6,209.5 / 6,598.9 MiB | 6,920.9 / 6,921.0 MiB | — |
| smaps: model-file regions Rss | 6,584.7 MiB | 6,906.7 MiB | −322.0 MiB |
| smaps: anonymous regions Rss | 7,014.7 MiB | 529.7 MiB | +6,485.0 MiB |
| cgroup `memory.current` | 7,055.1 MiB | 559.0 MiB | +6,496.1 MiB |
| cgroup `memory.stat` anon | 7,027.1 MiB | 542.1 MiB | **+6,485.0 MiB** |
| cgroup `memory.stat` file | 192 KiB | 20 KiB | — |
| cgroup `memory.events.max` / `.local.max` | 0 / 0 | 0 / 0 | — |
| reported `CPU_REPACK` buffer | **6,484.57 MiB** | absent | 6,484.57 MiB |

The two independent ways of measuring the same thing — the runtime's declared buffer size and the kernel's accounting of the process' anonymous pages — differ by **0.5 MiB**. That is the strongest agreement this setup can produce, and it is the reason the Phase 2.1 hypothesis is now upgraded from HYPOTHESIS to **VERIFIED**.

## Scope: why cgroup ≠ process here, and how Phase 2 got to 14 GiB
In this experiment the model file was restored from the Actions cache **before** the cgroup existed, so its page cache is charged to a different cgroup; the process still maps and counts those 6.6–6.9 GiB, but `memory.current` does not. Hence RSS 13.6 GiB vs cgroup 6.9 GiB in condition A. **VERIFIED by the numbers** (`memory.stat file` = 192 KiB, `file_mapped` = 56 KiB).

Phase 2 downloaded the model **inside** its own cgroup, so there the same page cache *was* charged to the cgroup: 6.9 GiB of file pages + ~6.5 GiB of repack copy ≈ 13.8 GiB, which is exactly the 14.00 GiB ceiling and the `events.max = 179`. **CONSISTENT WITH ALL MEASUREMENTS — but that specific run was never instrumented with `-lv 4`, so the attribution is SOURCE-BASED/OWN-CALCULATION, not a direct log capture.**

## The first attempt, kept honest
The earlier Phase 2.2 dispatch produced four runs with **identical** memory in both modes (anon 530.6 MiB, no repack activity visible) because that version of the harness lacked `-lv 4` and per-run CPU capture. Most plausible reading: that job landed on a host without `avx512_vnni`, so the documented repack gate failed in *both* branches and `--no-repack` had nothing to disable. The host CPU was not captured in that run, so this stays **UNRESOLVED** — it is superseded by the instrumented rerun, in which all four runs report `AMD EPYC 9V74`, `avx512f=true`, `avx512_vnni=true` and A ≠ B by 6.3 GiB.

## A tooling bug I introduced and did not hide
`merge22.py` read cgroup fields through dotted paths (`cgroup_at_load.memory.current`) that do not exist — the JSON keys are flat (`"memory.current"`) — so the merged artifact printed `0.0` for cgroup memory. The values in the table above were recomputed **directly from the per-run files**; the original merge output is left unedited in the artifact.

## What this does NOT establish
- **Inference speed** with repack on vs off. Deliberately not measured: the instruction was to validate memory first, and then stop.
- **8K / 16K** behaviour. Not run.
- **Numerical equivalence** of the two modes. No tokens were generated, so output was not compared.
- **ARM behaviour**: the gate there is NEON-based (`pq2_0_4x8_q8_K`), not AVX512, so the "6.5 GiB repack" result should not be assumed for ARM.
- **Whether `--no-repack` is safe at scale**: it keeps 6.9 GiB file-backed, which is reclaimable, but every matmul then runs the generic `vec_dot` path instead of the 4-row repacked kernel; the cost is unknown here.

## Immediate practical consequence (not yet acted on)
At ctx 4096 the model fits in **7.5 GiB of process RSS** with `--no-repack`, versus 13.6 GiB with the default. On a 16 GB machine that flips the 27B from "pinned at the ceiling" to "comfortable", and makes 8K (+0.25 GiB KV) and 16K (+0.75 GiB) plausible — at an unknown decode-speed cost that has not been measured. No claim is made until that A/B is run.

## Constraints honoured
Corpus V2, tokenizer and Chimera checkpoints untouched. No earlier report overwritten. No estimate presented as measurement. Missing items labelled UNVERIFIED/UNRESOLVED above. Model reused from cache, SHA-256 re-verified in every run.
