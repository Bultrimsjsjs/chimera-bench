# Bonsai 2.5 27B — Phase 2.1 memory forensics

**Date:** 2026-12-05 · **No new model download, no other quant, no 8K/16K, no 18 GiB envelope, no inference experiment started.**
Two model-free diagnostics were run on the same public runner to settle two questions: a CPU-flag probe and a `llama-server --help`/binary probe. Neither downloaded a model nor generated a token.
**Tags:** VERIFIED · SOURCE-BASED · OWN-CALCULATION · HYPOTHESIS · UNRESOLVED / GAP

---

## Priority 1 — measurement consistency

### The RSS vs PSS "contradiction" was mine. RESOLVED.
Phase 2 reported *"peak RSS 14,096.6 MB, PSS 14,426.7 MB"* — impossible, since Pss ≤ Rss by definition. Cause, from the stored bytes:

| figure | what it actually is | conversion |
|---|---|---|
| 14,096.6 | `VmHWM` in kB ÷ **1024** | MiB |
| 14,426.7 | `Pss` in kB ÷ **1000** | decimal MB |

Two different units compared as equals, **and** the second number was mislabelled as RSS. Same-instant values, one unit (kB ÷ 1024 = MiB):

| instant | Rss | Pss | Pss_Anon | Pss_File | Private_Dirty |
|---|---|---|---|---|---|
| at load | 13,623.9 | 13,615.9 | 7,015.6 | 6,600.3 | 7,540.9 |
| after TR request | 13,790.1 | 13,782.1 | 7,182.2 | 6,599.9 | 7,182.2 |
| after EN request | **14,096.5** | **14,088.6** | **7,489.2** | **6,599.3** | 7,489.2 |

**Pss − Rss = −7.9 MiB.** The kernel behaved correctly; my report did not. **VERIFIED (arithmetic on stored bytes).**

### What is genuinely missing
`Private_Clean`, `Shared_Clean`, `Shared_Dirty`, `Pss_Shmem`, `SwapPss` and per-region `smaps` were never captured — the capture code stored five fields of `smaps_rollup` only. That breakdown **cannot be reconstructed**; it needs a new run. **GAP.**

### Scopes kept apart
| scope | source | what it contains | value |
|---|---|---|---|
| process | `/proc/<pid>/status`, `smaps_rollup` | llama-server only | peak VmHWM 14,096.6 MiB, VmSwap 0.0 |
| cgroup | own `run-*.scope` counters | llama-server + parent python + shell + curl + page cache charged here | `memory.current` 14.00 GiB, `memory.max` 14.00 GiB |
| runner | `/proc/meminfo` | whole VM | MemTotal 15,983 MiB |

The cgroup number exceeds the process number by **~0.23 GiB** of legitimate non-llama-server accounting. They were never the same quantity and must not be quoted as one. **VERIFIED.**

---

## Priority 2 — cgroup analysis

- **`memory.stat` was not captured during the 27B run → UNRESOLVED.** The anon/file/shmem/file_mapped/file_dirty/file_writeback/inactive_file/active_file/slab split for that instant does not exist. Back-filling it is impossible.
- **`memory.events` vs `memory.events.local`:** only the aggregate `memory.events` was read (counts include descendants): `max=179`, `high=0`, `low=0`, `oom=0`, `oom_kill=0`. The local-only counter was **not** captured. **GAP.**
- **Why `memory.peak` equals `memory.max` exactly:** `memory.peak` is the maximum of `memory.current` over the cgroup's lifetime, and `memory.current` is clamped by `memory.max`. Once the limit is reached, `peak == max` **by construction**. The exact byte equality (15,032,385,536) is expected arithmetic, not a coincidence, and it is genuine evidence that the ceiling was reached. **SOURCE-BASED (cgroup v2 semantics).**
- **Reclaim evidence, partial:** across the two requests this process' own file-backed pages did **not** shrink — `Pss_File` went 6,600.3 → 6,599.9 → 6,599.3 MiB (−1.3 MiB total) while `Pss_Anon` grew 7,015.6 → 7,182.2 → 7,489.2 MiB (+473.6 MiB). So the 179 limit events were **not** resolved by dropping this process' mapped weights. *Which* pages were discarded is unknown without `memory.stat`. **PARTIAL / UNRESOLVED.**

---

## Priority 3 — where the anonymous memory comes from

### Finding: this build repacks PQ2_0 weights into a second, anonymous copy — on by default
Three independent lines of evidence:

1. **CLI, from the shipped binary** (`--help` executed on the runner):
```
--repack, -nr, --no-repack   whether to enable weight repacking (default: enabled)
(env: LLAMA_ARG_REPACK)
```
2. **Source**, `ggml/src/ggml-cpu/repack.cpp` @ `ba8becbe8`:
```cpp
} else if (cur->type == GGML_TYPE_PQ2_0) {
    if (ggml_cpu_has_avx512() && ggml_cpu_has_avx512_vnni()) {
        if (cur->ne[0] % QK_PQ2_0 == 0 && cur->ne[1] % 4 == 0) {
            return &pq2_0_4x8_q8_0;   // 4-rows-at-a-time layout
        }
    }
```
and the buffer it fills is allocated as:
```cpp
ggml_backend_buffer_t buffer = ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(), size);
```
i.e. **anonymous host memory**, populated by `repack()` during load. (`SOURCE-BASED`)
3. **CPU, measured on the runner:** flags include `avx512f` **`avx512_vnni`** `avx512_bf16` `avx_vnni` on AMD EPYC 9V45 → the gate is satisfied. (`VERIFIED`)

### Does the arithmetic fit?
| component | MiB | basis |
|---|---|---|
| mapped weight file (`Pss_File`) | 6,599 | measured |
| repacked copy (if all eligible tensors) | ≈ 6,900 | OWN-CALCULATION from the 6,921 MiB file |
| KV cache, f16, ctx 4096 (16 full-attn layers × 2 × 4 heads × 256 × 2 B = 64 KiB/token) | 256 | OWN-CALCULATION |
| linear-attention state, fp32 (48 × 48 × 128 × 128 × 4 B) | 144 | OWN-CALCULATION |
| conv state (rough) | ~4.5 | OWN-CALCULATION |
| **sum** | **≈ 7,300** | vs **7,489 measured anon** |
Match is within ~1%. Counter-check: a no-repack model should behave like Bonsai 2 4B PQ2_0, which we measured at **494 MiB** anonymous on the 2-vCPU runner. 

**Status: HYPOTHESIS (strong, not proven).** Nothing captured the repacked buffer itself — no log line from that process, no allocation trace. I am not upgrading it to VERIFIED.

### Components deliberately *not* quantified
- **Thread workspace (4 threads):** `ggml-cpu` per-thread scratch was never instrumented. No size claimed. **UNVERIFIED.**
- **Graph/scheduler buffers, logits buffer:** not instrumented. **UNVERIFIED.**
- **Hadamard:** the rotation is folded into the stored weights offline; at runtime FWHT is applied to activations and F32 rotation matrices are cached per block size per buffer type. Exact byte cost not measured. **SOURCE-BASED / no size claimed.**

### An anomaly I will not paper over
The model-free byte scan printed `size_bytes = 17,864` for the file it scanned, while the same path produced working llama.cpp `--help` output. A 17 KB llama-server is impossible, so that scan targeted the wrong object and its zero counts prove **nothing** either way. It is recorded in the JSON as unreliable and is **not** used as evidence.

---

## What would settle this — cheapest first
1. **One load-only run**, reading llama-server's own `load_tensors: … model buffer size = …` lines. That log names the buffer type for every buffer (`CPU` vs `CPU_REPACK`) and would turn the hypothesis into a measurement in a single line.
2. Same run: capture `memory.stat` + `memory.events.local` alongside `smaps_rollup` + full `smaps`.
3. **A/B at ctx 4096 with `-nr`** (repack off) vs default. Prediction from the hypothesis: anonymous memory falls by roughly 6.7 GiB. **PREDICTION, not a result.**

None of the three was executed — the standing instruction was to finish forensics and stop. On current evidence the 14 GiB ceiling probably was not a model-size limit at all but a **duplicate-copy** limit, which if confirmed would make 8K and 16K viable at a *smaller* envelope. That is precisely why it must be measured before anything is claimed.

## Constraints honoured
No model download, no PTQ1_0, no 8K/16K, no 18 GiB test, no phone, no codespace, no paid resource. Corpus V2, tokenizer and Chimera checkpoints untouched. No earlier report overwritten. Raw numbers preserved in `results/dualcore/bonsai27b_memory_forensics.json`.
