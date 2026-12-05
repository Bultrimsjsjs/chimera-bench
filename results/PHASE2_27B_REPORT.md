# Bonsai 2.5 27B on CPU — Phase 2 test report (first inference)

**Date:** 2026-12-05 · **Public benchmark repo:** `Bultrimsjsjs/chimera-bench` (separate repo; the main Chimera repo stayed private, untouched) · **Run:** `47553034620` (public repo, `ubuntu-latest`)
**Result: the 27B ternary model loads and produces coherent Turkish and English text on CPU — but it does it while pinned against the 14 GiB cgroup ceiling, so the memory measurement is censored and the context ladder is stopped here, per the agreed rule.**

## 1. Environment actually used (re-verified before any download)
| Item | Measured |
|---|---|
| Runner | public repo `ubuntu-latest`, `ImageOS=ubuntu26`, X64 |
| CPU | **4 vCPU** (2 cores × 2 SMT, `online 0-3`) AMD EPYC 9V45 |
| **MemTotal** | **15,983 MB = 15.61 GiB** (this is the real 16 GB class; the private repo was 7.75 GiB) |
| MemAvailable at probe | 15,115 MB |
| Swap | 3.0 GiB (present, and the test cgroup had `memory.swap.max=0`, so it was unusable by design) |
| Disk | 145 GB total, 87 GB free at probe; 80 GB after the model |
| sudo / systemd-run / docker | all available |
Honest note: the `verdict` field in `results/runner_preflight.json` says `NOT_16GB` — that is a **unit bug in my own helper** (it divided MB by 1024 twice). The raw `MemTotal_GiB = 15.61` in the same file is the measurement and it governs.

## 2. What was downloaded, and proof it is the right bytes
- Repo `prism-ml/Ternary-Bonsai-2.5-27B-GGUF`, file `Ternary-Bonsai-2.5-27B-PQ2_0.gguf`
- Downloaded **on the runner only**, 28.6 s, 7,253,354,848 bytes exactly (253 MB/s)
- `sha256sum` → `103a11c94324029d8bae3f8152f30bba414730064cfb77438f8589db72e1aa85` = approved value **MATCH** (3.9 s)
- Runtime: `llama-prism-b12303-ba8becb-bin-ubuntu-x64`, `version: 0.7.0-dev (build 12303, commit ba8becbe8)`
- mmproj / vision: **not** downloaded (text-only)

## 3. The memory envelope — was it really applied?
Yes, and it was read back from inside the process, not assumed:
```
cgroup path  /system.slice/run-p2201-i565.scope
memory.max   15,032,385,536   (= 14 GiB exactly)
memory.swap.max            0
```
Start-up probe: `memory.current = 11,231,232`, `events.max = 0`.

## 4. First inference — it worked
Server: `-c 4096 -t 4 -np 1 -fa on` (no mmap flag, i.e. the default, which Phase 2C proved is a real mmap).

| id | prompt | wall | TTFT | prefill tok/s* | generated | decode tok/s | peak RSS |
|---|---|---|---|---|---|---|---|
| tr | "Merhaba. Tek cumleyle kendini tanit." | 14.55 s | 1,228.7 ms | 9.77 (12 tok) | 48 | **3.53** | 13,789.9 MB |
| en | "Hello. Introduce yourself in one sentence." | 8.76 s | 1,311.8 ms | 6.86 (9 tok) | 26 (EOS) | **3.43** | 14,096.6 MB |

`*` prefill tok/s over a 9–12 token prompt is dominated by fixed overhead; it is **not** a valid prefill rate and must not be quoted as one.

Output (verbatim, unedited):
```
tr: Bir yapay zekâ asistanı olarak, kullanıcıların sorularını yanıtlaması, içerik üretmesi ve
    günlük görevlerde yardımcı olmaya yönelik gelişmiş doğal dil işleme kapasitesine sahip…
en: Hello! I am a helpful and harmless AI assistant designed to assist you with any questions or tasks you have.
```
Turkish grammar and word choice are correct → the ternary weights, the Hadamard path and the PQ2_0 CPU kernels are all functioning. (The Turkish answer drifts to a generic self-description rather than "one sentence" — a quality observation, not a format failure.)

## 5. Memory — the part that changes the plan
| Metric | ctx 4096 |
|---|---|
| Load to /health 200 | **5.2 s** |
| Peak RSS during load (VmHWM) | 13,623.9 MB |
| Peak RSS during inference (VmHWM) | **14,096.6 MB (13.77 GiB)** |
| PSS at that point | 14,426.7 MB → **anon 7.31 GiB / file 6.44 GiB** |
| VmSwap | **0.0 MB in every sample** |
| cgroup `memory.peak` | **15,032,385,536 = 14.00 GiB — exactly the cap** |
| cgroup `memory.current` at end | 15,032,156,160 ≈ the cap |
| cgroup `memory.events.max` | **179** (limit pressure events) |
| `oom` / `oom_kill` | **0 / 0** |
| server exit code | 0 |

**What that means, stated carefully:** the process never got killed, but the cgroup sat exactly at its ceiling with 179 reclaim/throttle events. So **13.77 GiB is a floor, not a footprint.** The true unconstrained requirement of this model at 4K context is *unknown and ≥ the measured value*; the kernel may have silently reclaimed file pages to keep the process alive. Any claim of the form "27B PQ2_0 needs X GiB on CPU" from this run would be wrong in the optimistic direction.

## 6. Consequence — the context ladder stops at 4K
Agreed rule: if the 14 GiB limit is approached or OOM occurs, stop and report instead of spending more memory to hide the result. The limit was not merely approached, it was **hit** (`memory.peak == memory.max`, `events.max = 179`). Therefore:
- **8K and 16K were not run.** Not because of a failure, but because the 4K data already says the envelope is exhausted.
- Extrapolation from the verified KV arithmetic (64 KiB/token f16): 8K would add +0.25 GiB and 16K +0.75 GiB over the 4K figure — on a process already pinned at the cap, that is not runnable at 14 GiB. **OWN-CALCULATION, not measured.**

## 7. Correction to my own Phase 0 arithmetic
Phase 0 gave an RSS floor of **7.15 GiB** for PQ2_0 at 4K (weights 6.76 + KV 0.25 + state 0.14). Measured: **13.77 GiB**. The floor was off by ~6.6 GiB because it excluded the anonymous pool the runtime actually builds — measured here at **7.31 GiB anon *on top of* 6.44 GiB of mapped weights**. Compare Bonsai 2 4B PQ2_0, which we measured at 0.49 GiB anon. So the 27B build holds a large private allocation beyond the file mapping. **Cause UNVERIFIED** — candidates (not tested): a repacked/dequantized copy, activation/quantisation buffers scaled by 4 threads and the much wider hidden size (5120), or KV held privately rather than in a mapping. I am not asserting any of them.

## 8. Speed vs the 4B, for context only
27B PQ2_0 decodes at **3.43–3.53 tok/s** here; Bonsai 2 4B PQ2_0 measured **4.89–7.37 tok/s** on the 2-vCPU runner. A 6.75× parameter increase costing only ~2× decode throughput is the ternary kernels doing their job — but the 2-vCPU 4B numbers came from a different machine shape (2 vCPU vs 4), so this is an observation, not a controlled comparison.

## 9. What would have to be true before an 8K/16K claim
1. Re-run 4K with the cap raised (e.g. `MemoryMax=18G`) to learn the **uncensored** 4K footprint — otherwise every larger-context number is built on a censored baseline.
2. Only then try 8K, then 16K, each with the same harness, and report `events.max` next to every memory figure.
3. State per run whether `memory.peak == memory.max`; if it does, the number is a bound, not a measurement.
None of this was done — it needs a decision on the larger envelope.

## 10. Rules honoured
Download on the real 16 GB cloud runner only; no phone, no codespace, no paid resource. Main repo stayed private; the benchmark lives in a separate public repo containing only scripts and results. No `prlimit --as`. cgroup `MemoryMax=14G` + `MemorySwapMax=0`, read back and recorded. Model SHA-256 verified before inference. Failure causes were classified in code (`classify_failure`) rather than answered with random flag changes — the three infrastructure failures were `--pipe` invalid with `--scope`, `--wait` invalid with `--scope`, and an `AttributeError` in my own helper; all are recorded, not hidden. No alternate quant was downloaded. Raw JSON preserved at `results/dualcore/bonsai27b_phase2_first_inference.json` (private repo) and `results/phase2_report.json` (public repo). No earlier report overwritten. Corpus V2, Chimera checkpoints/tokenizer and all 4B artifacts untouched. LoRA / DNA Injector / RAG not started.
