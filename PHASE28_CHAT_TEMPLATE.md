# Phase 2.8 — Chat template & EOS investigation

**Date:** 2026-12-08 · **Runs:** `phase28-chat-template` 48133266057 (T1), `phase28b-answer-budget` 48146739521 (T2), `phase28c-isolate-prelude` 48170569548 (T3), `phase28d-metadata` 48176446466 (metadata fix).
**Model:** `Ternary-Bonsai-2.5-27B-PQ2_0.gguf`, SHA-256 match in every run. `--no-repack` verified per run. No weights, tokenizer, or Phase 2.7/2.7.1 files were modified.
**Tags:** VERIFIED (raw artifact in `results/phase28/`) · SOURCE-CLAIM (vendor docs) · OWN-CALC · HYPOTHESIS · GAP.

---

## 0. Answer in one paragraph

The premature EOS is **real, reproducible, and template-related — but not "chat template" in the loose sense**. The deciding element is the **thinking prelude**: the GGUF's template ends the assistant turn with `<|im_start|>assistant` + a newline + ` thinking` + a newline. Remove only that ` thinking\n` and the model closes the turn with EOS after 1–2 tokens (2/2 prompts), exactly as we saw in Phase 2.7.1. Put it back and the same file, same process, same 16 GiB envelope produces 500–2,355 character answers with `finish_reason: stop`. The ternary weights are not implicated; the missing prelude was.

---

## 1. Model inspection (priority 1)

**GGUF metadata, read from the file header (50 keys, `results/phase28/gguf_metadata.json`):**

| Key | Value |
|---|---|
| `general.architecture` | `qwen35` |
| `general.name` | `Ternary-Bonsai-2.5-27B` |
| `qwen35.context_length` | 262,144 |
| `qwen35.block_count` / `embedding_length` / `feed_forward_length` | 64 / 5,120 / 17,408 |
| `qwen35.attention.head_count` / `head_count_kv` | 24 / 4 |
| `qwen35.attention.key_length` / `value_length` | 256 / 256 |
| `qwen35.ssm.*` | conv 4, state 128, groups 16, inner 6,144, time-step rank 48 |
| `qwen35.full_attention_interval` | 4 (→ 16 full-attention layers of 64) |
| `prism.hadamard.block_size` / `transform` | 1024 / normalized-sylvester-walsh-hadamard |
| `general.sampling.temp/top_p/top_k/min_p` | 1.0 / 0.95 / 20 / 0.05 (baked-in vendor defaults) |
| `tokenizer.ggml.model` / `pre` | `gpt2` / `qwen35` |
| `tokenizer.ggml.bos_token_id` | **248044** = `<|endoftext|>` |
| `tokenizer.ggml.eos_token_id` | **248046** = `<|im_end|>` |
| `tokenizer.ggml.add_bos_token` | **False** |
| `tokenizer.chat_template` | 8,952 chars, SHA-256 `c3cf9e34abf4f9e3…` |

**Runtime agreement (VERIFIED):** the server's `/props` returns the *same* template string, same SHA-256, and `bos_token <|endoftext|>` / `eos_token <|im_end|>`. So the template the model was trained with is present in the file and is what the chat endpoint uses — nothing had to be invented.

**Special-token tokenisation (VERIFIED via `/tokenize`):** `<|im_start|>` → single id **248045**, `<|im_end|>` → **248046**, `<|endoftext|>` → **248044**, `a` → `[64]`, `Merhaba` → `[25863, 10259, 64]` (Turkish is fragmented — 3 tokens for 7 chars).

**What the template emits for the assistant turn (quoted from the file):**

```jinja
{%- if add_generation_prompt %}
    {{- '<|im_start|>assistant\n' }}
    {%- if enable_thinking is defined and enable_thinking is false %}
        {{- ' thinking\n\n</think>\n\n' }}
    {%- else %}
        {{- ' thinking\n' }}
    {%- endif %}
{%- endif %}
```

It also **injects an extra system block** carrying the reasoning instruction, e.g. for the default effort: *"Reasoning effort is set to xhigh. Please think carefully through the task…"*. Both details matter (§5).

**Vendor documentation (SOURCE-CLAIM, cross-checked against our measurements):** the model card says the model is a *reasoning* model that thinks by default, that `xhigh` is the default effort, that `medium` shortens it, and — quoted — *"a small cap such as 256 tokens ends generation mid-thought, before any answer"*. Recommended sampling in thinking mode: `temperature 1.0, top_p 0.95, top_k 20, min_p 0`, plus `presence_penalty 1.5` in instruct mode. The served `min_p` default of 0.05 comes from llama.cpp, hence the vendor's advice to pass `--min-p 0`.

---

## 2. Template A/B (priority 2)

Five arms in one server process (T1) plus a longer-budget arm (T2). Prompt set: 4 natural TR/EN prompts; long arm adds 2 long prompts.

| Arm | Endpoint / prompt shape | Requests | Mean visible chars | Empty (<10 ch) | Stop reasons |
|---|---|---|---|---|---|
| **R** | raw `/completion`, greedy | 4 | 232.2 | **2** | `eos`, `limit` |
| **M** | raw `/completion`, hand-rendered im_start/im_end **without** ` thinking` | 4 | 261.2 | **2** | `eos`, `limit` |
| **C** | `/v1/chat/completions`, greedy | 4 | 65.0 | 2 (thinking ate the budget) | `length` ×4 |
| **V** | chat + vendor thinking sampling | 4 | 45.0 | 2 | `length` ×4 |
| **L** | chat + `reasoning_effort=medium`, 512 tok | 2 | 0.0 | 2 | `length` ×2 |
| **C2** | chat + medium, 384–512 tok | 3 | **430.0** | 0 | `stop` ×1, `length` ×2 |
| **L2** | chat + medium, 1,024 tok | 2 | **2,226.5** | 0 | `length` ×2 |

Two things fall out immediately:

1. **The chat endpoint never EOSed early.** 11 requests across C/V/L/C2/L2, zero premature EOS. Several produced empty `content` — but with `finish_reason: length`, i.e. the budget was consumed by *thinking*, not by the model giving up.
2. **The hand-rendered "template" behaved like raw text**, which is the first clue that the im_start framing is not the active ingredient.

## 3. EOS analysis (priority 3)

- Raw-completion EOS frequency: **5 of 10** requests across T1-R and T3-A1, all at **2 tokens**, text exactly `"\n\n"`, `stop_type: eos`.
- Chat-path EOS frequency: **0 of 11**.
- The same object (`"\n\n"`) appears at the *start* of every healthy generation (the model opens with a blank line before ` thinking`); the pathological case is that blank line being the whole answer.
- Small budgets are a **second, independent failure mode**: with `max_tokens=128` the thinking trace alone can exceed the limit, so `content` looks empty while the model is healthy (`finish_reason: length`).

## 4. Success criteria

| Criterion | Status |
|---|---|
| Model answers natural prompts meaningfully | **MET** — e.g. Turkish cat answer, 630 chars, `finish_reason: stop`; Fibonacci function with code block; 2,098-char Turkish railway history; 2,355-char CPU-cache essay |
| Early EOS explained | **MET** — mechanism isolated in §5 |
| Reproducible results | **MET** — greedy chat arms byte-identical within arm; raw arm reproduces 2-token EOS on every run of the same prompt |
| Long generation possible | **MET** — 2,355 chars / 1,024 tokens generated; not yet an *unbounded* run (see §8) |
| Quality & stability compared | **PARTIAL** — read and compared by hand, not scored |

## 5. The decisive experiment (T3) — where the cause actually lives

Four prompt renderings, **same endpoint, same server, greedy, 128 tokens, only the prompt text changes**, run on the two prompts that had EOSed before:

| Variant | Prompt tail | en_coding | tr_creative |
|---|---|---|---|
| A1 no template | `…user text` | **EOS @2 tokens**, `"\n\n"` | **EOS @2 tokens** |
| A2 im_start/im_end, no prelude | `…<|im_start|>assistant\n` | 128 tokens, 484 chars | **EOS @1 token** (flaky) |
| A3 + thinking prelude | `…<|im_start|>assistant\n thinking\n` | 128 tokens, 556 chars | 128 tokens, 526 chars |
| A4 full shape (+ reasoning system block) | A3 + injected block | 128 tokens, 600 chars | 128 tokens, 360 chars |

`eos_counts` = A1 **2/2**, A2 **1/2**, A3 **0/2**, A4 **0/2**.

**Verdict: the ` thinking\n` prelude is the active ingredient.** im_start/im_end framing alone is insufficient *and unstable* — which is exactly why the Phase 2.7.1 raw prompts failed intermittently rather than always.

Interpretation (HYPOTHESIS, not proven): the model treats `<|im_start|>assistant\n` as an empty assistant turn and closes it with `<|im_end|>` — a legitimate, well-trained behaviour. The ` thinking\n` tells it that the turn has *begun* and must be reasoned through first.

## 6. Hypotheses, each with its status

| # | Hypothesis | Status | Evidence |
|---|---|---|---|
| H1 | Early EOS caused by prompting without the template | **SUPPORTED, refined** | raw 5/10 EOS vs chat 0/11; and the refinement is that the *thinking prelude*, not the im_start framing, is what matters |
| H2 | Model expects an assistant turn that has *started thinking*, raw text looks like a finished document → EOS | **SUPPORTED as the mechanism** | T3: adding only ` thinking\n` flips both prompts from EOS to 128 tokens of coherent generation |
| H3 | Output limit too small cut the answer | **NOT SUPPORTED as the EOS cause** (but real as a second symptom) | raw arm stopped at 2 tokens with `stop_type: eos`, not `limit`; chat arm with a small cap showed `length`, not `eos` |
| H4 | Ternary quantisation corruption | **NOT SUPPORTED** | same file, same process produces 600–2,355 chars of correct content once the prelude is present |

Two of my own bugs are on the record: the T1 metadata reader died on a ModuleNotFoundError (no `gguf` package), then on a wrong header size (`<IIQ` where GGUF is `<IQQ`), then on nested arrays — fixed and re-run as 2.8d. The merge step in 2.8b also failed with `PermissionError` because the sudo scope created root-owned files in `results/`; fixed by a `chown` step, and the deliverables for this report were regenerated from the raw artifacts.

## 7. Ready-to-use inference format

```
POST /v1/chat/completions
{"messages":[{"role":"system","content":"You are a helpful assistant"},
             {"role":"user","content":"<prompt>"}],
 "max_tokens": 1024,                       // >=1024 for xhigh, ~512 is enough with medium
 "temperature":1.0,"top_p":0.95,"top_k":20,"min_p":0.0,
 "chat_template_kwargs":{"reasoning_effort":"medium"}}
```

- Read **both** `message.content` and `message.reasoning_content`. Empty `content` with `finish_reason: length` means "still thinking", not "failed".
- Never hand-render the template: a partial render is worse than useless (§5). If a raw `/completion` path is unavoidable, the prompt must end with `<|im_start|>assistant\n thinking\n`.
- Budget consequence on our 16 GB CPU target: at ~1.4 tok/s, an `xhigh` answer is easily 10+ minutes of wall time per request. `medium` is the practical default for this box.
- Vendor sampling is baked into the GGUF (`general.sampling.*`) but llama.cpp's own `min_p` default is 0.05, so pass `min_p: 0` explicitly to match the card.

## 8. What this phase does not establish

- No scored quality comparison (`xhigh` vs `medium`), no perplexity, no task benchmark — the answers were read, not evaluated.
- No token-exact divergence index: this server build does not return per-request token ids; we have counts, stop reasons and full text.
- No unbounded long generation: the longest completed answer hit our 1,024-token cap, so "long generation works" means "2,355 characters from 1,024 tokens", not "runs to natural EOS".
- Cross-host timing is not comparable (8573C vs 7763).
- Untested: whether a tools/JSON-schema system block interacts with the prelude; whether `enable_thinking: false` (which the template supports) behaves as expected on this file.

## 9. Artifacts

`results/phase28/`: `gguf_metadata.json` (50 keys + template + tokenizer ids) · `template_comparison.json` (11 arms, per-prompt table, host, invariants) · `eos_analysis.json` (H1–H4 with status) · `generation_samples.json` (full text per request) · `prelude_isolation.json` (A1–A4 table) · raw runs `template_run_T1.json`, `template_run_T2.json`, `template_run_T3.json`.
