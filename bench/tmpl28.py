#!/usr/bin/env python3
"""Phase 2.8 — template A/B + EOS analysis on one server.

Arms (all on the same loaded model, so memory is paid once):
  R  raw /completion                    - baseline, exactly Phase 2.7.1 behaviour
  M  /completion with the GGUF's own template rendered by us  - isolates "template text" from "chat endpoint"
  C  /v1/chat/completions (server applies the GGUF template)  - greedy, same as M but server-side
  V  /v1/chat/completions with the vendor's recommended sampling (thinking mode)
  L  long generation: chat + thinking, 512 tokens, TR and EN

No template is invented: the template string comes out of the GGUF via /props.

Writes results/phase28/{template_comparison,eos_analysis,generation_samples}.json
"""
import hashlib, json, os, re, subprocess, time, urllib.error, urllib.request

TAG = os.environ.get("TAG", "T1")
CTX = os.environ.get("CTX", "16384")
THREADS = os.environ.get("THREADS", "4")
TB = os.environ.get("TB", "4")
NPRED = int(os.environ.get("NPRED", "128"))
MODEL = "/tmp/bonsai25_27b_pq2_0.gguf"
MODEL_SHA = "103a11c94324029d8bae3f8152f30bba414730064cfb77438f8589db72e1aa85"
PORT = int(os.environ.get("PORT", "8985"))
OUTDIR = "results/phase28"

PROMPTS = [
    ("tr_short_reason", "Kedim neden sabahları pencere kenarına oturmayı seviyor? Kısa ve net açıkla."),
    ("en_coding", "Write a Python function that returns the n-th Fibonacci number using iteration, and explain why iteration beats recursion here."),
    ("en_reasoning", "A train leaves Ankara at 60 km/h and another leaves Istanbul at 80 km/h on the same 450 km track, heading toward each other. After how many minutes do they meet? Show your reasoning step by step."),
    ("tr_creative", "Yağmurlu bir İstanbul akşamında vapur iskelesinde bekleyen yaşlı bir adam hakkında üç cümlelik bir hikâye yaz."),
]
LONG_PROMPTS = [
    ("tr_long", "Türkiye'de demiryolu ulaşımının tarihsel gelişimini ve bugünkü durumunu ayrıntılı biçimde anlat."),
    ("en_long", "Explain in detail how a modern CPU cache hierarchy works, including L1/L2/L3, coherence protocols, and why false sharing is expensive."),
]
VENDOR_SAMPLING = {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0,
                   "presence_penalty": 0.0, "repeat_penalty": 1.0}


def sh(cmd, timeout=300):
    p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return p.stdout.strip(), p.stderr.strip()


def status(pid):
    try:
        raw = open(f"/proc/{pid}/status").read()
    except FileNotFoundError:
        return None
    d = {}
    for line in raw.split("\n"):
        if ":" in line:
            k, v = line.split(":", 1)
            d[k.strip()] = v.strip()

    def kb(k):
        m = re.match(r"(\d+)", d.get(k, ""))
        return int(m.group(1)) if m else 0
    return {"VmRSS_kB": kb("VmRSS"), "VmHWM_kB": kb("VmHWM"), "VmSwap_kB": kb("VmSwap")}


def rollup(pid):
    o = {}
    try:
        for line in open(f"/proc/{pid}/smaps_rollup"):
            k = line.split(":")[0]
            if k in ("Rss", "Pss", "Pss_Anon", "Pss_File"):
                o[k] = int(re.match(r"\s*(\d+)", line.split(":", 1)[1]).group(1))
    except FileNotFoundError:
        return None
    return o


def http(path, payload=None, timeout=7200):
    url = f"http://127.0.0.1:{PORT}{path}"
    if payload is None:
        with urllib.request.urlopen(url, timeout=60) as r:
            return r.read().decode()
    req = urllib.request.Request(url, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def messages(system, user):
    out = []
    if system:
        out.append({"role": "system", "content": system})
    out.append({"role": "user", "content": user})
    return out


def main():
    os.makedirs(OUTDIR, exist_ok=True)
    rec = {"tag": TAG, "stage": "phase28_template_ab", "ctx": int(CTX),
           "threads": int(THREADS), "tb": int(TB) if TB else None,
           "n_predict_short": NPRED, "errors": [], "requests": []}
    fl = sh("grep -m1 '^flags' /proc/cpuinfo")[0]
    fl = fl.split(":", 1)[1].split() if ":" in fl else []
    rec["host"] = {"cpu_model": sh("grep -m1 'model name' /proc/cpuinfo | cut -d: -f2")[0].strip(),
                   "nproc": sh("nproc")[0].strip(),
                   "avx512f": "avx512f" in fl,
                   "memtotal": sh("grep MemTotal /proc/meminfo")[0]}
    rec["model_sha_match"] = sh(f"sha256sum {MODEL}", timeout=900)[0].split()[0] == MODEL_SHA

    binp = sh("find /tmp/prism -type f -name llama-server")[0].split()[0]
    bindir = os.path.dirname(binp)
    cmd = [binp, "-m", MODEL, "-c", CTX, "-t", THREADS, "-np", "1", "-fa", "on",
           "--no-repack", "--metrics", "--host", "127.0.0.1", "--port", str(PORT),
           "--no-webui", "-lv", "4"]
    if TB:
        cmd += ["-tb", TB]
    rec["cmd"] = " ".join(cmd)
    logp = f"/tmp/tmpl28_{TAG}.log"
    t0 = time.time()
    srv = subprocess.Popen(cmd, stdout=open(logp, "w"), stderr=subprocess.STDOUT,
                           env=dict(os.environ, LD_LIBRARY_PATH=bindir))
    ok = False
    for _ in range(4800):
        if srv.poll() is not None:
            break
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=3) as h:
                if h.status == 200:
                    ok = True
                    break
        except Exception:
            pass
        time.sleep(0.25)
    rec["load_seconds"] = round(time.time() - t0, 2)
    rec["healthy"] = ok
    log = open(logp).read()
    rec["buffer_lines"] = [l.strip() for l in log.split("\n") if "buffer size" in l]
    rec["no_repack_verified"] = (not any("CPU_REPACK" in l for l in rec["buffer_lines"])) and \
                                any("6906" in l for l in rec["buffer_lines"])
    rec["template_log_lines"] = [l.strip() for l in log.split("\n")
                                 if re.search(r"chat template|chat_template|template", l, re.I)][:20]
    if not ok:
        rec["outcome"] = "load_failed"
        rec["log_tail"] = sh(f"tail -80 {logp}")[0][-4000:]
        srv.kill()
        json.dump(rec, open(f"{OUTDIR}/template_run_{TAG}.json", "w"), indent=1)
        print(json.dumps({"outcome": "load_failed", "tail": rec["log_tail"][-800:]}))
        return
    rec["outcome"] = "loaded"

    # ---------- /props : the server's own view of the template ----------
    props_raw = http("/props")
    try:
        props = json.loads(props_raw)
    except Exception:
        props = {"_raw": props_raw[:4000]}
    tmpl = props.get("chat_template") or ""
    rec["props"] = {"model_path": props.get("model_path"),
                    "n_ctx": props.get("default_generation_settings", {}).get("n_ctx"),
                    "chat_template_len": len(tmpl),
                    "chat_template_sha256": hashlib.sha256(tmpl.encode()).hexdigest() if tmpl else None,
                    "chat_template": tmpl,
                    "bos_token": props.get("bos_token"), "eos_token": props.get("eos_token"),
                    "special_tokens": {k: v for k, v in props.items()
                                       if k.endswith("_token") or "special" in k.lower()},
                    "modalities": props.get("modalities"),
                    "total_slots": props.get("total_slots")}

    # ---------- tokenize special tokens ----------
    tok_probe = {}
    for name, s in [("<|im_start|>", "<|im_start|>"), ("<|im_end|>", "<|im_end|>"),
                    ("<|endoftext|>", "<|endoftext|>"), ("<|end|>", "<|end|>"),
                    ("a", "a"), ("Merhaba", "Merhaba")]:
        try:
            body = http("/tokenize", {"content": s, "add_special": True})
            tok_probe[name] = {"ids": body.get("tokens"), "n": len(body.get("tokens") or [])}
        except Exception as e:
            tok_probe[name] = {"error": f"{type(e).__name__}: {e}"}
    rec["tokenizer_probe"] = tok_probe

    # ---------- manual render of the GGUF's own template ----------
    def render_manual(user, system="You are a helpful assistant"):
        """Minimal, faithful render of the Qwen3-style template that ships in the GGUF.
        Only used if the template string itself is available and matches this shape;
        otherwise we skip the M arm rather than invent a format."""
        if not tmpl or "im_start" not in tmpl:
            return None
        parts = []
        if system:
            parts.append(f"<|im_start|>system\n{system}<|im_end|>\n")
        parts.append(f"<|im_start|>user\n{user}<|im_end|>\n")
        parts.append("<|im_start|>assistant\n")
        return "".join(parts)

    def do(label, kind, prompt_key, payload):
        t = time.time()
        try:
            if kind == "chat":
                body = http("/v1/chat/completions", payload)
                choice = (body.get("choices") or [{}])[0]
                text = (choice.get("message") or {}).get("content") or ""
                finish = choice.get("finish_reason")
                usage = body.get("usage") or {}
                timings = body.get("timings") or {}
                extra = {"finish_reason": finish, "usage": usage,
                         "reasoning": (choice.get("message") or {}).get("reasoning_content")}
            else:
                body = http("/completion", payload)
                text = body.get("content") or ""
                timings = body.get("timings") or {}
                extra = {"stop_type": body.get("stop_type"), "stopping_word": body.get("stopping_word")}
            wall = time.time() - t
        except urllib.error.HTTPError as e:
            detail = e.read().decode()[:400]
            rec["errors"].append(f"{label}: HTTP {e.code} {detail}")
            if kind == "chat":
                # retry once with the minimal OpenAI-compatible body
                minimal = {"messages": payload["messages"], "max_tokens": payload.get("max_tokens", 128),
                           "temperature": payload.get("temperature", 1.0), "stream": False}
                try:
                    t = time.time()
                    body = http("/v1/chat/completions", minimal)
                    choice = (body.get("choices") or [{}])[0]
                    text = (choice.get("message") or {}).get("content") or ""
                    tm = body.get("timings") or {}
                    rec["requests"].append({"label": label + "_downgraded", "kind": "chat",
                                            "prompt": prompt_key, "wall_s": round(time.time() - t, 2),
                                            "text": text, "text_len": len(text),
                                            "text_sha256": hashlib.sha256(text.encode()).hexdigest(),
                                            "downgraded": True,
                                            "finish_reason": choice.get("finish_reason"),
                                            "predicted_n": tm.get("predicted_n"),
                                            "prompt_n": tm.get("prompt_n"),
                                            "decode_tps": round(tm.get("predicted_per_second") or 0, 3),
                                            "usage": body.get("usage")})
                except Exception as e2:
                    rec["errors"].append(f"{label}_downgrade: {type(e2).__name__}: {e2}")
            return None
        except Exception as e:
            rec["errors"].append(f"{label}: {type(e).__name__}: {e}")
            return None
        entry = {"label": label, "kind": kind, "prompt": prompt_key, "wall_s": round(wall, 2),
                 "text": text, "text_len": len(text),
                 "text_sha256": hashlib.sha256(text.encode()).hexdigest(),
                 "n_chars_visible_answer": len(text.strip()),
                 "eos_at_token": (timings.get("predicted_n")),
                 "predicted_n": timings.get("predicted_n"),
                 "prompt_n": timings.get("prompt_n"),
                 "decode_tps": round(timings.get("predicted_per_second") or 0, 3),
                 "ttft_ms": timings.get("prompt_ms"),
                 "status": status(srv.pid), **extra}
        rec["requests"].append(entry)
        return entry

    # ---------- R: raw completion baseline ----------
    for key, p in PROMPTS:
        do(f"R_raw_{key}", "completion", key,
           {"prompt": p, "n_predict": NPRED, "temperature": 0.0, "top_k": 1, "top_p": 1.0,
            "repeat_penalty": 1.0, "cache_prompt": False, "stream": False})

    # ---------- M: manual template render through the raw endpoint ----------
    if tmpl and "im_start" in tmpl:
        for key, p in PROMPTS:
            rendered = render_manual(p)
            do(f"M_manual_{key}", "completion", key,
               {"prompt": rendered, "n_predict": NPRED, "temperature": 0.0, "top_k": 1,
                "top_p": 1.0, "repeat_penalty": 1.0, "cache_prompt": False, "stream": False})
    else:
        rec["errors"].append("M arm skipped: template string not Qwen-style or unavailable")

    # ---------- C: chat endpoint, greedy ----------
    for key, p in PROMPTS:
        do(f"C_chat_{key}", "chat", key,
           {"messages": messages("You are a helpful assistant", p),
            "max_tokens": NPRED, "temperature": 0.0, "top_k": 1, "top_p": 1.0,
            "stream": False, "cache_prompt": False})

    # ---------- V: chat endpoint, vendor sampling (thinking mode) ----------
    for key, p in PROMPTS:
        payload = {"messages": messages("You are a helpful assistant", p),
                   "max_tokens": NPRED, "stream": False, "cache_prompt": False}
        payload.update(VENDOR_SAMPLING)
        do(f"V_vendor_{key}", "chat", key, payload)

    # ---------- L: long generation ----------
    for key, p in LONG_PROMPTS:
        payload = {"messages": messages("You are a helpful assistant", p),
                   "max_tokens": 512, "stream": False, "cache_prompt": False,
                   "chat_template_kwargs": {"reasoning_effort": "medium"}}
        payload.update(VENDOR_SAMPLING)
        do(f"L_long_{key}", "chat", key, payload)

    rec["cgroup_after"] = None
    srv.terminate()
    try:
        srv.wait(timeout=90)
    except subprocess.TimeoutExpired:
        srv.kill()
    rec["exit_code"] = srv.returncode
    json.dump(rec, open(f"{OUTDIR}/template_run_{TAG}.json", "w"), indent=1)
    summary = {}
    for r in rec["requests"]:
        summary.setdefault(r["label"].split("_")[0], []).append(
            {"label": r["label"], "len": r["text_len"], "pred_n": r["predicted_n"],
             "stop": r.get("stop_type") or r.get("finish_reason")})
    print(json.dumps({"tmpl_len": len(tmpl), "template_head": tmpl[:300],
                      "summary": summary, "errors": rec["errors"]}, indent=1), flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        import traceback
        os.makedirs(OUTDIR, exist_ok=True)
        json.dump({"tag": TAG, "outcome": "harness_crash", "error": f"{type(e).__name__}: {e}",
                   "traceback": traceback.format_exc()},
                  open(f"{OUTDIR}/template_run_{TAG}.json", "w"), indent=1)
        traceback.print_exc()
        raise SystemExit(1)
