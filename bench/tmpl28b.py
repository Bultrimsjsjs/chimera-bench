#!/usr/bin/env python3
"""Phase 2.8b — does the model produce a *finished answer* once the thinking
budget is large enough? Same server config as 2.8, chat endpoint only.

Writes results/phase28/template_run_T2.json (merge28.py picks it up).
"""
import hashlib, json, os, re, subprocess, time, urllib.error, urllib.request

TAG = os.environ.get("TAG", "T2")
CTX = os.environ.get("CTX", "16384")
THREADS = os.environ.get("THREADS", "4")
TB = os.environ.get("TB", "4")
MODEL = "/tmp/bonsai25_27b_pq2_0.gguf"
MODEL_SHA = "103a11c94324029d8bae3f8152f30bba414730064cfb77438f8589db72e1aa85"
PORT = int(os.environ.get("PORT", "8986"))
OUTDIR = "results/phase28"

# (label, prompt, max_tokens) — budgets sized so thinking can finish
JOBS = [
    ("C2_answer_tr_short", "Kedim neden sabahları pencere kenarına oturmayı seviyor? Kısa ve net açıkla.", 512),
    ("C2_answer_en_coding", "Write a Python function that returns the n-th Fibonacci number using iteration, and explain why iteration beats recursion here.", 512),
    ("C2_answer_tr_creative", "Yağmurlu bir İstanbul akşamında vapur iskelesinde bekleyen yaşlı bir adam hakkında üç cümlelik bir hikâye yaz.", 384),
    ("L2_answer_tr_long", "Türkiye'de demiryolu ulaşımının tarihsel gelişimini ve bugünkü durumunu ayrıntılı biçimde anlat.", 1024),
    ("L2_answer_en_long", "Explain in detail how a modern CPU cache hierarchy works, including L1/L2/L3, coherence protocols, and why false sharing is expensive.", 1024),
]
SAMPLING = {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0,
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


def http(path, payload=None, timeout=7200):
    url = f"http://127.0.0.1:{PORT}{path}"
    if payload is None:
        with urllib.request.urlopen(url, timeout=60) as r:
            return r.read().decode()
    req = urllib.request.Request(url, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def main():
    os.makedirs(OUTDIR, exist_ok=True)
    rec = {"tag": TAG, "stage": "phase28_answer_budget", "ctx": int(CTX),
           "threads": int(THREADS), "tb": int(TB) if TB else None,
           "errors": [], "requests": []}
    rec["host"] = {"cpu_model": sh("grep -m1 'model name' /proc/cpuinfo | cut -d: -f2")[0].strip(),
                   "nproc": sh("nproc")[0].strip(),
                   "memtotal": sh("grep MemTotal /proc/meminfo")[0]}
    rec["model_sha_match"] = sh(f"sha256sum {MODEL}", timeout=900)[0].split()[0] == MODEL_SHA

    binp = sh("find /tmp/prism -type f -name llama-server")[0].split()[0]
    bindir = os.path.dirname(binp)
    cmd = [binp, "-m", MODEL, "-c", CTX, "-t", THREADS, "-np", "1", "-fa", "on",
           "--no-repack", "--host", "127.0.0.1", "--port", str(PORT), "--no-webui", "-lv", "4"]
    if TB:
        cmd += ["-tb", TB]
    rec["cmd"] = " ".join(cmd)
    logp = f"/tmp/tmpl28b_{TAG}.log"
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
    if not ok:
        rec["outcome"] = "load_failed"
        rec["log_tail"] = sh(f"tail -80 {logp}")[0][-3000:]
        srv.kill()
        json.dump(rec, open(f"{OUTDIR}/template_run_{TAG}.json", "w"), indent=1)
        print(json.dumps({"outcome": "load_failed"}))
        return
    rec["outcome"] = "loaded"
    props = json.loads(http("/props"))
    rec["props"] = {"chat_template_len": len(props.get("chat_template") or ""),
                    "chat_template_sha256": hashlib.sha256((props.get("chat_template") or "").encode()).hexdigest(),
                    "bos_token": props.get("bos_token"), "eos_token": props.get("eos_token")}

    for label, prompt, max_tokens in JOBS:
        payload = {"messages": [{"role": "system", "content": "You are a helpful assistant"},
                                {"role": "user", "content": prompt}],
                   "max_tokens": max_tokens, "stream": False,
                   "chat_template_kwargs": {"reasoning_effort": "medium"}}
        payload.update(SAMPLING)
        t = time.time()
        try:
            body = http("/v1/chat/completions", payload)
        except urllib.error.HTTPError as e:
            detail = e.read().decode()[:300]
            rec["errors"].append(f"{label}: HTTP {e.code} {detail}")
            # retry without chat_template_kwargs
            payload.pop("chat_template_kwargs", None)
            try:
                body = http("/v1/chat/completions", payload)
                rec["errors"].append(f"{label}: retried without chat_template_kwargs")
            except Exception as e2:
                rec["errors"].append(f"{label}: retry failed {type(e2).__name__}: {e2}")
                continue
        except Exception as e:
            rec["errors"].append(f"{label}: {type(e).__name__}: {e}")
            continue
        wall = time.time() - t
        choice = (body.get("choices") or [{}])[0]
        msg = choice.get("message") or {}
        content = msg.get("content") or ""
        reasoning = msg.get("reasoning_content") or ""
        tm = body.get("timings") or {}
        rec["requests"].append({
            "label": label, "kind": "chat", "prompt": label, "max_tokens": max_tokens,
            "prompt_text": prompt,
            "wall_s": round(wall, 2), "text": content, "text_len": len(content),
            "n_chars_visible_answer": len(content.strip()),
            "reasoning": reasoning, "reasoning_len": len(reasoning),
            "text_sha256": hashlib.sha256(content.encode()).hexdigest(),
            "finish_reason": choice.get("finish_reason"),
            "stop_type": None,
            "predicted_n": tm.get("predicted_n") or (body.get("usage") or {}).get("completion_tokens"),
            "prompt_n": tm.get("prompt_n") or (body.get("usage") or {}).get("prompt_tokens"),
            "decode_tps": round(tm.get("predicted_per_second") or 0, 3),
            "ttft_ms": tm.get("prompt_ms"),
            "usage": body.get("usage"),
            "status": status(srv.pid)})
        print(json.dumps({"label": label, "finish": choice.get("finish_reason"),
                          "content_chars": len(content), "reasoning_chars": len(reasoning),
                          "wall_s": round(wall, 1)}), flush=True)

    srv.terminate()
    try:
        srv.wait(timeout=90)
    except subprocess.TimeoutExpired:
        srv.kill()
    rec["exit_code"] = srv.returncode
    json.dump(rec, open(f"{OUTDIR}/template_run_{TAG}.json", "w"), indent=1)
    print(json.dumps({"tag": TAG, "n_requests": len(rec["requests"]), "errors": rec["errors"]}, indent=1))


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
