#!/usr/bin/env python3
"""Phase 2.8c — isolate the exact template element that stops the early EOS.

The GGUF template emits, for the assistant turn:
    <|im_start|>assistant\n</think>\n
plus an injected system block carrying the reasoning instructions.
Phase 2.8's manual render (M arm) omitted both, and behaved exactly like raw text
(immediate EOS). This run tests four renderings on the *two prompts that EOS'd*,
through the same /completion endpoint, so nothing but the prompt text differs.

  A1  no template                         (expected: EOS)
  A2  im_start/im_end, no thinking prelude (expected: EOS - reproduces M arm)
  A3  A2 + " thinking\n"                    (the hypothesis under test)
  A4  A3 + injected reasoning-instruction system block (full template shape)

Writes results/phase28/template_run_T3.json
"""
import hashlib, json, os, re, subprocess, time, urllib.error, urllib.request

TAG = os.environ.get("TAG", "T3")
CTX = os.environ.get("CTX", "16384")
THREADS = os.environ.get("THREADS", "4")
TB = os.environ.get("TB", "4")
NPRED = int(os.environ.get("NPRED", "128"))
MODEL = "/tmp/bonsai25_27b_pq2_0.gguf"
MODEL_SHA = "103a11c94324029d8bae3f8152f30bba414730064cfb77438f8589db72e1aa85"
PORT = int(os.environ.get("PORT", "8987"))
OUTDIR = "results/phase28"

PROMPTS = [
    ("en_coding", "Write a Python function that returns the n-th Fibonacci number using iteration, and explain why iteration beats recursion here."),
    ("tr_creative", "Yağmurlu bir İstanbul akşamında vapur iskelesinde bekleyen yaşlı bir adam hakkında üç cümlelik bir hikâye yaz."),
]
SYSTEM_PLAIN = "You are a helpful assistant"
# the exact sentence the template injects for effort=xhigh (read from the GGUF template)
REASONING_XHIGH = ("Reasoning effort is set to xhigh. Please think carefully through the task, validate key "
                   "assumptions, consider plausible alternatives, and prioritize correctness, consistency, and "
                   "completeness in your final answer.")


def renders(user):
    base = f"<|im_start|>system\n{SYSTEM_PLAIN}<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n"
    with_reason = (f"<|im_start|>system\n{REASONING_XHIGH}<|im_end|>\n"
                   f"<|im_start|>system\n{SYSTEM_PLAIN}<|im_end|>\n"
                   f"<|im_start|>user\n{user}<|im_end|>\n")
    return {
        "A1_none": user,
        "A2_im_no_think": base + "<|im_start|>assistant\n",
        "A3_im_think": base + "<|im_start|>assistant\n thinking\n",
        "A4_full_shape": with_reason + "<|im_start|>assistant\n thinking\n",
    }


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
    return {"VmRSS_kB": kb("VmRSS"), "VmHWM_kB": kb("VmHWM")}


def http(path, payload=None, timeout=3600):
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
    rec = {"tag": TAG, "stage": "phase28c_isolate_prelude", "ctx": int(CTX),
           "errors": [], "requests": [],
           "hypothesis": "the assistant turn must end with 'assistant\\n thinking\\n' (and the injected "
                         "reasoning-instruction system block) or the model answers with an immediate EOS"}
    rec["model_sha_match"] = sh(f"sha256sum {MODEL}", timeout=900)[0].split()[0] == MODEL_SHA
    binp = sh("find /tmp/prism -type f -name llama-server")[0].split()[0]
    bindir = os.path.dirname(binp)
    cmd = [binp, "-m", MODEL, "-c", CTX, "-t", THREADS, "-np", "1", "-fa", "on",
           "--no-repack", "--host", "127.0.0.1", "--port", str(PORT), "--no-webui", "-lv", "3"]
    if TB:
        cmd += ["-tb", TB]
    rec["cmd"] = " ".join(cmd)
    logp = f"/tmp/tmpl28c_{TAG}.log"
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
        rec["log_tail"] = sh(f"tail -60 {logp}")[0][-2500:]
        srv.kill()
        json.dump(rec, open(f"{OUTDIR}/template_run_{TAG}.json", "w"), indent=1)
        print(json.dumps({"outcome": "load_failed"}))
        return
    rec["outcome"] = "loaded"

    for key, user in PROMPTS:
        for variant, prompt_text in renders(user).items():
            t = time.time()
            try:
                body = http("/completion", {"prompt": prompt_text, "n_predict": NPRED,
                                            "temperature": 0.0, "top_k": 1, "top_p": 1.0,
                                            "repeat_penalty": 1.0, "cache_prompt": False,
                                            "stream": False})
            except Exception as e:
                rec["errors"].append(f"{key}/{variant}: {type(e).__name__}: {e}")
                continue
            wall = time.time() - t
            tm = body.get("timings") or {}
            text = body.get("content") or ""
            rec["requests"].append({
                "label": f"{variant.split('_')[0]}_{key}", "variant": variant,
                "prompt_key": key, "prompt_chars": len(prompt_text),
                "prompt_tail_repr": repr(prompt_text[-40:]),
                "wall_s": round(wall, 2), "stop_type": body.get("stop_type"),
                "predicted_n": tm.get("predicted_n"),
                "text_len": len(text), "text_head": text[:200],
                "text_sha256": hashlib.sha256(text.encode()).hexdigest(),
                "decode_tps": round(tm.get("predicted_per_second") or 0, 3),
                "status": status(srv.pid)})
            print(json.dumps({"variant": variant, "prompt": key, "stop": body.get("stop_type"),
                              "pred_n": tm.get("predicted_n"), "chars": len(text),
                              "head": text[:60]}), flush=True)

    srv.terminate()
    try:
        srv.wait(timeout=90)
    except subprocess.TimeoutExpired:
        srv.kill()
    rec["exit_code"] = srv.returncode
    json.dump(rec, open(f"{OUTDIR}/template_run_{TAG}.json", "w"), indent=1)
    print(json.dumps({"tag": TAG, "n": len(rec["requests"]), "errors": rec["errors"]}, indent=1))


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
