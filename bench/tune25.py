#!/usr/bin/env python3
"""Phase 2.5 — CPU tuning runs: B (baseline), C (threads), D (batch threads),
E (ubatch), F (poll). One server per run, one systemd scope per run.

Every run does, after a discarded warm-up:
  REPS short-prompt decode requests         (128 new tokens each)
  REPS long-prompt prefill requests         (n_predict=1, ~256-token prompt)
so that "prompt processing" claims rest on a prompt long enough to exercise
batched prefill, instead of a 12-token prompt dominated by fixed cost.

env: TAG, CTX, THREADS, TB, UB, POLL, REPS, NPRED, LPROMPT_REPEAT
"""
import json, os, re, subprocess, time, urllib.request

TAG = os.environ.get("TAG", "run")
CTX = os.environ.get("CTX", "16384")
THREADS = os.environ.get("THREADS", "4")
TB = os.environ.get("TB", "")            # empty -> llama.cpp default (= threads)
UB = os.environ.get("UB", "")
POLL = os.environ.get("POLL", "")
REPS = int(os.environ.get("REPS", "3"))
NPRED = int(os.environ.get("NPRED", "128"))
LREP = int(os.environ.get("LPROMPT_REPEAT", "40"))
STAGE = os.environ.get("STAGE", "?")
MODEL = "/tmp/bonsai25_27b_pq2_0.gguf"
MODEL_SHA = "103a11c94324029d8bae3f8152f30bba414730064cfb77438f8589db72e1aa85"
PORT = int(os.environ.get("PORT", "8981"))
OUT = "results"
SHORT_PROMPT = "Merhaba. Tek cumleyle kendini tanit."
LONG_PROMPT = "Turkiye'nin baskenti Ankara'dir. " * LREP


def sh(cmd, timeout=300):
    p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return p.stdout.strip(), p.stderr.strip()


def own_cgroup(paths=("/sys/fs/cgroup",)):
    p = None
    for line in open("/proc/self/cgroup"):
        if line.startswith("0::"):
            p = line.strip().split("::", 1)[1]
    base = "/sys/fs/cgroup" + (p or "")
    d = {"path": p}
    for k in ["memory.max", "memory.current", "memory.peak", "memory.swap.max"]:
        try:
            d[k] = int(open(f"{base}/{k}").read().strip())
        except Exception:
            d[k] = None
    for name in ("memory.stat", "memory.events", "cpu.stat"):
        try:
            d[name] = {l.split()[0]: int(l.split()[1]) for l in open(f"{base}/{name}") if len(l.split()) == 2}
        except Exception:
            d[name] = None
    return d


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


FIELDS = ["Rss", "Pss", "Pss_Anon", "Pss_File", "Private_Dirty"]
def rollup(pid):
    o = {}
    try:
        for line in open(f"/proc/{pid}/smaps_rollup"):
            k = line.split(":")[0]
            if k in FIELDS:
                o[k] = int(re.match(r"\s*(\d+)", line.split(":", 1)[1]).group(1))
    except FileNotFoundError:
        return None
    return o


def cpu_ticks(pid):
    try:
        f = open(f"/proc/{pid}/stat").read().rsplit(")", 1)[1].split()
        return int(f[11]) + int(f[12])
    except Exception:
        return None


def http(path, payload=None, timeout=3600):
    url = f"http://127.0.0.1:{PORT}{path}"
    if payload is None:
        with urllib.request.urlopen(url, timeout=30) as r:
            return r.read().decode()
    req = urllib.request.Request(url, data=json.dumps(payload).encode(),
                                headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def main():
    os.makedirs(OUT, exist_ok=True)
    rec = {"tag": TAG, "stage": STAGE, "ctx": int(CTX), "threads": int(THREADS),
           "tb": int(TB) if TB else None, "ub": int(UB) if UB else None,
           "poll": int(POLL) if POLL != "" else None, "reps": REPS, "n_predict": NPRED,
           "short_prompt": SHORT_PROMPT, "long_prompt_tokens_target": 0,
           "long_prompt_chars": len(LONG_PROMPT),
           "sampling": {"temperature": 0.0, "top_k": 1, "top_p": 1.0, "repeat_penalty": 1.0,
                        "cache_prompt": False, "stream": False},
           "errors": [], "decode_runs": [], "prefill_runs": []}
    fl = sh("grep -m1 '^flags' /proc/cpuinfo")[0]
    fl = fl.split(":", 1)[1].split() if ":" in fl else []
    rec["host"] = {"cpu_model": sh("grep -m1 'model name' /proc/cpuinfo | cut -d: -f2")[0].strip(),
                   "nproc": sh("nproc")[0].strip(), "hostname": sh("hostname")[0].strip(),
                   "avx512_vnni": "avx512_vnni" in fl,
                   "loadavg": sh("cat /proc/loadavg")[0]}
    if not os.path.exists(MODEL):
        rec["errors"].append("model missing"); json.dump(rec, open(f"{OUT}/tune_{TAG}.json", "w"), indent=1); return
    rec["model_sha256"] = sh(f"sha256sum {MODEL}", timeout=900)[0].split()[0]
    rec["model_sha_match"] = rec["model_sha256"] == MODEL_SHA
    rec["cgroup_before"] = own_cgroup()

    binp = sh("find /tmp/prism -type f -name llama-server")[0].split()[0]
    bindir = os.path.dirname(binp)
    cmd = [binp, "-m", MODEL, "-c", CTX, "-t", THREADS, "-np", "1", "-fa", "on",
           "--no-repack", "--metrics", "--host", "127.0.0.1", "--port", str(PORT),
           "--no-webui", "-lv", "4"]
    if TB:
        cmd += ["-tb", TB]
    if UB:
        cmd += ["-ub", UB]
    if POLL != "":
        cmd += ["--poll", POLL]
    rec["cmd"] = " ".join(cmd)
    logp = f"/tmp/tune_{TAG}.log"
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
                    ok = True; break
        except Exception:
            pass
        time.sleep(0.25)
    rec["load_seconds"] = round(time.time() - t0, 2)
    rec["healthy"] = ok
    log = open(logp).read()
    rec["buffer_lines"] = [l.strip() for l in log.split("\n") if "buffer size" in l]
    rec["thread_lines"] = [l.strip() for l in log.split("\n")
                           if re.search(r"n_threads|threadpool|n_batch|n_ubatch|n_ctx ", l)]
    rec["no_repack_verified"] = (not any("CPU_REPACK" in l for l in rec["buffer_lines"])) and \
                                any("6906" in l for l in rec["buffer_lines"])
    if not ok:
        rec["outcome"] = "load_failed"
        rec["log_tail"] = sh(f"tail -40 {logp}")[0][-2500:]
        srv.kill(); json.dump(rec, open(f"{OUT}/tune_{TAG}.json", "w"), indent=1); return
    rec["outcome"] = "loaded"

    def do_request(prompt, npred, label):
        cg0 = own_cgroup(); c0 = cpu_ticks(srv.pid)
        t = time.time()
        try:
            body = http("/completion", {"prompt": prompt, "n_predict": npred, "temperature": 0.0,
                                        "top_k": 1, "top_p": 1.0, "repeat_penalty": 1.0,
                                        "cache_prompt": False, "stream": False})
            wall = time.time() - t
        except Exception as e:
            rec["errors"].append(f"{label}: {type(e).__name__}: {e}")
            return None
        c1 = cpu_ticks(srv.pid)
        tm = body.get("timings") or {}
        cg1 = own_cgroup()
        return {"label": label, "wall_s": round(wall, 2),
                "prompt_n": tm.get("prompt_n"), "prompt_ms": round(tm.get("prompt_ms", 0), 1),
                "prompt_tps": round(tm.get("prompt_per_second") or 0, 3),
                "predicted_n": tm.get("predicted_n"),
                "predicted_ms": round(tm.get("predicted_ms", 0), 1),
                "decode_tps": round(tm.get("predicted_per_second") or 0, 3),
                "ttft_ms": round(tm.get("prompt_ms", 0), 1),
                "stop_type": body.get("stop_type"),
                "status": status(srv.pid), "rollup": rollup(srv.pid),
                "cgroup": {"current": cg1.get("memory.current"), "peak": cg1.get("memory.peak")},
                "cgroup_events": cg1.get("memory.events"),
                "cpu_stat": cg1.get("cpu.stat"),
                "cpu_stat_before": cg0.get("cpu.stat"),
                "cpu_core_equiv": round(((c1 - c0) / 100.0) / wall, 3) if (c0 and c1 and wall) else None,
                "text": (body.get("content") or "")}

    rec["warmup"] = do_request(SHORT_PROMPT, NPRED, "warmup")
    for i in range(REPS):
        r = do_request(SHORT_PROMPT, NPRED, f"decode{i+1}")
        if r: rec["decode_runs"].append(r)
    for i in range(REPS):
        r = do_request(LONG_PROMPT, 1, f"prefill{i+1}")
        if r: rec["prefill_runs"].append(r)
    try:
        rec["metrics_text"] = http("/metrics")[:4000]
    except Exception as e:
        rec["metrics_text"] = f"unavailable: {e}"
    rec["cgroup_after"] = own_cgroup()
    srv.terminate()
    try:
        srv.wait(timeout=60)
    except subprocess.TimeoutExpired:
        srv.kill()
    rec["exit_code"] = srv.returncode
    json.dump(rec, open(f"{OUT}/tune_{TAG}.json", "w"), indent=1)
    d = [r["decode_tps"] for r in rec["decode_runs"]]
    p = [r["prompt_tps"] for r in rec["prefill_runs"]]
    print(json.dumps({"tag": TAG, "stage": STAGE, "t": THREADS, "tb": TB or "default",
                      "ub": UB or "default", "poll": POLL or "default",
                      "decode_tps": d, "prefill_tps": p,
                      "prompt_n_long": [r["prompt_n"] for r in rec["prefill_runs"]][:1]}, indent=1),
          flush=True)


if __name__ == "__main__":
    main()
