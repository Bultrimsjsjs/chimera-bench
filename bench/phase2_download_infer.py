#!/usr/bin/env python3
"""Phase 2 — download Ternary-Bonsai-2.5-27B PQ2_0, verify, then first inference.

Runs under a cgroup scope: MemoryMax=14G, MemorySwapMax=0 (set by the workflow).
Nothing here raises or hides a memory conclusion: the cgroup's own counters are read
back from /proc/self/cgroup, and OOM kills are reported from memory.events.
"""
import json, os, re, subprocess, sys, threading, time, urllib.request

REL = ("https://github.com/PrismML-Eng/llama.cpp/releases/download/prism-b12303-ba8becb/"
       "llama-prism-b12303-ba8becb-bin-ubuntu-x64.tar.gz")
MODEL_URL = ("https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF/resolve/main/"
             "Ternary-Bonsai-2.5-27B-PQ2_0.gguf")
MODEL_SHA = "103a11c94324029d8bae3f8152f30bba414730064cfb77438f8589db72e1aa85"
MODEL_BYTES = 7253354848
MODEL = "/tmp/bonsai25_27b_pq2_0.gguf"
BIN_DIR = "/tmp/prism"
CTX = int(os.environ.get("CTX", "4096"))
NPRED = int(os.environ.get("NPRED", "48"))
PORT = 8940
OUT = "results"

PROMPTS = [
    {"id": "tr", "text": "Merhaba. Tek cumleyle kendini tanit."},
    {"id": "en", "text": "Hello. Introduce yourself in one sentence."},
]


def sh(cmd, timeout=300):
    p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return {"cmd": cmd, "rc": p.returncode, "out": p.stdout.strip()[:3000], "err": p.stderr.strip()[:1500]}


def own_cgroup():
    """Return (path, dict of limits/usage) for this process' cgroup."""
    path = None
    for line in open("/proc/self/cgroup"):
        if line.startswith("0::"):
            path = line.strip().split("::", 1)[1]
            break
    if path is None:
        return None, {}
    base = "/sys/fs/cgroup" + path
    got = {}
    for k in ["memory.max", "memory.current", "memory.peak", "memory.swap.max",
              "memory.swap.current", "memory.swap.peak"]:
        try:
            got[k] = int(open(f"{base}/{k}").read().strip())
        except Exception:
            got[k] = None
    try:
        ev = {}
        for line in open(f"{base}/memory.events"):
            a, b = line.split()
            ev[a] = int(b)
        got["events"] = ev
    except Exception:
        got["events"] = None
    return path, got


def read_status(pid):
    try:
        d = {}
        for line in open(f"/proc/{pid}/status"):
            if ":" in line:
                k, v = line.split(":", 1)
                d[k.strip()] = v.strip()
        def kb(k):
            m = re.match(r"(\d+)", d.get(k, ""))
            return int(m.group(1)) if m else 0
        return {"vm_rss_kb": kb("VmRSS"), "vm_hwm_kb": kb("VmHWM"), "vm_swap_kb": kb("VmSwap")}
    except FileNotFoundError:
        return None


def smaps_rollup(pid):
    out = {}
    try:
        for line in open(f"/proc/{pid}/smaps_rollup"):
            if line.split(":")[0] in ("Rss", "Pss", "Pss_Anon", "Pss_File", "Private_Dirty"):
                k, v = line.split(":", 1)
                out[k] = int(re.match(r"\s*(\d+)", v).group(1))
    except FileNotFoundError:
        return None
    return out


def dl(url, path, label, want_bytes=None, tries=6):
    for i in range(tries):
        have = os.path.getsize(path) if os.path.exists(path) else 0
        if want_bytes and have == want_bytes:
            print(f"{label}: already complete ({have} B)", flush=True)
            return True
        print(f"{label}: attempt {i+1}, starting at {have} B", flush=True)
        p = subprocess.run(["curl", "-sSL", "--retry", "5", "-C", "-", "-o", path, url],
                           capture_output=True, text=True)
        have = os.path.getsize(path) if os.path.exists(path) else 0
        print(f"  curl rc={p.returncode} size={have} err={p.stderr.strip()[:200]}", flush=True)
        if p.returncode == 0 and (want_bytes is None or have == want_bytes):
            return True
        time.sleep(5)
    return False


def main():
    os.makedirs(OUT, exist_ok=True)
    res = {"stage": "phase2", "ctx": CTX, "n_predict": NPRED,
           "model": {"repo": "prism-ml/Ternary-Bonsai-2.5-27B-GGUF",
                     "file": "Ternary-Bonsai-2.5-27B-PQ2_0.gguf",
                     "expected_bytes": MODEL_BYTES, "expected_sha256": MODEL_SHA},
           "errors": []}
    cgpath, cg = own_cgroup()
    res["cgroup_under_test"] = {"path": cgpath, **cg}
    res["cgroup_limit_applied"] = (cg.get("memory.max") == 15032385536)
    res["cgroup_swap_disabled"] = (cg.get("memory.swap.max") in (0, None))
    print("cgroup:", json.dumps(res["cgroup_under_test"])[:600], flush=True)

    sh(f"mkdir -p {BIN_DIR}")
    if not dl(REL, "/tmp/prism.tar.gz", "runtime"):
        res["errors"].append("runtime download failed")
        json.dump(res, open(f"{OUT}/phase2_report.json", "w"), indent=1)
        return
    sh(f"tar xzf /tmp/prism.tar.gz -C {BIN_DIR}")
    hits = sh(f"find {BIN_DIR} -type f -name llama-server")["out"].split()
    if not hits:
        res["errors"].append("llama-server missing in archive")
        json.dump(res, open(f"{OUT}/phase2_report.json", "w"), indent=1)
        return
    bindir = hits[0].rsplit("/", 1)[0]
    sh(f"chmod +x {bindir}/*")
    res["runtime"] = {"version": sh(f"{bindir}/llama-server --version 2>&1 | head -3")["out"],
                      "binary": hits[0]}

    t0 = time.time()
    if not dl(MODEL_URL, MODEL, "model", want_bytes=MODEL_BYTES):
        res["errors"].append("model download incomplete")
        res["download"] = {"seconds": round(time.time() - t0, 1),
                           "bytes_on_disk": os.path.getsize(MODEL) if os.path.exists(MODEL) else 0,
                           "disk": sh("df -h /tmp")["out"]}
        json.dump(res, open(f"{OUT}/phase2_report.json", "w"), indent=1)
        return
    res["download"] = {"seconds": round(time.time() - t0, 1), "bytes": os.path.getsize(MODEL),
                       "disk_after": sh("df -h /tmp")["out"]}

    t1 = time.time()
    sha = sh(f"sha256sum {MODEL}", timeout=900)["out"].split()[0]
    res["verify"] = {"sha256": sha, "match": sha == MODEL_SHA, "seconds": round(time.time() - t1, 1)}
    print("sha256:", sha, "match:", sha == MODEL_SHA, flush=True)
    if sha != MODEL_SHA:
        res["errors"].append("SHA256 MISMATCH - inference not attempted")
        json.dump(res, open(f"{OUT}/phase2_report.json", "w"), indent=1)
        return

    nproc = sh("nproc")["out"]
    cmd = [f"{bindir}/llama-server", "-m", MODEL, "-c", str(CTX), "-t", nproc, "-np", "1",
           "-fa", "on", "--host", "127.0.0.1", "--port", str(PORT), "--no-webui"]
    res["server_cmd"] = " ".join(cmd)
    logpath = "/tmp/server_27b.log"
    t2 = time.time()
    srv = subprocess.Popen(cmd, stdout=open(logpath, "w"), stderr=subprocess.STDOUT,
                           env=dict(os.environ, LD_LIBRARY_PATH=bindir))
    samples = []
    stop = threading.Event()

    def samp():
        while not stop.is_set():
            s = read_status(srv.pid)
            if s:
                samples.append(s)
            time.sleep(0.2)

    th = threading.Thread(target=samp, daemon=True); th.start()
    healthy = False
    for _ in range(3600):                      # up to 15 min for the 27B load
        if srv.poll() is not None:
            break
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=3) as h:
                if h.status == 200:
                    healthy = True
                    break
        except Exception:
            pass
        time.sleep(0.25)
    stop.set(); th.join(timeout=3)
    res["load"] = {"seconds": round(time.time() - t2, 1), "healthy": healthy,
                   "peak_vm_hwm_mb": round(max([s["vm_hwm_kb"] for s in samples] or [0]) / 1024, 1),
                   "smaps_rollup": smaps_rollup(srv.pid) if healthy else None,
                   "log_tail": sh(f"tail -25 {logpath}")["out"][-2500:]}
    if not healthy:
        rc = srv.poll()
        res["outcome"] = "load_failed"
        res["failure"] = {"exit_code": rc, "cgroup": own_cgroup()[1],
                          "classified": classify_failure(res["load"]["log_tail"], rc)}
        srv.kill()
        json.dump(res, open(f"{OUT}/phase2_report.json", "w"), indent=1)
        print("LOAD FAILED:", json.dumps(res["failure"])[:800], flush=True)
        return
    res["outcome"] = "loaded_and_served"

    runs = []
    for pr in PROMPTS:
        istop = threading.Event(); isamp = []
        def s2():
            while not istop.is_set():
                s = read_status(srv.pid)
                if s:
                    isamp.append(s)
                time.sleep(0.2)
        th2 = threading.Thread(target=s2, daemon=True); th2.start()
        t3 = time.time()
        try:
            req = urllib.request.Request(
                f"http://127.0.0.1:{PORT}/completion",
                data=json.dumps({"prompt": pr["text"], "n_predict": NPRED, "temperature": 1.0,
                                 "top_p": 0.95, "top_k": 20, "min_p": 0.0,
                                 "cache_prompt": False, "stream": False}).encode(),
                headers={"Content-Type": "application/json"}, method="POST")
            with urllib.request.urlopen(req, timeout=2400) as r:
                body = json.loads(r.read().decode())
            wall = time.time() - t3
        except Exception as e:
            body, wall = None, None
            res["errors"].append(f"{pr['id']}: {type(e).__name__}: {e}")
        istop.set(); th2.join(timeout=3)
        t = (body or {}).get("timings") or {}
        runs.append({"id": pr["id"], "prompt": pr["text"], "wall_s": round(wall, 2) if wall else None,
                     "text": (body or {}).get("content", ""),
                     "ttft_ms": round(t.get("prompt_ms", 0), 1) if t else None,
                     "prompt_n": t.get("prompt_n"), "prompt_tps": round(t.get("prompt_per_second") or 0, 3),
                     "predicted_n": t.get("predicted_n"),
                     "decode_tps": round(t.get("predicted_per_second") or 0, 3),
                     "peak_vm_hwm_mb": round(max([s["vm_hwm_kb"] for s in isamp] or [0]) / 1024, 1),
                     "peak_vm_swap_mb": round(max([s["vm_swap_kb"] for s in isamp] or [0]) / 1024, 1),
                     "smaps_rollup": smaps_rollup(srv.pid),
                     "cgroup": own_cgroup()[1]})
        print("run", pr["id"], "decode_tps", runs[-1]["decode_tps"], "ttft", runs[-1]["ttft_ms"],
              "peak", runs[-1]["peak_vm_hwm_mb"], flush=True)
    res["inference"] = runs
    res["disk_final"] = sh("df -h /tmp")["out"]
    res["cgroup_final"] = own_cgroup()[1]
    srv.terminate()
    try:
        srv.wait(timeout=60)
    except subprocess.TimeoutExpired:
        srv.kill()
    res["server_exit_code"] = srv.returncode
    json.dump(res, open(f"{OUT}/phase2_report.json", "w"), indent=1)
    print(json.dumps({k: res[k] for k in ("outcome", "verify", "load", "server_exit_code") if k in res},
                     indent=1)[:1200])


def classify_failure(log_tail, rc):
    """Map a failure to a category instead of guessing a new flag."""
    t = (log_tail or "").lower()
    if rc in (-9, 137) or "killed" in t:
        return "SIGKILL/OOM-killed (cgroup MemoryMax hit or host OOM)"
    if "unknown model architecture" in t or "unsupported" in t or "unknown type" in t:
        return "runtime rejects architecture/format"
    if "failed to allocate" in t or "out of memory" in t or "ggml_backend_cpu_buffer_type_alloc_buffer" in t:
        return "allocation failure reported by ggml"
    if "error loading model" in t:
        return "model load error (see log_tail)"
    return f"unclassified (exit {rc}); log_tail preserved"


if __name__ == "__main__":
    main()
