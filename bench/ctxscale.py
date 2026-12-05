#!/usr/bin/env python3
"""Phase 2.4 — context scaling: 8K / 16K, --no-repack, load-only then short inference.

env: CTX (8192|16384), PHASE (load|infer), THREADS, NPRED, TAG
Each stage runs in its own systemd scope so cgroup counters belong to that stage.
"""
import json, os, re, subprocess, sys, threading, time, urllib.request

CTX = os.environ.get("CTX", "8192")
PHASE = os.environ.get("PHASE", "load")
THREADS = os.environ.get("THREADS", "4")
NPRED = int(os.environ.get("NPRED", "128"))
TAG = os.environ.get("TAG", f"{CTX}_{PHASE}")
MODEL = "/tmp/bonsai25_27b_pq2_0.gguf"
MODEL_SHA = "103a11c94324029d8bae3f8152f30bba414730064cfb77438f8589db72e1aa85"
PORT = int(os.environ.get("PORT", "8971"))
OUT = "results"
PROMPT = "Merhaba. Tek cumleyle kendini tanit."
KV_BYTES_PER_TOKEN_THEORY = 64 * 1024      # 16 full-attn layers x 2 x 4 kv_heads x 256 head_dim x 2 B


def sh(cmd, timeout=300):
    p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return p.stdout.strip(), p.stderr.strip()


def own_cgroup():
    path = None
    for line in open("/proc/self/cgroup"):
        if line.startswith("0::"):
            path = line.strip().split("::", 1)[1]
    base = "/sys/fs/cgroup" + (path or "")
    d = {"path": path}
    for k in ["memory.max", "memory.current", "memory.peak", "memory.swap.max", "memory.swap.current"]:
        try:
            d[k] = int(open(f"{base}/{k}").read().strip())
        except Exception:
            d[k] = None
    for name in ("memory.stat", "memory.events", "memory.events.local"):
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
    return {"VmRSS_kB": kb("VmRSS"), "VmHWM_kB": kb("VmHWM"), "VmSwap_kB": kb("VmSwap"),
            "VmPeak_kB": kb("VmPeak"), "VmSize_kB": kb("VmSize")}


FIELDS = ["Rss", "Pss", "Pss_Anon", "Pss_File", "Pss_Shmem", "Private_Clean", "Private_Dirty",
          "Shared_Clean", "Shared_Dirty", "Anonymous", "Swap", "Locked"]
def rollup(pid):
    out = {}
    try:
        for line in open(f"/proc/{pid}/smaps_rollup"):
            k = line.split(":")[0]
            if k in FIELDS:
                out[k] = int(re.match(r"\s*(\d+)", line.split(":", 1)[1]).group(1))
    except FileNotFoundError:
        return None
    return out


def smaps_buckets(pid):
    agg = {"model_file": {"regions": 0, "Rss": 0, "size": 0},
           "anon": {"regions": 0, "Rss": 0, "size": 0},
           "other_file": {"regions": 0, "Rss": 0}}
    cur = None
    try:
        f = open(f"/proc/{pid}/smaps")
    except FileNotFoundError:
        return None
    for line in f:
        if re.match(r"^[0-9a-f]+-[0-9a-f]+ ", line):
            p = line.split()
            a, b = p[0].split("-")
            size = (int(b, 16) - int(a, 16)) / 1024
            pathname = p[5] if len(p) > 5 else ""
            if MODEL in pathname:
                cur = "model_file"
            elif pathname.startswith("/"):
                cur = "other_file"
            else:
                cur = "anon"
            agg[cur]["regions"] += 1
            agg[cur]["size"] = agg[cur].get("size", 0) + size
        elif cur and line.startswith("Rss:"):
            agg[cur]["Rss"] += int(re.match(r"Rss:\s*(\d+)", line).group(1))
    f.close()
    return agg


def health():
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=3) as h:
            return h.status == 200
    except Exception:
        return False


def main():
    os.makedirs(OUT, exist_ok=True)
    rec = {"tag": TAG, "phase": PHASE, "ctx": int(CTX), "threads": int(THREADS),
           "mode": "no_repack (--no-repack enforced)", "n_predict_target": NPRED if PHASE == "infer" else 0,
           "errors": []}
    flags = sh("grep -m1 '^flags' /proc/cpuinfo")[0]
    fl = flags.split(":", 1)[1].split() if ":" in flags else []
    rec["host"] = {"cpu_model": sh("grep -m1 'model name' /proc/cpuinfo | cut -d: -f2")[0].strip(),
                   "nproc": sh("nproc")[0].strip(), "hostname": sh("hostname")[0].strip(),
                   "avx512f": "avx512f" in fl, "avx512_vnni": "avx512_vnni" in fl}
    if not os.path.exists(MODEL):
        rec["errors"].append("model missing"); json.dump(rec, open(f"{OUT}/ctx_{TAG}.json", "w"), indent=1); return
    rec["model_bytes"] = os.path.getsize(MODEL)
    rec["model_sha256"] = sh(f"sha256sum {MODEL}", timeout=900)[0].split()[0]
    rec["model_sha_match"] = rec["model_sha256"] == MODEL_SHA
    rec["cgroup_before"] = own_cgroup()
    rec["cgroup_cap_bytes"] = (rec["cgroup_before"] or {}).get("memory.max")
    rec["cgroup_cap_applied"] = rec["cgroup_cap_bytes"] == 15032385536
    rec["cgroup_swap_disabled"] = (rec["cgroup_before"] or {}).get("memory.swap.max") in (0, None)

    binp = sh("find /tmp/prism -type f -name llama-server")[0].split()
    bindir = os.path.dirname(binp[0])
    cmd = [binp[0], "-m", MODEL, "-c", CTX, "-t", THREADS, "-np", "1", "-fa", "on",
           "--no-repack", "--host", "127.0.0.1", "--port", str(PORT), "--no-webui", "-lv", "4"]
    rec["cmd"] = " ".join(cmd)
    logpath = f"/tmp/ctx_{TAG}.log"
    t0 = time.time()
    srv = subprocess.Popen(cmd, stdout=open(logpath, "w"), stderr=subprocess.STDOUT,
                           env=dict(os.environ, LD_LIBRARY_PATH=bindir))
    samples = []; stop = threading.Event()
    def samp():
        while not stop.is_set():
            s = status(srv.pid)
            if s: samples.append(s)
            time.sleep(0.2)
    th = threading.Thread(target=samp, daemon=True); th.start()
    ok = False
    for _ in range(4800):
        if srv.poll() is not None:
            break
        if health():
            ok = True; break
        time.sleep(0.25)
    stop.set(); th.join(timeout=3)
    rec["load_seconds"] = round(time.time() - t0, 2)
    rec["healthy"] = ok
    log = open(logpath).read()
    rec["log_bytes"] = len(log)
    rec["buffer_lines"] = [l.strip() for l in log.split("\n") if "buffer size" in l]
    rec["ctx_lines"] = [l.strip() for l in log.split("\n")
                        if re.search(r"n_ctx|kv_unified|n_slots|context size|KV cache", l)]
    rec["repack_lines_present"] = [l for l in rec["buffer_lines"] if "CPU_REPACK" in l]
    rec["no_repack_verified"] = (not rec["repack_lines_present"]) and any("6906" in l for l in rec["buffer_lines"])
    kv_lines = [l for l in rec["buffer_lines"] if "llama_kv_cache" in l]
    rec["kv_buffer_reported"] = kv_lines
    m = re.search(r"KV buffer size =\s*([\d.]+) MiB", " ".join(kv_lines))
    rec["kv_buffer_MiB"] = round(float(m.group(1)), 2) if m else None
    rec["kv_theory_MiB"] = round(int(CTX) * KV_BYTES_PER_TOKEN_THEORY / 2**20, 2)
    rec["kv_theory_vs_actual_ratio"] = (round(rec["kv_buffer_MiB"] / rec["kv_theory_MiB"], 4)
                                       if rec["kv_buffer_MiB"] and rec["kv_theory_MiB"] else None)
    if not ok:
        rec["outcome"] = "load_failed"
        rec["log_tail"] = sh(f"tail -40 {logpath}")[0][-3000:]
        rec["cgroup_after"] = own_cgroup()
        srv.kill()
        json.dump(rec, open(f"{OUT}/ctx_{TAG}.json", "w"), indent=1)
        print("LOAD FAILED", flush=True); return
    time.sleep(3)
    rec["outcome"] = "loaded"
    rec["status"] = status(srv.pid)
    rec["rollup"] = rollup(srv.pid)
    rec["smaps_buckets_kB"] = smaps_buckets(srv.pid)
    rec["cgroup_at_load"] = own_cgroup()

    if PHASE == "infer":
        istop = threading.Event(); isamp = []
        def s2():
            while not istop.is_set():
                s = status(srv.pid)
                if s: isamp.append(s)
                time.sleep(0.2)
        th2 = threading.Thread(target=s2, daemon=True); th2.start()
        t1 = time.time()
        try:
            req = urllib.request.Request(f"http://127.0.0.1:{PORT}/completion",
                data=json.dumps({"prompt": PROMPT, "n_predict": NPRED, "temperature": 0.0,
                                 "top_k": 1, "top_p": 1.0, "repeat_penalty": 1.0,
                                 "cache_prompt": False, "stream": False}).encode(),
                headers={"Content-Type": "application/json"}, method="POST")
            with urllib.request.urlopen(req, timeout=3600) as r:
                body = json.loads(r.read().decode())
            wall = time.time() - t1
        except Exception as e:
            body, wall = None, None
            rec["errors"].append(f"{type(e).__name__}: {e}")
        istop.set(); th2.join(timeout=3)
        t = (body or {}).get("timings") or {}
        rec["inference"] = {
            "wall_s": round(wall, 2) if wall else None,
            "ttft_ms": round(t.get("prompt_ms", 0), 1) if t else None,
            "prompt_n": t.get("prompt_n"), "prompt_tps": round(t.get("prompt_per_second") or 0, 3),
            "predicted_n": t.get("predicted_n"),
            "decode_tps": round(t.get("predicted_per_second") or 0, 3),
            "stop_type": (body or {}).get("stop_type"),
            "text_len": len((body or {}).get("content") or ""),
            "text": (body or {}).get("content", ""),
            "peak_vm_hwm_MiB": round(max([s["vm_hwm_kb"] for s in isamp] or [0]) / 1024, 1),
            "peak_vm_swap_MiB": round(max([s["vm_swap_kb"] for s in isamp] or [0]) / 1024, 1),
            "rollup_at_end": rollup(srv.pid),
            "cgroup_after": own_cgroup()}
        peak = (rec["inference"]["cgroup_after"] or {}).get("memory.peak") or 0
        cap = rec["cgroup_cap_bytes"] or 1
        rec["inference"]["cgroup_peak_pct_of_cap"] = round(100.0 * peak / cap, 1)
        rec["inference"]["events_max"] = ((rec["inference"]["cgroup_after"] or {})
                                          .get("memory.events") or {}).get("max")
        rec["inference"]["events_local_max"] = ((rec["inference"]["cgroup_after"] or {})
                                                .get("memory.events.local") or {}).get("max")
    srv.terminate()
    try:
        srv.wait(timeout=60)
    except subprocess.TimeoutExpired:
        srv.kill()
    rec["exit_code"] = srv.returncode
    rec["cgroup_final"] = own_cgroup()
    json.dump(rec, open(f"{OUT}/ctx_{TAG}.json", "w"), indent=1)
    print(json.dumps({"tag": TAG, "ok": ok, "load_s": rec["load_seconds"],
                      "kv_reported_MiB": rec["kv_buffer_MiB"], "kv_theory_MiB": rec["kv_theory_MiB"],
                      "no_repack_verified": rec["no_repack_verified"],
                      "rss_MiB": round((rec["status"] or {}).get("VmRSS_kB", 0) / 1024, 1),
                      "anon_MiB": round(((rec["rollup"] or {}).get("Pss_Anon", 0)) / 1024, 1),
                      "inference": (rec.get("inference") or {}).get("decode_tps")}, indent=1), flush=True)


if __name__ == "__main__":
    main()
