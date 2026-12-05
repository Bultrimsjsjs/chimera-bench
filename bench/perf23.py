#!/usr/bin/env python3
"""Phase 2.3 — repack ON vs OFF, real inference A/B.

One server per mode, one systemd scope per mode. Inside a mode:
  warm-up request (recorded separately, excluded from the measured stats)
  then REPS measured requests, same prompt, greedy decoding, n_predict=256.

env: TAG (A|B), MODE (repack|norepack), CTX, THREADS, NPRED, REPS
"""
import json, os, re, subprocess, sys, time, urllib.request

TAG = os.environ.get("TAG", "A")
MODE = os.environ.get("MODE", "repack")
CTX = os.environ.get("CTX", "4096")
THREADS = os.environ.get("THREADS", "4")
NPRED = int(os.environ.get("NPRED", "256"))
REPS = int(os.environ.get("REPS", "3"))
MODEL = "/tmp/bonsai25_27b_pq2_0.gguf"
MODEL_SHA = "103a11c94324029d8bae3f8152f30bba414730064cfb77438f8589db72e1aa85"
PORT = 8961
OUT = "results"
PROMPT = "Merhaba. Tek cumleyle kendini tanit."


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


def cpu_ticks(pid):
    try:
        f = open(f"/proc/{pid}/stat").read().rsplit(")", 1)[1].split()
        return int(f[11]) + int(f[12])          # utime + stime
    except Exception:
        return None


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


FIELDS = ["Rss", "Pss", "Pss_Anon", "Pss_File", "Private_Dirty", "Private_Clean", "Shared_Clean", "Swap"]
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


def http_json(path, payload=None, timeout=3600):
    url = f"http://127.0.0.1:{PORT}{path}"
    if payload is None:
        with urllib.request.urlopen(url, timeout=30) as r:
            return json.loads(r.read().decode())
    req = urllib.request.Request(url, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def main():
    os.makedirs(OUT, exist_ok=True)
    rec = {"tag": TAG, "mode": MODE, "ctx": int(CTX), "threads": int(THREADS),
           "n_predict_target": NPRED, "reps": REPS, "prompt": PROMPT,
           "sampling": {"temperature": 0.0, "top_k": 1, "top_p": 1.0, "repeat_penalty": 1.0,
                        "cache_prompt": False, "stream": False},
           "errors": [], "requests": []}
    flags = sh("grep -m1 '^flags' /proc/cpuinfo")[0].split(":", 1)[1].split() if "flags" in sh("grep -m1 '^flags' /proc/cpuinfo")[0] else []
    rec["host"] = {"cpu_model": sh("grep -m1 'model name' /proc/cpuinfo | cut -d: -f2")[0].strip(),
                   "nproc": sh("nproc")[0].strip(), "avx512f": "avx512f" in flags,
                   "avx512_vnni": "avx512_vnni" in flags,
                   "hostname": sh("hostname")[0].strip()}
    rec["model_sha256"] = sh(f"sha256sum {MODEL}", timeout=900)[0].split()[0] if os.path.exists(MODEL) else None
    rec["model_sha_match"] = rec["model_sha256"] == MODEL_SHA
    if not os.path.exists(MODEL) or not rec["model_sha_match"]:
        rec["errors"].append("model missing or checksum mismatch - not benchmarking")
        json.dump(rec, open(f"{OUT}/perf_{TAG}.json", "w"), indent=1)
        return
    rec["cgroup_before"] = own_cgroup()

    binp = sh("find /tmp/prism -type f -name llama-server")[0].split()
    bindir = os.path.dirname(binp[0])
    cmd = [binp[0], "-m", MODEL, "-c", CTX, "-t", THREADS, "-np", "1", "-fa", "on",
           "--host", "127.0.0.1", "--port", str(PORT), "--no-webui", "-lv", "4"]
    if MODE == "norepack":
        cmd.append("--no-repack")
    rec["cmd"] = " ".join(cmd)
    logpath = f"/tmp/perf_{TAG}.log"
    t0 = time.time()
    srv = subprocess.Popen(cmd, stdout=open(logpath, "w"), stderr=subprocess.STDOUT,
                           env=dict(os.environ, LD_LIBRARY_PATH=bindir))
    healthy = False
    for _ in range(3600):
        if srv.poll() is not None:
            break
        try:
            if http_json("/health") and True:
                healthy = True
                break
        except Exception:
            pass
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=3) as h:
                if h.status == 200:
                    healthy = True
                    break
        except Exception:
            pass
        time.sleep(0.25)
    rec["load_seconds"] = round(time.time() - t0, 2)
    rec["healthy"] = healthy
    if not healthy:
        rec["outcome"] = "load_failed"
        rec["log_tail"] = sh(f"tail -40 {logpath}")[0][-3000:]
        rec["cgroup_after"] = own_cgroup()
        srv.kill()
        json.dump(rec, open(f"{OUT}/perf_{TAG}.json", "w"), indent=1)
        return
    rec["outcome"] = "loaded"
    log = open(logpath).read()
    rec["buffer_lines"] = [l.strip() for l in log.split("\n") if "buffer size" in l]
    rec["repack_buffer"] = [l for l in rec["buffer_lines"] if "CPU_REPACK" in l]
    rec["mapped_buffer"] = [l for l in rec["buffer_lines"] if "CPU_Mapped" in l and "6906" in l]

    def one_request(idx, is_warmup):
        cg0 = own_cgroup(); t_c0 = cpu_ticks(srv.pid)
        st_before = status(srv.pid)
        t_w = time.time()
        try:
            body = http_json("/completion", {"prompt": PROMPT, "n_predict": NPRED,
                                             "temperature": 0.0, "top_k": 1, "top_p": 1.0,
                                             "repeat_penalty": 1.0, "cache_prompt": False,
                                             "stream": False})
            wall = time.time() - t_w
        except Exception as e:
            rec["errors"].append(f"{TAG}#{idx}: {type(e).__name__}: {e}")
            return None
        t_c1 = cpu_ticks(srv.pid)
        tm = body.get("timings") or {}
        st = status(srv.pid); rl = rollup(srv.pid); cg1 = own_cgroup()
        ticks = (t_c1 - t_c0) if (t_c0 is not None and t_c1 is not None) else None
        nproc = float(rec["host"]["nproc"] or 1)
        return {
            "index": idx, "warmup": is_warmup, "wall_s": round(wall, 2),
            "ttft_ms": round(tm.get("prompt_ms", 0), 1),
            "prompt_n": tm.get("prompt_n"), "prompt_ms": round(tm.get("prompt_ms", 0), 1),
            "prompt_tps": round(tm.get("prompt_per_second") or 0, 3),
            "predicted_n": tm.get("predicted_n"), "predicted_ms": round(tm.get("predicted_ms", 0), 1),
            "decode_tps": round(tm.get("predicted_per_second") or 0, 3),
            "text": (body.get("content") or ""),
            "stop_type": body.get("stop_type"), "tokens_predicted_field": body.get("tokens_predicted"),
            "status": st, "rollup": rl,
            "cgroup": {k: cg1.get(k) for k in ("memory.current", "memory.peak",
                                              "memory.swap.current")},
            "cgroup_stat": {k: (cg1.get("memory.stat") or {}).get(k) for k in
                            ("anon", "file", "file_mapped", "shmem", "slab")},
            "cgroup_events": cg1.get("memory.events"),
            "cgroup_events_local": cg1.get("memory.events.local"),
            "cpu_ticks": ticks,
            "cpu_percent": round(100.0 * ticks / (100.0 * wall) * 1.0, 1) if ticks else None,
            "cpu_core_equiv": round((ticks / 100.0) / wall, 2) if ticks and wall else None,
        }

    rec["warmup"] = one_request(0, True)
    for i in range(1, REPS + 1):
        r = one_request(i, False)
        if r is None:
            continue
        rec["requests"].append(r)
        print(f'  {TAG} rep{i}: decode={r["decode_tps"]} tok/s ttft={r["ttft_ms"]}ms '
              f'pred={r["predicted_n"]} wall={r["wall_s"]}s cpu={r["cpu_core_equiv"]}cores', flush=True)
        peak = (r["cgroup"] or {}).get("memory.peak") or 0
        cap = (rec["cgroup_before"] or {}).get("memory.max") or 0
        if cap and peak > 0.92 * cap:
            rec["errors"].append(f"stopped early: cgroup peak {peak} within 8% of max {cap}")
            break
    rec["cgroup_final"] = own_cgroup()
    srv.terminate()
    try:
        srv.wait(timeout=60)
    except subprocess.TimeoutExpired:
        srv.kill()
    rec["exit_code"] = srv.returncode
    json.dump(rec, open(f"{OUT}/perf_{TAG}.json", "w"), indent=1)
    print(json.dumps({"tag": TAG, "mode": MODE, "load_s": rec["load_seconds"],
                      "measured_requests": len(rec["requests"]),
                      "repack_buffer": rec["repack_buffer"][:1]}, indent=1), flush=True)


if __name__ == "__main__":
    main()
