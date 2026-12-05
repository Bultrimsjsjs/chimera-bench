#!/usr/bin/env python3
"""Phase 2.2 — LOAD-ONLY probe: does CPU_REPACK really cost ~6.9 GiB extra anonymous RAM?

One server start, wait for /health, capture everything, terminate. No prompt is sent,
no token is generated. Each invocation runs inside its own systemd scope so the
cgroup counters belong to this run alone.

env: TAG (label), MODE=repack|norepack, CTX, THREADS
"""
import json, os, re, subprocess, sys, time, urllib.request

TAG = os.environ.get("TAG", "run")
MODE = os.environ.get("MODE", "repack")
CTX = os.environ.get("CTX", "4096")
THREADS = os.environ.get("THREADS", "4")
MODEL = "/tmp/bonsai25_27b_pq2_0.gguf"
PORT = int(os.environ.get("PORT", "8951"))
OUT = "results"
MODEL_SHA = "103a11c94324029d8bae3f8152f30bba414730064cfb77438f8589db72e1aa85"


def sh(cmd, timeout=300):
    p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return p.stdout.strip(), p.stderr.strip()


def own_cgroup():
    path = None
    for line in open("/proc/self/cgroup"):
        if line.startswith("0::"):
            path = line.strip().split("::", 1)[1]
            break
    base = "/sys/fs/cgroup" + (path or "")
    d = {"path": path}
    for k in ["memory.max", "memory.current", "memory.peak", "memory.swap.max",
              "memory.swap.current", "memory.swap.peak"]:
        try:
            d[k] = int(open(f"{base}/{k}").read().strip())
        except Exception:
            d[k] = None
    for name in ["memory.stat", "memory.events", "memory.events.local"]:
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


ROLLUP_FIELDS = ["Rss", "Pss", "Pss_Anon", "Pss_File", "Pss_Shmem", "Shared_Clean",
                 "Shared_Dirty", "Private_Clean", "Private_Dirty", "Referenced", "Anonymous",
                 "Swap", "Locked"]


def smaps_rollup(pid):
    out = {}
    try:
        for line in open(f"/proc/{pid}/smaps_rollup"):
            k = line.split(":")[0]
            if k in ROLLUP_FIELDS:
                out[k] = int(re.match(r"\s*(\d+)", line.split(":", 1)[1]).group(1))
    except FileNotFoundError:
        return None
    return out


def smaps_detail(pid):
    """Aggregate per-region smaps into: model-file mapping, other file, anonymous, and totals."""
    agg = {"model_file": {"regions": 0, "Rss": 0, "Pss": 0, "Private_Dirty": 0, "Private_Clean": 0,
                          "Shared_Clean": 0, "Swap": 0, "size": 0},
           "other_file": {"regions": 0, "Rss": 0, "Pss": 0, "Private_Dirty": 0, "Shared_Clean": 0},
           "anon": {"regions": 0, "Rss": 0, "Pss": 0, "Private_Dirty": 0},
           "total": {"regions": 0, "Rss": 0, "Pss": 0}}
    cur = None
    try:
        f = open(f"/proc/{pid}/smaps")
    except FileNotFoundError:
        return None
    for line in f:
        if re.match(r"^[0-9a-f]+-[0-9a-f]+ ", line):
            parts = line.split()
            a, b = parts[0].split("-")
            size = (int(b, 16) - int(a, 16)) / 1024
            pathname = parts[5] if len(parts) > 5 else ""
            if MODEL in pathname:
                cur = "model_file"
                agg[cur]["regions"] += 1
                agg[cur]["size"] += size
            elif pathname.startswith("/"):
                cur = "other_file"
                agg[cur]["regions"] += 1
            else:
                cur = "anon"
                agg[cur]["regions"] += 1
            agg["total"]["regions"] += 1
        elif cur and line.startswith(("Rss:", "Pss:", "Private_Dirty:", "Private_Clean:", "Shared_Clean:", "Swap:")):
            k = line.split(":")[0]
            v = int(re.match(r"\s*(\d+)", line.split(":", 1)[1]).group(1))
            for key, bucket in (("Rss", "Rss"), ("Pss", "Pss"), ("Private_Dirty", "Private_Dirty"),
                                ("Private_Clean", "Private_Clean"), ("Shared_Clean", "Shared_Clean"),
                                ("Swap", "Swap")):
                if k == key and bucket in agg[cur]:
                    agg[cur][bucket] += v
            if k in ("Rss", "Pss"):
                agg["total"][k] += v
    f.close()
    return agg


LOG_PAT = re.compile(r"load_tensors|buffer size|repack|CPU_MAPPED|CPU_REPACK|n_ctx|model type|"
                     r"ggml_backend|n_slots|kv_unified|type  *=", re.I)


def main():
    os.makedirs(OUT, exist_ok=True)
    rec = {"tag": TAG, "mode": MODE, "ctx": int(CTX), "threads": int(THREADS),
           "model": MODEL, "errors": []}
    if not os.path.exists(MODEL):
        rec["errors"].append("model file missing (cache not restored)")
        json.dump(rec, open(f"{OUT}/loadonly_{TAG}.json", "w"), indent=1)
        print("MODEL MISSING", flush=True)
        return
    flags_line = sh("grep -m1 '^flags' /proc/cpuinfo")[0]
    flags = flags_line.split(":", 1)[1].split() if ":" in flags_line else []
    rec["host"] = {"cpu_model": sh("grep -m1 'model name' /proc/cpuinfo | cut -d: -f2")[0].strip(),
                   "nproc": sh("nproc")[0].strip(),
                   "avx512f": "avx512f" in flags, "avx512_vnni": "avx512_vnni" in flags,
                   "avx512_bf16": "avx512_bf16" in flags, "avx2": "avx2" in flags,
                   "repack_gate_satisfied": ("avx512f" in flags and "avx512_vnni" in flags)}
    rec["model_bytes"] = os.path.getsize(MODEL)
    rec["model_sha256"] = sh(f"sha256sum {MODEL}", timeout=900)[0].split()[0]
    rec["model_sha_match"] = rec["model_sha256"] == MODEL_SHA
    rec["cgroup_before"] = own_cgroup()

    binp = sh("find /tmp/prism -type f -name llama-server")[0].split()
    if not binp:
        rec["errors"].append("llama-server not found")
        json.dump(rec, open(f"{OUT}/loadonly_{TAG}.json", "w"), indent=1)
        return
    bindir = os.path.dirname(binp[0])
    cmd = [binp[0], "-m", MODEL, "-c", CTX, "-t", THREADS, "-np", "1", "-fa", "on",
           "--host", "127.0.0.1", "--port", str(PORT), "--no-webui", "-lv", "4"]
    if MODE == "norepack":
        cmd.append("--no-repack")
    rec["cmd"] = " ".join(cmd)
    logpath = f"/tmp/srv_{TAG}.log"
    t0 = time.time()
    srv = subprocess.Popen(cmd, stdout=open(logpath, "w"), stderr=subprocess.STDOUT,
                           env=dict(os.environ, LD_LIBRARY_PATH=bindir))
    healthy = False
    for _ in range(2400):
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
    rec["load_seconds"] = round(time.time() - t0, 2)
    rec["healthy"] = healthy
    time.sleep(3)   # let the load-time graph allocate settle
    if not healthy:
        rec["outcome"] = "load_failed"
        rec["log_tail"] = sh(f"tail -40 {logpath}")[0][-3000:]
        rec["cgroup_after"] = own_cgroup()
        srv.kill()
        json.dump(rec, open(f"{OUT}/loadonly_{TAG}.json", "w"), indent=1)
        return
    rec["outcome"] = "loaded"
    rec["status"] = status(srv.pid)
    rec["smaps_rollup"] = smaps_rollup(srv.pid)
    rec["smaps_detail_kB"] = smaps_detail(srv.pid)
    rec["cgroup_at_load"] = own_cgroup()
    try:
        rec["server_cgroup"] = open(f"/proc/{srv.pid}/cgroup").read().strip()
    except Exception as e:
        rec["server_cgroup"] = f"unreadable: {e}"
    try:
        big = []
        for line in open(f"/proc/{srv.pid}/maps"):
            parts = line.split()
            a, b = parts[0].split("-")
            size_mib = (int(b, 16) - int(a, 16)) / 2**20
            if size_mib >= 64:
                big.append({"size_MiB": round(size_mib, 1),
                            "perms": parts[1],
                            "path": parts[5] if len(parts) > 5 else "[anon]"})
        rec["maps_big_regions"] = big[:40]
        rec["maps_big_total_MiB"] = round(sum(x["size_MiB"] for x in big), 1)
    except Exception as e:
        rec["maps_big_regions"] = f"unreadable: {e}"
    log = open(logpath).read()
    rec["log_load_tensors"] = [l.strip() for l in log.split("\n") if "load_tensors" in l]
    rec["log_buffer_sizes"] = [l.strip() for l in log.split("\n") if "buffer size" in l]
    rec["log_other"] = [l.strip() for l in log.split("\n") if LOG_PAT.search(l)][:60]
    rec["log_bytes"] = len(log)
    srv.terminate()
    try:
        srv.wait(timeout=60)
    except subprocess.TimeoutExpired:
        srv.kill()
    rec["exit_code"] = srv.returncode
    rec["cgroup_after_exit"] = own_cgroup()
    json.dump(rec, open(f"{OUT}/loadonly_{TAG}.json", "w"), indent=1)
    print(json.dumps({"tag": TAG, "mode": MODE, "healthy": healthy, "load_s": rec["load_seconds"],
                      "rss_MiB": round((rec["status"] or {}).get("VmRSS_kB", 0) / 1024, 1),
                      "anon_MiB": round(((rec["smaps_rollup"] or {}).get("Pss_Anon", 0)) / 1024, 1),
                      "file_MiB": round(((rec["smaps_rollup"] or {}).get("Pss_File", 0)) / 1024, 1),
                      "buffer_lines": len(rec["log_buffer_sizes"])}, indent=1), flush=True)
    for l in rec["log_buffer_sizes"][:12]:
        print("   ", l, flush=True)


if __name__ == "__main__":
    main()
