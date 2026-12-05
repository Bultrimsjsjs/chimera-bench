#!/usr/bin/env python3
"""No model, no inference. Byte-scan the shipped llama-server for the repack
code path (strings(1) is not guaranteed to exist on the runner, so scan bytes
directly), and list CLI flags that mention extra buffers / repack."""
import json, os, re, subprocess

REL = ("https://github.com/PrismML-Eng/llama.cpp/releases/download/prism-b12303-ba8becb/"
       "llama-prism-b12303-ba8becb-bin-ubuntu-x64.tar.gz")

def sh(cmd, timeout=180):
    p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return {"rc": p.returncode, "out": p.stdout.strip()[:6000], "err": p.stderr.strip()[:800]}

out = {}
sh("mkdir -p /tmp/prism")
sh(f"curl -sSL -o /tmp/prism.tar.gz {REL}")
sh("tar xzf /tmp/prism.tar.gz -C /tmp/prism")
hits = sh("find /tmp/prism -type f -name llama-server")["out"].split()
out["binary"] = hits[0] if hits else None
needles = [b"CPU_REPACK", b"repack", b"pq2_0_4x8", b"PQ2_0", b"pq2_0", b"extra_bufts",
           b"ggml_backend_cpu_repack_buffer_type", b"hadamard", b"fwht"]
if hits:
    path = hits[0]
    out["size_bytes"] = os.path.getsize(path)
    found = {n.decode(): 0 for n in needles}
    first_off = {}
    with open(path, "rb") as f:
        off = 0
        prev = b""
        while True:
            chunk = f.read(8 << 20)
            if not chunk:
                break
            buf = prev + chunk
            for n in needles:
                c = buf.count(n)
                if c:
                    found[n.decode()] += c
                    if n.decode() not in first_off:
                        first_off[n.decode()] = off + buf.find(n)
            prev = buf[-64:]
            off += len(chunk)
    out["needle_counts"] = found
    out["first_offsets"] = first_off
    out["strings_tool"] = sh("command -v strings || echo missing")["out"]
out["help_extra_flags"] = [l.strip() for l in
                           sh(f"{hits[0]} --help 2>&1")["out"].split("\n")
                           if re.search(r"extra|repack|buft|load-mode|mmap", l, re.I)][:20] if hits else []
os.makedirs("results", exist_ok=True)
json.dump(out, open("results/binary_scan.json", "w"), indent=1)
print(json.dumps({k: out[k] for k in ("size_bytes", "needle_counts", "first_offsets", "strings_tool")}, indent=1))
print("help flags:", out["help_extra_flags"])
