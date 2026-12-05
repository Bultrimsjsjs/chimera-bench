#!/usr/bin/env python3
"""No model, no inference: only CPU feature flags + proof the shipped binary
contains the CPU_REPACK code path. Exists to decide one HYPOTHESIS in the
27B memory forensics: whether PQ2_0 weights get repacked into a second,
anonymous copy at load time."""
import json, os, re, subprocess

def sh(cmd, timeout=180):
    p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return {"cmd": cmd, "rc": p.returncode, "out": p.stdout.strip()[:6000], "err": p.stderr.strip()[:1000]}

out = {}
flags_line = sh("grep -m1 '^flags' /proc/cpuinfo")["out"]
flags = flags_line.split(":", 1)[1].split() if ":" in flags_line else []
out["flags"] = flags
for f in ["avx2", "avx512f", "avx512_vnni", "avx512_bf16", "avx_vnni", "vnni"]:
    out[f"has_{f}"] = f in flags
out["cpu_model"] = sh("grep -m1 'model name' /proc/cpuinfo | cut -d: -f2")["out"].strip()
out["repack_gate_source"] = {
    "file": "ggml/src/ggml-cpu/repack.cpp",
    "predicate": "ggml_repack_get_optimal_repack_type(): PQ2_0 -> pq2_0_4x8_q8_0 only if "
                 "ggml_cpu_has_avx512() && ggml_cpu_has_avx512_vnni() && ne[0]%QK_PQ2_0==0 && ne[1]%4==0",
    "buffer": "ggml_backend_cpu_repack_buffer_type_alloc_buffer() allocates via "
              "ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(), size) -> anonymous host memory",
    "tag": "SOURCE-BASED (read at commit ba8becbe8)"}

REL = ("https://github.com/PrismML-Eng/llama.cpp/releases/download/prism-b12303-ba8becb/"
       "llama-prism-b12303-ba8becb-bin-ubuntu-x64.tar.gz")
sh("mkdir -p /tmp/prism")
sh(f"curl -sSL -o /tmp/prism.tar.gz {REL}")
sh("tar xzf /tmp/prism.tar.gz -C /tmp/prism")
hits = sh("find /tmp/prism -type f -name llama-server")["out"].split()
out["binary"] = hits[0] if hits else None
if hits:
    st = sh(f"strings -a {hits[0]} | grep -c -E 'CPU_REPACK'{' '}|| true")["out"]
    out["binary_strings_cpu_repack_count"] = st
    out["binary_strings_samples"] = sh(
        f"strings -a {hits[0]} | grep -E 'CPU_REPACK|pq2_0_4x8|repack' | head -20")["out"].split("\n")
    out["version"] = sh(f"{hits[0]} --version 2>&1 | head -3")["out"]
os.makedirs("results", exist_ok=True)
json.dump(out, open("results/cpu_repack_check.json", "w"), indent=1)
print(json.dumps({k: out[k] for k in out if k.startswith("has_") or k in
                  ("cpu_model", "binary_strings_cpu_repack_count", "version")}, indent=1))
print("repack strings sample:", out.get("binary_strings_samples"))
