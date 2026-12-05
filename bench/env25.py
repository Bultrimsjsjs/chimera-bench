#!/usr/bin/env python3
"""Phase 2.5-A — environment audit. No model, no inference."""
import json, os, re, subprocess

def sh(cmd, timeout=120):
    p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return {"cmd": cmd, "rc": p.returncode, "out": p.stdout.strip()[:8000], "err": p.stderr.strip()[:1500]}

out = {"probes": {}}
P = out["probes"]
P["nproc"] = sh("nproc")
P["nproc_all"] = sh("nproc --all")
P["lscpu"] = sh("lscpu")
P["cpuinfo_blocks"] = sh("grep -E 'processor|model name|physical id|core id|siblings|cpu cores|flags' /proc/cpuinfo | head -60")
P["online"] = sh("cat /sys/devices/system/cpu/online")
P["present"] = sh("cat /sys/devices/system/cpu/present")
P["topology"] = sh("for c in /sys/devices/system/cpu/cpu[0-9]*; do echo -n \"$(basename $c) core=$(cat $c/topology/core_id 2>/dev/null) siblings=$(cat $c/topology/thread_siblings_list 2>/dev/null) pkg=$(cat $c/topology/physical_package_id 2>/dev/null) ; \"; done")
P["governor"] = sh("for c in /sys/devices/system/cpu/cpu[0-9]*/cpufreq; do echo -n \"$(basename $(dirname $c)): $(cat $c/scaling_governor 2>/dev/null) cur=$(cat $c/scaling_cur_freq 2>/dev/null) max=$(cat $c/scaling_max_freq 2>/dev/null) ; \"; done")
P["numa_nodes"] = sh("ls -d /sys/devices/system/node/node* 2>/dev/null; cat /sys/devices/system/node/node*/cpulist 2>/dev/null")
P["numactl"] = sh("command -v numactl && numactl --hardware || echo no_numactl")
P["cgroup_self"] = sh("cat /proc/self/cgroup")
P["cgroup_cpu_max"] = sh("cat /sys/fs/cgroup/cpu.max 2>/dev/null || echo missing")
P["cgroup_cpuset"] = sh("cat /sys/fs/cgroup/cpuset.cpus.effective 2>/dev/null; cat /sys/fs/cgroup/cpuset.cpus 2>/dev/null")
P["cgroup_cpu_stat"] = sh("cat /sys/fs/cgroup/cpu.stat 2>/dev/null || echo missing")
P["cgroup_cpu_pressure"] = sh("cat /sys/fs/cgroup/cpu.pressure 2>/dev/null || echo missing")
P["meminfo"] = sh("grep -E 'MemTotal|MemAvailable|SwapTotal' /proc/meminfo")
P["loadavg"] = sh("cat /proc/loadavg")
P["perf_tools"] = sh("for t in perf valgrind taskset numactl py-spy gdb strace ltrace likwid-perfctr; do printf '%s=%s ' $t \"$(command -v $t || echo missing)\"; done; echo; cat /proc/sys/kernel/perf_event_paranoid 2>/dev/null")
P["sudo"] = sh("sudo -n /bin/true && echo sudo_ok || echo sudo_denied")
P["llama_binaries"] = sh("find /tmp/prism -type f \\( -name 'llama-*' -o -name '*.so' \\) | head -20")
P["llama_version"] = sh("$(find /tmp/prism -type f -name llama-server | head -1) --version 2>&1 | head -5")
P["build_info"] = sh("$(find /tmp/prism -type f -name llama-server | head -1) --build-info 2>&1 | head -40 || echo no_build_info")
P["binary_size"] = sh("ls -la $(find /tmp/prism -type f -name llama-server | head -1)")

flags_line = sh("grep -m1 '^flags' /proc/cpuinfo")["out"]
flags = flags_line.split(":", 1)[1].split() if ":" in flags_line else []
out["flags_all"] = flags
out["flags_relevant"] = {k: (k in flags) for k in
    ["avx", "avx2", "avx512f", "avx512dq", "avx512bw", "avx512vl", "avx512_vnni", "avx_vnni",
     "avx512_bf16", "avx512_vbmi", "amx_tile", "amx_int8", "f16c", "fma", "sha_ni"]}
os.makedirs("results", exist_ok=True)
json.dump(out, open("results/env25.json", "w"), indent=1)
print(json.dumps({"flags_relevant": out["flags_relevant"], "nproc": P["nproc"]["out"],
                  "cpu_max": P["cgroup_cpu_max"]["out"], "cpu_stat": P["cgroup_cpu_stat"]["out"],
                  "topology": P["topology"]["out"][:600]}, indent=1))
