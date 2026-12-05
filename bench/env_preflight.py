#!/usr/bin/env python3
"""Pre-flight: prove what this runner actually is before downloading 7 GB."""
import json, os, shutil, subprocess

def sh(cmd):
    p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=120)
    return {"cmd": cmd, "rc": p.returncode, "out": p.stdout.strip()[:4000], "err": p.stderr.strip()[:1500]}

out = {}
out["nproc"] = sh("nproc")["out"]
out["cpuinfo_model"] = sh("grep -m1 'model name' /proc/cpuinfo | cut -d: -f2")["out"]
mem = {}
for line in open("/proc/meminfo"):
    k, v = line.split(":", 1)
    mem[k] = int(v.strip().split()[0]) // 1024
out["MemTotal_GiB"] = round(mem.get("MemTotal", 0) / 1024, 2)
out["MemAvailable_GiB"] = round(mem.get("MemAvailable", 0) / 1024, 2)
out["SwapTotal_GiB"] = round(mem.get("SwapTotal", 0) / 1024, 2)
out["meminfo_mb"] = mem
du = shutil.disk_usage("/tmp")
out["tmp_free_GiB"] = round(du.free / 2**30, 2)
out["tmp_total_GiB"] = round(du.total / 2**30, 2)
out["df"] = sh("df -h / /tmp")["out"]
out["siblings"] = sh("cat /sys/devices/system/cpu/cpu0/topology/thread_siblings_list")["out"]
out["cpu_count_online"] = sh("cat /sys/devices/system/cpu/online")["out"]
out["own_cgroup"] = open("/proc/self/cgroup").read().strip()
out["cgroup_mount"] = sh("mount | grep cgroup2")["out"]
out["sudo"] = sh("sudo -n /bin/true && echo sudo_ok")["out"]
out["systemd_run"] = sh("command -v systemd-run || echo none")["out"]
out["docker"] = sh("command -v docker || echo none")["out"]
out["runner_env"] = {k: os.environ.get(k) for k in
                     ("ImageOS", "RUNNER_NAME", "RUNNER_ARCH", "RUNNER_OS", "GITHUB_REPOSITORY", "GITHUB_RUN_ID")}
# does the public-repo runner really get 16 GB, or is this still the 8 GB shape?
out["verdict"] = ("sixteen_gb_class" if mem.get("MemTotal", 0) / 1024 / 1024 >= 15.0
                  else f"NOT_16GB (MemTotal {round(mem.get('MemTotal',0)/1024/1024,2)} GiB)")
os.makedirs("results", exist_ok=True)
json.dump(out, open("results/runner_preflight.json", "w"), indent=1)
print(json.dumps({k: out[k] for k in ("nproc", "cpuinfo_model", "MemTotal_GiB", "MemAvailable_GiB",
                                     "SwapTotal_GiB", "tmp_free_GiB", "cpu_count_online", "sudo",
                                     "verdict")}, indent=1))
