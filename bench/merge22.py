#!/usr/bin/env python3
"""Merge the four load-only runs into one comparison artifact."""
import json, os, glob

runs = {}
for f in sorted(glob.glob("results/loadonly_*.json")):
    j = json.load(open(f))
    runs[j["tag"]] = j

def get(rec, path, default=0):
    cur = rec
    for p in path.split("."):
        if not isinstance(cur, dict):
            return default
        cur = cur.get(p, default)
    return cur if cur is not None else default

def mib(kb):
    """kB (or a value already scaled as kB) -> MiB"""
    return round(kb / 1024, 1)


def mib_bytes(b):
    return round(b / 2**20, 1)

out = {"stage": "phase22_repack_validation", "runs": runs, "comparison": {}}
repack = [t for t in runs if runs[t]["mode"] == "repack"]
norepack = [t for t in runs if runs[t]["mode"] == "norepack"]
def row(tag):
    r = runs[tag]
    return {"tag": tag, "mode": r["mode"], "healthy": r.get("healthy"), "load_s": r.get("load_seconds"),
            "VmRSS_MiB": mib(get(r, "status.VmRSS_kB")),
            "VpHWM_MiB": mib(get(r, "status.VmHWM_kB")),
            "VmSwap_MiB": mib(get(r, "status.VmSwap_kB")),
            "rollup_Rss_MiB": mib(get(r, "smaps_rollup.Rss")),
            "rollup_Pss_MiB": mib(get(r, "smaps_rollup.Pss")),
            "rollup_Pss_Anon_MiB": mib(get(r, "smaps_rollup.Pss_Anon")),
            "rollup_Pss_File_MiB": mib(get(r, "smaps_rollup.Pss_File")),
            "rollup_Private_Dirty_MiB": mib(get(r, "smaps_rollup.Private_Dirty")),
            "rollup_Private_Clean_MiB": mib(get(r, "smaps_rollup.Private_Clean")),
            "rollup_Shared_Clean_MiB": mib(get(r, "smaps_rollup.Shared_Clean")),
            "smaps_model_file_Rss_MiB": mib(get(r, "smaps_detail_kB.model_file.Rss")),
            "smaps_model_file_regions": get(r, "smaps_detail_kB.model_file.regions"),
            "smaps_anon_Rss_MiB": mib(get(r, "smaps_detail_kB.anon.Rss")),
            "smaps_anon_regions": get(r, "smaps_detail_kB.anon.regions"),
            "smaps_other_file_Rss_MiB": mib(get(r, "smaps_detail_kB.other_file.Rss")),
            "cgroup_memory_current_MiB": mib_bytes(get(r, "cgroup_at_load.memory.current")),
            "cgroup_memory_peak_MiB": mib_bytes(get(r, "cgroup_at_load.memory.peak")),
            "cgroup_stat_anon_MiB": mib(get(r, "cgroup_at_load.memory.stat.anon")),
            "cgroup_stat_file_MiB": mib(get(r, "cgroup_at_load.memory.stat.file")),
            "cgroup_stat_shmem_MiB": mib(get(r, "cgroup_at_load.memory.stat.shmem")),
            "cgroup_stat_file_mapped_MiB": mib(get(r, "cgroup_at_load.memory.stat.file_mapped")),
            "cgroup_events_max": get(r, "cgroup_at_load.memory.events.max"),
            "cgroup_events_local_max": get(r, "cgroup_at_load.memory.events.local.max") if isinstance(get(r, "cgroup_at_load.memory.events.local", None), dict) else None,
            "buffer_size_lines": r.get("log_buffer_sizes", []),
            "exit_code": r.get("exit_code"),
            "host": r.get("host"),
            "server_cgroup": r.get("server_cgroup"),
            "maps_big_total_MiB": r.get("maps_big_total_MiB"),
            "maps_big_anon_MiB": round(sum(x["size_MiB"] for x in (r.get("maps_big_regions") or [])
                                          if isinstance(x, dict) and x.get("path") == "[anon]"), 1),
            "log_bytes": r.get("log_bytes"),
            "load_tensors_lines": r.get("log_load_tensors", [])[:20]}
out["comparison"] = {t: row(t) for t in runs}
os.makedirs("results", exist_ok=True)
json.dump(out, open("results/phase22_repack.json", "w"), indent=1)
print(json.dumps(out["comparison"], indent=1)[:4000])
