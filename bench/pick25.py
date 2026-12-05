#!/usr/bin/env python3
"""Emit the best value found so far, for the next stage to consume.
usage: pick25.py threads|tb   -> prints an integer, falls back to 4 (threads) / 4 (tb)"""
import glob, json, statistics as st, sys

what = sys.argv[1] if len(sys.argv) > 1 else "threads"

def mean_decode(rec):
    v = [r["decode_tps"] for r in rec.get("decode_runs", []) if r.get("decode_tps")]
    return st.mean(v) if v else None

if what == "threads":
    best, bestv = 4, -1
    for f in sorted(glob.glob("results/tune_C*.json")):
        rec = json.load(open(f))
        m = mean_decode(rec)
        if m and m > bestv:
            best, bestv = rec["threads"], m
    print(best)
elif what == "tb":
    best, bestv = 4, -1
    for f in sorted(glob.glob("results/tune_D*.json")):
        rec = json.load(open(f))
        m = mean_decode(rec)
        if m and m > bestv:
            best, bestv = rec["tb"], m
    print(best)
elif what == "ub":
    best, bestv = 0, -1
    for f in sorted(glob.glob("results/tune_E*.json")):
        rec = json.load(open(f))
        v = [r["prompt_tps"] for r in rec.get("prefill_runs", []) if r.get("prompt_tps")]
        m = st.mean(v) if v else None
        if m and m > bestv:
            best, bestv = rec["ub"], m
    print(best)
else:
    print("4")
