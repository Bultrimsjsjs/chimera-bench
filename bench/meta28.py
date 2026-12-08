#!/usr/bin/env python3
"""Phase 2.8 step 1 — read GGUF metadata + special tokens from the cached model.

Reads only the GGUF header/key-value section (never rewrites anything).
Uses the gguf Python package if present, else a minimal self-contained parser.
Writes results/phase28/gguf_metadata.json
"""
import json, os, struct, sys

MODEL = "/tmp/bonsai25_27b_pq2_0.gguf"
OUT = "results/phase28/gguf_metadata.json"
os.makedirs("results/phase28", exist_ok=True)
rec = {"stage": "phase28_gguf_metadata", "model": MODEL, "mode": None, "metadata": {},
       "special_tokens": {}, "errors": []}

# ---------- try gguf package ----------
def via_gguf_pkg():
    import gguf
    reader = gguf.GGUFReader(MODEL)
    meta = {}
    for field in reader.fields.values():
        try:
            key = field.name
            val = field.contents()
        except Exception:
            continue
        if isinstance(val, bytes):
            try:
                val = val.decode("utf-8", "replace")
            except Exception:
                pass
        if isinstance(val, list):
            flat = []
            for v in val:
                if isinstance(v, bytes):
                    v = v.decode("utf-8", "replace")
                if isinstance(v, (int, float, str, bool)) or v is None:
                    if len(flat) < 60:
                        flat.append(v)
                elif len(flat) < 60:
                    flat.append(str(v)[:60])
            val = flat
        meta[key] = val
    return meta

# ---------- minimal parser (header kv section only) ----------
def via_minimal():
    TYPE_MAP = {0: "u8", 1: "i8", 2: "u16", 3: "i16", 4: "u32", 5: "i32",
                6: "f32", 7: "bool", 8: "string", 9: "array", 10: "u64", 11: "i64", 12: "f64"}
    fmt = {"u8": "<B", "i8": "<b", "u16": "<H", "i16": "<h", "u32": "<I", "i32": "<i",
           "u64": "<Q", "i64": "<q", "f32": "<f", "f64": "<d", "bool": "<B"}
    f = open(MODEL, "rb")
    magic = f.read(4)
    if magic not in (b"GGUF",):
        raise SystemExit(f"not a GGUF file: {magic!r}")
    # GGUF header after magic: u32 version, u64 n_tensors, u64 n_kv  (20 bytes)
    version, n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))
    def r_str():
        (n,) = struct.unpack("<Q", f.read(8))
        return f.read(n).decode("utf-8", "replace")
    KEEP = 512  # store at most this many array items, count the rest

    def r_val(t, depth=0):
        if depth > 6:
            raise ValueError("array nesting too deep")
        if t == 8:
            return r_str()
        if t == 9:
            (et, n) = struct.unpack("<IQ", f.read(12))
            keep = min(n, KEEP)
            arr = []
            for i in range(n):
                v = r_val(et, depth + 1)
                if i < keep:
                    arr.append(v)
            if n > KEEP:
                arr.append(f"<{n - KEEP} more items truncated>")
            return arr
        pk = fmt[TYPE_MAP[t]]
        (v,) = struct.unpack(pk, f.read(struct.calcsize(pk)))
        return bool(v) if t == 7 else v
    meta = {"_gguf_version": version, "_n_tensors": n_tensors}
    for _ in range(n_kv):
        k = r_str()
        (t,) = struct.unpack("<I", f.read(4))
        try:
            v = r_val(t)
        except Exception as e:
            meta[k] = f"<unreadable: {e}>"
            break
        meta[k] = v
    return meta

meta = None
try:
    meta = via_gguf_pkg()
    rec["mode"] = "gguf package"
except Exception as e:
    rec["errors"].append(f"gguf package: {type(e).__name__}: {e}")
    try:
        meta = via_minimal()
        rec["mode"] = "minimal parser"
    except Exception as e2:
        rec["errors"].append(f"minimal parser: {type(e).__name__}: {e2}")

if meta:
    # tokenizer.ggml.tokens is ~150k strings; keep the size and a sample only
    t = meta.get("tokenizer.ggml.tokens")
    if isinstance(t, list) and len(t) > 600:
        meta["tokenizer.ggml.tokens"] = [f"<{len(t)} tokens, first 40 below>"] + t[:40]
    rec["metadata"] = meta
    # pull special tokens / template keys to the top
    interesting = {}
    for k, v in meta.items():
        lk = k.lower()
        if any(s in lk for s in ("chat", "template", "eos", "bos", "eot", "turn", "sep",
                                  "special", "add_bos", "add_eos", "vocab_size", "n_ctx_train",
                                  "general.architecture", "general.name", "general.finetune",
                                  "general.organization", "general.url", "general.license")):
            interesting[k] = v
    rec["special_tokens_interesting"] = interesting
json.dump(rec, open(OUT, "w"), indent=1, ensure_ascii=False)
print(json.dumps({"mode": rec["mode"], "errors": rec["errors"],
                  "n_meta_keys": len(rec["metadata"]),
                  "interesting": rec.get("special_tokens_interesting")}, indent=1, ensure_ascii=False)[:4000])
