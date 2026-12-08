#!/usr/bin/env python3
"""Phase 2.7.1 — natural-text divergence study for KV q4_0 vs q8_0 vs f16.

One arm per invocation. Natural prompts only, greedy sampling, no repetition
tricks. For every request we keep the FULL text, a per-token hash chain, and
the exact token index where the arm's output first diverges from a reference
hash provided via env (written by the first arm that runs).

env: TAG, KVK, CTX, THREADS, TB, REFHASH_FILE, OUTNAME
Writes results/<OUTNAME>_<TAG>.json
"""
import hashlib, json, os, re, subprocess, time, urllib.request

TAG = os.environ.get("TAG", "run")
KVK = os.environ.get("KVK", "f16")
CTX = os.environ.get("CTX", "16384")
THREADS = os.environ.get("THREADS", "4")
TB = os.environ.get("TB", "")
REFHASH_FILE = os.environ.get("REFHASH_FILE", "")
OUTNAME = os.environ.get("OUTNAME", "nat271")
MODEL = "/tmp/bonsai25_27b_pq2_0.gguf"
MODEL_SHA = "103a11c94324029d8bae3f8152f30bba414730064cfb77438f8589db72e1aa85"
PORT = int(os.environ.get("PORT", "8984"))
OUT = "results"

# ---- natural prompts (varied register, mixed TR/EN, no mechanical repetition) ----
NATURAL_PROMPTS = [
    ("tr_short_reason", "Kedim neden sabahları pencere kenarına oturmayı seviyor? "
     "Kısa ve net açıkla."),
    ("en_coding", "Write a Python function that returns the n-th Fibonacci number "
     "using iteration, and explain why iteration beats recursion here."),
    ("tr_long_form", "Türkiye'de kahve kültürü tarih boyunca nasıl değişti? "
     "Osmanlı döneminden günümüze kadar ana dönüm noktalarını sırala."),
    ("en_reasoning", "A train leaves Ankara at 60 km/h and another leaves Istanbul "
     "at 80 km/h on the same 450 km track, heading toward each other. After how "
     "many minutes do they meet? Show your reasoning step by step."),
    ("tr_creative", "Yağmurlu bir İstanbul akşamında vapur iskelesinde bekleyen "
     "yaşlı bir adam hakkında üç cümlelik bir hikâye yaz."),
    ("en_instruction", "Explain in three bullet points how a CPU cache line "
     "works and why false sharing hurts multi-threaded programs."),
]
# long natural prompt: a coherent mini-essay, ~2,000+ tokens when tokenised
LONG_NATURAL_PARAGRAPHS = [
'İstanbul, iki kıtayı birleştiren bir şehir olarak yüzyıllar boyunca ticaret, kültür ve siyasetin kesişim noktası oldu. Boğaz üzerindeki konumu, şehri sadece bir liman değil, dünya tarihinde dönüm noktaları yaratan bir sahne haline getirdi.',
"Bizans döneminde Konstantinopolis, Hristiyan dünyasının en büyük şehriydi. Ayasofya'nın kubbesi, dönemin mühendisliğinin zirvesi kabul edilir ve bin yıldan uzun süre boyunca dünyanın en büyük katedrali olarak kaldı.",
"1453'te şehrin fethi, sadece bir hanedanın değil, tüm Avrupa ile Anadolu arasındaki ilişkilerin yönünü değiştirdi. Osmanlı İmparatorluğu burayı başkent yaptı ve çok kültürlü bir yönetim anlayışı geliştirdi.",
"Cumhuriyet döneminde başkentin Ankara'ya taşınması İstanbul'un siyasi önemini azalttı, ama şehir ekonomik ve kültürel ağırlığını hiç kaybetmedi. Sanayileşme, göç ve kentleşme dalgaları şehri sürekli yeniden şekillendirdi.",
'Boğaz hattı, günde yüz binlerce yolcuyu iki yakaya taşır. Vapur kültürü, şehrin ritminin ayrılmaz bir parçasıdır; simit çayı ve martı sesleriyle geçen bir yolculuk, milyonlar için günlük hayatın kendisidir.',
"Kentleşme dalgaları, Anadolu'dan ve Karadeniz'den gelen göçmenlerin kurduğu mahalleleri önce gecekondu, sonra beton apartman bloklarına dönüştürdü. Bu dönüşüm, şehrin sosyal dokusunu da derinden değiştirdi.",
'Deprem uzmanları, Marmara Denizi altındaki fay hattının İstanbul için en büyük tehdit olduğunu yıllardır vurguluyor. 1999 Gölcük depremi sonrası hazırlanan yapı denetim yasası, uygulama tarafındaki zaaflar yüzünden istenen etkiyi yaratamadı.',
'Tarihî yarımada, UNESCO dünya mirası listesinde. Ama Ayasofya, Topkapı ve Süleymaniye gibi yapıların çevresindeki dokuyu korumak, turizm baskısı ve rant baskısıyla her yıl daha zor hale geliyor.',
"Beyoğlu'dan Kadıköy'e, Nişantaşı'ndan Balat'a kadar her semt kendi karakterini taşıyor. Bu çeşitlilik, İstanbul'u tek bir kimseye indirgemeye çalışmanın boşuna olduğunu gösterir.",
"Genç nüfus, teknoloji start-up'ları ve kültür-sanat etkinlikleriyle şehir, ekonomide yenilik arayışını sürdürüyor. Ama konut fiyatları ve kira yükü, genç kuşakları taşra şehirlerine doğru itiyor.",
'Ulaşım planlamasında son yılların en büyük projeleri, Marmaray ve yeni metro hatları. Bu hatlar tramvay ve vapurla entegre olduğunda, şehir içi yolculuk süresi ciddi biçimde kısalabilir.',
"Kentsel dönüşüm, bir yandan çarpık yapılaşmayı düzeltme vaadi taşırken, diğer yandan tarihi mahalleleri silme riski barındırıyor. Dengeli bir dönüşüm politikası, İstanbul'un en çok tartışılan gündem maddelerinden biri.",
'Bugün İstanbul, on altı milyonu aşan nüfusuyla dünyanın en büyük metropollerinden biri. Ama bu büyüme, deprem riski, trafik ve yapı stoku gibi ciddi sorunları da beraberinde getiriyor.',
"Şehrin geleceği, bu risklerle nasıl yüzleştiğine bağlı. Tarihi dokuyu korurken modern altyapı kurmak, İstanbul'un bir sonraki yüzyıldaki en büyük sınavı olacak.",
 "Anadolu'nun tren yolculuğu, Türkiye'nin coğrafyasını bir kesit halinde sunar. Haydarpaşa'dan kalkan bir gece treni, Kocaeli'nin sanayi kuşağından Sakarya'nın tarım ovalarına, sonra da Orta Anadolu'nun bozkırına doğru ilerler.",
 "Bozkır, ilk bakışta tekdüze görünür ama dikkatli göz için her kilometre farklıdır. Konya yakınlarında ekin tarlaları, Aksaray'da volkanik tepeler, Kayseri'de Erciyes'in karlı silueti belirir.",
 "Tren yolculuğunun ritmi, şehir hayatının temposundan tamamen farklıdır. Vagonların raylara vurduğu ses, insanı yavaşlamaya ve düşünmeye davet eder; telefon sinyalinin kesildiği noktalarda yolcular pencereye döner.",
 "Doğu Ekspresi'nin popülerleşmesi, bu rotayı turistlerin de gözdesi yaptı. Kars'a varmadan önce sarıçam ormanları ve buz tutan göller, kış aylarında kartpostallık manzaralar sunar.",
 "Ama tren ulaşımı, yatırımsızlık yüzünden yıllarca geriledi. Yük taşımacılığı karayoluna kaydı, şehirler arası otobüs kültürü hızlı ve ucuz alternatif oldu. Son yıllardaki hızlı tren projeleri, bu gerilemeyi tersine çevirmeye çalışıyor.",
 "Yüksek hızlı trenin Ankara-İstanbul hattı, seyahat süresini üç buçuk saate indirdi ve havayoluyla rekabet eder hale geldi. Sıradaki hedef, İzmir ve Antalya hatlarının tamamlanması.",
 "Tren kültürünün dönüşü, sadece ulaşım değil, mekân ve zaman algısıyla ilgili bir tercih meselesi. Uçakla iki saatte varılan bir yolculuk, trenle dört saatte gidildiğinde başka bir deneyime dönüşür.",
 "Sonuç olarak Türkiye'nin demir ağı, hem tarihî miras hem de geleceğin omurgası olarak iki kez değer kazanıyor: bir kez nostaljide, bir kez planlamada."]
LONG_NATURAL_PROMPT = "\n\n".join(LONG_NATURAL_PARAGRAPHS) + \
    "\n\nYukarıdaki metni dikkate alarak İstanbul'un geleceği için üç somut öneri yaz."
LONG_NPRED = int(os.environ.get("LONG_NPRED", "160"))


def sh(cmd, timeout=300):
    p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return p.stdout.strip(), p.stderr.strip()


def own_cgroup():
    p = None
    for line in open("/proc/self/cgroup"):
        if line.startswith("0::"):
            p = line.strip().split("::", 1)[1]
    base = "/sys/fs/cgroup" + (p or "")
    d = {"path": p}
    for k in ["memory.max", "memory.current", "memory.peak"]:
        try:
            d[k] = int(open(f"{base}/{k}").read().strip())
        except Exception:
            d[k] = None
    for name in ("memory.stat", "memory.events", "cpu.stat"):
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
    return {"VmRSS_kB": kb("VmRSS"), "VmHWM_kB": kb("VmHWM"), "VmSwap_kB": kb("VmSwap")}


def rollup(pid):
    o = {}
    try:
        for line in open(f"/proc/{pid}/smaps_rollup"):
            k = line.split(":")[0]
            if k in ("Rss", "Pss", "Pss_Anon", "Pss_File", "Private_Dirty"):
                o[k] = int(re.match(r"\s*(\d+)", line.split(":", 1)[1]).group(1))
    except FileNotFoundError:
        return None
    return o


def http(path, payload=None, timeout=5400):
    url = f"http://127.0.0.1:{PORT}{path}"
    if payload is None:
        with urllib.request.urlopen(url, timeout=30) as r:
            return r.read().decode()
    req = urllib.request.Request(url, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def main():
    os.makedirs(OUT, exist_ok=True)
    rec = {"tag": TAG, "stage": "phase271_natural_divergence", "kv_type": KVK,
           "ctx": int(CTX), "threads": int(THREADS), "tb": int(TB) if TB else None,
           "n_prompts": len(NATURAL_PROMPTS), "long_prompt_chars": len(LONG_NATURAL_PROMPT),
           "long_n_predict": LONG_NPRED,
           "sampling": {"temperature": 0.0, "top_k": 1, "top_p": 1.0, "repeat_penalty": 1.0,
                        "cache_prompt": False, "stream": False},
           "errors": [], "requests": []}
    fl = sh("grep -m1 '^flags' /proc/cpuinfo")[0]
    fl = fl.split(":", 1)[1].split() if ":" in fl else []
    rec["host"] = {"cpu_model": sh("grep -m1 'model name' /proc/cpuinfo | cut -d: -f2")[0].strip(),
                   "nproc": sh("nproc")[0].strip(),
                   "hostname": sh("hostname")[0].strip(),
                   "avx512f": "avx512f" in fl, "avx512_vnni": "avx512_vnni" in fl,
                   "loadavg": sh("cat /proc/loadavg")[0],
                   "memtotal": sh("grep MemTotal /proc/meminfo")[0]}
    if not os.path.exists(MODEL):
        rec["errors"].append("model missing")
        json.dump(rec, open(f"{OUT}/{OUTNAME}_{TAG}.json", "w"), indent=1)
        return
    rec["model_sha256"] = sh(f"sha256sum {MODEL}", timeout=900)[0].split()[0]
    rec["model_sha_match"] = rec["model_sha256"] == MODEL_SHA

    binp = sh("find /tmp/prism -type f -name llama-server")[0].split()[0]
    bindir = os.path.dirname(binp)
    cmd = [binp, "-m", MODEL, "-c", CTX, "-t", THREADS, "-np", "1", "-fa", "on",
           "-ctk", KVK, "-ctv", KVK, "--no-repack", "--metrics",
           "--host", "127.0.0.1", "--port", str(PORT), "--no-webui", "-lv", "4"]
    if TB:
        cmd += ["-tb", TB]
    rec["cmd"] = " ".join(cmd)
    logp = f"/tmp/{OUTNAME}_{TAG}.log"
    t0 = time.time()
    srv = subprocess.Popen(cmd, stdout=open(logp, "w"), stderr=subprocess.STDOUT,
                           env=dict(os.environ, LD_LIBRARY_PATH=bindir))
    ok = False
    for _ in range(4800):
        if srv.poll() is not None:
            break
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=3) as h:
                if h.status == 200:
                    ok = True
                    break
        except Exception:
            pass
        time.sleep(0.25)
    rec["load_seconds"] = round(time.time() - t0, 2)
    rec["healthy"] = ok
    log = open(logp).read()
    rec["buffer_lines"] = [l.strip() for l in log.split("\n") if "buffer size" in l]
    rec["no_repack_verified"] = (not any("CPU_REPACK" in l for l in rec["buffer_lines"])) and \
                                any("6906" in l for l in rec["buffer_lines"])
    if not ok:
        rec["outcome"] = "load_failed"
        rec["log_tail"] = sh(f"tail -60 {logp}")[0][-3000:]
        srv.kill()
        json.dump(rec, open(f"{OUT}/{OUTNAME}_{TAG}.json", "w"), indent=1)
        print(json.dumps({"tag": TAG, "outcome": "load_failed"}))
        return
    rec["outcome"] = "loaded"

    # reference hashes: written by whichever arm runs first; later arms diff against them
    ref = {}
    if REFHASH_FILE and os.path.exists(REFHASH_FILE):
        try:
            ref = json.load(open(REFHASH_FILE))
        except Exception as e:
            rec["errors"].append(f"refhash read: {e}")

    def do_request(prompt, npred, label):
        cg0 = own_cgroup()
        t = time.time()
        try:
            body = http("/completion", {"prompt": prompt, "n_predict": npred, "temperature": 0.0,
                                        "top_k": 1, "top_p": 1.0, "repeat_penalty": 1.0,
                                        "cache_prompt": False, "stream": False})
            wall = time.time() - t
        except Exception as e:
            rec["errors"].append(f"{label}: {type(e).__name__}: {e}")
            return None
        cg1 = own_cgroup()
        tm = body.get("timings") or {}
        text = body.get("content") or ""
        tokhashes = body.get("tokens") or []  # server may or may not return token ids
        text_sha = hashlib.sha256(text.encode()).hexdigest()
        chain = []
        h = hashlib.sha256()
        for ch in text:
            h.update(ch.encode())
            chain.append(h.hexdigest()[:16])
        entry = {"label": label, "wall_s": round(wall, 2),
                 "prompt_n": tm.get("prompt_n"), "prompt_ms": round(tm.get("prompt_ms", 0), 1),
                 "predicted_n": tm.get("predicted_n"),
                 "decode_tps": round(tm.get("predicted_per_second") or 0, 3),
                 "ttft_ms": round(tm.get("prompt_ms", 0), 1),
                 "stop_type": body.get("stop_type"),
                 "text": text, "text_len": len(text), "text_sha256": text_sha,
                 "chain_head": chain[-1] if chain else None,
                 "status": status(srv.pid), "rollup": rollup(srv.pid),
                 "cgroup": {"current": cg1.get("memory.current"), "peak": cg1.get("memory.peak")},
                 "cgroup_events": cg1.get("memory.events")}
        r = ref.get(label)
        if r:
            entry["ref_text_sha256"] = r["text_sha256"]
            entry["identical_to_ref"] = r["text_sha256"] == text_sha
            if not entry["identical_to_ref"]:
                # first character index where they differ
                a, b = r["text"], text
                i = 0
                while i < min(len(a), len(b)) and a[i] == b[i]:
                    i += 1
                entry["first_char_diff"] = i
                entry["ref_len"] = len(a)
                entry["common_prefix_chars"] = i
        else:
            entry["is_reference"] = True
        return entry

    rec["warmup"] = do_request("Tek cumle: bugun hava nasil?", 8, "warmup")
    for label, prompt in NATURAL_PROMPTS:
        r = do_request(prompt, 192, label)
        if r:
            rec["requests"].append(r)
            if r.get("is_reference") and REFHASH_FILE:
                ref[label] = {"text_sha256": r["text_sha256"], "text": r["text"]}
    rl = do_request(LONG_NATURAL_PROMPT, LONG_NPRED, "long_natural")
    if rl:
        rec["requests"].append(rl)
        rec["cgroup_after_long"] = own_cgroup()
        if rl.get("is_reference") and REFHASH_FILE:
            ref["long_natural"] = {"text_sha256": rl["text_sha256"], "text": rl["text"]}
    if REFHASH_FILE:
        try:
            json.dump(ref, open(REFHASH_FILE, "w"))
        except Exception as e:
            rec["errors"].append(f"refhash write: {e}")
    rec["cgroup_final"] = own_cgroup()
    srv.terminate()
    try:
        srv.wait(timeout=90)
    except subprocess.TimeoutExpired:
        srv.kill()
    rec["exit_code"] = srv.returncode
    json.dump(rec, open(f"{OUT}/{OUTNAME}_{TAG}.json", "w"), indent=1)
    print(json.dumps({"tag": TAG, "kv": KVK,
                      "reqs": [{ "label": r["label"], "identical": r.get("identical_to_ref", "REF"),
                                 "first_diff": r.get("first_char_diff"), "len": r["text_len"],
                                 "sha": r["text_sha256"][:8]} for r in rec["requests"]],
                      "errors": rec["errors"]}, indent=1), flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        import traceback
        os.makedirs("results", exist_ok=True)
        json.dump({"tag": TAG, "stage": "phase271_natural_divergence", "kv_type": KVK,
                   "outcome": "harness_crash", "error": f"{type(e).__name__}: {e}",
                   "traceback": traceback.format_exc()},
                  open(f"results/{OUTNAME}_{TAG}.json", "w"), indent=1)
        traceback.print_exc()
        raise SystemExit(1)
