#!/usr/bin/env python3
"""Phase 5 llama.cpp/GGUF arm. Host CPU only; pp512/tg128, threads=8."""
import hashlib, json, os, re, subprocess, time

WORK = "/work"; OUT = f"{WORK}/gguf"; RES = f"{WORK}/results/phase5-llama.json"
BIN = f"{WORK}/llama.cpp/build/bin"
PROMPTS = [
    "What is the capital of France? Answer in one sentence.",
    "Explain what a KV cache is in two sentences.",
    "Write a haiku about autumn leaves.",
    "What is 17 + 25? Show the answer only.",
    "Translate 'good morning' into Japanese.",
    "List three primary colors.",
    "Who wrote Romeo and Juliet?",
    "Give one tip for saving battery on a phone.",
]
MATRIX = [
    ("Qwen/Qwen3-0.6B", "qwen3-0_6b", ["F16", "Q8_0", "Q4_K_M", "Q4_0"]),
    ("openbmb/MiniCPM5-1B", "minicpm5-1b", ["F16", "Q8_0", "Q4_K_M", "Q4_0"]),
    ("openbmb/MiniCPM5-2B", "minicpm5-2b", ["Q8_0", "Q4_K_M"]),
]
results = {"arms": []}
if os.path.exists(RES):
    results = json.load(open(RES))

def save():
    os.makedirs(os.path.dirname(RES), exist_ok=True)
    json.dump(results, open(RES, "w"), indent=1, ensure_ascii=False)

def sh(cmd, timeout=3600):
    t0 = time.time()
    p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return p.returncode, p.stdout + p.stderr, time.time() - t0

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def main():
    os.makedirs(OUT, exist_ok=True)
    rc, log, _ = sh(f"cd {WORK}/llama.cpp && git log --oneline -1")
    results["llama_cpp_commit"] = log.strip()
    save()
    for model_id, tag, quants in MATRIX:
        src = f"{WORK}/hf-src/{tag}"
        if not os.path.exists(src):
            from huggingface_hub import snapshot_download
            snapshot_download(model_id, local_dir=src)
        f16 = f"{OUT}/{tag}-F16.gguf"
        if not os.path.exists(f16):
            rc, log, dt = sh(f"{WORK}/venvA/bin/python {WORK}/llama.cpp/convert_hf_to_gguf.py "
                             f"{src} --outfile {f16} --outtype f16", timeout=1800)
            open(f"{WORK}/logs/gguf-convert-{tag}.log", "w").write(log[-20000:])
            if rc != 0:
                results["arms"].append({"key": f"{tag}|convert", "status": "failed",
                                        "error": log[-1500:]})
                save(); continue
        for q in quants:
            key = f"{tag}|{q}"
            if any(a.get("key") == key and a.get("status") == "done" for a in results["arms"]):
                continue
            arm = {"key": key, "model": model_id, "quant": q, "kind": "self",
                   "status": "running"}
            results["arms"] = [a for a in results["arms"] if a.get("key") != key] + [arm]
            save()
            try:
                path = f16 if q == "F16" else f"{OUT}/{tag}-{q}.gguf"
                if q != "F16" and not os.path.exists(path):
                    rc, log, dt = sh(f"{BIN}/llama-quantize {f16} {path} {q}", timeout=1800)
                    if rc != 0:
                        raise RuntimeError(log[-1500:])
                arm["file_bytes"] = os.path.getsize(path)
                arm["sha256"] = sha256(path)
                rc, log, dt = sh(f"/usr/bin/time -v {BIN}/llama-bench -m {path} "
                                 f"-p 512 -n 128 -t 8 -r 3 -o json", timeout=1800)
                open(f"{WORK}/logs/llama-bench-{tag}-{q}.log", "w").write(log[-20000:])
                bench = {}
                m = re.search(r"\[\s*\{.*\}\s*\]", log, re.S)
                if m:
                    for row in json.loads(m.group(0)):
                        bench[f"pp{row.get('n_prompt')}_tg{row.get('n_gen')}"] = {
                            "avg_ts": row.get("avg_ts"), "stddev_ts": row.get("stddev_ts")}
                rss = re.findall(r"Maximum resident set size \(kbytes\): (\d+)", log)
                arm["benchmark"] = {"rc": rc, "rows": bench,
                                    "peak_rss_kb": int(rss[-1]) if rss else None,
                                    "conditions": "llama-bench pp512/tg128 threads=8 reps=3 host CPU"}
                outs = []
                for prompt in PROMPTS:
                    rc, log, dt = sh(
                        f"{BIN}/llama-cli -m {path} -t 8 -c 2048 --temp 0 -n 32 "
                        f"--no-display-prompt -p {json.dumps(prompt)} 2>/dev/null", timeout=600)
                    outs.append(log.strip()[-2000:])
                arm["outputs_raw"] = outs
                arm["status"] = "done"
            except Exception as e:
                arm["status"] = "failed"; arm["error"] = str(e)[-1500:]
            save()
            print("ARM", key, arm["status"], arm.get("file_bytes"), flush=True)
    print("PHASE5_LLAMA_DONE", flush=True)

if __name__ == "__main__":
    main()
