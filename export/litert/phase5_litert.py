#!/usr/bin/env python3
"""Phase 5 Arm A: LiteRT-LM export sweep + benchmark + accuracy.

Runs on the RunPod host (x86 CPU). Numbers are host-CPU numbers,
not phone numbers. Thinking disabled, greedy decoding, fixed prompts.
"""
import json, os, re, subprocess, sys, time, traceback

WORK = "/work"
OUT = f"{WORK}/out"
RES = f"{WORK}/results/phase5-litert.json"
VENV = f"{WORK}/venvA/bin"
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
# (model_id, tag, recipes, kind)
MATRIX = [
    ("Qwen/Qwen3-0.6B", "qwen3-0_6b",
     ["none", "dynamic_wi8_afp32", "dynamic_wi4b32_afp32", "weight_only_wi8_afp32"], "self"),
    ("openbmb/MiniCPM5-1B", "minicpm5-1b",
     ["none", "dynamic_wi8_afp32", "dynamic_wi4b32_afp32", "weight_only_wi8_afp32"], "self"),
    ("openbmb/MiniCPM5-2B", "minicpm5-2b",
     ["dynamic_wi8_afp32", "dynamic_wi4b32_afp32"], "self"),
]
PRECONVERTED = [
    ("Qwen/Qwen3.5-0.8B", "qwen3_5-0_8b", "litert-community/Qwen3.5-0.8B",
     "Qwen3.5-0.8B_dynamic_wi8_afp32.litertlm", "dynamic_wi8_afp32 (per filename)"),
    ("LiquidAI/LFM3-1.7B", "lfm3-1_7b", "litert-community/LFM3-1.7B-LiteRT",
     "LFM3-1.7B_mixed_int4_ekv2048.litertlm", "mixed_int4 ekv2048 (per filename)"),
    ("Qwen/Qwen3-0.6B", "qwen3-0_6b-official", "litert-community/Qwen3-0.6B",
     "Qwen3-0.6B.litertlm", "dynamic INT8 (per model card)"),
]

results = {"host": {}, "versions": {}, "arms": [], "hf_reference": {}}
if os.path.exists(RES):
    results = json.load(open(RES))

def save():
    os.makedirs(os.path.dirname(RES), exist_ok=True)
    json.dump(results, open(RES, "w"), indent=1, ensure_ascii=False)

def sh(cmd, timeout=3600):
    t0 = time.time()
    p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return p.returncode, p.stdout + p.stderr, time.time() - t0

def export_model(model_id, tag, recipe):
    outdir = f"{OUT}/{tag}-{recipe}"
    os.makedirs(outdir, exist_ok=True)
    existing = [f for f in os.listdir(outdir) if f.endswith(".litertlm")]
    if existing:
        return os.path.join(outdir, existing[0]), 0.0, "cached"
    rec = "" if recipe == "none" else f"--quantization_recipe={recipe}"
    if recipe == "none":
        rec = "--quantization_recipe="
    cmd = (f"{VENV}/litert-torch export_hf --model={model_id} --output_dir={outdir} {rec} "
           f"--cache_length=2048 --prefill_lengths=128,256 --bundle_litert_lm=true")
    rc, log, dt = sh(cmd, timeout=2700)
    open(f"{WORK}/logs/export-{tag}-{recipe}.log", "w").write(log[-20000:])
    files = [f for f in os.listdir(outdir) if f.endswith(".litertlm")]
    if rc != 0 or not files:
        raise RuntimeError(f"export rc={rc} files={files} tail={log[-1500:]}")
    return os.path.join(outdir, files[0]), dt, "exported"

def benchmark(path):
    cmd = (f"/usr/bin/time -v {VENV}/litert-lm benchmark {path} --backend cpu "
           f"--prefill-tokens 256 --decode-tokens 128 --runs 3 "
           f"--max-num-tokens 2048 --cpu-thread-count 8 --cache no")
    rc, log, dt = sh(cmd, timeout=1800)
    open(f"{WORK}/logs/bench-{os.path.basename(os.path.dirname(path))}.log", "w").write(log[-20000:])
    info = {"rc": rc, "wall_s": round(dt, 1), "raw_tail": log[-3000:]}
    for key, pat in [
        ("prefill_tok_s", r"[Pp]refill[^0-9]*([0-9.]+)\s*(?:tokens/s|tok/s)"),
        ("decode_tok_s", r"[Dd]ecode[^0-9]*([0-9.]+)\s*(?:tokens/s|tok/s)"),
        ("ttft_s", r"(?:TTFT|[Tt]ime to first token)[^0-9]*([0-9.]+)\s*s"),
        ("peak_rss_kb", r"Maximum resident set size \(kbytes\): (\d+)"),
    ]:
        m = re.findall(pat, log)
        if m:
            info[key] = float(m[-1])
    return info

def generate_litert(path):
    import litert_lm
    outs = []
    for prompt in PROMPTS:
        engine = litert_lm.Engine(path, backend=litert_lm.Backend.CPU(thread_count=8),
                                   max_num_tokens=2048)
        try:
            conv = engine.create_conversation(
                thinking_config=litert_lm.ThinkingConfig(enable_thinking=False),
                sampler_config=litert_lm.SamplerConfig(top_k=1, temperature=0.0),
                max_output_tokens=32)
            msg = conv.send_message(prompt)
            text = ""
            content = msg.content if hasattr(msg, "content") else msg.get("content")
            if isinstance(content, str):
                text = content
            elif content:
                for part in content:
                    if isinstance(part, dict):
                        text += part.get("text", "")
                    else:
                        text += getattr(part, "text", "") or ""
            outs.append(text.strip())
        finally:
            try: engine.close()
            except Exception: pass
    return outs

def hf_reference(model_id):
    if model_id in results["hf_reference"]:
        return results["hf_reference"][model_id]
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16)
    model.eval()
    outs = []
    for prompt in PROMPTS:
        try:
            text = tok.apply_chat_template(
                [{"role": "user", "content": prompt}], tokenize=False,
                add_generation_prompt=True, enable_thinking=False)
        except Exception:
            text = tok.apply_chat_template(
                [{"role": "user", "content": prompt}], tokenize=False,
                add_generation_prompt=True)
        ids = tok(text, return_tensors="pt")
        with torch.no_grad():
            gen = model.generate(**ids, max_new_tokens=32, do_sample=False,
                                 pad_token_id=tok.eos_token_id if isinstance(tok.eos_token_id, int) else None)
        outs.append(tok.decode(gen[0][ids["input_ids"].shape[1]:],
                               skip_special_tokens=True).strip())
    results["hf_reference"][model_id] = outs
    save()
    del model
    return outs

def score(outs, ref):
    exact = sum(1 for a, b in zip(outs, ref) if a == b)
    prefix = 0
    for a, b in zip(outs, ref):
        aw, bw = a.split(), b.split()
        n = 0
        for x, y in zip(aw, bw):
            if x != y: break
            n += 1
        prefix += n / max(1, min(len(aw), len(bw)))
    return {"exact_match": f"{exact}/{len(ref)}",
            "mean_word_prefix_ratio": round(prefix / max(1, len(ref)), 3)}

def run_arm(model_id, tag, recipe, kind, path=None, source=None):
    key = f"{tag}|{recipe}|{kind}"
    if any(a.get("key") == key and a.get("status") == "done" for a in results["arms"]):
        print("skip done", key, flush=True); return
    arm = {"key": key, "model": model_id, "tag": tag, "recipe": recipe, "kind": kind,
           "source": source, "status": "running"}
    results["arms"] = [a for a in results["arms"] if a.get("key") != key] + [arm]
    save()
    try:
        if path is None:
            path, dt, how = export_model(model_id, tag, recipe)
            arm["export_seconds"] = round(dt, 1); arm["export_how"] = how
        arm["artifact"] = os.path.basename(path)
        arm["file_bytes"] = os.path.getsize(path)
        arm["benchmark"] = benchmark(path)
        outs = generate_litert(path)
        arm["outputs"] = outs
        arm["accuracy_vs_hf_bf16"] = score(outs, hf_reference(model_id))
        arm["status"] = "done"
    except Exception as e:
        arm["status"] = "failed"
        arm["error"] = f"{type(e).__name__}: {e}"[-2000:]
        traceback.print_exc()
    save()
    print("ARM", key, arm["status"], arm.get("file_bytes"), flush=True)

def main():
    import platform
    results["host"] = {"platform": platform.platform(), "cpu_count": os.cpu_count(),
                       "note": "RunPod host x86 CPU, benchmark threads=8; not phone numbers"}
    rc, log, _ = sh(f"{VENV}/pip list 2>/dev/null | grep -iE 'litert|torch|transformers|ai-edge'")
    results["versions"] = dict(re.findall(r"^(\S+)\s+(\S+)$", log, re.M))
    save()
    for model_id, tag, recipes, kind in MATRIX:
        for recipe in recipes:
            run_arm(model_id, tag, recipe, kind)
    from huggingface_hub import hf_hub_download
    for model_id, tag, repo, fname, quant in PRECONVERTED:
        try:
            path = hf_hub_download(repo, fname, local_dir=f"{OUT}/preconverted-{tag}")
        except Exception as e:
            results["arms"].append({"key": f"{tag}|preconverted", "model": model_id,
                                    "kind": "preconverted", "status": "failed",
                                    "error": str(e)[-1000:], "source": f"{repo}/{fname}"})
            save(); continue
        run_arm(model_id, tag, quant, "preconverted", path=path, source=f"{repo}/{fname}")
    print("PHASE5_LITERT_DONE", flush=True)

if __name__ == "__main__":
    main()
