"""Phase 7: locate the dominant source of MobileLLM-R1-950M 8da4w loss.

Fake-quant simulation on the HF model (no ET export): weight 4-bit
groupwise symmetric scale-only with torchao's own HQQ scale search
(_choose_qparams_and_quantize_scale_only_hqq, qmin=-8, qmax=7) -- the
same algorithm ET 1.6's llama quantize path uses for both linear layers
(Int8DynamicActivationIntxWeightConfig, intx_choose_qparams_algorithm=
"hqq_scale_only") and the embedding (EmbeddingQuantHandler ->
IntxWeightOnlyConfig, same algorithm; embedding_quantize "4,32").
Optional activation fake-quant: dynamic per-token symmetric int8 on
every transformer Linear input (lm_head excluded, matching the default
8da4w output path), scale = max_abs/127, clamp [-128, 127].

Experiments per model (bench/prompts.jsonl, teacher forcing, HF fp32
reference, same harness definitions as bench/accuracy.py):
  full weight-only g32/g128, full + activation, activation-only,
  only-one-class-quantized (embedding tied/input-only/head-only,
  attention, MLP, and q/k/v/o/gate/up/down separately),
  leave-one-class-fp32, per-layer-block linear quantization,
  weight quantization-error stats, activation outlier stats.

Weights are restored from the safetensors file (mmap) between groups,
so peak RAM is one fp32 model + transient per-tensor copies. Results
are checkpointed to --out after every evaluation.

Usage:
  python bench/r1_quant_sensitivity.py --model r1 \
      --out /tmp/phase7_r1.json
  python bench/r1_quant_sensitivity.py --model qwen3 \
      --out /tmp/phase7_qwen3.json
"""
import argparse, gc, json, math, os, re, sys, time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
ROOT = Path(__file__).parent.parent

MODELS = {
    "r1": ("facebook/MobileLLM-R1-950M", ROOT / "models/hf/MobileLLM-R1-950M"),
    "qwen3": ("Qwen/Qwen3-0.6B", None),  # resolved from local HF cache
}

LAYER_RE = re.compile(r"layers\.(\d+)\.")
CLASS_PATTERNS = {
    "embedding": lambda n: n.endswith("embed_tokens.weight"),
    "attn_q": lambda n: ".self_attn.q_proj.weight" in n,
    "attn_k": lambda n: ".self_attn.k_proj.weight" in n,
    "attn_v": lambda n: ".self_attn.v_proj.weight" in n,
    "attn_o": lambda n: ".self_attn.o_proj.weight" in n,
    "mlp_gate": lambda n: ".gate_proj.weight" in n,
    "mlp_up": lambda n: ".up_proj.weight" in n,
    "mlp_down": lambda n: ".down_proj.weight" in n,
}
CLASS_PATTERNS["attention"] = lambda n: any(
    p in n for p in (".q_proj.", ".k_proj.", ".v_proj.", ".o_proj."))
CLASS_PATTERNS["mlp"] = lambda n: any(
    p in n for p in (".gate_proj.", ".up_proj.", ".down_proj."))


def fake_quant_chunk(c, group_size):
    """torchao HQQ scale-only int4 fake-quant of one row chunk."""
    from torchao.quantization.quant_primitives import (
        _choose_qparams_and_quantize_scale_only_hqq)
    q, scale = _choose_qparams_and_quantize_scale_only_hqq(
        c, [1, group_size], -8, 7)
    dq = q.float() * scale.float().repeat_interleave(group_size, dim=1)
    del q, scale
    return dq


def trim():
    gc.collect()
    try:
        import ctypes
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass


def act_fake_quant(x):
    """Dynamic per-token symmetric int8 fake-quant (last dim = channel)."""
    import torch
    scale = (x.float().abs().amax(dim=-1, keepdim=True) / 127.0).clamp_min(1e-12)
    q = (x.float() / scale).round().clamp(-128, 127)
    return (q * scale).to(x.dtype)


class Experiment:
    def __init__(self, model_key, prompts_path):
        import torch
        from safetensors import safe_open
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        torch.set_num_threads(4)
        self.model_id, local = MODELS[model_key]
        if local is None:
            from huggingface_hub import snapshot_download
            local = Path(snapshot_download(self.model_id, local_files_only=True))
        self.local = local
        tok = AutoTokenizer.from_pretrained(str(local))
        prompts = [json.loads(l) for l in open(prompts_path) if l.strip()]
        self.seqs = [tok(p["text"])["input_ids"] for p in prompts]
        self.n_prompts = len(prompts)
        self.model = AutoModelForCausalLM.from_pretrained(
            str(local), dtype=torch.float32, trust_remote_code=True)
        self.model.eval()
        self.params = dict(self.model.named_parameters())
        self.sf = safe_open(str(local / "model.safetensors"), framework="pt")
        self.sf_keys = set(self.sf.keys())
        self.emb_name = next(n for n in self.params
                             if n.endswith("embed_tokens.weight"))
        self.n_layers = 1 + max(
            int(LAYER_RE.search(n).group(1)) for n in self.params
            if LAYER_RE.search(n))
        self.ref_logits = None
        self.quant_err = {}  # (class, group) -> aggregated stats
        print(f"{self.model_id}: {self.n_layers} layers, emb={self.emb_name}, "
              f"tied={self.model.lm_head.weight is self.params[self.emb_name]}",
              file=sys.stderr, flush=True)

    def original(self, name):
        return self.sf.get_tensor(name).float()

    def original_rows(self, name, lo, hi):
        return self.sf.get_slice(name)[lo:hi].float()

    def names_for(self, classes, layer_range=None):
        out = []
        for n in self.params:
            if n not in self.sf_keys:
                continue
            if not any(CLASS_PATTERNS[c](n) for c in classes):
                continue
            if layer_range is not None:
                m = LAYER_RE.search(n)
                if not m or not (layer_range[0] <= int(m.group(1)) < layer_range[1]):
                    continue
            out.append(n)
        return out

    def apply_quant(self, classes, group_size, layer_range=None,
                    emb_group=32):
        """Fake-quantize selected classes in place. Returns names touched."""
        torch = self.torch
        names = self.names_for(classes, layer_range)
        agg = {}
        with torch.no_grad():
            for n in names:
                g = emb_group if CLASS_PATTERNS["embedding"](n) else group_size
                cls = next(c for c in CLASS_PATTERNS
                           if c not in ("attention", "mlp")
                           and CLASS_PATTERNS[c](n))
                a = agg.setdefault((cls, g), {"params": 0, "err2": 0.0,
                                              "w2": 0.0, "max_abs_err": 0.0})
                rows = self.params[n].shape[0]
                for lo in range(0, rows, 1024):
                    hi = min(lo + 1024, rows)
                    orig = self.original_rows(n, lo, hi).contiguous()
                    dq = fake_quant_chunk(orig, g)
                    self.params[n].data[lo:hi].copy_(dq)
                    a["params"] += orig.numel()
                    a["err2"] += float(((orig - dq) ** 2).sum())
                    a["w2"] += float((orig ** 2).sum())
                    a["max_abs_err"] = max(
                        a["max_abs_err"], float((orig - dq).abs().max()))
                    del orig, dq
        for (cls, g), a in agg.items():
            key = f"{cls}_g{g}"
            if self.quant_err.get(key, {}).get("params", 0) >= a["params"]:
                continue  # keep the widest (full-class) measurement
            self.quant_err[key] = {
                "params": a["params"],
                "rel_rmse": math.sqrt(a["err2"] / a["w2"]),
                "max_abs_err": a["max_abs_err"]}
        trim()
        return names

    def restore(self, names):
        torch = self.torch
        with torch.no_grad():
            for n in names:
                rows = self.params[n].shape[0]
                for lo in range(0, rows, 4096):
                    hi = min(lo + 4096, rows)
                    self.params[n].data[lo:hi].copy_(
                        self.original_rows(n, lo, hi))
        trim()

    def run_logits(self, act_quant=False):
        torch = self.torch
        handles = []
        if act_quant:
            for mod_name, mod in self.model.named_modules():
                if isinstance(mod, torch.nn.Linear) and mod_name != "lm_head":
                    handles.append(mod.register_forward_pre_hook(
                        lambda m, inp: (act_fake_quant(inp[0]),) + inp[1:]))
        out = []
        try:
            with torch.no_grad():
                for ids in self.seqs:
                    out.append(self.model(
                        input_ids=torch.tensor([ids])).logits[0].float())
        finally:
            for h in handles:
                h.remove()
        return out

    def evaluate(self, label, act_quant=False):
        torch = self.torch
        t0 = time.time()
        logits = self.run_logits(act_quant=act_quant)
        if self.ref_logits is None:
            # Keep only what comparisons need (full logits are ~190MB).
            self.ref_logits = []
            for r, ids in zip(logits, self.seqs):
                tgt = torch.tensor(ids[1:])
                self.ref_logits.append({
                    "argmax": r[:-1].argmax(-1),
                    "final": r[-1].clone(),
                    "nll": float(torch.nn.functional.cross_entropy(
                        r[:-1], tgt, reduction="sum"))})
        agree = total = 0
        cosines, ref_nll, nll, n_tok = [], 0.0, 0.0, 0
        for r, a, ids in zip(self.ref_logits, logits, self.seqs):
            agree += int((r["argmax"] == a[:-1].argmax(-1)).sum())
            total += len(ids) - 1
            cosines.append(float(torch.nn.functional.cosine_similarity(
                r["final"], a[-1], dim=0)))
            tgt = torch.tensor(ids[1:])
            ref_nll += r["nll"]
            nll += float(torch.nn.functional.cross_entropy(
                a[:-1], tgt, reduction="sum"))
            n_tok += len(ids) - 1
        del logits
        trim()
        ppl_ref, ppl = math.exp(ref_nll / n_tok), math.exp(nll / n_tok)
        res = {"label": label, "positions": total,
               "top1_agreement": agree / total,
               "logit_cosine_final_mean": sum(cosines) / len(cosines),
               "perplexity": ppl, "perplexity_reference": ppl_ref,
               "perplexity_delta_pct": 100.0 * (ppl - ppl_ref) / ppl_ref,
               "eval_seconds": round(time.time() - t0, 1)}
        print(f"{label}: ppl {ppl:.2f} ({res['perplexity_delta_pct']:+.2f}%) "
              f"top1 {res['top1_agreement']:.3f} [{res['eval_seconds']}s]",
              file=sys.stderr, flush=True)
        return res

    def weight_stats(self):
        """Per-class weight distribution stats from original weights."""
        torch = self.torch
        out = {}
        for cls in ("embedding", "attn_q", "attn_k", "attn_v", "attn_o",
                    "mlp_gate", "mlp_up", "mlp_down"):
            n = s1 = s2 = s4 = 0.0
            max_abs = 0.0
            for name in self.names_for([cls]):
                rows = self.sf.get_slice(name).get_shape()[0]
                for i in range(0, rows, 4096):
                    c = self.original_rows(
                        name, i, min(i + 4096, rows)).double()
                    n += c.numel()
                    s1 += float(c.sum()); s2 += float((c ** 2).sum())
                    s4 += float((c ** 4).sum())
                    max_abs = max(max_abs, float(c.abs().max()))
                    del c
            mean, var = s1 / n, s2 / n - (s1 / n) ** 2
            out[cls] = {"params": int(n), "std": math.sqrt(var),
                        "max_abs": max_abs,
                        "max_abs_over_std": max_abs / math.sqrt(var),
                        "kurtosis_raw_m4_over_var2": (s4 / n) / var ** 2}
            gc.collect()
        return out

    def activation_stats(self):
        """Per-Linear-input outlier stats on the reference model."""
        torch = self.torch
        stats = {}

        def make_hook(name):
            def hook(mod, inp):
                x = inp[0].float().reshape(-1, inp[0].shape[-1])
                s = stats.setdefault(name, {
                    "tokens": 0, "s1": 0.0, "s2": 0.0, "s4": 0.0,
                    "max_abs": 0.0,
                    "chan_max": torch.zeros(x.shape[1]),
                    "chan_abs_sum": torch.zeros(x.shape[1])})
                xd = x.double()
                s["tokens"] += x.shape[0]
                s["s1"] += float(xd.sum()); s["s2"] += float((xd ** 2).sum())
                s["s4"] += float((xd ** 4).sum())
                s["max_abs"] = max(s["max_abs"], float(x.abs().max()))
                s["chan_max"] = torch.maximum(s["chan_max"], x.abs().amax(0))
                s["chan_abs_sum"] += x.abs().sum(0)
            return hook

        handles = [mod.register_forward_pre_hook(make_hook(name))
                   for name, mod in self.model.named_modules()
                   if isinstance(mod, torch.nn.Linear) and name != "lm_head"]
        try:
            self.run_logits()
        finally:
            for h in handles:
                h.remove()
        rows = []
        for name, s in stats.items():
            dim = s["chan_max"].numel()
            n = s["tokens"] * dim
            mean, var = s["s1"] / n, s["s2"] / n - (s["s1"] / n) ** 2
            chan_mean_abs = s["chan_abs_sum"] / s["tokens"]
            med_chan_max = float(s["chan_max"].median())
            rows.append({
                "module": name, "dim": dim, "tokens": s["tokens"],
                "rms": math.sqrt(s["s2"] / n), "max_abs": s["max_abs"],
                "max_over_rms": s["max_abs"] / math.sqrt(s["s2"] / n),
                "kurtosis_raw_m4_over_var2": (s["s4"] / n) / var ** 2,
                "chan_max_median": med_chan_max,
                "chan_max_max": float(s["chan_max"].max()),
                "outlier_chan_frac_gt10x_median_chan_max":
                    float((s["chan_max"] > 10 * med_chan_max).float().mean()),
                "mean_abs_median_chan": float(chan_mean_abs.median())})
        return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=list(MODELS), required=True)
    ap.add_argument("--prompts", default=str(ROOT / "bench/prompts.jsonl"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--suite", choices=["full", "qwen", "down-blocks"], default="full")
    ap.add_argument("--resume", action="store_true",
                    help="skip labels already present in --out")
    args = ap.parse_args()

    exp = Experiment(args.model, args.prompts)
    out = {"model": exp.model_id, "dtype": "float32",
           "prompts": exp.n_prompts,
           "prompt_tokens_total": sum(len(s) for s in exp.seqs),
           "n_layers": exp.n_layers, "results": []}
    if args.resume and Path(args.out).exists():
        prev = json.loads(Path(args.out).read_text())
        out["results"] = prev.get("results", [])
        exp.quant_err = prev.get("weight_quant_error", {})
        for k in ("weight_stats", "activation_stats"):
            if k in prev:
                out[k] = prev[k]
    done = {r["label"] for r in out["results"]}
    print(f"resume: {sorted(done)}", file=sys.stderr, flush=True)

    def checkpoint():
        out["weight_quant_error"] = exp.quant_err
        Path(args.out).write_text(json.dumps(out, indent=2))

    def record(res):
        if res["label"] not in done:
            out["results"].append(res)
            done.add(res["label"])
        checkpoint()

    record(exp.evaluate("reference_fp32"))  # also sets reference stats
    ALL = ["embedding", "attention", "mlp"]

    for g in (32, 128):
        if {f"full_weight_only_g{g}", f"full_weight_act_g{g}"} <= done:
            continue
        names = exp.apply_quant(ALL, g)
        if f"full_weight_only_g{g}" not in done:
            record(exp.evaluate(f"full_weight_only_g{g}"))
        if f"full_weight_act_g{g}" not in done:
            record(exp.evaluate(f"full_weight_act_g{g}", act_quant=True))
        exp.restore(names)
    if "activation_only_int8" not in done:
        record(exp.evaluate("activation_only_int8", act_quant=True))

    # Only-one-class-quantized (g32; embedding always g32 as in ET config)
    for cls in ("embedding", "attention", "mlp"):
        if f"only_{cls}_g32" in done:
            continue
        names = exp.apply_quant([cls], 32)
        record(exp.evaluate(f"only_{cls}_g32"))
        exp.restore(names)
    if args.suite == "down-blocks":
        blocks = [(0, 6), (6, 12), (12, 18), (18, exp.n_layers)]
        for lo, hi in blocks:
            if f"only_mlp_down_layers_{lo}_{hi - 1}_g32" in done:
                continue
            names = exp.apply_quant(["mlp_down"], 32, layer_range=(lo, hi))
            record(exp.evaluate(f"only_mlp_down_layers_{lo}_{hi - 1}_g32"))
            exp.restore(names)
    if args.suite == "full":
        for cls in ("attn_q", "attn_k", "attn_v", "attn_o",
                    "mlp_gate", "mlp_up", "mlp_down"):
            if f"only_{cls}_g32" in done:
                continue
            names = exp.apply_quant([cls], 32)
            record(exp.evaluate(f"only_{cls}_g32"))
            exp.restore(names)
        for cls in ("attention", "mlp"):
            if f"only_{cls}_g128" in done:
                continue
            names = exp.apply_quant([cls], 128)
            record(exp.evaluate(f"only_{cls}_g128"))
            exp.restore(names)

        # Embedding input vs tied head, separated by untying in memory.
        import torch
        emb_param = exp.params[exp.emb_name]
        head_clone = torch.nn.Parameter(torch.empty_like(emb_param.data))
        exp.restore([exp.emb_name])  # ensure fp32 originals
        with torch.no_grad():
            rows = emb_param.shape[0]
            for lo in range(0, rows, 4096):
                hi = min(lo + 4096, rows)
                head_clone.data[lo:hi].copy_(
                    exp.original_rows(exp.emb_name, lo, hi))
        exp.model.lm_head.weight = head_clone
        names = exp.apply_quant(["embedding"], 32)
        record(exp.evaluate("only_embedding_input_g32_head_fp32"))
        exp.restore(names)
        with torch.no_grad():
            for lo in range(0, rows, 1024):
                hi = min(lo + 1024, rows)
                orig = exp.original_rows(exp.emb_name, lo, hi).contiguous()
                head_clone.data[lo:hi].copy_(fake_quant_chunk(orig, 32))
                del orig
        trim()
        record(exp.evaluate("only_embedding_head_g32_input_fp32"))
        exp.model.lm_head.weight = emb_param
        del head_clone
        gc.collect()

        # Leave-one-class-fp32 (everything else weight-quantized g32)
        for keep in ("embedding", "attention", "mlp"):
            if f"all_g32_except_{keep}_fp32" in done:
                continue
            classes = [c for c in ALL if c != keep]
            names = exp.apply_quant(classes, 32)
            record(exp.evaluate(f"all_g32_except_{keep}_fp32"))
            exp.restore(names)

        # Per-layer-block: linear layers of one block only, g32
        blocks = [(0, 6), (6, 12), (12, 18), (18, exp.n_layers)]
        for lo, hi in blocks:
            if f"only_linear_layers_{lo}_{hi - 1}_g32" in done:
                continue
            names = exp.apply_quant(["attention", "mlp"], 32,
                                    layer_range=(lo, hi))
            record(exp.evaluate(f"only_linear_layers_{lo}_{hi - 1}_g32"))
            exp.restore(names)

    if "weight_stats" not in out:
        out["weight_stats"] = exp.weight_stats()
        checkpoint()
    if "activation_stats" not in out:
        out["activation_stats"] = exp.activation_stats()
    checkpoint()
    print(f"wrote {args.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
