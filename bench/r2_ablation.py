"""R2 soft-cap / embedding-norm ablation (Phase 6, workstream A).

ET 1.6's llama transformer silently drops MobileLLM-R2's embedding norm
and logit soft cap at export. This bounds each dropped op's effect in
logit space by running the HF reference three ways on bench/prompts.jsonl:
full model, soft-cap removed, embedding-norm removed, both removed.
The both-removed reference is what the .pte actually computes (before
quantization), so artifact-vs-ablated residual = quantization only.

Monkeypatches the local gated modeling copy in memory only; weights and
files under models/hf/ are never modified.

Usage: python bench/r2_ablation.py [--dtype bfloat16]
"""
import argparse, json, math, os, sys

os.environ.setdefault("HF_HUB_OFFLINE", "1")
sys.path.insert(0, "models/hf/MobileLLM-R2-2.5B")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--prompts", default="bench/prompts.jsonl")
    args = ap.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model_dir = "models/hf/MobileLLM-R2-2.5B"
    tok = AutoTokenizer.from_pretrained(model_dir)
    prompts = [json.loads(l) for l in open(args.prompts) if l.strip()]
    seqs = [tok(p["text"])["input_ids"] for p in prompts]

    model = AutoModelForCausalLM.from_pretrained(
        model_dir, dtype=getattr(torch, args.dtype),
        trust_remote_code=True)
    model.eval()
    cfg = model.config
    print("config soft_cap:", getattr(cfg, "output_soft_cap_temp", None),
          "normalize_tok_embeddings:",
          getattr(cfg, "normalize_tok_embeddings", None), file=sys.stderr)

    def run_all():
        out = []
        with torch.no_grad():
            for ids in seqs:
                out.append(model(input_ids=torch.tensor([ids])).logits[0].float())
        return out

    def compare(ref, var):
        agree = total = 0
        cosines, max_diffs = [], []
        nll_r = nll_v = n = 0
        for r, v, ids in zip(ref, var, seqs):
            agree += int((r[:-1].argmax(-1) == v[:-1].argmax(-1)).sum())
            total += len(ids) - 1
            cosines.append(float(torch.nn.functional.cosine_similarity(
                r[-1], v[-1], dim=0)))
            max_diffs.append(float((r - v).abs().max()))
            tgt = torch.tensor(ids[1:])
            nll_r += float(torch.nn.functional.cross_entropy(
                r[:-1], tgt, reduction="sum"))
            nll_v += float(torch.nn.functional.cross_entropy(
                v[:-1], tgt, reduction="sum"))
            n += len(ids) - 1
        return {"top1_agreement_vs_full": agree / total,
                "logit_cosine_final_mean": sum(cosines) / len(cosines),
                "logit_max_abs_diff_max": max(max_diffs),
                "perplexity": math.exp(nll_v / n),
                "perplexity_full": math.exp(nll_r / n)}

    full = run_all()
    results = {"model": "facebook/MobileLLM-R2-2.5B", "dtype": args.dtype,
               "prompts": len(prompts),
               "prompt_tokens_total": sum(len(s) for s in seqs)}

    # Toggle via config attributes the modeling code reads, if present.
    # Fallback: report which attributes exist so the gap is documented.
    toggles = {}
    for attr in ("output_soft_cap_temp", "normalize_tok_embeddings"):
        toggles[attr] = getattr(cfg, attr, None)
    results["config_toggles_found"] = toggles

    orig_cap = getattr(cfg, "output_soft_cap_temp", None)
    orig_norm = getattr(cfg, "normalize_tok_embeddings", None)
    if orig_cap:
        cfg.output_soft_cap_temp = None
        results["no_soft_cap"] = compare(full, run_all())
        cfg.output_soft_cap_temp = orig_cap
    if orig_norm:
        # Embedding norm is a module built at init; null it in memory.
        holder = next(m for m in model.modules()
                      if getattr(m, "tok_embeddings_norm", None) is not None)
        saved_norm = holder.tok_embeddings_norm
        holder.tok_embeddings_norm = None
        results["no_embedding_norm"] = compare(full, run_all())
        if orig_cap:
            cfg.output_soft_cap_temp = None
            results["neither"] = compare(full, run_all())
            cfg.output_soft_cap_temp = orig_cap
        holder.tok_embeddings_norm = saved_norm
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
