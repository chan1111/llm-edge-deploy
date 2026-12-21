"""Accuracy harness (Phase 6, workstream A).

Compares a deployed artifact against an HF reference on bench/prompts.jsonl:
- top-1 next-token agreement over all prompt positions (teacher forcing:
  artifact and reference both score the same token sequence; artifact is
  fed token-by-token with KV cache, reference in one forward)
- logit cosine / max|diff| at the final position of each prompt
- perplexity of each side on the prompt texts (next-token NLL)

Artifact kinds: et (.pte via ExecuTorch runtime), onnx (ORT, no KV cache,
full-sequence forward per prompt; positions from one forward).

Usage:
  python bench/accuracy.py --model Qwen/Qwen3-0.6B \
      --artifact models/qwen3_0_6b_xnnpack_8da4w.pte --kind et
That artifact path is the legacy Phase 0/1 file (incomplete RoPE
params: rope_theta, interleaved vs rotate_half, QK-norm order).
Phase 6 says its KV cache was the default 128; the Phase 0 JSON
conditions say max_seq 2048. Those two records disagree. The
fixed-params g128 file is
models/phase6_raw/qwen3_0_6b_xnnpack_8da4w_g128.pte.
Reference weights must already be in the local HF cache (offline).
"""
import argparse, json, math, os

os.environ.setdefault("HF_HUB_OFFLINE", "1")


def load_prompts(path):
    return [json.loads(l) for l in open(path) if l.strip()]


def reference_logits(model_id, token_seqs, dtype="float32"):
    import torch
    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(
        model_id, dtype=getattr(torch, dtype))
    model.eval()
    out = []
    with torch.no_grad():
        for ids in token_seqs:
            logits = model(input_ids=torch.tensor([ids])).logits[0]
            out.append(logits.float())
    del model
    return out


def et_logits(pte_path, token_seqs):
    import torch
    from executorch.extension.llm.custom_ops import custom_ops  # noqa: F401
    from executorch.kernels import quantized  # noqa: F401
    from executorch.runtime import Runtime
    method = Runtime.get().load_program(pte_path).load_method("forward")
    out = []
    for ids in token_seqs:
        rows = []
        for pos, tok in enumerate(ids):
            o = method.execute([torch.tensor([[tok]]),
                                torch.tensor([pos])])[0]
            rows.append((o[0, -1] if o.dim() == 3 else o.flatten()).float())
        out.append(torch.stack(rows))
    return out


def onnx_logits(onnx_path, token_seqs):
    import numpy as np
    import onnxruntime as ort
    import torch
    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    out = []
    for ids in token_seqs:
        logits = sess.run(None, {"input_ids": np.array([ids], dtype=np.int64)})[0]
        out.append(torch.tensor(logits[0]).float())
    return out


def compare(ref, art, token_seqs):
    import torch
    agree = total = 0
    cosines, max_diffs = [], []
    ref_nll = art_nll = n_tok = 0
    for r, a, ids in zip(ref, art, token_seqs):
        # position i predicts token i+1
        agree += int((r[:-1].argmax(-1) == a[:-1].argmax(-1)).sum())
        total += len(ids) - 1
        cosines.append(float(torch.nn.functional.cosine_similarity(
            r[-1], a[-1], dim=0)))
        max_diffs.append(float((r[-1] - a[-1]).abs().max()))
        tgt = torch.tensor(ids[1:])
        ref_nll += float(torch.nn.functional.cross_entropy(
            r[:-1], tgt, reduction="sum"))
        art_nll += float(torch.nn.functional.cross_entropy(
            a[:-1], tgt, reduction="sum"))
        n_tok += len(ids) - 1
    ppl_ref, ppl_art = math.exp(ref_nll / n_tok), math.exp(art_nll / n_tok)
    return {
        "positions": total,
        "top1_agreement": agree / total,
        "logit_cosine_final_mean": sum(cosines) / len(cosines),
        "logit_max_abs_diff_final_max": max(max_diffs),
        "perplexity_reference": ppl_ref,
        "perplexity_artifact": ppl_art,
        "perplexity_delta_pct": 100.0 * (ppl_art - ppl_ref) / ppl_ref,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--artifact", required=True)
    ap.add_argument("--kind", choices=["et", "onnx"], required=True)
    ap.add_argument("--prompts", default="bench/prompts.jsonl")
    ap.add_argument("--ref-dtype", default="float32")
    args = ap.parse_args()

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model)
    prompts = load_prompts(args.prompts)
    seqs = [tok(p["text"])["input_ids"] for p in prompts]
    ref = reference_logits(args.model, seqs, args.ref_dtype)
    art = (et_logits if args.kind == "et" else onnx_logits)(
        args.artifact, seqs)
    result = {"model": args.model, "artifact": args.artifact,
              "kind": args.kind, "reference": f"hf-{args.ref_dtype}",
              "prompts": len(prompts),
              "prompt_tokens_total": sum(len(s) for s in seqs),
              **compare(ref, art, seqs)}
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
