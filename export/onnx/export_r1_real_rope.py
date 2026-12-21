"""ONNX export adaptation for MobileLLM-R1-950M.

Unmodified Hugging Face modeling does not export. The dynamo exporter
fails on ``aten.unsqueeze`` of the complex RoPE table (``freqs_cis``,
built with ``torch.polar`` and applied via ``torch.view_as_complex``):
ONNX has no complex tensor type. The legacy exporter fails separately.
That failure is still the result for unmodified modeling. See
docs/ERRATA.md (E3).

This script rewrites that rotation in real arithmetic so the exporter
has something it can lower. For an interleaved pair (x0, x1) and angle
a, multiplication by exp(i*a) is

    (x0*cos(a) - x1*sin(a),  x0*sin(a) + x1*cos(a))

which is the same rotation, not a quantized approximation. It is applied
as a monkeypatch on the installed transformers module (no upstream file
and no file under models/hf/ is modified; weights are read-only):

  1. Llama4TextRotaryEmbedding.forward returns a real tensor of shape
     [batch, seq, head_dim/2, 2] holding (cos, sin) * attention_scaling
     instead of the complex64 freqs_cis [batch, seq, head_dim/2].
     (A stacked tensor, not a tuple, because the attention code calls
     position_embeddings.to(device).)
  2. apply_rotary_emb consumes that tensor with the identity above.

The exported graph is fp32, eager attention, no KV cache. It is a
lowered graph, not a deployable substitute for the ExecuTorch 8da4w
``.pte``.

Subcommands (each a separate process, so peak RAM is one stage at a time;
the fp32 model alone is ~3.8 GB and this host has ~8 GB total):

  equivalence  load model, forward once unpatched and once patched on the
               same prompt/weights, report logit max|delta| + top-1
               agreement; saves patched reference logits for the ORT check
  export       patched dynamo ONNX export (eager attention, no KV cache,
               opset 18 -- same conditions as the Phase 2 failure)
  ort          ONNX Runtime CPU forward: latency (warmup + repeats) and
               logit comparison against the saved HF reference
  rope-unit    tiny random-tensor check of the identity vs the complex
               formula (no weights needed)

Weights are gated (FAIR NC): read from the local models/hf/ copy only,
never written into the repo. Exported .onnx goes to models/phase6_onnx/
(gitignored via models/ + *.onnx).

``export/onnx/rescue_r1_rope.py`` is a deprecated entry point that runs
this file. Do not describe the adaptation as a rescue.

Usage:
  .venv/bin/python export/onnx/export_r1_real_rope.py equivalence --dtype float32
  .venv/bin/python export/onnx/export_r1_real_rope.py export      --dtype float32
  .venv/bin/python export/onnx/export_r1_real_rope.py ort
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = ROOT / "models" / "hf" / "MobileLLM-R1-950M"
OUT_DIR = ROOT / "models" / "phase6_onnx"
PROMPT = "The capital of France is Paris. The capital of Japan is"


# ---------------------------------------------------------------------------
# The rewrite. Everything between the markers is the entire model-code cost:
# two replacement functions + two assignment lines in patch_real_rope().
# --- REWRITE BEGIN ---
def _rotary_forward_real(self, x, position_ids):
    """Llama4TextRotaryEmbedding.forward, real-valued.

    Identical to upstream except the last step: upstream returns
    torch.polar(1, freqs) * attention_scaling (complex64); this returns
    stack([cos(freqs), sin(freqs)], -1) * attention_scaling (float32).
    The dynamic_rope_update decorator is dropped: rope_scaling is null
    for R1 (rope_type="default"), so it is a no-op check upstream.
    """
    inv_freq_expanded = self.inv_freq[None, :, None].float().expand(
        position_ids.shape[0], -1, 1
    )
    position_ids_expanded = position_ids[:, None, :].float()
    freqs = (inv_freq_expanded.to(x.device) @ position_ids_expanded).transpose(1, 2)
    cos_sin = torch.stack([torch.cos(freqs), torch.sin(freqs)], dim=-1)
    return cos_sin * self.attention_scaling


def _apply_rotary_emb_real(xq, xk, cos_sin):
    """apply_rotary_emb, real-valued. xq/xk: [bs, seq, heads, head_dim];
    cos_sin: [bs, seq, head_dim/2, 2] from _rotary_forward_real."""
    cos = cos_sin[..., 0].unsqueeze(2)  # [bs, seq, 1, head_dim/2]
    sin = cos_sin[..., 1].unsqueeze(2)

    def rotate(x):
        pairs = x.float().reshape(*x.shape[:-1], -1, 2)
        x0, x1 = pairs[..., 0], pairs[..., 1]
        rotated = torch.stack([x0 * cos - x1 * sin, x0 * sin + x1 * cos], dim=-1)
        return rotated.flatten(3).type_as(x)

    return rotate(xq), rotate(xk)


def patch_real_rope() -> None:
    """Monkeypatch the installed transformers llama4 module in-process."""
    from transformers.models.llama4 import modeling_llama4 as m

    m.Llama4TextRotaryEmbedding.forward = _rotary_forward_real
    m.apply_rotary_emb = _apply_rotary_emb_real


# --- REWRITE END ---

torch = None  # lazy: the ort stage must not pay torch's RSS (fp32 weights
# alone are 3.8 GB and this host OOM-killed the first ORT attempt when a
# second workstream held ~2.4 GB; see docs/experiments/phase6-onnx-real-rope.md)


def _import_torch():
    global torch
    if torch is None:
        import torch as _t

        torch = _t
    return torch


def rewrite_line_count() -> dict:
    """Count the rewrite cost from this file's own markers."""
    lines = Path(__file__).read_text().splitlines()
    begin = next(i for i, l in enumerate(lines) if "REWRITE BEGIN" in l)
    end = next(i for i, l in enumerate(lines) if "REWRITE END" in l)
    block = lines[begin + 1 : end]
    code = [l for l in block if l.strip() and not l.strip().startswith("#")]
    return {
        "block_lines_incl_docstrings_blanks": len(block),
        "nonempty_noncomment_lines": len(code),
        "files_touched": ["export/onnx/export_r1_real_rope.py (monkeypatch only)"],
        "upstream_files_modified": 0,
    }


def load_model(dtype: str):
    _import_torch()
    from transformers import AutoModelForCausalLM

    torch_dtype = {"float32": torch.float32, "bfloat16": torch.bfloat16}[dtype]
    t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(
        str(MODEL_DIR),
        dtype=torch_dtype,
        attn_implementation="eager",
        local_files_only=True,
    )
    model.eval()
    return model, time.time() - t0


def prompt_ids() -> list[int]:
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(MODEL_DIR), local_files_only=True)
    return tok(PROMPT, add_special_tokens=True)["input_ids"]


def cmd_rope_unit(_args) -> dict:
    """Identity check vs the complex formula on random tensors (fp32)."""
    _import_torch()
    torch.manual_seed(0)
    xq = torch.randn(2, 17, 24, 64)
    xk = torch.randn(2, 17, 6, 64)
    angles = torch.randn(2, 17, 32) * 3.0
    freqs_cis = torch.polar(torch.ones_like(angles), angles)
    cos_sin = torch.stack([torch.cos(angles), torch.sin(angles)], dim=-1)

    def complex_ref(x):
        xc = torch.view_as_complex(x.float().reshape(*x.shape[:-1], -1, 2))
        return torch.view_as_real(xc * freqs_cis[:, :, None, :]).flatten(3)

    rq, rk = _apply_rotary_emb_real(xq, xk, cos_sin)
    return {
        "stage": "rope-unit",
        "shapes": {"xq": list(xq.shape), "xk": list(xk.shape)},
        "max_abs_diff_q": (rq - complex_ref(xq)).abs().max().item(),
        "max_abs_diff_k": (rk - complex_ref(xk)).abs().max().item(),
    }


def cmd_equivalence(args) -> dict:
    _import_torch()
    ids = prompt_ids()
    input_ids = torch.tensor([ids], dtype=torch.long)
    model, load_s = load_model(args.dtype)
    with torch.no_grad():
        t0 = time.time()
        ref = model(input_ids=input_ids, use_cache=False).logits.float()
        ref_s = time.time() - t0
        patch_real_rope()
        t0 = time.time()
        new = model(input_ids=input_ids, use_cache=False).logits.float()
        new_s = time.time() - t0
    diff = (ref - new).abs()
    top1_ref = ref.argmax(-1)
    top1_new = new.argmax(-1)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    # Reference for the ORT stage: patched-model logits, all positions.
    import numpy as np

    np.savez(
        OUT_DIR / "ref_logits.npz",
        input_ids=np.array(ids, dtype=np.int64),
        logits=new.numpy(),
        dtype=args.dtype,
    )
    return {
        "stage": "equivalence",
        "dtype": args.dtype,
        "prompt": PROMPT,
        "prompt_tokens": len(ids),
        "input_ids": ids,
        "load_seconds": round(load_s, 2),
        "forward_seconds_unpatched": round(ref_s, 3),
        "forward_seconds_patched": round(new_s, 3),
        "logit_max_abs_diff_all_positions": diff.max().item(),
        "logit_mean_abs_diff": diff.mean().item(),
        "logit_max_abs_diff_last_position": diff[0, -1].max().item(),
        "top1_agreement_all_positions": (top1_ref == top1_new).float().mean().item(),
        "top1_last_position_ref": int(top1_ref[0, -1]),
        "top1_last_position_patched": int(top1_new[0, -1]),
        "rewrite": rewrite_line_count(),
    }


def cmd_export(args) -> dict:
    _import_torch()

    class Wrap(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, input_ids):
            return self.m(input_ids=input_ids, use_cache=False).logits

    patch_real_rope()  # patch before load so no complex path is ever traced
    model, load_s = load_model(args.dtype)
    out = OUT_DIR / f"mobilellm_r1_950m_{args.dtype}.onnx"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    dummy = torch.randint(0, 1000, (1, 16))
    batch = torch.export.Dim("batch", min=1, max=4)
    seq = torch.export.Dim("seq", min=1, max=2048)
    wrap = Wrap(model)
    wrap.eval()
    t0 = time.time()
    try:
        torch.onnx.export(
            wrap,
            (dummy,),
            str(out),
            input_names=["input_ids"],
            output_names=["logits"],
            opset_version=18,
            dynamo=True,
            dynamic_shapes={"input_ids": {0: batch, 1: seq}},
        )
        error = None
    except Exception as e:  # record, don't crash the harness
        error = f"{type(e).__name__}: {e}"[:4000]
    wall = time.time() - t0
    result = {
        "stage": "export",
        "dtype": args.dtype,
        "exporter": "dynamo",
        "opset": 18,
        "attn_implementation": "eager",
        "kv_cache": False,
        "dummy_shape": [1, 16],
        "load_seconds": round(load_s, 2),
        "export_wall_seconds": round(wall, 2),
        "ok": error is None and out.exists(),
        "error": error,
        "onnx_path": str(out.relative_to(ROOT)) if out.exists() else None,
    }
    if result["ok"]:
        import onnx
        from collections import Counter

        proto = onnx.load(str(out), load_external_data=False)
        ops = Counter(n.op_type for n in proto.graph.node)
        ext = list(OUT_DIR.glob(out.name + ".data")) + list(
            OUT_DIR.glob(out.stem + "*.data")
        )
        result.update(
            {
                "node_count": len(proto.graph.node),
                "op_type_counts": dict(ops.most_common()),
                "onnx_file_bytes": out.stat().st_size,
                "external_data_files": [
                    {"name": p.name, "bytes": p.stat().st_size} for p in sorted(set(ext))
                ],
                "total_artifact_bytes": out.stat().st_size
                + sum(p.stat().st_size for p in set(ext)),
                "opset_imports": [
                    {"domain": o.domain, "version": o.version}
                    for o in proto.opset_import
                ],
            }
        )
    return result


def cmd_ort(args) -> dict:
    import numpy as np
    import onnxruntime as ort

    onnx_path = OUT_DIR / f"mobilellm_r1_950m_{args.dtype}.onnx"
    ref = np.load(OUT_DIR / "ref_logits.npz")
    input_ids = ref["input_ids"][None, :]
    ref_logits = ref["logits"]

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = args.threads
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.enable_cpu_mem_arena = False
    opts.enable_mem_pattern = False
    t0 = time.time()
    sess = ort.InferenceSession(
        str(onnx_path), opts, providers=["CPUExecutionProvider"]
    )
    load_s = time.time() - t0

    feed = {"input_ids": input_ids}
    for _ in range(args.warmup):
        sess.run(None, feed)
    times = []
    out = None
    for _ in range(args.reps):
        t0 = time.time()
        out = sess.run(None, feed)[0]
        times.append(time.time() - t0)
    out32 = out.astype(np.float32)
    diff = np.abs(out32 - ref_logits)
    cos = float(
        np.dot(out32[0, -1], ref_logits[0, -1])
        / (np.linalg.norm(out32[0, -1]) * np.linalg.norm(ref_logits[0, -1]))
    )
    return {
        "stage": "ort",
        "dtype": args.dtype,
        "onnxruntime": ort.__version__,
        "provider": "CPUExecutionProvider",
        "threads_intra_op": args.threads,
        "prompt_tokens": int(input_ids.shape[1]),
        "warmup": args.warmup,
        "reps": args.reps,
        "session_load_seconds": round(load_s, 2),
        "forward_seconds_all": [round(t, 4) for t in times],
        "forward_seconds_median": round(statistics.median(times), 4),
        "forward_seconds_min": round(min(times), 4),
        "logit_max_abs_diff_all_positions": float(diff.max()),
        "logit_max_abs_diff_last_position": float(diff[0, -1].max()),
        "logit_cosine_last_position": cos,
        "top1_agreement_all_positions": float(
            (out32.argmax(-1) == ref_logits.argmax(-1)).mean()
        ),
        "top1_last_position_ort": int(out32[0, -1].argmax()),
        "top1_last_position_hf_ref": int(ref_logits[0, -1].argmax()),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "stage", choices=["rope-unit", "equivalence", "export", "ort"]
    )
    ap.add_argument("--dtype", default="float32", choices=["float32", "bfloat16"])
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--out", default=None, help="also write JSON result here")
    args = ap.parse_args()
    fn = {
        "rope-unit": cmd_rope_unit,
        "equivalence": cmd_equivalence,
        "export": cmd_export,
        "ort": cmd_ort,
    }[args.stage]
    result = fn(args)
    text = json.dumps(result, indent=2, ensure_ascii=False)
    print(text)
    if args.out:
        Path(args.out).write_text(text + "\n")


if __name__ == "__main__":
    main()
