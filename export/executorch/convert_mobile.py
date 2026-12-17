"""Convert MobileLLM-R1 / MobileLLM-R2 HF checkpoints to the ExecuTorch
Llama-transformer checkpoint format (params JSON + .pth state dict), for use
with `executorch.extension.llm.export.export_llm` (model_class: llama3).

Weights are gated (FAIR Noncommercial Research License): download them with
your own Hugging Face account first, keep them out of git (models/ is
gitignored), and do not redistribute.

Usage:
  python export/executorch/convert_mobile.py r1 models/hf/MobileLLM-R1-950M models/r1_950m_et.pth
  python export/executorch/convert_mobile.py r2 models/hf/MobileLLM-R2-2.5B models/r2_2p5b_et.pth

Then export, e.g. 8da4w:
  base: {model_class: llama3, params: export/executorch/mobilellm_r1_950m_params.json,
         checkpoint: models/r1_950m_et.pth, metadata: '{"get_bos_id": 128000, "get_eos_ids": [128001, 128008, 128009]}'}
  model: {use_sdpa_with_kv_cache: True, use_kv_cache: True, dtype_override: fp32}
  quantization: {qmode: 8da4w, group_size: 128, embedding_quantize: 4,32}
  backend: {xnnpack: {enabled: True, extended_ops: True}}
  debug: {verbose: True}   # prints the delegated/non-delegated op table

Notes / known gaps (ExecuTorch 1.6.0 llama transformer):
- R1: QK-norm is scaleless RMSNorm after RoPE (qk_norm_affine: false,
  qk_norm_before_rope: false); RoPE is interleaved-complex in both HF
  Llama4 and ExecuTorch, so q/k rows map directly.
- R2: qkv_proj is split into wq/wk/wv/og (attention output gate). The
  params flags use_attn_o_gate / use_attn_o_norm / use_residual_gate /
  use_ffn_learnable_scales / norm_zero_centered_gamma are implemented in
  the 1.6.0 llama transformer, but normalize_tok_embeddings and
  output_soft_cap_temp exist as ModelArgs fields without being applied in
  Transformer.forward — an export through this path silently drops the
  embedding norm and the logit soft cap. Partition numbers are barely
  affected (two elementwise ops); numerics are not bit-faithful.
- MobileMoE-S needs no conversion here: facebook/MobileMoE-S-PTE ships
  export_pte.py, which reproduces the official model.pte byte-identically
  (verified 2026-12-17, sha256 match).
"""
import json
import math
import os
import sys

import torch
from safetensors.torch import load_file


def convert_r1(model_dir):
    sd = load_file(os.path.join(model_dir, "model.safetensors"))
    cfg = json.load(open(os.path.join(model_dir, "config.json")))
    out = {"tok_embeddings.weight": sd["model.embed_tokens.weight"],
           "norm.weight": sd["model.norm.weight"]}
    out["output.weight"] = out["tok_embeddings.weight"]  # tied
    for i in range(cfg["num_hidden_layers"]):
        h, e = f"model.layers.{i}.", f"layers.{i}."
        for src, dst in [("self_attn.q_proj", "attention.wq"),
                         ("self_attn.k_proj", "attention.wk"),
                         ("self_attn.v_proj", "attention.wv"),
                         ("self_attn.o_proj", "attention.wo"),
                         ("feed_forward.gate_proj", "feed_forward.w1"),
                         ("feed_forward.down_proj", "feed_forward.w2"),
                         ("feed_forward.up_proj", "feed_forward.w3")]:
            out[e + dst + ".weight"] = sd[h + src + ".weight"]
        out[e + "attention_norm.weight"] = sd[h + "input_layernorm.weight"]
        out[e + "ffn_norm.weight"] = sd[h + "post_attention_layernorm.weight"]
    return out


def convert_r2(model_dir):
    sd = load_file(os.path.join(model_dir, "model.safetensors"))
    cfg = json.load(open(os.path.join(model_dir, "config.json")))
    q_dim = cfg["n_heads"] * cfg["head_dim"]
    kv_dim = cfg["n_kv_heads"] * cfg["head_dim"]
    out = {"tok_embeddings.weight": sd["tok_embeddings.weight"].float(),
           "norm.weight": sd["output_norm.weight"].float()}
    out["output.weight"] = out["tok_embeddings.weight"]  # tied
    for i in range(cfg["n_layers"]):
        h, e = f"layers.{i}.", f"layers.{i}."
        qkv = sd[h + "attention.qkv_proj.weight"].float()
        out[e + "attention.wq.weight"] = qkv[:q_dim].contiguous()
        out[e + "attention.wk.weight"] = qkv[q_dim:q_dim + kv_dim].contiguous()
        out[e + "attention.wv.weight"] = qkv[q_dim + kv_dim:q_dim + 2 * kv_dim].contiguous()
        out[e + "attention.og.weight"] = qkv[q_dim + 2 * kv_dim:].contiguous()
        out[e + "attention.wo.weight"] = sd[h + "attention.o_proj.weight"].float()
        out[e + "attention_norm.weight"] = sd[h + "attention.qkv_proj_norm.weight"].float()
        out[e + "ffn_norm.weight"] = sd[h + "feed_forward.norm.weight"].float()
        for w in ("w1", "w2", "w3"):
            out[e + f"feed_forward.{w}.weight"] = sd[h + f"feed_forward.{w}.weight"].float()
        out[e + "add_attn.gate"] = sd[h + "add_attn.gate"].float()
        out[e + "add_ffn.gate"] = sd[h + "add_ffn.gate"].float()
        out[e + "post_ffn_norm.weight"] = sd[h + "post_ffn_norm.weight"].float()
    return out


R1_PARAMS = {"dim": 1536, "n_layers": 22, "n_heads": 24, "n_kv_heads": 6,
             "head_dim": 64, "vocab_size": 128256, "hidden_dim": 6144,
             "norm_eps": 1e-05, "rope_theta": 8000000.0, "use_qk_norm": True,
             "qk_norm_affine": False, "qk_norm_before_rope": False}

R2_PARAMS = {"dim": 2048, "n_layers": 32, "n_heads": 32, "n_kv_heads": 8,
             "head_dim": 64, "vocab_size": 202048, "hidden_dim": 8192,
             "norm_eps": 1e-05, "rope_theta": 10000000.0, "use_qk_norm": True,
             "qk_norm_affine": False, "qk_norm_before_rope": False,
             # HF: q *= scale_query_base/sqrt(head_dim), then SDPA 1/sqrt(head_dim)
             "scale_query_by": 43.7840518911 / math.sqrt(64),
             "use_attn_o_gate": True, "use_attn_o_norm": True,
             "use_residual_gate": True, "use_ffn_learnable_scales": True,
             "norm_zero_centered_gamma": True, "normalize_tok_embeddings": True,
             "output_soft_cap_temp": 20.0, "output_norm_gain_center_type": "zero"}

if __name__ == "__main__":
    kind, model_dir, out_path = sys.argv[1], sys.argv[2], sys.argv[3]
    sd = convert_r1(model_dir) if kind == "r1" else convert_r2(model_dir)
    torch.save(sd, out_path)
    print(f"saved {out_path} ({os.path.getsize(out_path)} bytes, {len(sd)} tensors)")
