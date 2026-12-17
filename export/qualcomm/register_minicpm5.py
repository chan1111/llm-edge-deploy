import json, os
base = "/work/executorch/examples/models/minicpm5/config"
os.makedirs(base, exist_ok=True)
cfgs = {
 "1b_config.json": dict(dim=1536, hidden_dim=4608, n_heads=16, head_dim=128,
   n_kv_heads=2, n_layers=24, norm_eps=1e-6, rope_theta=5000000.0, vocab_size=130560),
 "2b_config.json": dict(dim=2048, hidden_dim=6144, n_heads=16, head_dim=128,
   n_kv_heads=2, n_layers=42, norm_eps=1e-6, rope_theta=5000000.0, vocab_size=130560),
}
for name, c in cfgs.items():
    c.update(ffn_dim_multiplier=1, use_scaled_rope=False, use_hf_rope=True,
             attention_qkv_bias=False, use_qk_norm=False)
    json.dump(c, open(os.path.join(base, name), "w"), indent=2)
init = "/work/executorch/examples/qualcomm/oss_scripts/llama/__init__.py"
src = open(init).read()
if "minicpm5-1b" not in src:
    src = src.replace(
      "from executorch.examples.models.qwen3 import convert_weights as convert_qwen3_weights",
      "from executorch.examples.models.llama.convert_weights import convert_hf_to_meta as convert_llama_weights\n"
      "from executorch.examples.models.qwen3 import convert_weights as convert_qwen3_weights")
    src += '''

@register_llm_model("minicpm5-1b")
@dataclass(init=False, frozen=True)
class MiniCPM5_1B(LLMModelConfig):
    repo_id: str = "openbmb/MiniCPM5-1B"
    params_path: str = os.path.join(BASE_DIR, "../../../models/minicpm5/config/1b_config.json")
    convert_weights = convert_llama_weights
    transform_weight = False
    instruct_model = True
    num_sharding = 1
    masked_softmax = True
    seq_mse_candidates = 0
    r1 = False
    r2 = False
    r3 = False
    quant_recipe = Llama3_1BQuantRecipe


@register_llm_model("minicpm5-2b")
@dataclass(init=False, frozen=True)
class MiniCPM5_2B(LLMModelConfig):
    repo_id: str = "openbmb/MiniCPM5-2B"
    params_path: str = os.path.join(BASE_DIR, "../../../models/minicpm5/config/2b_config.json")
    convert_weights = convert_llama_weights
    transform_weight = False
    instruct_model = True
    num_sharding = 2
    masked_softmax = True
    seq_mse_candidates = 0
    r1 = False
    r2 = False
    r3 = False
    quant_recipe = Llama3_1BQuantRecipe
'''
    open(init, "w").write(src)
print("MINICPM_REGISTERED")

# Also required: DECODER_MODEL_VERSION entries in decoder_constants.py
# ("minicpm5-1b": "llama3", "minicpm5-2b": "llama3"), and seq_mse_candidates=0
# (50 took >1h calibration on host CPU for Qwen3-0.6B; recorded deviation).
