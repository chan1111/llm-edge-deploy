# llm-edge-deploy

Which part of a small model reaches an accelerator, and which route is worth shipping?

Chinese summary: [docs/FINDINGS.zh-TW.md](docs/FINDINGS.zh-TW.md). Numbers: `results/*.json`.

x86 only. Phase 5 is a RunPod host, 8 threads. Phase 6 ExecuTorch is another shared host (~1.5 cores). Do not rank those speeds together. No phone or NPU latency.

## 1. 8da4w is what gets matmul onto XNNPACK

bf16 delegates no matmuls. After 8da4w, coverage goes from ~23% to 56–62%.

| Model | bf16 | 8da4w |
|---|---|---|
| Qwen3-0.6B | 1012/4480 = 22.59% | 2700/4764 = 56.68% |
| MobileLLM-R1-950M | 796/3482 = 22.86% | 2080/3706 = 56.13% |
| MobileLLM-R2-2.5B | 2340/7708 = 30.36% | 4588/7360 = 62.34%, 516 subgraphs |

Qwen3 coverage is graph shape only: those files used `rope_theta` 10000, `use_hf_rope` false, `qk_norm_before_rope` false. R2's `.pte` drops the embedding norm (top-1 6.4% vs the full model). MobileMoE's official `.pte` is 953,349,776 bytes; the heavy ops stay in portable kernels and it does not run on the x86 pip runtime.

Analytic FLOPs estimate at context 1024, assuming the rest is `custom_sdpa`: R1 93.2%, R2 94.9%. Not a measured profile.

## 2. Group size does not transfer

Qwen3-0.6B, corrected params, 16 prompts, 296 positions, HF fp32, prompt 128 / gen 64:

| Group | Bytes | top-1 | perplexity Δ | decode |
|---|---|---|---|---|
| 32 | 435,495,936 | 75.0% | +5.4% | 17.5 ms/token |
| 128 | 407,559,168 | 70.6% | +48.8% | 15.7 ms/token |

g32 costs ~28 MB and cuts the perplexity gap from +49% to +5%. g64 is +20.4%, g256 is +48.7% (`results/phase6-qwen3-0_6b-8da4w_g*.json`).

Same 8da4w on MobileLLM-R1, 355 positions: g32 is +92.6% perplexity (top-1 52.7%); g128 is +296.7% (top-1 38.0%). A fake-quant simulation puts most of that on MLP `down_proj` (+40.9% alone). Mixed precision was not exported.

![Quantization Pareto](docs/assets/quantization_pareto.svg)

## 3. On one host, llama.cpp beats LiteRT

Qwen3-0.6B, RunPod, 8 threads. Accuracy is an 8-prompt literal match, not the top-1 above.

| Route | Config | Bytes | Decode |
|---|---|---|---|
| llama.cpp | Q4_0 | 469,087,360 | 49.4 tok/s |
| llama.cpp | Q8_0 | 804,759,680 | 18.2 tok/s |
| LiteRT-LM | dynamic INT8 | 622,100,480 | 9.63 tok/s |
| LiteRT-LM | dynamic INT4 block-32 | 343,670,784 | 9.93 tok/s |

Q4_0 matches 2/8 prompts; Q8_0 matches 6/8. INT4 prefill drops from 131 tok/s to 91. QNN 16a4w and 16a8w are one delegate and 692,247,552 bytes; 8a8w is 29 subgraphs. No NPU speed.

## Do not ship

- Phase 0/1 Qwen3 ExecuTorch files (wrong RoPE). The Phase 0 file says `max_seq 2048`; a later note says KV cache 128.
- R2 `.pte` (missing embedding norm). Soft cap alone keeps top-1 at 100% and moves perplexity from 149.5 to 446.5.
- R1's real-valued RoPE ONNX graph: fp32, no KV cache, one 13-token check. Unmodified Mobile ONNX export failed.
- No on-device latency. Qwen3-1.7B 8da4w, corrected Qwen3 bf16, and R1 mixed precision were not finished. `make reproduce` only runs the Qwen3 ONNX export.

![Decode cost versus context](docs/assets/phase7_decode_context.svg)

Decode CPU time is linear in context (0.104 ms per token, R²=0.989). The old 4× jump was host load.

```bash
make test && make validate && make charts
```
