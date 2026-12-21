# llm-edge-deploy

What part of a small language model actually runs on an accelerator
backend, and which deployment route is doing real work?

The page to quote is [docs/FINDINGS.zh-TW.md](docs/FINDINGS.zh-TW.md).
This file is the same conclusions in English. Numbers come from
`results/*.json`. Lab notes in `docs/experiments/` are dated records;
[docs/ERRATA.md](docs/ERRATA.md) lists the claims that used to be
written up as findings and are not.

x86 speeds are relative. Phase 5 ran on a RunPod host at 8 threads.
Phase 6 ExecuTorch ran on a different shared host (about 1.5 cores
visible). Do not rank those tok/s against each other. No phone and no
NPU latency was measured.

## 1. Quantization decides whether matmul is delegated

In bf16, XNNPACK delegates none of the matmuls. After 8da4w the
linears are delegated and node coverage roughly doubles.

| Model | bf16 | 8da4w |
|---|---|---|
| Qwen3-0.6B | 1012/4480 = 22.59% | 2700/4764 = 56.68% |
| MobileLLM-R1-950M | 796/3482 = 22.86% | 2080/3706 = 56.13% |
| MobileLLM-R2-2.5B | 2340/7708 = 30.36% | 4588/7360 = 62.34%, 516 subgraphs |

The Qwen3 row is graph shape only. Those ExecuTorch files used
incomplete RoPE params ([E1](docs/ERRATA.md)). The R2 `.pte` drops the
embedding norm, so that coverage is not a deployable R2. The ablation
is in section 4.
`bench/make_charts.py` also draws an analytic FLOPs estimate that
assumes the remaining compute is `custom_sdpa`: 93.2% (R1) and 94.9%
(R2) at context 1024. That estimate is not a profile. The R2 figure
describes the exported graph, which is the wrong function.

MobileMoE-S's official INT4 QAT `.pte` was reproduced byte-identical
(953,349,776 bytes). The heavy ops run in portable torchao/llama
kernels. That file does not run on the x86 pip runtime.

## 2. Group size does not transfer from Qwen3 to R1

Corrected-params Qwen3-0.6B 8da4w. 16 prompts, 296 teacher-forcing
positions, HF fp32. Prompt 128 / gen 64, contended x86 host.

| Group | Bytes | top-1 | perplexity Δ | decode |
|---|---|---|---|---|
| 32 | 435,495,936 | 75.0% | +5.4% | 17.5 ms/token |
| 64 | 416,871,424 | 75.0% | +20.4% | 16.2 ms/token |
| 128 | 407,559,168 | 70.6% | +48.8% | 15.7 ms/token |
| 256 | 402,903,040 | 62.2% | +48.7% | 16.6 ms/token |

g32 costs about 28 MB over g128 and cuts the perplexity gap from +49%
to +5%. Decode is about 1.8 ms slower.

The same 8da4w recipe on MobileLLM-R1, 16 prompts, 355 positions:
g32 is perplexity +92.6% and top-1 52.7% (658,645,376 bytes, 19.8
ms/token); g128 is +296.7% and top-1 38.0% (614,132,096 bytes, 18.1
ms/token). A fake-quant simulation, not a new `.pte`, puts most of
that on MLP `down_proj` (+40.9% alone; weight-only g32 simulation
+77.9% against the measured +92.6%). Mixed precision was not exported.

![Quantization Pareto](docs/assets/quantization_pareto.svg)

![R1 per-class quantization sensitivity](docs/assets/phase7_r1_quant_loss.svg)

## 3. On one host, a handwritten kernel beats the graph delegate

Phase 5, Qwen3-0.6B, RunPod x86, 8 threads. Accuracy here is an
8-prompt greedy literal match, not the 296-position top-1 above.

| Route | Config | Bytes | Decode |
|---|---|---|---|
| llama.cpp | Q4_0 | 469,087,360 | 49.4 tok/s |
| llama.cpp | Q8_0 | 804,759,680 | 18.2 tok/s |
| llama.cpp | F16 | 1,509,347,712 | 12.4 tok/s |
| LiteRT-LM | dynamic INT8 | 622,100,480 | 9.63 tok/s |
| LiteRT-LM | dynamic INT4 block-32 | 343,670,784 | 9.93 tok/s |

Q4_0 is the fast one and the literal match drops to 2/8. Q8_0 is 6/8.
INT4 does not decode faster than INT8 on this host; prefill falls from
131 tok/s to 91. ExecuTorch's 57 tok/s at g32 was measured on the
other, smaller host. It is not a ranking against this table.

QNN is SM8750 `compile_only`. Qwen3-0.6B 16a4w and 16a8w each compile
to one QnnBackend delegate with zero portable ops outside it
(692,247,552 bytes). 8a8w splits into 29 subgraphs and 28 portable
kernel calls. No NPU speed.

## 4. Do not deploy these artifacts

- Phase 0/1 Qwen3 ExecuTorch files: RoPE params were left at the
  llama-transformer defaults. Coverage stands. Quality does not.
  [E1](docs/ERRATA.md).
- The R2 `.pte`: removing the embedding norm drops top-1 against the
  full HF model to 6.4%. Removing only the logit soft cap keeps top-1
  at 100% and moves perplexity from 149.5 to 446.5.
- Unmodified MobileLLM and MobileMoE ONNX exports failed (complex RoPE;
  data-dependent MoE routing). The later R1 real-valued RoPE graph is
  fp32, has no KV cache, and was checked on one 13-token prompt.
  [E3](docs/ERRATA.md).
- Decode cost versus context is linear in CPU time (0.104 ms per
  context token, R²=0.989). The earlier 4× wall-clock jump was host
  load. [E4](docs/ERRATA.md).

![Decode cost versus context](docs/assets/phase7_decode_context.svg)

## Still open

No on-device or NPU latency. Qwen3-1.7B 8da4w was not finished.
Corrected Qwen3 bf16 was not re-exported. R2's dropped ops are not
patched. R1 mixed precision is not an artifact. The R1 ONNX graph is
still fp32 without a KV cache. `make reproduce` runs the Qwen3-0.6B
ONNX export only and does not write a schema-v1 result JSON.

## Layout

- `docs/FINDINGS.zh-TW.md` — the short version
- `docs/ERRATA.md` — claims that are not results
- `docs/DESIGN.zh-TW.md` — the original design
- `docs/UPGRADE_PLAN.md` — a historical plan
- `docs/experiments/` — lab notes
- `export/` — export scripts
- `bench/` — measurement scripts
- `results/` — raw JSON, no weights

```bash
make test
make validate
make charts
```

Weights are not in this repo. Mobile-family checkpoints are gated
(FAIR Noncommercial).
