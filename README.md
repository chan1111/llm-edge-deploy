# llm-edge-deploy

How much of a small language model actually lands on an accelerator
backend when it is exported for on-device execution, and which
deployment route is doing real work?

Read [docs/ERRATA.md](docs/ERRATA.md) before quoting this repo.
`docs/experiments/` is the lab notebook. Several early pages stated a
false cause, and a later page then wrote the correction up as a
rescue. The errata is the current record. Result numbers live in
`results/*.json`.

## What was run

The design named Qwen3-1.7B as the control. The control that was
finished is **Qwen3-0.6B**. Qwen3-1.7B has a bf16 ExecuTorch partition
and ONNX fp32/int8 only; its 8da4w export was aborted.

| Record | What it is |
|---|---|
| Phase 0–1 | Qwen3-0.6B ExecuTorch XNNPACK partition, bf16 vs 8da4w, plus ONNX. The ExecuTorch artifacts used incomplete RoPE params ([E1](docs/ERRATA.md)). Coverage is usable. Quality is not. |
| Phase 2–4 | MobileLLM-R1-950M, MobileMoE-S, MobileLLM-R2-2.5B. Partition and size. R2's `.pte` drops the embedding norm and the logit soft cap, so it is not R2. |
| Phase 5 | LiteRT-LM, llama.cpp, and ExecuTorch QNN (`compile_only` on SM8750). Host-CPU or compile-only. No NPU latency. |
| Phase 6 | x86 latency and accuracy for configs whose export actually matches the reference, plus the R2 ablation. |
| Phase 7 | Where R1's int4 loss comes from (fake-quant simulation), and a correction of the Phase 6 decode-vs-context curve ([E4](docs/ERRATA.md)). |

CPU numbers are a shared x86 host. They are relative. They are not
phone numbers. No NPU latency was measured.

## Partition

XNNPACK node coverage. In bf16 the matmuls fall back. After 8da4w the
linears are delegated and coverage roughly doubles. Qwen3 rows are
graph shape only ([E1](docs/ERRATA.md)).

| Model | bf16 | 8da4w | 8da4w artifact |
|---|---|---|---|
| Qwen3-0.6B | 1012/4480 = 22.59% | 2700/4764 = 56.68% | 406,577,792 bytes, wrong RoPE |
| MobileLLM-R1-950M | 796/3482 = 22.86% | 2080/3706 = 56.13% | 614,132,096 bytes |
| MobileLLM-R2-2.5B | 2340/7708 = 30.36% | 4588/7360 = 62.34%, 516 subgraphs | 1,547,667,968 bytes, wrong function |

`bench/make_charts.py` also draws an analytic FLOPs estimate that
assumes every 8da4w linear is delegated and the remaining compute is
`custom_sdpa`. At context 1024 that estimate is 93.2% (R1) and 94.9%
(R2). It is not a measured profile. The R2 figure is the exported
graph, which drops the embedding norm.

MobileMoE-S's official INT4 QAT `.pte` was reproduced byte-identical
(953,349,776 bytes). The heavy ops run in portable torchao/llama
kernels, not in the XNNPACK delegate. That file does not run on the
x86 pip runtime.

Unmodified MobileLLM ONNX export failed: complex RoPE on R1 and R2,
data-dependent routing on MobileMoE. A later real-valued RoPE
adaptation lowers R1 to a fp32 graph with no KV cache
(3,802,839,810 bytes). That is an export adaptation, not a rescue,
and not a deployable artifact ([E3](docs/ERRATA.md)). Qwen3, which
does not use that complex RoPE, exports on both routes.

## Latency and accuracy that match the reference

x86, contended host, prompt 128 / gen 64 unless noted. Qwen3: 16
prompts, 296 teacher-forcing positions, HF fp32 reference, params in
`export/executorch/qwen3_0_6b_params.json`. R1 uses the same prompts
and 355 positions. Do not quote a single "296 positions" for both.

| Config | Artifact bytes | top-1 | perplexity Δ | decode |
|---|---|---|---|---|
| Qwen3-0.6B 8da4w g32 | 435,495,936 | 75.0% | +5.4% | 17.5 ms/token |
| Qwen3-0.6B 8da4w g64 | 416,871,424 | 75.0% | +20.4% | 16.2 ms/token |
| Qwen3-0.6B 8da4w g128 | 407,559,168 | 70.6% | +48.8% | 15.7 ms/token |
| Qwen3-0.6B 8da4w g256 | 402,903,040 | 62.2% | +48.7% | 16.6 ms/token |
| R1-950M 8da4w g32 | 658,645,376 | 52.7% | +92.6% | 19.8 ms/token |
| R1-950M 8da4w g128 | 614,132,096 | 38.0% | +296.7% | 18.1 ms/token |

Group size does not transfer across models. On Qwen3, g32 costs about
28 MB over g128 and cuts the perplexity gap from +49% to +5%. On R1,
g32 is still +93%.

A fake-quant simulation on HF R1 (not a new `.pte`) attributes most of
that loss to MLP `down_proj`: weight-only g32 simulation +77.9% versus
the measured +92.6%; `down_proj` alone +40.9%; the tied embedding
+5.2%. Mixed precision was not exported or re-measured.

R2 ablation on the HF bf16 reference: removing the logit soft cap
keeps top-1 at 100% (perplexity 149.5 → 446.5); removing the embedding
norm drops top-1 against the full model to 6.4%. The Phase 4 `.pte`
computes that ablated function.

Qwen3 ONNX fp32 agrees with HF on the 296-position set (top-1 100%).
The R1 ONNX graph was checked on one 13-token prompt only. It does
not have a perplexity on this set.

Decode cost versus context, after Phase 7, is linear in CPU time
(0.104 ms per context token, R²=0.989), dominated by portable fp32
`custom_sdpa` reading the KV cache. The earlier 4× wall-clock jump
was host load.

![Quantization Pareto](docs/assets/quantization_pareto.svg)

![R1 per-class quantization sensitivity](docs/assets/phase7_r1_quant_loss.svg)

![Decode cost versus context](docs/assets/phase7_decode_context.svg)

## Not results

- Catching the Qwen3 RoPE misconfiguration. The artifacts are invalid for quality. See [E1](docs/ERRATA.md).
- "The pip runtime has no `custom_sdpa`." It does. See [E2](docs/ERRATA.md).
- The real-valued RoPE rewrite as an ONNX rescue, a line-count, or a 16-prompt accuracy result. See [E3](docs/ERRATA.md).
- A decode-context threshold between 256 and 512. See [E4](docs/ERRATA.md).

## Still open

No on-device or NPU latency. Qwen3-1.7B 8da4w was not finished.
Corrected Qwen3 bf16 was not re-exported. R2's dropped ops are not
patched. R1 mixed precision is not an artifact. The R1 ONNX graph is
still fp32 without a KV cache. `make reproduce` does not write a
schema-v1 result JSON.

## Layout

- `docs/ERRATA.md` — current corrections
- `docs/DESIGN.zh-TW.md` — original design
- `docs/CONCEPTS.md` — partition, delegate, execution provider
- `docs/UPGRADE_PLAN.md` — historical plan, not status
- `docs/experiments/` — lab notes, one file per phase
- `export/` — export scripts. R1's ONNX adaptation is `export/onnx/export_r1_real_rope.py`
- `bench/` — coverage, latency, accuracy, schema, charts
- `results/` — raw JSON, no weights

```bash
make test
make validate
make charts
make reproduce MODEL=qwen3-0.6b ROUTE=onnx DRY_RUN=1
```

Weights are not in this repo. Mobile-family checkpoints are gated
(FAIR Noncommercial). Every number above states its file; if this
page and a JSON disagree, the JSON wins.
