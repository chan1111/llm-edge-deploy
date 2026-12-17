# llm-edge-deploy

How does a small language model get split between an accelerator and the CPU
when deployed on-device — and how much does the deployment route matter?

This project compares **ExecuTorch** and **ONNX Runtime** deployment of the
same small models, measuring graph partition coverage (how much of the graph
is delegated to an accelerator backend vs. falling back to CPU), quantization
accuracy loss, model size, and CPU latency.

## Models (easy to hard)

| Phase | Model | Why |
|---|---|---|
| 0 | Qwen3-1.7B | Control group; both routes have official recipes |
| 1 | Qwen3-1.7B quantized | INT8/INT4 accuracy vs. size/speed tradeoff |
| 2 | MobileLLM-R1 | Llama4 architecture |
| 3 | MobileMoE-S | Quantized MoE op; expert weight memory on device |
| 4 | MobileLLM-R2 | Non-standard ops and the cost of imperfect partitioning |

## Honesty notes

- CPU numbers are measured locally (ExecuTorch XNNPACK vs. ONNX Runtime CPU EP).
- QNN / CoreML results are export-time partition coverage only.
  No NPU latency is claimed without a real device.
- Model weights are not in this repo. Mobile-family weights are gated;
  see docs for how they were obtained.
- Every number states its measurement conditions. Unmeasured = stated as such.

## Layout

- `docs/DESIGN.zh-TW.md` — design doc (Chinese): questions, plan, risks
- `docs/CONCEPTS.md` — partition / delegate / Execution Provider notes
- `docs/experiments/` — per-phase records: thinking, process, results, analysis
- `export/` — export scripts per route
- `bench/` — measurement scripts (coverage, latency, accuracy)
- `results/` — raw CSV/JSON data

## Status

Phase 0+1 done for Qwen3-0.6B (ExecuTorch XNNPACK bf16 coverage 22.6%, 8da4w 56.7%, 407MB; ONNX fp32/int8 measured) and Qwen3-1.7B bf16 (22.59%, 3.44GB; 8da4w terminated unfinished). Phases 2-4 done 2026-12-17 with gated Mobile weights on a RunPod pod: MobileLLM-R1-950M ET bf16 22.86% / 8da4w 56.13% (614MB), MobileMoE-S official .pte dissected (204 XNNPACK subgraphs; heavy ops are portable torchao/llama custom kernels) and reproduced byte-identically from the official export script, MobileLLM-R2-2.5B ET bf16 30.36% / 8da4w 62.34% (514-516 subgraphs; embedding-norm/soft-cap gap in ET 1.6 noted). ONNX export failed for all three Mobile models under both the dynamo and legacy exporters (complex RoPE, data-dependent MoE routing, rms_norm) — failure modes recorded per phase. No on-device latency measured anywhere. See docs/experiments/.
