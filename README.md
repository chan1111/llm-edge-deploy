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

## Results

ExecuTorch XNNPACK delegate coverage (delegated nodes / total nodes),
measured 2026-12-16/17. Full records in `docs/experiments/`, raw data in
`results/`.

| Model | bf16 | 8da4w quantized | .pte size (8da4w) | ONNX export |
|---|---|---|---|---|
| Qwen3-0.6B (control) | 22.6% | **56.7%** | 407 MB | OK (fp32/int8 measured) |
| MobileLLM-R1-950M | 22.86% | **56.13%** | 614 MB | Failed, both exporters |
| MobileLLM-R2-2.5B | 30.36% | **62.34%** | 1.55 GB (516 subgraphs) | Failed, both exporters |
| MobileMoE-S | — | Official INT4 QAT `.pte` reproduced **byte-identical** | 953 MB | Failed, both exporters |

MobileMoE-S official `.pte` dissection: 204 XNNPACK subgraphs, but the
heavy compute (141 INT4 linears, 20 `quantized_moe_ffn`) runs in portable
torchao/llama custom kernels, not in the delegate.

### Key findings

1. **Quantization gates delegation, not just size.** In bf16, XNNPACK
   delegates none of the matmuls (155/155 `aten_mm` fell back for R1);
   after 8da4w quantization every linear is delegated and surrounding
   elementwise ops get pulled in with them. Coverage roughly doubles on
   every model measured.
2. **Node-count coverage understates compute coverage.** The
   non-delegated nodes are almost all zero-compute bookkeeping
   (`getitem`, `view`, `slice`, asserts). FLOPs-weighted delegate
   coverage (analytic estimate, decode, batch=1; the only material
   non-delegated compute is `custom_sdpa` attention, itself an optimized
   custom kernel) at context ≤1024 is **93.2% for R1 and 94.9% for R2**;
   at context 2048 it is 87.3% / 90.3% as attention share grows.
3. **ONNX failed on all three Mobile models, for exporter-tolerance
   reasons**: complex-valued RoPE (`freqs_cis`) has no ONNX
   decomposition (R1, R2), data-dependent MoE routing
   (`if not mask.any():`) cannot be expressed in a static graph
   (MobileMoE), and `aten::rms_norm` is unsupported at opset 18 (R2,
   legacy exporter). ExecuTorch stays inside the PyTorch graph and
   allows portable/custom-op fallback, so partial delegation still
   produces a program. Qwen3, a standard architecture, exports fine on
   both routes.
4. **R2's deployment tax is fragmentation, not fallback**: 516 subgraphs
   (gated residual + output gate + learnable scales cut the graph every
   ~16 segments per layer), and ExecuTorch 1.6 silently drops the
   embedding norm and logit soft cap — the exported program is not
   bit-faithful to the reference model.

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

All phases measured; see **Results** above and `docs/experiments/` for
per-phase records. Remaining gaps: no on-device latency anywhere,
quantization accuracy loss unmeasured, Qwen3-1.7B 8da4w export
terminated unfinished (bf16 done: 22.59%, 3.44 GB).
