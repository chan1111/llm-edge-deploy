# llm-edge-deploy

How does a small language model get split between an accelerator and the CPU
when deployed on-device — and how much does the deployment route matter?

This project compares **ExecuTorch**, **ONNX Runtime**, **LiteRT-LM**,
**ExecuTorch QNN** (Snapdragon HTP), and **llama.cpp** deployment of the
same small models, measuring graph partition coverage (how much of the graph
is delegated to an accelerator backend vs. falling back to CPU), quantization
tradeoffs, model size, and CPU latency.

## Models (easy to hard)

| Phase | Model | Why |
|---|---|---|
| 0 | Qwen3-1.7B | Control group; both routes have official recipes |
| 1 | Qwen3-1.7B quantized | INT8/INT4 accuracy vs. size/speed tradeoff |
| 2 | MobileLLM-R1 | Llama4 architecture |
| 3 | MobileMoE-S | Quantized MoE op; expert weight memory on device |
| 4 | MobileLLM-R2 | Non-standard ops and the cost of imperfect partitioning |
| 5 | Qwen3-0.6B, MiniCPM5-1B/2B, Qwen3.5-0.8B, LFM3-1.7B | LiteRT-LM vs. QNN vs. llama.cpp; quantization matrix; 2026 sub-3B models |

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

### Phase 5: LiteRT-LM vs. QNN vs. llama.cpp (2026-12-17)

Same models, three more routes, plus a quantization sweep. LiteRT-LM and
llama.cpp numbers are x86 host CPU (8 threads), not phone numbers; QNN is
SM8750 `compile_only` partition/size only. Full record:
`docs/experiments/phase5-litert-qnn.md`.

| Route | Qwen3-0.6B config | Size | Decode (host CPU) |
|---|---|---|---|
| LiteRT-LM | dynamic INT8 (self-export) | 622 MB | 9.63 tok/s |
| LiteRT-LM | dynamic INT4 block-32 | 344 MB | 9.93 tok/s (prefill 131→91) |
| llama.cpp | Q8_0 | 805 MB | 18.23 tok/s |
| llama.cpp | Q4_K_M | 484 MB | 36.74 tok/s |
| llama.cpp | Q4_0 | 469 MB | 49.36 tok/s |
| ExecuTorch QNN | 16a4w calibrated PTQ, SM8750 | 692 MB `.pte` | compile-only, single delegate subgraph |

5. **Handwritten kernels beat the graph delegate on CPU by ~2–5x.**
   At matched bit-width, llama.cpp decode is ~1.9x LiteRT-LM at INT8
   and 4–5x at INT4 on the same host. GGUF Q8_0 is the accuracy
   sweet spot; Q4_0 is fastest but literal output consistency drops
   most. (Accuracy here = 8-prompt greedy literal consistency vs.
   HF bf16, not a quality score; perplexity unmeasured.)
6. **On QNN, activation bit-width decides partitioning.** 16a4w and
   16a8w compile to a single QnnBackend delegate subgraph with zero
   portable ops; 8a8w fragments into 29 subgraphs (per-layer
   `aten::cat` falls back to portable). 16-bit activations are the
   sweet spot. Export cost is real: 38.5 min, 26.8 GB peak RSS for
   a 0.6B model; MiniCPM5-1B/2B HTP compile OOMed at 31 GB RAM.
7. **2026 sub-3B models**: MiniCPM5-1B/2B self-export fine on
   LiteRT-LM (2B INT4 artifact exports but fails to load: XNNPACK
   zero-scale channel) and register cleanly in the QNN harness up to
   the compile OOM. Hybrid-architecture Qwen3.5-0.8B / LFM3-1.7B run
   from community pre-converted LiteRT/GGUF artifacts only; no QNN
   recipe exists for them.

### Phase 6: correctness, latency, quantization Pareto, ONNX rescue (2026-12-17)

Phase 6 measured what export success does not guarantee: numerical
correctness vs. an HF reference (16-prompt EN/zh-TW set, ~296
teacher-forcing positions), ExecuTorch CPU latency, and a quantization
group-size sweep. Latency is a shared x86 host (relative numbers under
contention, not phone numbers); no on-device numbers exist. Full
records: `docs/experiments/phase6-latency-accuracy-pareto.md` and
`docs/experiments/phase6-onnx-rescue.md`.

8. **Export success is not correctness.** The Phase 0/1 Qwen3 artifacts
   had wrong RoPE params (`rope_theta`, interleaved vs. rotate_half,
   QK-norm order all at defaults): top-1 agreement vs. HF was 57.8%,
   perplexity +291%, while the ONNX fp32 control scored 100%. The
   accuracy harness caught it; coverage numbers were unaffected
   (same graph shape), output-quality claims were not. Fixed params
   are in `export/executorch/qwen3_0_6b_params.json`.
9. **Quantization is a ~40x decode speed difference, and group size
   is a 10x accuracy difference.** Qwen3-0.6B bf16 decode 674.6
   ms/token (matmuls fall back to portable kernels) vs. ~16 ms/token
   for 8da4w. Pareto: g32 = 435 MB, ppl +5.4%, 17.5 ms/token;
   g128 = 408 MB, ppl +48.8%, 15.7 ms/token. g32 costs 27 MB to cut
   the perplexity loss from +49% to +5%.

   ![Quantization Pareto: perplexity loss vs. artifact size by group size](docs/assets/quantization_pareto.svg)
10. **The same 8da4w recipe costs MobileLLM-R1 far more.** R1 g32
    still loses +92.6% perplexity (top-1 52.7%); g128 loses +296.7%.
    Group size does not transfer across models. Phase 7 isolated
    the root cause: MLP `down_proj` weight quantization, not the
    tied embedding (finding 13). The rescued ONNX fp32 graph scores top-1 100% on the
    same set, so the loss is on the quantized-artifact side.
11. **ONNX rescue: the blocker was complex RoPE, and it costs 31
    lines.** Rewriting R1's complex-valued RoPE as real-valued
    cos/sin (algebraically identical; full-model logit max|Δ|
    1.28e-04, top-1 13/13) lets the dynamo exporter produce an fp32
    ONNX graph (1,864 nodes, 3.80 GB, no KV cache). This corrects
    finding 3's wording: "ONNX failed" holds for the unmodified
    model; the real cost is a 31-line rewrite plus an fp32 graph,
    which is not yet a deployable artifact (quantization and a
    KV-cache graph are separate work). R2's `rms_norm` already
    decomposes on the dynamo path; only RoPE remains there, untested
    due to host RAM.
12. **R2's dropped embedding norm is load-bearing.** Ablating the
    reference: removing the logit soft cap keeps top-1 at 100%
    (perplexity 149.5 → 446.5); removing the embedding norm drops
    top-1 vs. full model to 6.4%. The Phase 4 `.pte` therefore
    computes a different function, not an approximation — its
    coverage numbers stand, but it cannot be deployed or used for
    latency/accuracy measurement. Fix = patch the ExecuTorch llama
    transformer forward, or wait for upstream.

### Phase 7: R1 quantization root cause, decode-context profiling (2026-12-18)

Phase 7 closed the two open Phase 6 questions with local, zero-spend
experiments. Full records: `docs/experiments/phase7-r1-quant-loss.md`
and `docs/experiments/phase7-decode-context.md`.

13. **R1's quantization loss is MLP `down_proj`, not the embedding.**
    Fake-quant simulation on the HF fp32 model (torchao HQQ int4,
    same algorithm as the ET export) reproduces ~84% of the ET
    perplexity delta (g32 simulated +77.9% vs. measured +92.6%).
    Quantizing only `down_proj` at g32 already costs +40.9%
    perplexity (MLP overall +45.7%); the tied embedding alone costs
    +5.2%, all on the input side. `down_proj` input activations
    have extreme outliers (max/RMS median 104, kurtosis ~1863 vs.
    ~12–25 / 11–35 for other classes), amplifying both weight and
    activation quantization error. Qwen3-0.6B has no single
    dominant class under the same method. Mixed precision (keep
    `down_proj` at higher precision) is the implied fix, not yet
    validated end-to-end.

    ![R1 per-class quantization sensitivity](docs/assets/phase7_r1_quant_loss.svg)

14. **The decode-context jump was a host artifact, not a kernel
    threshold.** Phase 6 saw decode jump 4x between context 256
    and 512. Five independent measurements (interleaved sweep,
    sequential protocol, isolated-kernel microbenchmark, ETDump
    op share, single-core control) agree: per-token CPU work grows
    linearly with context (slope 0.104 ms/context-token, R²=0.989,
    no breakpoint), dominated by portable fp32 `custom_sdpa`
    reading the KV cache (17.6% → 78.0% of op time from context
    128 → 1024; `update_cache` flat at 0.1%, full-cache-copy
    hypothesis refuted). Wall-clock samples are bimodal under the
    shared host's CPU quota; the median flips when the slow mode
    crosses 50%, and the flip point moves with load — that flip
    was the Phase 6 "jump". The real cost driver is KV-cache
    bandwidth (117 MB/token read at context 512, fp32), so the
    optimization direction is KV quantization or getting sdpa
    into the delegate, not chasing a cache-size threshold.

    ![Decode cost vs. context: CPU work is linear, wall median flips](docs/assets/phase7_decode_context.svg)

    ![Per-op share of decode time vs. context](docs/assets/phase7_decode_op_share.svg)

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
per-phase records. Remaining gaps: no on-device (phone/NPU) latency
anywhere (Phase 6 latency is shared-x86-host relative numbers),
perplexity measured only on a small 16-prompt set, R1 mixed-precision
fix implied by Phase 7 not yet validated, R2 artifact numerically wrong until
the ExecuTorch forward is patched, Qwen3-1.7B 8da4w export terminated
unfinished (bf16 done: 22.59%, 3.44 GB), MiniCPM5 QNN compile
blocked on host RAM.
