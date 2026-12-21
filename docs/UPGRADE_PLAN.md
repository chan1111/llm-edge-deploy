# Upgrade plan: from export-coverage experiment to credible on-device deployment benchmark

> **HISTORICAL PLAN.** Written before Phase 6. Do not read "no latency" or "no accuracy" below as the current state of this repo. Current conclusions are README.md and docs/ERRATA.md. Section 0 separates the gaps at the time this plan was written, what Phase 6–7 closed, and what is still open. Sections 1–9, including the cost table and the method, are the plan as proposed. No GPU spend is authorized by this document; §7 proposes a budget.

## 0. Where the project stands

### Gaps at the time this plan was written

Measured then (Phases 0–4): ExecuTorch/XNNPACK delegate coverage and
artifact size for Qwen3-0.6B/1.7B and the Mobile family (R1-950M,
MobileMoE-S, R2-2.5B), bf16 vs 8da4w; ONNX export success on Qwen3 and
failure on all three Mobile models with root causes; MobileMoE official
`.pte` reproduced byte-identically; FLOPs-weighted coverage as an
analytic estimate (93–95% at context ≤1024).

Gaps this plan was written against:

1. **No latency anywhere.** Every ET result said "not measured".
2. **No accuracy anywhere.** Quantization loss was unquantified; a schema
   audit of the 13 Phase 0–4 result files found `accuracy` absent in all
   13 and `latency` documented-null in 9 (see §6).
3. **A correctness hole was unquantified**: ET 1.6 silently drops R2's
   embedding norm and logit soft cap. The drop was known; its effect on
   the output was not.
4. **ONNX failure was recorded, not challenged.** "ONNX can't" meant
   "ONNX can't unmodified".
5. **No charts, high reproduce cost.** Numbers lived in prose and JSON;
   rerunning anything required reading phase records and guessing pins.

### What Phase 6–7 actually closed

- Phase 6 measured x86 latency and accuracy for the configs it ran, ran
  the quantization group sweep, and ran the R2 ablation. The embedding-norm
  and soft-cap drops are quantified on the HF reference. The `.pte` still
  omits both ops (still open).
- Phase 6 adapted R1 ONNX export to real-valued RoPE. Unmodified R1 export
  still fails. The adaptation exports fp32 and matches HF within 1.28e-04
  logit max abs on one 13-token prompt. That graph is not a quantized
  deployable artifact (still open).
- Phase 7 explained the R1 quantization loss with a fake-quant simulation,
  and explained the decode-context curve. Mixed precision was not validated
  end to end.
- The pip runtime does contain `llama::custom_sdpa` and `update_cache`.
  Phase 6 used them. The Phase 0–4 records were updated on 2026-12-21.
  MobileMoE's torchao kernels on x86 are a separate gap (still open).

### Still open

1. No on-device or NPU latency.
2. Perplexity only on 16 prompts. Qwen3 uses 296 teacher-forcing positions; R1 uses 355.
3. R1 mixed precision is not validated end to end.
4. The R2 `.pte` still drops embedding norm and soft cap, so it is not a deployable R2.
5. Qwen3-1.7B 8da4w export never finished.
6. MobileMoE cannot run on the x86 pip runtime (torchao kernels).
7. The real-valued RoPE ONNX graph is fp32 without KV cache, not a quantized deployable artifact.
8. `make reproduce` does not regenerate schema-v1 JSON.

## 1. What "10x better" means, measurably

Not more models, not more routes. The upgrade is from *describing
exports* to *supporting a deployment decision*. Concretely, done means:

| # | Criterion | Target |
|---|---|---|
| 1 | Every headline config has latency | TTFT + decode ms/token, median of ≥5 runs, threads and prompt/gen lengths stated |
| 2 | Every quantized config has accuracy | top-1 agreement + perplexity delta vs fp32 reference on a fixed text set |
| 3 | Correctness holes quantified | R2 soft-cap/norm drop measured in logit space, with a fix or a documented bound |
| 4 | Claims are falsifiable | ONNX export adaptation (real-valued RoPE) attempted; result reported either way |
| 5 | One-command reproduce | `make reproduce MODEL=... ROUTE=...` regenerates a result JSON that passes schema validation |
| 6 | Results are visual | charts generated from result JSON by script, zero hand-entered numbers |
| 7 | Schema enforced | CI fails if a new result file lacks latency/accuracy or a documented reason |

If a workstream does not move one of these numbers, it is cut (§8).

## 2. Workstream A — correctness verification

**Outcome, not the method below.** Phase 6–7 measured accuracy and the R2
ablation for the configs they ran. What remains is in §0: the prompt set,
R1 mixed precision not validated end to end, and an R2 `.pte` that is
still not deployable. Those measurements are in the Phase 6–7 records.
The method below is the plan as proposed.

**Question:** does the deployed artifact compute the same function as the
reference model, and what does quantization cost?

Method:
- Reference: HF fp32 (Qwen3, R1) / bf16 (R2, memory) greedy forward on a
  fixed prompt set (32 prompts, checked into `bench/prompts.jsonl`,
  mixed EN/zh-TW, lengths 16–512 tokens).
- Metrics per config: top-1 next-token agreement over ≥512 positions,
  logit cosine similarity, max |Δlogit|, perplexity on a fixed held-out
  text slice (state source and token count; small is fine if fixed).
- **R2 soft-cap isolation**: run R2 reference three ways — full model,
  soft-cap removed, embedding-norm removed — to bound each dropped op's
  effect before blaming the artifact. Then compare artifact vs the
  ablated reference: residual diff should be quantization only.
- Fix path if impact is material: patch the ET llama transformer export
  to emit the two ops (they are elementwise; the partition cost is ~2
  nodes) and re-export. Report upstream-worthy diff separately; do not
  silently fork.

Success: accuracy block filled for every existing config; R2 gap bounded
numerically; if top-1 agreement < 95% for any 8da4w config, that config
is flagged in README, not buried.

Cost: CPU-only for Qwen3-0.6B/R1 reference forwards (slow but free);
R2 reference wants one GPU session (~30 min) or patient CPU. Budget in §7.

## 3. Workstream B — latency

**Outcome.** The belief that the pip runtime lacked
`llama::custom_sdpa` / `update_cache` was wrong. Phase 6 used those
kernels for x86 latency. The Phase 0–4 records were updated on
2026-12-21. On-device and NPU latency were not measured (§0). The method
below is the plan as proposed.

**Blocker status: removed [done 2026-12-17].** The pip runtime was
believed to lack `llama::custom_sdpa`/`update_cache`. It does not: the
kernels ship in the wheel and register on import —

```python
from executorch.extension.llm.custom_ops import custom_ops  # noqa
from executorch.kernels import quantized                     # noqa
from executorch.runtime import Runtime
```

Verified locally (executorch 1.6.0, x86, 4 cores): Qwen3-0.6B 8da4w
`.pte` loads in ~1.4 s, first forward 0.25 s, subsequent decode steps
11–55 ms/token (noisy, unwarmed, single prompt — a smoke test, not a
benchmark). Logits are sane (bf16 and 8da4w top-5 overlap). No source
build needed; the fallback path, had this failed, was building the LLM
runner from source (`install_executorch.sh` / `cmake --workflow
--preset llm-release`, `EXECUTORCH_BUILD_EXTENSION_LLM_RUNNER=ON`),
estimated half a day including toolchain friction. That cost is now $0
and ~0 hours. Phase 6 then used these kernels for the x86 latency runs.
The Phase 0–4 records were updated on 2026-12-21; they are not waiting
on this workstream to land.

Method:
- `bench/et_latency.py`: load `.pte`, warmup 3 prompts, then ≥5 measured
  runs; report TTFT (prefill, prompt 128/512/1024), decode ms/token and
  tok/s (gen 128), peak RSS, thread sweep 1/2/4 (x86 host) via XNNPACK
  threadpool controls where exposed.
- Same prompts as Workstream A so latency and accuracy describe the same
  workload.
- ONNX Runtime gets the identical harness for Qwen3 (the only route that
  exported), KV-cache caveat stated.
- **Honesty label**: x86 numbers are *relative* (bf16 vs 8da4w, route vs
  route, thread scaling). They are not phone numbers and will be
  labelled as such everywhere. Arm64 device numbers require hardware we
  do not have; the harness is written so a device run is a rerun, not a
  rewrite.

Success: latency block filled for Qwen3-0.6B bf16/8da4w + ONNX fp32/int8
locally at $0; Mobile configs measured wherever their `.pte` files exist
or in one rented session (§7).

## 4. Workstream C — quantization Pareto sweep

**Outcome.** Phase 6 ran the group sweep. The method below is the plan
as proposed. Remaining limits are in §0.

**Question:** is 8da4w group128 actually the right point, or just the
default?

Sweep on Qwen3-0.6B (free, local) then confirm the winner on R1:
group size {32, 64, 128, 256} × weight bits {4, 8} where the recipe
supports it, embedding quantization on/off. Each point: size, coverage,
latency (B), accuracy (A). Output is a Pareto plot (size vs perplexity
delta, bubble = decode tok/s), not a table of everything.

Success: a defensible sentence of the form "group64 costs +X MB, buys
Y% perplexity, changes decode by Z%", or "the default is already on the
frontier" — either is a result.

Cost: exports are CPU-bound (R1 8da4w export took ~19 min on a pod CPU;
Qwen3-0.6B locally is faster). Local sweep ≈ an evening of wall time,
$0. R1 confirmation: one rented session.

## 5. Workstream D — ONNX export adaptation (real-valued RoPE)

**Outcome.** Unmodified R1 export still fails. The adaptation exports fp32 and matches HF within 1.28e-04 logit max abs on one 13-token prompt.

**Plan as proposed.** Question: what does it actually cost to make the Mobile family
export to ONNX, and is the result competitive?

Attempts, in order of expected value:
1. **R1/R2 complex RoPE → real-valued cos/sin rewrite** in a local
   modeling copy (never modify upstream weights/code in place). This is
   the known fix for the dynamo failure. Measure: lines changed, export
   success, node count, ORT CPU latency vs ET on identical prompts,
   accuracy vs reference (the rewrite must be numerically identical —
   prove it, don't assert it).
2. **R2 `rms_norm` decomposition** for the legacy exporter (or confirm
   dynamo path makes it moot).
3. **MobileMoE static routing**: replace `if not mask.any()` with
   static-shape masked computation. Expected outcome is export success
   with poor partition (no fused quantized MoE op in ORT CPU EP);
   quantifying "exports but slow" is the point.

Success: each attempt ends in a number — exported or not, rewrite cost,
latency ratio vs ET. "ONNX can't" becomes "ONNX costs N lines and runs
X× slower/faster", which is a claim a reviewer can check.

Cost: local CPU for R1 attempt; MoE attempt may want RAM headroom
(rented session, §7). Timebox: half a day per attempt, then write up
the failure — a bounded negative result beats an open-ended sink.

## 6. Workstream E — reproducibility & presentation

This section is the plan as proposed, including the "still to do" list
as it stood when the plan was written. Current gaps are §0.
`make reproduce` still does not regenerate schema-v1 JSON.

Done already **[2026-12-17]**:
- `bench/results_schema.py`: canonical schema (v1) + validator. Rule:
  latency/accuracy may be null only with an explicit note; silence is an
  error. Audit of the 13 Phase 0–4 files: **9 errors** (accuracy absent
  in all 9 runnable-artifact files), **46 warnings** (missing
  schema_version/date/status, one aggregate file that should be split,
  legacy latency field name). Export-failure files are correctly exempt
  from latency/accuracy. That 2026-12-17 count is not the current gate.
  `bench/validate_results.py` `BASELINE` is empty: those partition
  files now set `accuracy` to null with an `accuracy_note`, or point
  at a later measurement. Phase 6 measurements are in
  `results/phase6-*.json`.
- `bench/make_charts.py`: three charts generated from result JSON into
  `docs/assets/` (coverage bf16 vs 8da4w, artifact size, node-count vs
  FLOPs-weighted coverage), PNG+SVG, no hand-entered numbers; the
  FLOPs series is computed in-code with assumptions stated and labelled
  "analytic est." on the chart.
- Tests: `tests/test_results_schema.py` (5 tests) + existing coverage
  tests, 7 passed.

Still to do when this plan was written (not current status):
- `requirements.lock` (executorch/torch/onnxruntime/transformers exact
  pins per phase; the 4.57.6-vs-5.x transformers split must be explicit).
  The lock file is checked in.
- `Makefile` targets: `make charts`, `make validate`, `make reproduce
  MODEL= ROUTE=` wrapping existing export scripts. Those targets exist.
  `make reproduce` still does not regenerate schema-v1 JSON, and it only
  wires the Qwen3-0.6B ONNX export step (§0, Makefile header).
- CI (GitHub Actions): run tests + schema validation + chart generation
  on every push; fail on schema errors beyond the legacy baseline. The
  workflow is `.github/workflows/ci.yml` (job `test-validate-charts`).
- README: current conclusions are README.md and docs/ERRATA.md. The
  "pip runtime lacks kernels" belief was wrong; Phase 6 used the kernels,
  and the Phase 0–4 records were updated on 2026-12-21. Phase 6–7
  measured x86 latency and accuracy for the configs they ran.
- Data-quality check (resolved 2026-12-17): `phase0-executorch-qwen3-1_7b-bf16.json`
  reports identical op counts to the 0.6B file (4480/1012). This is
  correct, not a copy error: Qwen3-0.6B and Qwen3-1.7B both have 28
  layers and 16 attention heads; they differ in hidden size (1024 vs
  2048), which changes tensor shapes and file size (1.19 GB vs 3.44 GB)
  but not graph op counts. No re-export needed to verify.

## 7. Cost estimate & proposed budget

This table is the plan as proposed, not a ledger of what was spent.

Most of this upgrade is local CPU and engineering time. Rented compute
is needed only where RAM/export time bites (R2 reference + export,
R1 Pareto confirmation, Mobile `.pte` latency if artifacts aren't local).

| Item | Where | Est. cost |
|---|---|---|
| A: Qwen3/R1 accuracy, R2 ablation (CPU, patient) | local | $0 |
| B: Qwen3 latency harness + runs | local | $0 |
| C: Qwen3 Pareto sweep | local | $0 |
| D: R1 ONNX export adaptation (real-valued RoPE) | local | $0 |
| E: schema/charts/CI/README | local | $0 |
| R2 reference forwards + re-export if soft-cap fix lands | RunPod CPU-heavy pod, ~1–2 h | ~$1–2 |
| R1 Pareto winner confirmation + Mobile latency session | RunPod, ~1–2 h | ~$1–2 |
| MoE static-routing attempt (RAM) | RunPod, ~1 h | ~$1 |
| Contingency (failed exports, reruns) | — | ~$2 |

**Proposed hard cap: US$8** for the whole upgrade, spent in at most two
sessions, each with a pre-written run list. First batch (all $0, start
immediately on approval): B harness + Qwen3 latency, A prompt set +
Qwen3/R1 accuracy, D R1 RoPE rewrite attempt. Sequencing constraint:
latency runs must not overlap the Phase 5 llama.cpp local-CPU sweep
(same 4 cores / ~8 GB RAM) or the numbers are polluted; write harness
and prompt set first, measure after Phase 5 finishes. Those three alone fill
the two biggest holes (latency, accuracy) and test the strongest claim
(ONNX) before any money moves.

## 8. Priority & cut order

The order below is the plan as proposed.

1. **B (latency)** — blocker already removed; highest credibility per hour.
2. **A (accuracy + R2 bound)** — a benchmark without accuracy is marketing.
3. **E (reproduce/CI/README)** — makes 1–2 stick; cheap.
4. **D (ONNX export adaptation, real-valued RoPE)** — strong claim, bounded timebox.
5. **C (Pareto sweep)** — nice depth; first to cut if time shrinks.
   Cut inside C: drop group256 and 8-bit arms before dropping models.
   Cut inside D: MoE attempt goes before R1 (R1 fix is likeliest to land).

## 9. Risks

- **x86 latency misread as phone latency.** Mitigation: label every
  number with hardware; report ratios, not absolutes, in headlines.
- **Accuracy reference drift** (transformers version changes numerics).
  Mitigation: pin versions in result JSON `versions{}`; schema requires it.
- **R2 fix turns into upstream archaeology.** Mitigation: timebox;
  a measured bound without a fix still satisfies criterion 3.
- **Export time explosion** (R2 8da4w export: 39 min on pod CPU).
  Mitigation: sweep on Qwen3, confirm once on Mobile; never sweep on R2.
- **Scope creep into Phase 5 routes** (LiteRT/QNN/llama.cpp). Those are
  separate work in flight; this plan deliberately does not touch them.
  When they land, they inherit the schema/harness from A/B/E for free —
  that inheritance is part of the 10x.
