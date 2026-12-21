# Experiment records

One file per phase. Each record separates:

1. **Thinking** — hypothesis and why this experiment, before running it
2. **Process** — what was actually done, failures and workarounds included
3. **Results** — raw numbers with measurement conditions
4. **Analysis** — what the numbers mean, what remains unmeasured

Read [docs/FINDINGS.zh-TW.md](../FINDINGS.zh-TW.md) for the conclusions. These files are the lab notes. [docs/ERRATA.md](../ERRATA.md) lists claims that are not results.

- Phase 0: [phase0-qwen3-control.md](phase0-qwen3-control.md)
- Phase 1: [phase1-quantization.md](phase1-quantization.md)
- Phase 2: [phase2-mobilellm-r1.md](phase2-mobilellm-r1.md)
- Phase 3: [phase3-mobilemoe.md](phase3-mobilemoe.md)
- Phase 4: [phase4-mobilellm-r2.md](phase4-mobilellm-r2.md)
- Phase 5 (LiteRT-LM, llama.cpp, QNN compile-only): [phase5-litert-qnn.md](phase5-litert-qnn.md). Design: [../phase5-design.zh-TW.md](../phase5-design.zh-TW.md).
- Phase 6 (latency / accuracy / quantization Pareto, and the R1 real-valued RoPE ONNX export): [phase6-latency-accuracy-pareto.md](phase6-latency-accuracy-pareto.md), [phase6-onnx-real-rope.md](phase6-onnx-real-rope.md). [phase6-onnx-rescue.md](phase6-onnx-rescue.md) is the old filename and only points here.
- Phase 7 (R1 quantization root cause / decode-context curve): [phase7-r1-quant-loss.md](phase7-r1-quant-loss.md), [phase7-decode-context.md](phase7-decode-context.md).
