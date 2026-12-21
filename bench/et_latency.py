"""ExecuTorch .pte latency harness (Phase 6, workstream B).

Measures, per repetition: TTFT = prefill forward over the prompt,
decode = greedy single-token steps with KV cache (start_pos).
Reports medians over repetitions, peak RSS of this process, and the
exact conditions. x86 host numbers are RELATIVE (config vs config),
not phone numbers.

Usage:
  python bench/et_latency.py models/qwen3_0_6b_xnnpack_8da4w.pte \
      --prompt-tokens 128 --gen-tokens 64 --reps 5 --warmup 2
That path is the legacy Phase 0/1 artifact: incomplete RoPE params
(rope_theta, interleaved vs rotate_half, QK-norm order). Phase 6
says its KV cache was the default 128; the Phase 0 JSON conditions
say max_seq 2048. Those two records disagree. The fixed-params g128
file is models/phase6_raw/qwen3_0_6b_xnnpack_8da4w_g128.pte.
Thread control is via environment (OMP_NUM_THREADS etc.) set by caller;
the values in effect are recorded.
"""
import argparse, json, os, resource, statistics, time

os.environ.setdefault("HF_HUB_OFFLINE", "1")


def load_method(path):
    from executorch.extension.llm.custom_ops import custom_ops  # noqa: F401
    from executorch.kernels import quantized  # noqa: F401
    from executorch.runtime import Runtime
    t = time.perf_counter()
    prog = Runtime.get().load_program(path)
    method = prog.load_method("forward")
    return method, time.perf_counter() - t


def run_once(method, prompt_ids, gen_tokens):
    import torch
    ids = torch.tensor([prompt_ids], dtype=torch.long)
    t = time.perf_counter()
    out = method.execute([ids, torch.tensor([0])])[0]
    ttft = time.perf_counter() - t
    logits = out[0, -1] if out.dim() == 3 else out.flatten()
    nxt = int(logits.argmax())
    pos = len(prompt_ids)
    decode_times = []
    generated = [nxt]
    for _ in range(gen_tokens - 1):
        t = time.perf_counter()
        out = method.execute([torch.tensor([[nxt]]), torch.tensor([pos])])[0]
        decode_times.append(time.perf_counter() - t)
        logits = out[0, -1] if out.dim() == 3 else out.flatten()
        nxt = int(logits.argmax())
        generated.append(nxt)
        pos += 1
    return ttft, decode_times, generated


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pte")
    ap.add_argument("--prompt-tokens", type=int, default=128)
    ap.add_argument("--gen-tokens", type=int, default=64)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--seed", type=int, default=17)
    args = ap.parse_args()

    # Deterministic pseudo-prompt: token ids in a safe mid-vocab range.
    # Latency of dense decode does not depend on token values.
    prompt_ids = [1000 + (i * 7919 + args.seed) % 30000
                  for i in range(args.prompt_tokens)]

    method, load_s = load_method(args.pte)
    for _ in range(args.warmup):
        run_once(method, prompt_ids, min(args.gen_tokens, 8))

    ttfts, decode_medians, generated = [], [], None
    for _ in range(args.reps):
        ttft, dts, generated = run_once(method, prompt_ids, args.gen_tokens)
        ttfts.append(ttft * 1000)
        decode_medians.append(statistics.median(dts) * 1000)

    rss_peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    result = {
        "pte": args.pte,
        "file_bytes": os.path.getsize(args.pte),
        "load_s": load_s,
        "prompt_tokens": args.prompt_tokens,
        "gen_tokens": args.gen_tokens,
        "repetitions": args.reps,
        "warmup_reps": args.warmup,
        "ttft_ms_median": statistics.median(ttfts),
        "ttft_ms_all": ttfts,
        "decode_ms_per_token_median": statistics.median(decode_medians),
        "decode_ms_per_token_rep_medians": decode_medians,
        "decode_tok_s": 1000.0 / statistics.median(decode_medians),
        "rss_peak_bytes": rss_peak,
        "env_threads": {k: os.environ.get(k) for k in
                        ("OMP_NUM_THREADS", "MKL_NUM_THREADS",
                         "XNNPACK_NUM_THREADS")},
        "cpu_count": os.cpu_count(),
        "generated_first16": generated[:16],
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
