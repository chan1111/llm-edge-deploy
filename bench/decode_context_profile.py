"""Phase 7: locate the Qwen3-0.6B 8da4w decode-vs-context jump.

Phase 6 found decode 15.7 / 20.8 / 82.0 ms/token at prompt 128/256/512
on a shared host (~1.5-core quota). Suspects: llama::custom_sdpa /
llama::update_cache slow path past some cache size, or host
quota/contention collapsing parallelism. This script separates *work*
(process CPU time, all threads) from *waiting* (wall time):

  sweep   Interleaved fixed-start_pos decode: prefill once to max ctx,
          then decode single tokens at shuffled start_pos values.
          Cache allocation (max_seq 2048) is identical for every point;
          only the effective context length changes. Round-robin order
          cancels load drift; min/p25/median + CPU time are reported
          because contention only ever adds wall time.
  seq     Phase-6 protocol replication: prefill ctx, then sequential
          greedy-position decode tokens, per ctx.
  etdump  ET profiler (enable_etdump) per ctx in a subprocess: op-group
          time shares (custom_sdpa / update_cache / delegate / other).
          Debug buffer goes to outputs/ (NOT /tmp: 512MB tmpfs) and is
          deleted after parsing. ETDump logging inflates absolutes;
          shares are the evidence.
  micro   Standalone llama::custom_sdpa / update_cache kernels via
          torch.ops at Qwen3-0.6B shapes, vs start_pos.

Usage (from repo root):
  .venv/bin/python bench/decode_context_profile.py sweep --reps 15
  .venv/bin/python bench/decode_context_profile.py seq
  .venv/bin/python bench/decode_context_profile.py etdump --ctx 128,256,512,1024
  .venv/bin/python bench/decode_context_profile.py micro
  taskset -c 0 .venv/bin/python bench/decode_context_profile.py sweep --reps 8

Artifact: the fixed-params g128 .pte from Phase 6
(models/phase6_raw/qwen3_0_6b_xnnpack_8da4w_g128.pte, max_seq 2048).
models/qwen3_0_6b_xnnpack_8da4w.pte is the legacy pre-fix artifact
(wrong RoPE params, KV cache 128) and must not be used here.
"""
import argparse
import json
import os
import random
import statistics
import subprocess
import sys
import time

os.environ.setdefault("HF_HUB_OFFLINE", "1")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_PTE = "models/phase6_raw/qwen3_0_6b_xnnpack_8da4w_g128.pte"
CTXS = [64, 128, 192, 256, 320, 384, 448, 512, 768, 1024]


def loadavg():
    with open("/proc/loadavg") as f:
        return [float(x) for x in f.read().split()[:3]]


def load_method(pte, etdump=False, debug_buffer=0):
    from executorch.extension.llm.custom_ops import custom_ops  # noqa: F401
    from executorch.kernels import quantized  # noqa: F401
    from executorch.runtime import Runtime

    kw = {}
    if etdump:
        kw = dict(enable_etdump=True, debug_buffer_size=debug_buffer)
    prog = Runtime.get().load_program(os.path.join(ROOT, pte), **kw)
    return prog, prog.load_method("forward")


def prompt_ids(n, seed=17):
    import torch

    return torch.tensor(
        [[1000 + (i * 7919 + seed) % 30000 for i in range(n)]],
        dtype=torch.long)


def prefill(method, n):
    import torch

    t = time.perf_counter()
    method.execute([prompt_ids(n), torch.tensor([0])])
    return (time.perf_counter() - t) * 1000


def decode_tok(method, pos, token=1234):
    """One decode step; returns (wall_ms, cpu_ms). CPU = process_time,
    i.e. summed over all threads: work done, excluding waiting."""
    import torch

    w = time.perf_counter()
    c = time.process_time()
    method.execute([torch.tensor([[token]]), torch.tensor([pos])])
    return (time.perf_counter() - w) * 1000, (time.process_time() - c) * 1000


def pct(sorted_vals, q):
    return sorted_vals[min(len(sorted_vals) - 1, int(q * len(sorted_vals)))]


def summarize(walls, cpus):
    w, c = sorted(walls), sorted(cpus)
    return {
        "wall_ms_min": w[0], "wall_ms_p25": pct(w, 0.25),
        "wall_ms_median": statistics.median(w), "wall_ms_all": walls,
        "cpu_ms_min": c[0], "cpu_ms_median": statistics.median(c),
        "cpu_ms_all": cpus,
        "effective_cores_at_median": statistics.median(c) / statistics.median(w),
    }


def cmd_sweep(args):
    ctxs = [int(x) for x in args.ctx.split(",")]
    _, method = load_method(args.pte)
    out = {"mode": "sweep", "pte": args.pte,
           "file_bytes": os.path.getsize(os.path.join(ROOT, args.pte)),
           "affinity_cpus": sorted(os.sched_getaffinity(0)),
           "loadavg_start": loadavg(), "reps": args.reps, "points": {}}
    out["prefill_max_ms"] = prefill(method, max(ctxs))
    for c in ctxs:  # warmup each position once
        decode_tok(method, c)
    walls = {c: [] for c in ctxs}
    cpus = {c: [] for c in ctxs}
    rng = random.Random(0)
    out["loadavg_per_rep"] = []
    for _ in range(args.reps):
        order = ctxs[:]
        rng.shuffle(order)
        for c in order:
            w, cpu = decode_tok(method, c)
            walls[c].append(w)
            cpus[c].append(cpu)
        out["loadavg_per_rep"].append(loadavg())
    for c in ctxs:
        out["points"][str(c)] = summarize(walls[c], cpus[c])
    out["loadavg_end"] = loadavg()
    print(json.dumps(out, indent=2))


def cmd_seq(args):
    ctxs = [int(x) for x in args.ctx.split(",")]
    _, method = load_method(args.pte)
    out = {"mode": "seq", "pte": args.pte,
           "file_bytes": os.path.getsize(os.path.join(ROOT, args.pte)),
           "affinity_cpus": sorted(os.sched_getaffinity(0)),
           "loadavg_start": loadavg(), "gen_tokens": args.gen, "points": {}}
    for ctx in ctxs:
        ttft = prefill(method, ctx)
        pairs = [decode_tok(method, ctx + i) for i in range(args.gen)]
        s = summarize([p[0] for p in pairs], [p[1] for p in pairs])
        s["ttft_ms"] = ttft
        s["loadavg_after"] = loadavg()
        out["points"][str(ctx)] = s
    out["loadavg_end"] = loadavg()
    print(json.dumps(out, indent=2))


def _etdump_one(pte, ctx, tokens):
    """Run in a subprocess: fresh program so the debug buffer holds only
    this ctx. No prefill (cache zeros; timing of dense ops does not
    depend on values, and prefill intermediates would flood the buffer).
    Inspector collates each op instance into one event whose
    perf_data.raw list holds one duration per execute, in order; the
    first token (delegate init) is dropped and per-token group sums
    are medianed over the remaining tokens."""
    import collections

    tmpdir = os.path.join(ROOT, "outputs", "phase7_etdump_tmp")
    os.makedirs(tmpdir, exist_ok=True)
    etdp = os.path.join(tmpdir, f"ctx{ctx}.etdp")
    dbg = os.path.join(tmpdir, f"ctx{ctx}_debug.bin")
    prog, method = load_method(pte, etdump=True, debug_buffer=int(2e8))
    walls = [decode_tok(method, ctx)[0] for _ in range(tokens)]
    prog.write_etdump_result_to_file(etdp, dbg)
    del prog, method
    from executorch.devtools import Inspector
    from executorch.devtools.inspector import TimeScale

    insp = Inspector(etdump_path=etdp, source_time_scale=TimeScale.NS,
                     target_time_scale=TimeScale.MS)
    agg = collections.Counter()
    cnt = collections.Counter()
    per_token = collections.defaultdict(lambda: [0.0] * tokens)
    for eb in insp.event_blocks:
        if eb.name != "Execute":
            continue
        for e in eb.events:
            raw = e.perf_data.raw if e.perf_data else []
            raw = raw if isinstance(raw, list) else [raw]
            agg[e.name] += sum(raw)
            cnt[e.name] += 1
            for i, v in enumerate(raw[:tokens]):
                per_token[e.name][i] += v
    os.remove(etdp)
    os.remove(dbg)
    # Top-level partition: DELEGATE_CALL + named operator events
    # (OPERATOR_CALL is their parent total; XNNPACK-internal events are
    # children of DELEGATE_CALL -- summing everything double-counts).
    def group_series(name):
        return per_token.get(name, [0.0] * tokens)

    other = [0.0] * tokens
    for name, series in per_token.items():
        if name in ("OPERATOR_CALL", "DELEGATE_CALL", "Method::execute",
                    "llama::custom_sdpa.out", "llama::update_cache.out",
                    "native_call_embedding_4bit.dtype_out") \
                or name[0].isupper():
            continue
        other = [a + b for a, b in zip(other, series)]
    series = {
        "custom_sdpa": group_series("llama::custom_sdpa.out"),
        "update_cache": group_series("llama::update_cache.out"),
        "delegate_call": group_series("DELEGATE_CALL"),
        "embedding_4bit": group_series(
            "native_call_embedding_4bit.dtype_out"),
        "other_operators": other,
    }
    execute = group_series("Method::execute")
    # Drop token 0 (delegate init); median the rest, share vs the
    # median execute of the same tokens.
    groups = {k: statistics.median(v[1:]) for k, v in series.items()}
    total = statistics.median(execute[1:])
    return {"ctx": ctx, "tokens_in_dump": tokens, "wall_ms_all": walls,
            "execute_ms_per_token_all": execute,
            "execute_ms_median_excl_first": total,
            "groups_ms_median_per_token": groups,
            "groups_ms_per_token_all": series,
            # median of per-token shares (group medians / execute
            # median mixes tokens and can sum far from 100%)
            "groups_share_pct": {
                k: statistics.median(
                    [100.0 * a / b for a, b in zip(v[1:], execute[1:])])
                for k, v in series.items()},
            "counts_per_token": {k: cnt[k] for k in
                                 ("llama::custom_sdpa.out",
                                  "llama::update_cache.out",
                                  "DELEGATE_CALL")},
            "top_events_ms_total": dict(agg.most_common(12))}


def cmd_etdump(args):
    if args.one is not None:  # subprocess worker
        print(json.dumps(_etdump_one(args.pte, args.one, args.tokens)))
        return
    out = {"mode": "etdump", "pte": args.pte, "points": {}}
    for ctx in [int(x) for x in args.ctx.split(",")]:
        r = subprocess.run(
            [sys.executable, os.path.abspath(__file__), "etdump",
             "--pte", args.pte, "--one", str(ctx),
             "--tokens", str(args.tokens)],
            capture_output=True, text=True, cwd=ROOT)
        if r.returncode != 0:
            out["points"][str(ctx)] = {"error": r.stderr[-2000:]}
        else:
            out["points"][str(ctx)] = json.loads(r.stdout.strip().splitlines()[-1])
        out["points"][str(ctx)]["loadavg_after"] = loadavg()
    print(json.dumps(out, indent=2))


def cmd_micro(args):
    """Standalone kernels at Qwen3-0.6B shapes: 28 layers, 16 q heads,
    8 kv heads, head_dim 128, cache [1, 2048, 8, 128] fp32.
    custom_sdpa x28 = one token's attention; update_cache x56."""
    import torch
    from executorch.extension.llm.custom_ops import custom_ops  # noqa: F401

    torch.manual_seed(0)
    layers, max_seq = 28, 2048
    q = torch.randn(1, 1, 16, 128)
    kc = torch.randn(1, max_seq, 8, 128)
    vc = torch.randn(1, max_seq, 8, 128)
    new_kv = torch.randn(1, 1, 8, 128)
    out = {"mode": "micro", "torch_threads": torch.get_num_threads(),
           "affinity_cpus": sorted(os.sched_getaffinity(0)),
           "loadavg_start": loadavg(), "points": {}}
    ctxs = [int(x) for x in args.ctx.split(",")]
    sdpa = torch.ops.llama.custom_sdpa.default
    upd = torch.ops.llama.update_cache.default
    for ctx in ctxs:  # warmup
        sdpa(q, kc, vc, ctx)
        upd(new_kv, kc, ctx)
    rng = random.Random(0)
    res = {c: {"sdpa28": [], "upd56": []} for c in ctxs}
    for _ in range(args.reps):
        order = ctxs[:]
        rng.shuffle(order)
        for ctx in order:
            for name, fn, n in (("sdpa28", lambda: sdpa(q, kc, vc, ctx), layers),
                                ("upd56", lambda: upd(new_kv, kc, ctx), 2 * layers)):
                w = time.perf_counter()
                c = time.process_time()
                for _ in range(n):
                    fn()
                res[ctx][name].append(((time.perf_counter() - w) * 1000,
                                       (time.process_time() - c) * 1000))
    for ctx in ctxs:
        out["points"][str(ctx)] = {
            k: {"wall_ms_min": min(x[0] for x in v),
                "wall_ms_median": statistics.median([x[0] for x in v]),
                "cpu_ms_min": min(x[1] for x in v),
                "cpu_ms_median": statistics.median([x[1] for x in v])}
            for k, v in res[ctx].items()}
    out["loadavg_end"] = loadavg()
    print(json.dumps(out, indent=2))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="mode", required=True)
    for name, fn in (("sweep", cmd_sweep), ("seq", cmd_seq),
                     ("etdump", cmd_etdump), ("micro", cmd_micro)):
        p = sub.add_parser(name)
        p.add_argument("--pte", default=DEFAULT_PTE)
        p.add_argument("--ctx", default=",".join(map(str, CTXS)))
        p.add_argument("--reps", type=int, default=15)
        p.add_argument("--gen", type=int, default=32)
        p.add_argument("--tokens", type=int, default=4)
        p.add_argument("--one", type=int, default=None)
        p.set_defaults(fn=fn)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
