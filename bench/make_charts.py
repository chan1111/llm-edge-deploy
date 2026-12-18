"""Generate README/doc charts from results/*.json. No hand-entered numbers:
every bar is read from a result file (FLOPs-weighted coverage is the one
analytic series, computed in flops_weighted_coverage() with stated
assumptions and labelled as an estimate on the chart).

    python bench/make_charts.py            # writes docs/assets/*.png + .svg

Charts:
  coverage_bf16_vs_8da4w   node-count delegate coverage, bf16 vs 8da4w
  artifact_size            .pte size bf16 vs 8da4w (MB, log scale annotated)
  node_vs_flops_coverage   node-count vs FLOPs-weighted coverage (ctx 1024)
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).parent.parent
RESULTS = ROOT / "results"
OUT = ROOT / "docs" / "assets"

# (label, bf16 result file, 8da4w result file)
PAIRS = [
    ("Qwen3-0.6B", "phase0-executorch-qwen3-0_6b-bf16.json",
     "phase1-executorch-qwen3-0_6b-8da4w.json"),
    ("MobileLLM-R1-950M", "phase2-executorch-mobilellm-r1-950m-bf16.json",
     "phase2-executorch-mobilellm-r1-950m-8da4w.json"),
    ("MobileLLM-R2-2.5B", "phase4-executorch-mobilellm-r2-2p5b-bf16.json",
     "phase4-executorch-mobilellm-r2-2p5b-8da4w.json"),
]

# Architecture dims for the analytic FLOPs estimate (decode, batch=1).
# Linear FLOPs/token = 2 * linear_params (all delegated under 8da4w);
# the only material non-delegated compute is custom_sdpa attention,
# 4 * dim * context per layer. Bookkeeping ops and RMSNorm mean are <0.1%.
ARCH = {
    "MobileLLM-R1-950M": dict(layers=22, dim=1536, kv_dim=384, ffn=6144,
                              vocab=128256, extra_per_layer=0),
    "MobileLLM-R2-2.5B": dict(layers=32, dim=2048, kv_dim=512, ffn=8192,
                              vocab=202048, extra_per_layer=2048 * 2048),
}


def load(name: str) -> dict:
    return json.loads((RESULTS / name).read_text())


def flops_weighted_coverage(label: str, context: int = 1024) -> float:
    m = ARCH[label]
    per_layer = (2 * m["dim"] ** 2 + 2 * m["dim"] * m["kv_dim"]
                 + 3 * m["dim"] * m["ffn"] + m["extra_per_layer"])
    linear_flops = 2 * (per_layer * m["layers"] + m["dim"] * m["vocab"])
    sdpa_flops = 4 * m["dim"] * context * m["layers"]
    return 100.0 * linear_flops / (linear_flops + sdpa_flops)


def _save(fig, name: str) -> list[Path]:
    OUT.mkdir(parents=True, exist_ok=True)
    paths = []
    for ext in ("png", "svg"):
        p = OUT / f"{name}.{ext}"
        fig.savefig(p, dpi=160, bbox_inches="tight")
        paths.append(p)
    plt.close(fig)
    return paths


def _grouped(labels, series: dict[str, list[float]], ylabel, title, fmt="{:.1f}"):
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    x = range(len(labels))
    width = 0.8 / len(series)
    for i, (name, values) in enumerate(series.items()):
        bars = ax.bar([xi + i * width for xi in x], values, width, label=name)
        for b, v in zip(bars, values):
            ax.annotate(fmt.format(v), (b.get_x() + b.get_width() / 2, v),
                        ha="center", va="bottom", fontsize=8)
    ax.set_xticks([xi + width * (len(series) - 1) / 2 for xi in x])
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=11)
    ax.legend(frameon=False, fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    ax.margins(y=0.18)
    return fig


def main() -> None:
    labels, bf16_cov, q_cov, bf16_mb, q_mb = [], [], [], [], []
    for label, bf, q in PAIRS:
        labels.append(label)
        bf16_cov.append(load(bf)["coverage_pct"])
        q_cov.append(load(q)["coverage_pct"])
        bf16_mb.append(load(bf)["file_bytes"] / 1e6)
        q_mb.append(load(q)["file_bytes"] / 1e6)

    written = []
    written += _save(_grouped(
        labels, {"bf16": bf16_cov, "8da4w (INT8 act / INT4 weight)": q_cov},
        "XNNPACK delegate coverage (% of graph nodes)",
        "Quantization gates delegation: node-count coverage"),
        "coverage_bf16_vs_8da4w")

    written += _save(_grouped(
        labels, {"bf16 .pte": bf16_mb, "8da4w .pte": q_mb},
        "artifact size (MB)",
        "Artifact size: bf16 vs 8da4w", fmt="{:.0f}"),
        "artifact_size")

    mob = [l for l in labels if l in ARCH]
    node = [q_cov[labels.index(l)] for l in mob]
    flops = [flops_weighted_coverage(l, 1024) for l in mob]
    fig = _grouped(
        mob, {"node-count coverage (measured)": node,
              "FLOPs-weighted coverage (analytic est., ctx 1024)": flops},
        "coverage (%)",
        "Node count dilutes coverage; compute coverage is >90%")
    fig.axes[0].set_ylim(0, 112)
    written += _save(fig, "node_vs_flops_coverage")

    # Phase 6 quantization Pareto: size vs perplexity delta (Qwen3 + R1).
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    for label, files, marker in [
        ("Qwen3-0.6B", [f"phase6-qwen3-0_6b-8da4w_g{g}.json"
                         for g in (32, 64, 128, 256)], "o"),
        ("MobileLLM-R1-950M", [f"phase6-mobilellm-r1-8da4w_g{g}.json"
                               for g in (32, 128)], "s"),
    ]:
        xs, ys = [], []
        for f in files:
            d = load(f)
            xs.append(d["size"]["file_bytes"] / 1e6)
            ys.append(d["accuracy"]["perplexity_delta_pct"])
            ax.annotate(f"g{f.split('_g')[1].split('.')[0]}",
                        (xs[-1], ys[-1]), fontsize=8,
                        xytext=(4, 4), textcoords="offset points")
        ax.plot(xs, ys, marker=marker, label=label)
    ax.set_yscale("log")
    ax.set_xlabel("artifact size (MB)")
    ax.set_ylabel("perplexity delta vs HF fp32 (%, log scale)")
    ax.set_title("Quantization Pareto: group size trades size for accuracy\n"
                 "(16 prompts, x86 host; relative comparison)")
    ax.legend(frameon=False, fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    written += _save(fig, "quantization_pareto")

    for p in written:
        print(p.relative_to(ROOT), p.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
