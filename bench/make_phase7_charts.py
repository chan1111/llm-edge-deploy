"""Phase 7 chart: R1 8da4w fake-quant sensitivity (from results JSON).

    python bench/make_phase7_charts.py
    # writes docs/assets/phase7_r1_quant_loss.svg (+ .png)

Every number is read from results/phase7-r1-quant-loss.json (which in
turn embeds the Phase 6 ET measurements for comparison); nothing is
hand-entered. SVG output is deterministic: fixed hashsalt, no date
metadata (matplotlib 3.11.2, same as CI).
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

matplotlib.rcParams["svg.hashsalt"] = "phase7-r1-quant-loss"

ROOT = Path(__file__).parent.parent
RESULTS = ROOT / "results" / "phase7-r1-quant-loss.json"
OUT = ROOT / "docs" / "assets"


def main() -> None:
    d = json.loads(RESULTS.read_text())
    sim = {r["label"]: r["perplexity_delta_pct"]
           for r in d["sensitivity"]["r1"]["results"]}
    et = d["et_measured_phase6"]

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.6),
                             gridspec_kw={"width_ratios": [1.35, 1]})

    # Panel A: only-one-class-quantized (g32), sorted descending.
    labels_a = [
        ("only_embedding_g32", "embedding (tied, both)"),
        ("only_embedding_head_g32_input_fp32", "embedding head only"),
        ("only_embedding_input_g32_head_fp32", "embedding input only"),
        ("only_mlp_g32", "MLP (gate+up+down)"),
        ("only_mlp_down_g32", "mlp down"),
        ("only_mlp_gate_g32", "mlp gate"),
        ("only_mlp_up_g32", "mlp up"),
        ("only_attention_g32", "attention (q+k+v+o)"),
        ("only_attn_o_g32", "attn o"),
        ("only_attn_q_g32", "attn q"),
        ("only_attn_k_g32", "attn k"),
        ("only_attn_v_g32", "attn v"),
        ("activation_only_int8", "activation int8 only"),
    ]
    rows = [(lab, sim[key]) for key, lab in labels_a if key in sim]
    rows.sort(key=lambda r: r[1])
    ax = axes[0]
    bars = ax.barh([r[0] for r in rows], [r[1] for r in rows])
    for b, (_, v) in zip(bars, rows):
        ax.annotate(f"{v:+.1f}%", (v, b.get_y() + b.get_height() / 2),
                    ha="left", va="center", fontsize=8,
                    xytext=(3, 0), textcoords="offset points")
    ax.set_xlabel("perplexity delta vs HF fp32 (%), only this class 4-bit g32")
    ax.set_title("Only-one-class-quantized sensitivity (R1, fake-quant)",
                 fontsize=11)
    ax.margins(x=0.22)
    ax.spines[["top", "right"]].set_visible(False)

    # Panel B: full simulation vs ET measured, and layer blocks.
    ax = axes[1]
    labels_b = [
        ("full_weight_only_g32", "sim weight-only g32"),
        ("full_weight_act_g32", "sim weight+act g32"),
        ("full_weight_only_g128", "sim weight-only g128"),
        ("full_weight_act_g128", "sim weight+act g128"),
    ]
    xs = [lab for key, lab in labels_b if key in sim]
    ys = [sim[key] for key, _ in labels_b if key in sim]
    bars = ax.bar(xs, ys, label="fake-quant simulation")
    for b, v in zip(bars, ys):
        ax.annotate(f"{v:+.0f}%", (b.get_x() + b.get_width() / 2, v),
                    ha="center", va="bottom", fontsize=8)
    for g, xpos in (("g32", 0.5), ("g128", 2.5)):
        v = et[g]["perplexity_delta_pct"]
        ax.plot([xpos - 0.9, xpos + 0.9], [v, v], color="crimson",
                linewidth=2)
        ax.annotate(f"ET measured {g} {v:+.0f}%", (xpos, v),
                    ha="center", va="bottom", fontsize=8, color="crimson",
                    xytext=(0, 3), textcoords="offset points")
    ax.set_ylabel("perplexity delta vs HF fp32 (%)")
    ax.set_title("Full-model simulation vs ET artifact (Phase 6)",
                 fontsize=11)
    ax.tick_params(axis="x", labelrotation=18, labelsize=8)
    for tick in ax.get_xticklabels():
        tick.set_ha("right")
    ax.margins(y=0.2)
    ax.spines[["top", "right"]].set_visible(False)

    fig.tight_layout()
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("svg", "png"):
        p = OUT / f"phase7_r1_quant_loss.{ext}"
        fig.savefig(p, dpi=160, bbox_inches="tight",
                    metadata={"Date": None} if ext == "svg" else None)
        print(p.relative_to(ROOT), p.stat().st_size, "bytes")
    plt.close(fig)


if __name__ == "__main__":
    main()
