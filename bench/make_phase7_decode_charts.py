"""Phase 7 charts: Qwen3-0.6B decode vs context (from results JSON).

    .venv/bin/python bench/make_phase7_decode_charts.py
    # writes docs/assets/phase7_decode_context.{svg,png}
    #        docs/assets/phase7_decode_op_share.{svg,png}

Separate from bench/make_phase7_charts.py (R1 quant-loss chart, another
workstream) to avoid clobbering it. Every number is read from
results/phase7-decode-context.json; nothing is hand-entered. SVG output
is deterministic: fixed hashsalt, no date metadata (matplotlib 3.11.2).
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

matplotlib.rcParams["svg.hashsalt"] = "phase7-decode-context"

ROOT = Path(__file__).parent.parent
RESULTS = ROOT / "results" / "phase7-decode-context.json"
OUT = ROOT / "docs" / "assets"


def _save(fig, name: str) -> list[Path]:
    OUT.mkdir(parents=True, exist_ok=True)
    paths = []
    for ext in ("png", "svg"):
        p = OUT / f"{name}.{ext}"
        fig.savefig(p, dpi=160, bbox_inches="tight",
                    metadata={"Date": None} if ext == "svg" else None)
        paths.append(p)
    plt.close(fig)
    return paths


def main() -> None:
    d = json.loads(RESULTS.read_text())
    sweep = d["sweep"]["points"]
    ctxs = sorted(int(c) for c in sweep)
    wall_min = [sweep[str(c)]["wall_ms_min"] for c in ctxs]
    wall_med = [sweep[str(c)]["wall_ms_median"] for c in ctxs]
    cpu_med = [sweep[str(c)]["cpu_ms_median"] for c in ctxs]
    phase6 = d["phase6_reference"]  # {ctx: decode_ms_per_token}

    # --- decode ms vs context -------------------------------------------
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    ax.plot(ctxs, wall_med, "o--", color="#b0b0b0",
            label="wall median (shared host, contended)")
    ax.plot(ctxs, wall_min, "o-", color="#1f77b4",
            label="wall min (interleaved reps)")
    ax.plot(ctxs, cpu_med, "s-", color="#d62728",
            label="process CPU median (all threads = work)")
    p6x = sorted(int(c) for c in phase6)
    ax.plot(p6x, [phase6[str(c)] for c in p6x], "^", color="#2ca02c",
            markersize=9, label="Phase 6 sequential median")
    for c, v in zip(ctxs, wall_min):
        ax.annotate(f"{v:.1f}", (c, v), textcoords="offset points",
                    xytext=(0, 6), ha="center", fontsize=8)
    ax.set_xlabel("decode context (start_pos, tokens)")
    ax.set_ylabel("ms / token")
    ax.set_title("Qwen3-0.6B 8da4w g128 decode vs context (x86, shared host)",
                 fontsize=11)
    ax.set_xticks(ctxs)
    ax.tick_params(axis="x", rotation=45)
    ax.legend(frameon=False, fontsize=8.5)
    ax.spines[["top", "right"]].set_visible(False)
    ax.margins(y=0.15)
    written = _save(fig, "phase7_decode_context")

    # --- op share stacked bars (ETDump) ----------------------------------
    et = d["etdump"]["points"]
    ectx = sorted(int(c) for c in et if "groups_share_pct" in et[c])
    # embedding_4bit median is 0 in the dump (init-token only); it is
    # folded into other. Shares are renormalized to 100% because group
    # medians come from different tokens and sum to ~103%.
    groups = [("delegate_call", "XNNPACK delegate (linear etc.)"),
              ("custom_sdpa", "llama::custom_sdpa"),
              ("update_cache", "llama::update_cache"),
              ("other_operators", "other operators (incl. embedding)")]
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    bottom = [0.0] * len(ectx)
    for key, label in groups:
        vals = []
        for c in ectx:
            sh = et[str(c)]["groups_share_pct"]
            tot = sum(sh.values())
            v = sh[key] + (sh["embedding_4bit"] if key == "other_operators" else 0)
            vals.append(100.0 * v / tot)
        ax.bar([str(c) for c in ectx], vals, bottom=bottom, label=label)
        for i, (v, b) in enumerate(zip(vals, bottom)):
            if v >= 4:
                ax.annotate(f"{v:.0f}%", (i, b + v / 2), ha="center",
                            va="center", fontsize=8, color="white")
        bottom = [b + v for b, v in zip(bottom, vals)]
    ax.set_xlabel("decode context (start_pos, tokens)")
    ax.set_ylabel("share of Method::execute (%)")
    ax.set_title("ETDump op-group share vs context (shares, not absolutes)",
                 fontsize=11)
    ax.set_ylim(0, 100)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left",
              bbox_to_anchor=(1.0, 1.0))
    ax.spines[["top", "right"]].set_visible(False)
    written += _save(fig, "phase7_decode_op_share")

    for p in written:
        print(p.relative_to(ROOT))


if __name__ == "__main__":
    main()
