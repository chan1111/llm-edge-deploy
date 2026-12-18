"""One-command reproduce entry point, honest about what is not wired yet.

    make reproduce MODEL=qwen3-0.6b ROUTE=onnx
    make reproduce MODEL=mobilellm-r1-950m ROUTE=executorch-8da4w DRY_RUN=1

What "reproduce" should mean (docs/UPGRADE_PLAN.md criterion 5): rerun
the export and regenerate a result JSON that passes schema validation.
Today NO route fully does that: the export scripts exist for some
routes, but nothing checked in writes a canonical schema-v1 result JSON,
and accuracy (workstream A) is unmeasured, so a regenerated file would
fail validation anyway. This script therefore:

- runs the export step where a checked-in script genuinely exists
  (currently only Qwen3-0.6B -> ONNX), refusing to overwrite an
  existing artifact unless FORCE=1;
- for every other (model, route), prints exactly which pieces are
  missing (weights, export config, result writer) and exits non-zero
  instead of pretending;
- never downloads gated weights and never touches Phase 5 routes
  (LiteRT/QNN/llama.cpp have their own scripts under export/ and are
  out of scope for this target).

Exit codes: 0 only if the requested export step actually ran (still
not a full result-JSON reproduction -- the output says so); 1 if the
route cannot be reproduced from the repo as-is; 2 on bad arguments.
DRY_RUN=1 prints the plan and missing pieces without running anything,
and exits 0 only for routes whose export step is runnable.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent

# route -> what is missing before it can be one-command reproduced.
# Keep this table truthful: when a config/script lands, update it here.
MISSING: dict[tuple[str, str], list[str]] = {
    ("qwen3-0.6b", "onnx"): [],  # export step runnable; see CAVEAT below
    ("qwen3-0.6b", "executorch-bf16"): [
        "no checked-in export_llm config for Qwen3 (Phase 0 ran ad hoc; "
        "only export/executorch/qwen3_0_6b_params.json is in the repo)",
        "no HF->ExecuTorch checkpoint conversion script for Qwen3",
    ],
    ("qwen3-0.6b", "executorch-8da4w"): [
        "no checked-in export_llm config for Qwen3 (Phase 1 ran ad hoc; "
        "only export/executorch/qwen3_0_6b_params.json is in the repo)",
        "no HF->ExecuTorch checkpoint conversion script for Qwen3",
    ],
    ("qwen3-1.7b", "executorch-bf16"): [
        "no checked-in export_llm config or params JSON for Qwen3-1.7B "
        "(Phase 0 1.7B ran on a RunPod pod)",
    ],
    ("qwen3-1.7b", "executorch-8da4w"): [
        "no checked-in export_llm config or params JSON for Qwen3-1.7B "
        "(Phase 0 1.7B ran on a RunPod pod)",
    ],
    ("mobilellm-r1-950m", "executorch-bf16"): [
        "export_llm YAML config not checked in (only the example in "
        "export/executorch/convert_mobile.py's docstring); convert step "
        "itself exists: convert_mobile.py r1",
        "gated weights must already be in models/hf/MobileLLM-R1-950M "
        "(FAIR NC; this script will not download them)",
        "export is heavy (~19 min CPU for 8da4w on a pod); run it "
        "deliberately, not as a side effect",
    ],
    ("mobilellm-r1-950m", "executorch-8da4w"): [
        "export_llm YAML config not checked in (only the example in "
        "export/executorch/convert_mobile.py's docstring); convert step "
        "itself exists: convert_mobile.py r1",
        "gated weights must already be in models/hf/MobileLLM-R1-950M "
        "(FAIR NC; this script will not download them)",
        "export is heavy (~19 min CPU on a pod); run it deliberately",
    ],
    ("mobilellm-r2-2.5b", "executorch-bf16"): [
        "export_llm YAML config not checked in (only the example in "
        "export/executorch/convert_mobile.py's docstring); convert step "
        "itself exists: convert_mobile.py r2",
        "gated weights must already be in models/hf/MobileLLM-R2-2.5B "
        "(FAIR NC; this script will not download them)",
        "export is heavy (8da4w took ~39 min on pod CPU); run it "
        "deliberately, and note the known embedding-norm/soft-cap drop "
        "in docs/experiments/phase4-mobilellm-r2.md",
    ],
    ("mobilellm-r2-2.5b", "executorch-8da4w"): [
        "export_llm YAML config not checked in (only the example in "
        "export/executorch/convert_mobile.py's docstring); convert step "
        "itself exists: convert_mobile.py r2",
        "gated weights must already be in models/hf/MobileLLM-R2-2.5B "
        "(FAIR NC; this script will not download them)",
        "export is heavy (~39 min on pod CPU); run it deliberately, "
        "and note the known embedding-norm/soft-cap drop in "
        "docs/experiments/phase4-mobilellm-r2.md",
    ],
    ("mobilemoe-s", "executorch"): [
        "official export_pte.py ships inside the gated "
        "facebook/MobileMoE-S-PTE download, not in this repo; "
        "reproduction was verified byte-identical on 2026-12-17 "
        "(docs/experiments/phase3-mobilemoe.md) but is not wired here",
    ],
}

# Known-failure routes: reproducing means reproducing the failure, and
# the attempt scripts were ad hoc on pods, not checked in.
KNOWN_FAILURES = {
    ("mobilellm-r1-950m", "onnx"): "both exporters failed in Phase 2 "
        "(complex RoPE / legacy exporter crash); attempt script not "
        "checked in -- see docs/experiments/phase2-mobilellm-r1.md",
    ("mobilellm-r2-2.5b", "onnx"): "both exporters failed in Phase 4; "
        "attempt script not checked in -- see "
        "docs/experiments/phase4-mobilellm-r2.md",
    ("mobilemoe-s", "onnx"): "both exporters failed in Phase 3 "
        "(data-dependent expert routing); attempt script not checked "
        "in -- see docs/experiments/phase3-mobilemoe.md",
}

CAVEAT = ("note: even where the export step runs, no checked-in script "
          "regenerates a canonical schema-v1 result JSON, and accuracy "
          "is unmeasured (workstream A), so criterion 5 in "
          "docs/UPGRADE_PLAN.md is not met yet by any route.")


def plan(model: str, route: str) -> tuple[list[str], list[str]]:
    """Return (missing_pieces, notes) for a (model, route) pair."""
    if route in ("litert", "qnn", "llama.cpp", "llamacpp"):
        return (["Phase 5 routes are not wrapped by make reproduce; "
                 "their scripts live under export/litert, "
                 "export/qualcomm, export/llama.cpp"], [])
    key = (model, route)
    if key in KNOWN_FAILURES:
        return ([KNOWN_FAILURES[key]], [])
    if key in MISSING:
        return (list(MISSING[key]), [CAVEAT] if not MISSING[key] else [])
    known = sorted({f"{m} ROUTE={r}" for m, r in MISSING} |
                   {f"{m} ROUTE={r}" for m, r in KNOWN_FAILURES})
    return ([f"unknown MODEL/ROUTE combination: {model} / {route}",
             "known combinations: " + "; ".join(known)], [])


def run_qwen3_onnx(force: bool) -> int:
    out = ROOT / "models" / "qwen3_0_6b_fp32.onnx"
    if out.exists() and not force:
        print(f"refusing to overwrite existing {out.relative_to(ROOT)} "
              f"({out.stat().st_size} bytes); rerun with FORCE=1 if you "
              "really want to re-export over it.")
        return 1
    out.parent.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, str(ROOT / "export/onnx/export_qwen3.py"),
           "Qwen/Qwen3-0.6B", str(out)]
    print("running:", " ".join(cmd))
    print("(export_qwen3.py sets HF_HUB_OFFLINE=1: Qwen/Qwen3-0.6B must "
          "already be in the local HF cache; it will not download.)")
    rc = subprocess.call(cmd, cwd=ROOT, env=os.environ.copy())
    if rc != 0:
        print(f"export failed with exit code {rc}")
        return rc
    print(f"export done: {out.relative_to(ROOT)} "
          f"({out.stat().st_size} bytes)")
    print(CAVEAT)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True)
    ap.add_argument("--route", required=True)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    model, route = args.model.strip().lower(), args.route.strip().lower()

    missing, notes = plan(model, route)
    if missing:
        print(f"cannot reproduce MODEL={model} ROUTE={route} from this "
              "repo as-is. Missing:")
        for m in missing:
            print(f"  - {m}")
        print(CAVEAT)
        return 1
    for n in notes:
        print(n)
    if args.dry_run:
        print(f"dry run: MODEL={model} ROUTE={route} export step is "
              "runnable via export/onnx/export_qwen3.py "
              "(needs Qwen/Qwen3-0.6B in the local HF cache; "
              "FORCE=1 to overwrite models/qwen3_0_6b_fp32.onnx).")
        return 0
    return run_qwen3_onnx(args.force)


if __name__ == "__main__":
    sys.exit(main())
