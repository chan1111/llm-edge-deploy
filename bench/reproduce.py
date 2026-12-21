"""One-command reproduce entry point, honest about what is not wired yet.

    make reproduce MODEL=qwen3-0.6b ROUTE=onnx
    make reproduce MODEL=mobilellm-r1-950m ROUTE=executorch-8da4w DRY_RUN=1

What "reproduce" should mean (docs/UPGRADE_PLAN.md criterion 5): rerun
the export and regenerate a result JSON that passes schema validation.
Today NO route fully does that. make reproduce runs an export script
only for Qwen3-0.6B -> ONNX (export/onnx/export_qwen3.py). It does not
invoke export_llm, including where a YAML is already checked in
(export/executorch/qwen3_0_6b_xnnpack_8da4w.yaml and
export/executorch/mobilellm_r1_xnnpack_8da4w.yaml; there is no separate
bf16 YAML, and those files are the quantized 8da4w configs). No
checked-in script writes a canonical schema-v1 result JSON. Accuracy
for some configs lives in results/phase6-*.json and was not produced
by make reproduce. This script therefore:

- runs the export step the target actually calls (currently only
  Qwen3-0.6B -> ONNX), refusing to overwrite an existing artifact
  unless FORCE=1;
- for every other (model, route), prints the real gaps (the target
  does not call export_llm, gated or HF weights are not in the repo,
  nothing writes schema-v1 JSON, or an unmodified export failed and
  the checked-in adaptation is not invoked) and exits non-zero;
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
        "no separate bf16 export_llm YAML; the only checked-in Qwen3 "
        "config is the quantized 8da4w file "
        "export/executorch/qwen3_0_6b_xnnpack_8da4w.yaml",
        "make reproduce does not call export_llm",
        "HF weights (Qwen/Qwen3-0.6B) are not in the repo",
        "no script writes a schema-v1 result JSON",
    ],
    ("qwen3-0.6b", "executorch-8da4w"): [
        "make reproduce does not call export_llm "
        "(config is checked in: "
        "export/executorch/qwen3_0_6b_xnnpack_8da4w.yaml)",
        "HF weights (Qwen/Qwen3-0.6B) are not in the repo",
        "no script writes a schema-v1 result JSON",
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
        "no separate bf16 export_llm YAML; the only checked-in R1 "
        "config is the quantized 8da4w file "
        "export/executorch/mobilellm_r1_xnnpack_8da4w.yaml "
        "(convert step exists: convert_mobile.py r1)",
        "make reproduce does not call export_llm",
        "gated weights are not in the repo "
        "(FAIR NC; this script will not download them)",
        "no script writes a schema-v1 result JSON",
    ],
    ("mobilellm-r1-950m", "executorch-8da4w"): [
        "make reproduce does not call export_llm "
        "(config is checked in: "
        "export/executorch/mobilellm_r1_xnnpack_8da4w.yaml; "
        "convert step exists: convert_mobile.py r1)",
        "gated weights are not in the repo "
        "(FAIR NC; this script will not download them)",
        "no script writes a schema-v1 result JSON",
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

# Routes this target will not run. R1 ONNX: the unmodified export
# failed, and the checked-in adaptation is not invoked. R2 and
# MobileMoE ONNX attempt scripts are still not checked in.
KNOWN_FAILURES = {
    ("mobilellm-r1-950m", "onnx"): "unmodified ONNX export failed "
        "(results/phase2-onnx-mobilellm-r1-950m.json, complex RoPE); "
        "the real-valued RoPE export adaptation is checked in at "
        "export/onnx/export_r1_real_rope.py "
        "(shim: export/onnx/rescue_r1_rope.py); make reproduce does "
        "not run it because it needs gated weights and does not write "
        "a schema-v1 result JSON",
    ("mobilellm-r2-2.5b", "onnx"): "both exporters failed in Phase 4; "
        "attempt script not checked in -- see "
        "docs/experiments/phase4-mobilellm-r2.md",
    ("mobilemoe-s", "onnx"): "both exporters failed in Phase 3 "
        "(data-dependent expert routing); attempt script not checked "
        "in -- see docs/experiments/phase3-mobilemoe.md",
}

CAVEAT = ("note: this target does not regenerate a schema-v1 result "
          "JSON; accuracy for some configs lives in results/phase6-*.json "
          "and was not produced by make reproduce.")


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
