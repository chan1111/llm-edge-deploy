"""CI/Makefile gate over bench/results_schema.py, with a legacy baseline.

Why this exists: the raw validator (`python bench/results_schema.py
results/`) reports 9 errors on the Phase 0-4 files -- every
runnable-artifact result is missing `accuracy` (workstream A has not
landed yet). Wiring that straight into CI would make CI permanently red,
and a permanently red CI gets ignored, which defeats the schema.

So this gate uses a ratchet instead:

- The 9 known legacy errors are allowlisted below, per file, by exact
  error text. They are printed on every run (not hidden), but do not
  fail the gate.
- ANY other error fails: a new result file with a schema error, a new
  error appearing in an allowlisted file, or an allowlisted error whose
  text changes.
- A stale allowlist entry also fails: if an allowlisted file is fixed
  (accuracy measured / documented) or removed, delete its entry here in
  the same change. The allowlist may only shrink.
- Warnings never fail (legacy field names, aggregate Phase 5 files);
  they are counted and shown by the raw validator.

When workstream A fills in accuracy, entries come off this list one by
one until it is empty and this file can be deleted in favour of calling
results_schema.py directly.

Usage:
    python bench/validate_results.py            # gate over results/
    python bench/validate_results.py --strict   # no allowlist (raw audit)
Exit code 0 = gate passes, 1 = new/stale schema errors.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from results_schema import audit  # noqa: E402

ROOT = Path(__file__).parent.parent
ACCURACY_ABSENT = ("accuracy absent with no accuracy_note "
                   "(document the gap or measure it)")

# filename -> exact error texts tolerated for that legacy file.
# All nine are the same gap: accuracy was never measured in Phases 0-4.
# Do not add entries for new files -- fix the file instead (measure it,
# or set "accuracy": null with an "accuracy_note" explaining why not).
BASELINE: dict[str, list[str]] = {
    "phase0-executorch-qwen3-0_6b-bf16.json": [ACCURACY_ABSENT],
    "phase0-executorch-qwen3-1_7b-bf16.json": [ACCURACY_ABSENT],
    "phase0-onnx-qwen3-0_6b-fp32.json": [ACCURACY_ABSENT],
    "phase1-executorch-qwen3-0_6b-8da4w.json": [ACCURACY_ABSENT],
    "phase2-executorch-mobilellm-r1-950m-8da4w.json": [ACCURACY_ABSENT],
    "phase2-executorch-mobilellm-r1-950m-bf16.json": [ACCURACY_ABSENT],
    "phase3-mobilemoe-s-pte-official.json": [ACCURACY_ABSENT],
    "phase4-executorch-mobilellm-r2-2p5b-8da4w.json": [ACCURACY_ABSENT],
    "phase4-executorch-mobilellm-r2-2p5b-bf16.json": [ACCURACY_ABSENT],
}


def gate(reports: list[dict], baseline: dict[str, list[str]]) -> tuple[list[str], list[str]]:
    """Return (failures, tolerated) given audit reports and the baseline."""
    failures: list[str] = []
    tolerated: list[str] = []
    seen: set[str] = set()
    for r in reports:
        name = Path(r["file"]).name
        allowed = list(baseline.get(name, []))
        for e in r["errors"]:
            if e in allowed:
                allowed.remove(e)
                tolerated.append(f"{name}: {e}")
                seen.add(name)
            else:
                failures.append(f"{name}: {e}")
    for name in baseline:
        if name not in seen:
            failures.append(
                f"{name}: stale baseline entry (file fixed or removed) -- "
                "delete it from BASELINE in bench/validate_results.py")
    return failures, tolerated


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--strict", action="store_true",
                    help="ignore the legacy baseline; any error fails")
    ap.add_argument("results_dir", nargs="?", default=str(ROOT / "results"))
    args = ap.parse_args()

    files = sorted(Path(args.results_dir).glob("*.json"))
    reports = audit(files)
    n_warn = sum(len(r["warnings"]) for r in reports)
    baseline = {} if args.strict else BASELINE
    failures, tolerated = gate(reports, baseline)

    for t in tolerated:
        print(f"  baseline (known legacy gap, not failing): {t}")
    for f in failures:
        print(f"  ERROR {f}")
    print(f"{len(reports)} files, {len(tolerated)} baseline errors tolerated, "
          f"{len(failures)} failing errors, {n_warn} warnings "
          f"(run bench/results_schema.py results/ for the full audit)")
    if failures:
        print("FAIL: fix the result file(s) above; do not extend the "
              "baseline for new files.")
        return 1
    print("OK: no schema errors beyond the documented legacy baseline.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
