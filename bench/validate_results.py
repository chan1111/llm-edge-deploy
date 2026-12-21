"""Schema gate for results/.

Latency and accuracy may be null only with a note. BASELINE allowlists
known errors by exact text and may only shrink. It is empty. A new
error fails. A leftover allowlist entry fails. Warnings do not.

    python bench/validate_results.py
    python bench/validate_results.py --strict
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
# Only files that still raise ACCURACY_ABSENT belong here. Phase 6
# measured some configs in results/phase6-*.json; a partition file that
# documents its gap with accuracy=null plus accuracy_note is not listed.
# Do not add entries for new files -- fix the file instead (measure it,
# or set "accuracy": null with an "accuracy_note" explaining why not).
# Empty on purpose. Phase 0–4 partition files now carry accuracy_note
# (or a later file's measurement). Do not re-add an entry to hide a
# new gap; fix the result file.
BASELINE: dict[str, list[str]] = {}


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
