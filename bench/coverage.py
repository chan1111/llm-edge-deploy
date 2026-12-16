"""Summarize graph partition coverage from an export report.

Input: JSON with {"total_ops": int, "delegated_ops": int,
"subgraphs": int, "fallback_ops": {"op_name": count, ...}}
Output: coverage percentages and the top fallback ops.

This is route-agnostic: ExecuTorch delegate reports and ONNX Runtime
EP assignment logs are both normalized into the input format by the
export scripts.
"""

from __future__ import annotations

import argparse
import json


def summarize(report: dict) -> dict:
    total = report["total_ops"]
    delegated = report["delegated_ops"]
    fallback = report.get("fallback_ops", {})
    return {
        "total_ops": total,
        "delegated_ops": delegated,
        "coverage_pct": round(100.0 * delegated / total, 2) if total else 0.0,
        "subgraphs": report.get("subgraphs", 0),
        "top_fallback_ops": sorted(fallback.items(), key=lambda kv: -kv[1])[:10],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", help="partition report JSON")
    args = parser.parse_args()
    with open(args.report) as f:
        print(json.dumps(summarize(json.load(f)), indent=2))


if __name__ == "__main__":
    main()
