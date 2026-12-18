"""Canonical schema + validator for results/*.json.

Every experiment result in this repo should be one JSON object describing
one (model, route, config) measurement. Historically each phase invented
its own field names; this module defines the canonical shape going forward
and audits legacy files against it, reporting what is missing rather than
rewriting history.

Canonical shape (schema_version 1):

{
  "schema_version": 1,
  "date": "2026-12-17",
  "model": "facebook/MobileLLM-R1-950M",
  "route": "executorch-xnnpack" | "onnxruntime-cpu-ep" | "onnx" | ...,
  "status": "ok" | "failed" | "partial",
  "config": {"dtype": ..., "quantization": ..., "max_seq_len": ...},
  "versions": {"executorch": "1.6.0", "torch": ..., "onnxruntime": ...},
  "conditions": "hardware, threads, seq len, KV cache, repetitions...",
  "partition": {"total_ops": int, "delegated_ops": int, "subgraphs": int,
                "coverage_pct": float, "portable_kernel_calls": int,
                "fallback_ops": {op: count}},
  "size": {"file_bytes": int, "activation_memory_bytes": int},
  "latency": {"ttft_ms_median": float, "decode_ms_per_token_median": float,
              "decode_tok_s": float, "rss_peak_bytes": int,
              "threads": int, "prompt_tokens": int, "gen_tokens": int,
              "repetitions": int} | null,
  "accuracy": {"reference": "hf-fp32", "top1_agreement": float,
               "logit_cosine": float, "logit_max_abs_diff": float,
               "perplexity": float, "perplexity_delta_pct": float} | null,
  "export_seconds": float,
  "caveats": ["..."]
}

Rules that matter:
- latency/accuracy may be null ONLY with an explicit *_note explaining why.
  A silent absence is a schema error; a documented gap is honest data.
- coverage_pct must agree with delegated_ops/total_ops (within rounding).
- failed exports (status="failed") must carry per-exporter error records.

Usage:
    python bench/results_schema.py results/          # audit a directory
    python bench/results_schema.py results/foo.json  # audit one file
Exit code 0 if no errors (warnings allowed), 1 otherwise.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

SCHEMA_VERSION = 1

CORE_REQUIRED = ["model", "route", "conditions"]
# Fields every new result should carry; legacy files are warned, not failed.
RECOMMENDED = ["schema_version", "date", "status", "config", "versions",
               "partition", "size", "latency", "accuracy", "caveats"]
LATENCY_FIELDS = ["ttft_ms_median", "decode_ms_per_token_median",
                  "threads", "prompt_tokens", "gen_tokens", "repetitions"]
ACCURACY_FIELDS = ["reference", "top1_agreement", "perplexity"]


def classify(d: dict) -> str:
    """Legacy files fall into a few shapes; name them so audits are readable."""
    if d.get("ok") is False:
        return "export-failure"
    if "forward_plan" in d or "reproduce" in d:
        return "official-pte-dissection"
    if "total_ops" in d or (d.get("partition") or {}).get("total_ops"):
        return "export-partition"
    return "aggregate/other"


def _get(d: dict, *names):
    for n in names:
        if n in d and d[n] is not None:
            return d[n]
    return None


def validate(d: dict, name: str = "<memory>") -> dict:
    """Return {"file", "kind", "errors": [...], "warnings": [...], "missing": [...]}."""
    errors: list[str] = []
    warnings: list[str] = []
    missing: list[str] = []
    kind = classify(d)

    if kind == "aggregate/other":
        warnings.append("not a single-measurement result (aggregate file); "
                        "split into one file per (model, route, config)")
        return {"file": name, "kind": kind, "errors": errors,
                "warnings": warnings, "missing": RECOMMENDED[:]}

    for f in CORE_REQUIRED:
        if not d.get(f):
            errors.append(f"missing core field: {f}")

    # --- partition consistency -------------------------------------------
    total = _get(d, "total_ops") or (d.get("partition") or {}).get("total_ops")
    delegated = _get(d, "delegated_ops") or (d.get("partition") or {}).get("delegated_ops")
    cov = _get(d, "coverage_pct") or (d.get("partition") or {}).get("coverage_pct")
    if total and delegated is not None and cov is not None:
        expect = 100.0 * delegated / total
        if abs(expect - cov) > 0.15:
            errors.append(f"coverage_pct {cov} disagrees with "
                          f"{delegated}/{total} = {expect:.2f}")
    if kind == "export-partition" and not total:
        errors.append("export-partition result without total_ops")

    # --- latency / accuracy: null is allowed, silence is not -------------
    # (export failures never produced a runnable artifact: N/A, not a gap)
    sections = () if kind == "export-failure" else (
        ("latency", LATENCY_FIELDS), ("accuracy", ACCURACY_FIELDS))
    for section, fields in sections:
        val = d.get(section)
        note = d.get(f"{section}_note")
        if val is None and section not in d:
            # legacy alias: ONNX files used forward_s_median_warm
            if section == "latency" and "forward_s_median_warm" in d:
                warnings.append("latency present under legacy name "
                                "forward_s_median_warm; rename to latency{}")
            else:
                errors.append(f"{section} absent with no {section}_note "
                              "(document the gap or measure it)")
                missing.append(section)
        elif val is None and not note:
            errors.append(f"{section} is null without {section}_note")
            missing.append(section)
        elif isinstance(val, dict):
            for f in fields:
                if f not in val:
                    warnings.append(f"{section}.{f} missing")
                    missing.append(f"{section}.{f}")

    # --- failure records ---------------------------------------------------
    if kind == "export-failure":
        for exporter in ("dynamo_exporter", "legacy_exporter"):
            rec = d.get(exporter)
            if not isinstance(rec, dict) or not rec.get("error"):
                warnings.append(f"{exporter} record missing error detail")

    # --- recommended canonical fields (legacy = warning) -------------------
    for f in RECOMMENDED:
        if f in ("latency", "accuracy"):
            continue
        if kind == "export-failure" and f in ("partition", "size"):
            continue
        if f not in d:
            # accept legacy equivalents without warning noise
            legacy_ok = {
                "config": any(k in d for k in ("dtype", "quantization")),
                "versions": any(k in d for k in
                                ("executorch", "torch", "onnxruntime", "onnx")),
                "partition": "total_ops" in d,
                "size": "file_bytes" in d,
                "status": d.get("ok") is not None,
                "caveats": any(k in d for k in
                               ("caveat", "coverage_note", "latency_note")),
            }.get(f, False)
            if not legacy_ok:
                warnings.append(f"missing recommended field: {f}")
                missing.append(f)

    return {"file": name, "kind": kind, "errors": errors,
            "warnings": warnings, "missing": sorted(set(missing))}


def audit(paths: list[Path]) -> list[dict]:
    out = []
    for p in paths:
        try:
            d = json.loads(p.read_text())
        except Exception as e:  # noqa: BLE001 - report, don't crash the audit
            out.append({"file": str(p), "kind": "unparseable",
                        "errors": [f"invalid JSON: {e}"], "warnings": [],
                        "missing": []})
            continue
        if not isinstance(d, dict):
            out.append({"file": str(p), "kind": "unparseable",
                        "errors": ["top level is not a JSON object"],
                        "warnings": [], "missing": []})
            continue
        out.append(validate(d, str(p)))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("paths", nargs="+", help="result JSON files or directories")
    ap.add_argument("--json", action="store_true", help="machine-readable output")
    args = ap.parse_args()

    files: list[Path] = []
    for raw in args.paths:
        p = Path(raw)
        files.extend(sorted(p.glob("*.json")) if p.is_dir() else [p])

    reports = audit(files)
    if args.json:
        print(json.dumps(reports, indent=2))
    else:
        for r in reports:
            print(f"\n{r['file']}  [{r['kind']}]")
            for e in r["errors"]:
                print(f"  ERROR   {e}")
            for w in r["warnings"]:
                print(f"  warn    {w}")
            if not r["errors"] and not r["warnings"]:
                print("  ok")
        n_err = sum(len(r["errors"]) for r in reports)
        print(f"\n{len(reports)} files, {n_err} errors, "
              f"{sum(len(r['warnings']) for r in reports)} warnings")
    return 1 if any(r["errors"] for r in reports) else 0


if __name__ == "__main__":
    sys.exit(main())
