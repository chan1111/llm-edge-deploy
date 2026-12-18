import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "bench"))

from results_schema import audit, classify, validate

GOOD = {
    "schema_version": 1, "date": "2026-12-17", "model": "m", "route": "r",
    "status": "ok", "config": {"dtype": "bf16"}, "versions": {"executorch": "1.6.0"},
    "conditions": "x86, 4 threads",
    "partition": {"total_ops": 200, "delegated_ops": 190, "coverage_pct": 95.0},
    "size": {"file_bytes": 123},
    "latency": {"ttft_ms_median": 10.0, "decode_ms_per_token_median": 5.0,
                "threads": 4, "prompt_tokens": 128, "gen_tokens": 64,
                "repetitions": 5},
    "accuracy": {"reference": "hf-fp32", "top1_agreement": 0.99,
                 "perplexity": 12.3},
    "caveats": [],
}


def test_good_result_passes_clean():
    r = validate(GOOD)
    assert r["errors"] == [] and r["warnings"] == []


def test_silent_latency_absence_is_error_documented_null_is_not():
    d = {k: v for k, v in GOOD.items() if k != "latency"}
    assert any("latency absent" in e for e in validate(d)["errors"])
    d2 = {**GOOD, "latency": None, "latency_note": "no device"}
    assert validate(d2)["errors"] == []


def test_coverage_mismatch_is_error():
    d = {**GOOD, "partition": {"total_ops": 200, "delegated_ops": 100,
                               "coverage_pct": 95.0}}
    assert any("disagrees" in e for e in validate(d)["errors"])


def test_legacy_shapes_classified():
    assert classify({"ok": False}) == "export-failure"
    assert classify({"total_ops": 10}) == "export-partition"
    assert classify({"forward_plan": {}}) == "official-pte-dissection"
    assert classify({"qwen3_0_6b": {}}) == "aggregate/other"


def test_repo_results_audit_runs():
    results = Path(__file__).parent.parent / "results"
    reports = audit(sorted(results.glob("phase[0-4]*.json")))
    assert len(reports) >= 13
    # every legacy file must at least be classifiable and parseable
    assert all(r["kind"] != "unparseable" for r in reports)
