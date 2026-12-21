import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "bench"))

from reproduce import plan
from validate_results import ACCURACY_ABSENT, BASELINE, gate


def _report(name, errors):
    return {"file": f"results/{name}", "kind": "export-partition",
            "errors": errors, "warnings": [], "missing": []}


def test_shipped_baseline_is_empty():
    assert BASELINE == {}


def test_baseline_error_tolerated_new_error_fails():
    sample = {"legacy.json": [ACCURACY_ABSENT]}
    reports = [_report(n, [ACCURACY_ABSENT]) for n in sample]
    failures, tolerated = gate(reports, sample)
    assert failures == [] and len(tolerated) == len(sample)

    reports.append(_report("phase9-new.json", [ACCURACY_ABSENT]))
    failures, _ = gate(reports, sample)
    assert len(failures) == 1 and "phase9-new.json" in failures[0]


def test_extra_error_in_baseline_file_and_stale_entry_fail():
    sample = {"legacy.json": [ACCURACY_ABSENT], "other.json": [ACCURACY_ABSENT]}
    name = next(iter(sample))
    reports = [_report(name, [ACCURACY_ABSENT, "coverage_pct disagrees"])]
    reports += [_report(n, [ACCURACY_ABSENT]) for n in sample if n != name]
    failures, _ = gate(reports, sample)
    assert len(failures) == 1 and "disagrees" in failures[0]

    reports = [_report(n, [ACCURACY_ABSENT]) for n in sample]
    reports[0] = _report(reports[0]["file"].split("/")[-1], [])
    failures, _ = gate(reports, sample)
    assert len(failures) == 1 and "stale baseline" in failures[0]


def test_reproduce_plan_honesty():
    missing, _ = plan("qwen3-0.6b", "onnx")
    assert missing == []  # only runnable export step
    for model, route in [("mobilellm-r1-950m", "executorch-8da4w"),
                         ("mobilellm-r1-950m", "onnx"),
                         ("qwen3-0.6b", "executorch-bf16"),
                         ("nope", "onnx"), ("qwen3-0.6b", "litert")]:
        missing, _ = plan(model, route)
        assert missing, (model, route)
