import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "bench"))

from coverage import summarize


def test_summarize():
    out = summarize(
        {
            "total_ops": 200,
            "delegated_ops": 190,
            "subgraphs": 3,
            "fallback_ops": {"aten.gelu": 6, "aten.rsqrt": 4},
        }
    )
    assert out["coverage_pct"] == 95.0
    assert out["subgraphs"] == 3
    assert out["top_fallback_ops"][0] == ("aten.gelu", 6)


def test_empty():
    assert summarize({"total_ops": 0, "delegated_ops": 0})["coverage_pct"] == 0.0
