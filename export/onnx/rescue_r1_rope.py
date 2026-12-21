"""Deprecated entry point. Use export/onnx/export_r1_real_rope.py.

Older notes called this an ONNX rescue. It is an export adaptation:
real-valued RoPE so the dynamo exporter can lower MobileLLM-R1.
Unmodified modeling still does not export. See docs/ERRATA.md (E3).
"""
from __future__ import annotations

import runpy
import sys
from pathlib import Path

if __name__ == "__main__":
    target = Path(__file__).with_name("export_r1_real_rope.py")
    sys.argv[0] = str(target)
    runpy.run_path(str(target), run_name="__main__")
