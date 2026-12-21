# llm-edge-deploy -- reproducibility entry points.
#
#   make charts    regenerate docs/assets/* from results/*.json
#   make validate  schema gate (bench/validate_results.py). BASELINE is
#                  empty: a result may leave latency/accuracy null only
#                  with a note. Any schema error fails the gate.
#   make validate-strict
#                  same audit with the allowlist ignored. With an empty
#                  allowlist this matches make validate.
#   make test      pytest
#   make reproduce MODEL=qwen3-0.6b ROUTE=onnx
#                  Only the Qwen3-0.6B ONNX export step is wired
#                  (bench/reproduce.py). It does not emit schema-v1
#                  JSON. YAML for Qwen3 8da4w and R1 8da4w is checked
#                  in under export/executorch/; this target does not
#                  call export_llm. DRY_RUN=1 previews. FORCE=1 may
#                  overwrite models/qwen3_0_6b_fp32.onnx.
#
# Environment: requirements.lock (transformers pinned to 4.57.6 for the
# Mobile remote code; read the header before changing it).

# Prefer the project venv; fall back to python3 (CI has no .venv).
PYTHON ?= $(shell test -x .venv/bin/python && echo .venv/bin/python || echo python3)

MODEL ?=
ROUTE ?=
DRY_RUN ?=
FORCE ?=

.PHONY: help charts validate validate-strict test reproduce
help:
	@sed -n '1,24p' Makefile

charts:
	$(PYTHON) bench/make_charts.py
	$(PYTHON) bench/make_phase7_charts.py
	$(PYTHON) bench/make_phase7_decode_charts.py

validate:
	$(PYTHON) bench/validate_results.py

validate-strict:
	$(PYTHON) bench/results_schema.py results/

test:
	$(PYTHON) -m pytest tests/ -q

reproduce:
	@if [ -z "$(MODEL)" ] || [ -z "$(ROUTE)" ]; then \
		echo "usage: make reproduce MODEL=<model> ROUTE=<route> [DRY_RUN=1] [FORCE=1]"; \
		echo "  e.g. make reproduce MODEL=qwen3-0.6b ROUTE=onnx DRY_RUN=1"; \
		echo "  models: qwen3-0.6b qwen3-1.7b mobilellm-r1-950m mobilellm-r2-2.5b mobilemoe-s"; \
		echo "  routes: onnx executorch-bf16 executorch-8da4w executorch (mobilemoe-s only)"; \
		exit 2; \
	fi
	$(PYTHON) bench/reproduce.py --model "$(MODEL)" --route "$(ROUTE)" \
		$(if $(DRY_RUN),--dry-run,) $(if $(FORCE),--force,)
