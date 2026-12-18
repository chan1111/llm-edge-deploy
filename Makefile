# llm-edge-deploy -- reproducibility entry points (workstream E,
# docs/UPGRADE_PLAN.md section 6).
#
#   make charts      regenerate docs/assets/* from results/*.json
#   make validate    schema gate over results/ (legacy baseline aware;
#                    see bench/validate_results.py -- the 9 known
#                    accuracy-absent errors are printed, not hidden,
#                    and any NEW schema error fails)
#   make validate-strict   raw audit, no baseline (currently exits 1:
#                    9 known errors; that is the honest state until
#                    workstream A measures accuracy)
#   make test        pytest
#   make reproduce MODEL=qwen3-0.6b ROUTE=onnx
#                    rerun an export where a checked-in script exists;
#                    for routes that cannot be reproduced from the repo
#                    as-is it prints exactly what is missing and exits
#                    non-zero (bench/reproduce.py has the matrix).
#                    DRY_RUN=1 previews, FORCE=1 allows overwriting an
#                    existing artifact. No route yet regenerates a
#                    schema-v1 result JSON -- reproduce says so.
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
