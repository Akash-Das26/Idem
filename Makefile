.PHONY: install install-dev lint format typecheck test check check-docs audit demo demo-multi fetch-models bench measure-live soak api dashboard clean

PYTHON ?= python
VENV ?= .venv/bin/python

install:
	$(PYTHON) -m pip install -r requirements.txt
	$(PYTHON) -m pip install -e . --no-deps

install-dev:
	$(PYTHON) -m pip install -r requirements-dev.txt
	$(PYTHON) -m pip install -e . --no-deps
	pre-commit install

lint:
	ruff check .

format:
	ruff format .

typecheck:
	mypy

test:
	pytest

check-docs:
	$(PYTHON) scripts/check_docs.py

audit:
	# CVE-2026-137940 has no fixed Pillow release on PyPI yet; Idem does not use ImageMath.
	# Remove this ignore when Pillow 13.1.0 or later is available (docs/decisions.md D-34).
	pip-audit -r requirements-dev.txt --ignore-vuln CVE-2026-137940

check: lint typecheck test check-docs

fetch-models:
	$(PYTHON) scripts/fetch_models.py

demo:
	$(PYTHON) -m idem.pipeline.cli demo --synthetic --backend stub \
		--enroll-synthetic synthetic-alice --frames 6

demo-multi:
	$(PYTHON) -m idem.pipeline.cli multi --synthetic --backend stub --frames 6

bench:
	$(PYTHON) scripts/bench.py

measure-live:
	$(PYTHON) scripts/measure_live_cpu.py

soak:
	$(PYTHON) scripts/soak_test.py

api:
	$(PYTHON) -m uvicorn idem.api.app:create_app --factory --host 127.0.0.1 --port 8000

dashboard:
	$(PYTHON) -m streamlit run dashboard/app.py

clean:
	rm -rf .pytest_cache .ruff_cache .mypy_cache data build dist
