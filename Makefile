.PHONY: install install-dev lint format test check

PYTHON ?= python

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

test:
	pytest

check: lint test
