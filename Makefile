PY ?= python

.PHONY: install install-dev test lint fixtures check

install:
	$(PY) -m pip install -e .

install-dev:
	$(PY) -m pip install -e ".[dev]"
	pre-commit install

fixtures:
	$(PY) scripts/make_fixtures.py

test:
	$(PY) -m pytest

lint:
	ruff check src tests scripts

check: lint test
