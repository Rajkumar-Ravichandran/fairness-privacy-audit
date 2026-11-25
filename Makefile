.PHONY: check demo install

PY ?= .venv/bin/python

install:
	python3 -m venv .venv
	.venv/bin/pip install -e ".[dev]"

check:
	$(PY) -m ruff check src tests
	$(PY) -m ruff format --check src tests
	$(PY) -m pytest -q

demo:
	$(PY) -m fairaudit.cli -o report.html --json