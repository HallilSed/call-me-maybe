PROJECT_NAME=call-me-maybe
ENTRY_POINT=src

PY_CMD=python

.PHONY: help install run lint clean

help:
	@echo "Availabe commands".
	@echo "   make install   -   Setup the Environment"
	@echo "   make run       -   Run the project"
	@echo "   make lint      -   Run flake8 and mypy checks"
	@echo "   make clean     -   Remove build artifacts"


install:
	uv sync

run:
	uv run $(PY_CMD) -m $(ENTRY_POINT)

debug:
	uv run $(PY_CMD) -m pdg -m $(ENTRY_POINT)

lint:
	uv run flake8 $(ENTRY_POINT)
	uv run mypy $(ENTRY_POINT) --warn-return-any --warn-unused-ignores --ignore-missing-imports --disallow-untyped-defs --check-untyped-defs


clean:
	find . -type d -name "__pycache__" -exec rm -rf {} +
	rm -rf .pytest_cache
	rm -rf .mypy_cache
	rm -rf .ruff_cache