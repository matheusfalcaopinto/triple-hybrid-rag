PYTHON ?= .venv/bin/python
UVICORN ?= .venv/bin/uvicorn
RUFF ?= .venv/bin/ruff

.PHONY: dev lint type test verify watch logs help

help:
	@echo "Available targets:"
	@echo "  make dev     - Install dependencies"
	@echo "  make watch   - Run development server with auto-reload"
	@echo "  make logs    - Tail and format application logs"
	@echo "  make test    - Run test suite"
	@echo "  make lint    - Run linter (ruff)"
	@echo "  make type    - Run type checker (mypy)"
	@echo "  make verify  - Run the P0/P1 cross-project verification fence"

dev:
	$(PYTHON) -m pip install -U pip
	$(PYTHON) -m pip install -e .

watch:
	@echo "Starting development server with auto-reload..."
	@echo "Access at http://localhost:5050"
	@echo "Press Ctrl+C to stop"
	PYTHONPATH=src $(UVICORN) voice_agent.app:app --host 0.0.0.0 --port 5050 --reload --log-level info

logs:
	@mkdir -p logs
	@echo "Tailing logs with trace viewer (Ctrl+C to exit)..."
	@echo "Filters: --call SID --event EVENT_NAME --since 5m"
	$(PYTHON) scripts/tail_traces.py

lint:
	$(RUFF) check .

type:
	$(PYTHON) -m mypy src scripts tool_tests

test:
	PYTHONPATH=src $(PYTHON) -m pytest tests/ -q

verify:
	bash scripts/verify_p0_p1.sh all
