.PHONY: help install dev run-backend lint format

help:
	@echo 'Targets:'
	@echo '  install             Sync runtime dependencies with uv'
	@echo '  dev                 Sync project + dev dependencies with uv'
	@echo '  run-backend         Start the FastAPI backend server'
	@echo '  run-prod            Start the production ASGI server with Gunicorn'
	@echo '  lint                Run Ruff check'
	@echo '  format              Run Ruff formatting'

install:
	uv sync --no-dev

dev:
	uv sync

run-backend:
	uv run uvicorn src.api.main:app --reload --host 0.0.0.0 --port 8000

run-prod:
	uv run gunicorn src.api.main:app -w 4 -k uvicorn.workers.UvicornWorker --bind 0.0.0.0:8000

lint:
	uv run python -m ruff check src

format:
	uv run python -m ruff format src

