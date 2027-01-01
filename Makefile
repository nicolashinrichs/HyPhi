# ================================================
# HyPhi Makefile
# ================================================

.PHONY: help install test check ci lint typecheck format clean pipeline tutorial docs assets
.DEFAULT_GOAL := help

help: ## Show available commands
	@grep -E '^[a-zA-Z_-]+:.*##' Makefile | awk -F ':.*## ' '{printf "  %-15s %s\n", $$1, $$2}'

am-i-ready: ## Check if everything is in place
	@python -c "import hyphi" >/dev/null 2>&1 && echo "You are set up" || echo "hyphi was not found, use: 'make install' or try 'uv sync' directly"

install: ## Install all dependencies
	uv sync --extra develop --extra notebook

test: ## Run tests with coverage
	uv run --extra develop pytest . --cov=hyphi --cov-report=html -v

check: format typecheck lint ## Run format, typecheck, and lint checks (reformats and fixes files)

ci: ## Run the format, lint, type and test steps of the CI workflow; changes no file
	uv run --extra develop ruff format --check code/hyphi code/tests
	uv run --extra develop ruff check code/hyphi
	uv run --extra develop ty check code/hyphi
	uv run --extra develop pytest code/tests --cov=hyphi --cov-report=term-missing
	HYPHI_ORC_SERIAL=1 uv run --extra develop pytest \
		code/tests/test_curvature_inputs.py code/tests/test_gain_invariance.py \
		code/tests/test_known_answers.py code/tests/test_orc_neglog.py code/tests/test_self_loops.py

lint: ## Lint code with ruff
	uv run --extra develop ruff check code/hyphi --fix

typecheck: ## Type-check code with ty
	uv run --extra develop ty check code/hyphi

format: ## Format code with ruff
	uv run --extra develop ruff format code/tests
	uv run --extra develop ruff format code/hyphi
	uv run --extra develop ruff format experiments/scripts

clean: ## Remove build artifacts and caches
	rm -rf code/hyphi.egg-info .pytest_cache .ruff_cache
	find . -type d -name __pycache__ -exec rm -rf {} +

tutorial: ## Open the quickstart notebook (marimo) for new HyPhi users
	uv run --extra notebook --extra tutorial marimo edit tutorials/01_quickstart.py

pipeline: ## Run the end-to-end curvature-entropy pipeline on a demo connectivity series
	uv run python -m hyphi.main

docs: ## Build the mkdocs site
	uv run --extra docs mkdocs build

assets: ## Draw the images of the README and the docs front page into docs/assets
	uv run python scripts/readme_assets.py
