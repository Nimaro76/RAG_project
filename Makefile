.PHONY: help install corpus ingest serve test eval sweep lint docker clean

help:
	@grep -E '^[a-z-]+:.*?## .*$$' $(MAKEFILE_LIST) | \
	  awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-10s\033[0m %s\n", $$1, $$2}'

install:  ## Install development dependencies
	pip install -r requirements-dev.txt

corpus:  ## Download the ROS 2 documentation corpus
	python -m scripts.fetch_corpus

ingest:  ## Build the search index from the corpus
	python -m scripts.ingest

serve:  ## Run the API at http://localhost:8000/docs
	uvicorn app.api:app --reload --port 8000

test:  ## Run unit tests
	pytest -q

eval:  ## Measure retrieval quality (no API key needed)
	python -m eval.run_eval --retrieval-only

sweep:  ## Compare chunking and retrieval configurations
	python -m eval.run_eval --retrieval-only --sweep

lint:  ## Lint
	ruff check app scripts eval tests

docker:  ## Build and run in Docker
	docker compose up --build

clean:
	rm -rf data/index.npz data/index.jsonl eval/results.json .pytest_cache .ruff_cache
	find . -name __pycache__ -type d -exec rm -rf {} +
