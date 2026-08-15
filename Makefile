.PHONY: install demo test lint serve docker-build docker-run

install:
	pip install -e ".[dev]"

demo:
	python scripts/demo.py

test:
	pytest -v --cov=docrag --cov-report=term-missing

lint:
	ruff check src tests

serve:
	uvicorn docrag.api.main:app --reload --port 8001

docker-build:
	docker build -t docrag:local .

docker-run:
	docker compose up --build
