.PHONY: bootstrap migrate api worker dashboard demo test lint typecheck benchmark docker-up docker-down clean

PYTHON := .venv/Scripts/python.exe
ifeq ($(OS),)
	PYTHON := .venv/bin/python
endif

bootstrap:
	$(PYTHON) -m pip install --upgrade pip
	$(PYTHON) -m pip install -e ".[dev]"

migrate:
	$(PYTHON) -m alembic upgrade head

api:
	$(PYTHON) -m uvicorn apps.api.main:app --host 127.0.0.1 --port 8000 --reload

worker:
	$(PYTHON) -m apps.worker.main

dashboard:
	cd apps/dashboard && npm install && npm run dev

demo:
	$(PYTHON) scripts/run_demo.py

benchmark:
	$(PYTHON) scripts/run_benchmarks.py

test:
	$(PYTHON) -m pytest --cov=evalforge --cov=apps --cov-report=term-missing

lint:
	$(PYTHON) -m ruff check evalforge apps training tests scripts

typecheck:
	$(PYTHON) -m mypy evalforge apps

docker-up:
	docker compose --profile core up -d

docker-down:
	docker compose down

clean:
	rm -rf .pytest_cache .mypy_cache .ruff_cache htmlcov .coverage .evalforge
