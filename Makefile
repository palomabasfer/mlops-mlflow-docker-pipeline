PY := $(shell [ -x .venv/bin/python ] && echo .venv/bin/python || echo python)
export PYTHONPATH := src

setup:
	$(PY) -m pip install -e ".[dev]"
data:
	$(PY) -c "from demandops.data import download; download('data/raw/hour.csv')"
pipeline:
	$(PY) scripts/run_pipeline.py
report:
	$(PY) scripts/make_report.py
app:
	$(PY) -m demandops.app
mlflow-ui:
	$(PY) -m mlflow ui --backend-store-uri sqlite:///mlflow.db
test:
	$(PY) -m pytest
lint:
	$(PY) -m ruff check src tests scripts
smoke:
	$(PY) scripts/smoke.py
