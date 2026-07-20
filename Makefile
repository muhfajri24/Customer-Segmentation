.PHONY: install pipeline test coverage lint validate app

install:
	python -m pip install -r requirements-dev.txt

pipeline:
	python run_pipeline.py

test:
	python -m pytest -q

coverage:
	python -m pytest --cov=src --cov-report=term-missing

lint:
	python -m ruff check .

validate:
	python -m src.artifact_validation

app:
	python -m streamlit run app.py
