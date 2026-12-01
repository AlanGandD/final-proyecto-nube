# Atajos de desarrollo para PatentePredict
.PHONY: install data model app test clean

install:
	python3 -m venv .venv
	.venv/bin/pip install -r requirements.txt
	.venv/bin/pip install -r requirements-dev.txt

data:
	.venv/bin/python src/extraction.py --skip-marks

model:
	.venv/bin/python src/modeling.py

app:
	.venv/bin/streamlit run app.py

test:
	.venv/bin/pytest -q

clean:
	rm -rf .pytest_cache __pycache__ src/__pycache__ tests/__pycache__
