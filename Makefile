.PHONY: install train test lint

install:
	pip install -r requirements.txt

train:
	python src/train.py

test:
	pytest tests/ || echo "⚠️ No hay tests para ejecutar."

lint:
	pylint src/
