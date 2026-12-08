.PHONY: install test lint smoke sanity pilot full
install:
	pip install -e ".[train,api,dev]"
test:
	pytest
lint:
	ruff check src tests scripts
smoke:
	python scripts/run_pipeline.py --config configs/smoke.yaml
sanity:
	python scripts/baseline_sanity.py --horizon 10 --episodes 20
pilot:
	python scripts/run_pipeline.py --config configs/pilot.yaml
full:
	python scripts/run_pipeline.py --config configs/full.yaml
