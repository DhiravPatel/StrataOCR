# StrataOCR task runner. All targets run locally with free tools; see README.md.
PY ?= .venv/bin/python
CLI ?= .venv/bin/strataocr
PYTHON_BOOT ?= python3.13

.PHONY: install fonts format lint typecheck test test-unit test-model test-integration test-security \
        dataset-validate synthetic-smoke synthetic-pages-smoke model-smoke train-recognition-smoke \
        train-recognition-multiscript train-detection-smoke evaluate evaluate-recognition api-test \
        studio-install studio-test studio-build docker-build docs-check all-checks clean-smoke

install:
	test -d .venv || $(PYTHON_BOOT) -m venv .venv
	$(PY) -m pip install --upgrade pip
	$(PY) -m pip install -e ".[dev]"
	$(MAKE) fonts

fonts:
	$(PY) scripts/fetch_fonts.py

format:
	$(PY) -m ruff format strataocr tests scripts
	$(PY) -m ruff check --fix strataocr tests scripts

lint:
	$(PY) -m ruff check strataocr tests scripts

typecheck:
	$(PY) -m mypy strataocr

test:
	$(PY) -m pytest -q

test-unit:
	$(PY) -m pytest -q tests/unit tests/property

test-model:
	$(PY) -m pytest -q tests/model

test-integration:
	$(PY) -m pytest -q tests/integration

test-security:
	$(PY) -m pytest -q tests/security

synthetic-smoke:
	$(CLI) synthetic generate --config configs/synthetic/lines-en-smoke.yaml --overwrite

synthetic-pages-smoke:
	$(CLI) synthetic generate --config configs/synthetic/pages-smoke.yaml --overwrite

dataset-validate:
	$(CLI) dataset validate datasets/synthetic/strata-synth-lines-en-smoke/manifest.yaml

model-smoke:
	$(CLI) train --config configs/recognition/smoke-en.yaml --smoke-test --no-register

train-recognition-smoke:
	$(CLI) train --config configs/recognition/smoke-en.yaml

train-recognition-multiscript:
	$(CLI) synthetic generate --config configs/synthetic/lines-multiscript-smoke.yaml --overwrite
	$(CLI) train --config configs/recognition/smoke-multiscript.yaml

train-detection-smoke:
	$(CLI) train --config configs/detection/smoke.yaml

evaluate evaluate-recognition:
	$(CLI) evaluate --config configs/recognition/eval-en-smoke.yaml

api-test:
	$(PY) -m pytest -q tests/integration/test_api.py

studio-install:
	cd studio && npm install

studio-test:
	cd studio && npm run typecheck && npm run build

studio-build:
	cd studio && npm run build

docker-build:
	$(PY) scripts/docker_build.py

docs-check:
	$(PY) scripts/docs_check.py

all-checks: lint test docs-check

.PHONY: lock audit sbom benchmark onnx-export release-check

lock:
	$(PY) -m piptools compile --quiet --generate-hashes --strip-extras --allow-unsafe -o requirements.lock pyproject.toml

audit:
	$(PY) -m pip_audit -r requirements.lock --require-hashes --disable-pip --format json -o benchmarks/reports/security/pip-audit.json

sbom:
	$(PY) -m pip_audit -r requirements.lock --require-hashes --disable-pip --format cyclonedx-json -o benchmarks/reports/security/sbom.cdx.json

benchmark:
	$(CLI) benchmark --manifest datasets/synthetic/strata-synth-layout-smoke/manifest.yaml --max-pages 40 -o benchmarks/reports/benchmark-full-pipeline.json

onnx-export:
	$(PY) scripts/onnx_export_active.py

release-check:
	$(CLI) release check --output benchmarks/reports/release-gates.json

clean-smoke:
	rm -rf artifacts/experiments/rec-smoke-en artifacts/experiments/det-smoke
