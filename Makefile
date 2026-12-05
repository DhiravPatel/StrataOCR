# StrataOCR task runner. All targets run locally with free tools; see README.md.
PY ?= .venv/bin/python
CLI ?= .venv/bin/strataocr
PYTHON_BOOT ?= python3.13

.PHONY: install fonts format lint typecheck test test-unit test-model test-integration test-security \
        dataset-validate synthetic-smoke synthetic-pages-smoke model-smoke train-recognition-smoke \
        train-recognition-multiscript train-detection-smoke evaluate evaluate-recognition api-test \
        studio-install studio-test studio-build studio-e2e docker-build docs-check all-checks clean-smoke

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

# Real-browser journeys (headless Chromium) against the real API + active models, copied to a temp dir.
# One-time: cd studio && npx playwright install chromium
studio-e2e:
	cd studio && npm run e2e

docker-build:
	$(PY) scripts/docker_build.py

# Deployment (T-026): active models only, relocatable read-only registry, verified.
model-bundle:
	rm -rf dist/model-bundle && $(CLI) models bundle --out dist/model-bundle && $(CLI) models verify-bundle dist/model-bundle

# Offline install bundle for a Linux host (PLATFORM=linux-aarch64|linux-x86_64); needs a clean, committed tree.
PLATFORM ?= linux-x86_64
offline-bundle:
	rm -rf dist/strataocr-offline-$(PLATFORM) && $(PY) scripts/offline_bundle.py --platform $(PLATFORM) --out dist/strataocr-offline-$(PLATFORM)

# Gate P9: offline install in a network-less container + compose serving a real OCR job (needs a container runtime).
deploy-smoke: model-bundle
	$(PY) scripts/deploy_smoke.py --offline-bundle dist/strataocr-offline-$(PLATFORM) --model-bundle dist/model-bundle

docs-check:
	$(PY) scripts/docs_check.py

# Spec §16.4: regenerate the committed OpenAPI document (then add a changelog note in docs/api/README.md).
openapi:
	$(PY) scripts/export_openapi.py

all-checks: lint test docs-check

.PHONY: lock lock-docker audit sbom benchmark onnx-export release-check model-bundle offline-bundle deploy-smoke openapi

lock:
	$(PY) -m piptools compile --quiet --generate-hashes --strip-extras --allow-unsafe -o requirements.lock pyproject.toml

# Container lock (T-057): Linux, CPU-only torch, hash-pinned for x86_64 and aarch64 (identical resolution, verified).
lock-docker:
	uv pip compile pyproject.toml deployment/docker/build-requirements.in --python-version 3.13 \
	  --python-platform x86_64-unknown-linux-gnu --generate-hashes --index-url https://pypi.org/simple \
	  --extra-index-url https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match \
	  -c deployment/docker/constraints.txt --no-header --quiet -o deployment/docker/requirements-docker.lock

audit:
	$(PY) -m pip_audit -r requirements.lock --require-hashes --disable-pip --format json -o benchmarks/reports/security/pip-audit.json
	$(PY) -m pip_audit -r deployment/docker/requirements-docker.lock --require-hashes --disable-pip --format json -o benchmarks/reports/security/pip-audit-docker.json

sbom:
	$(PY) -m pip_audit -r requirements.lock --require-hashes --disable-pip --format cyclonedx-json -o benchmarks/reports/security/sbom.cdx.json

benchmark:
	$(CLI) benchmark --manifest datasets/synthetic/strata-synth-layout-r2/manifest.yaml --max-pages 40 -o benchmarks/reports/benchmark-full-pipeline.json

onnx-export:
	$(PY) scripts/onnx_export_active.py

release-rc:
	$(CLI) release build-rc --plan configs/release/rc1.yaml

release-check:
	$(CLI) release check --output benchmarks/reports/release-gates.json

clean-smoke:
	rm -rf artifacts/experiments/rec-smoke-en artifacts/experiments/det-smoke
