# StrataOCR API image (CPU). Multi-stage, non-root, no build tools in the runtime image.
# Build:  docker build -f deployment/docker/Dockerfile -t strataocr:local .
# Supply chain (T-057): the base image is pinned by digest (multi-arch index, python:3.13-slim-bookworm as of
# 2026-12-01) and every Python package, including the build backend, is installed from the hash-pinned
# deployment/docker/requirements-docker.lock (`make lock-docker`). pip refuses any file whose hash is not in the lock.
ARG BASE_IMAGE=python:3.13-slim-bookworm@sha256:f0fa218d5b06f9b9235024fa061cde2cb141f726de52134471053d2d9b5324a3
FROM ${BASE_IMAGE} AS build
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
WORKDIR /src
RUN python -m venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH
# Dependencies first (cached layer): CPU-only torch from the PyTorch index, the rest from PyPI, all hash-checked.
COPY deployment/docker/requirements-docker.lock /tmp/requirements-docker.lock
RUN pip install --require-hashes --no-deps --only-binary=:all: \
      --index-url https://pypi.org/simple --extra-index-url https://download.pytorch.org/whl/cpu \
      -r /tmp/requirements-docker.lock \
    && pip check
COPY pyproject.toml README.md LICENSE ./
COPY strataocr ./strataocr
COPY configs ./configs
COPY scripts/fetch_fonts.py ./scripts/fetch_fonts.py
# The project itself: no dependency resolution and no isolated build env (which would fetch an unpinned backend).
# `wheel` is build-only and removed; `setuptools` stays because torch declares it as a runtime dependency.
RUN pip install --no-deps --no-build-isolation . && pip uninstall -y wheel && pip check \
    && python scripts/fetch_fonts.py

FROM ${BASE_IMAGE} AS runtime
# libraqm0: complex text layout (Indic shaping) for the synthetic generator; libgl not needed (headless OpenCV).
RUN apt-get update && apt-get install -y --no-install-recommends libraqm0 && rm -rf /var/lib/apt/lists/* \
    && groupadd --system --gid 10001 strata && useradd --system --uid 10001 --gid strata --home /home/strata strata
COPY --from=build /opt/venv /opt/venv
COPY --from=build /src/assets /opt/strataocr/assets
COPY --from=build /src/configs /opt/strataocr/configs
ENV PATH=/opt/venv/bin:$PATH PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    STRATAOCR_DATA_DIR=/data STRATAOCR_ARTIFACTS=/artifacts STRATAOCR_DEVICE=cpu
WORKDIR /opt/strataocr
RUN mkdir -p /data /artifacts && chown strata:strata /data /artifacts
USER strata
VOLUME ["/data", "/artifacts"]
EXPOSE 8765
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8765/api/v1/health/live', timeout=4).status==200 else 1)"
# Inside the container the API must listen on all interfaces; compose publishes it on 127.0.0.1 only.
CMD ["strataocr", "--artifacts", "/artifacts", "serve", "--host", "0.0.0.0", "--allow-public", "--port", "8765", "--data-dir", "/data"]
