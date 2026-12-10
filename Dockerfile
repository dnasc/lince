# syntax=docker/dockerfile:1
# `make docker` builds it, `make docker-smoke` checks it against the local server on the toy KG.
# The project directory (KB, index, models: several GB) is mounted at /project, never copied in.
ARG PYTHON_VERSION=3.12

FROM python:${PYTHON_VERSION}-slim-bookworm AS builder
ARG RUST_VERSION=1.100.1
# lto + codegen-units=1: fewer parallel jobs keep the build VM's memory modest
ARG CARGO_BUILD_JOBS=4
ENV CARGO_BUILD_JOBS=${CARGO_BUILD_JOBS} PATH=/root/.cargo/bin:${PATH}
RUN apt-get update \
 && apt-get install -y --no-install-recommends build-essential ca-certificates curl \
 && rm -rf /var/lib/apt/lists/*
RUN curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs \
    | sh -s -- -y --profile minimal --default-toolchain ${RUST_VERSION}
COPY --from=ghcr.io/astral-sh/uv:0.13.5 /uv /usr/local/bin/uv
WORKDIR /src
COPY rust/lince_core rust/lince_core
# text.rs embeds the Python package's affix list (include_str!)
COPY src/lince/core/corporationAffixes.txt src/lince/core/
RUN --mount=type=cache,target=/root/.cargo/registry \
    uv build --wheel --out-dir /wheels rust/lince_core
COPY pyproject.toml uv.lock README.md ./
COPY src src
RUN uv build --wheel --out-dir /wheels \
 && uv export --frozen --no-dev --extra api --no-emit-project -o /wheels/requirements.txt

FROM python:${PYTHON_VERSION}-slim-bookworm
# Dependencies come from uv.lock with hashes, binary wheels only: the image has no compiler.
RUN --mount=type=bind,from=builder,source=/wheels,target=/wheels \
    pip install --no-cache-dir --root-user-action=ignore --disable-pip-version-check --only-binary=:all: --require-hashes -r /wheels/requirements.txt \
 && pip install --no-cache-dir --root-user-action=ignore --disable-pip-version-check --no-deps /wheels/*.whl
RUN useradd --uid 10001 --create-home lince
COPY --chmod=755 docker/entrypoint.sh /usr/local/bin/lince-entrypoint
USER lince
ENV PYTHONUNBUFFERED=1 \
    LINCE_PROJECT=/project \
    LINCE_PROFILE=fast \
    LINCE_HOST=0.0.0.0 \
    LINCE_PORT=8080 \
    LINCE_WORKERS=1
VOLUME /project
EXPOSE 8080
HEALTHCHECK --interval=30s --timeout=5s --start-period=120s --retries=3 \
    CMD ["python", "-c", "import os, urllib.request; urllib.request.urlopen('http://127.0.0.1:%s/kb/stats' % os.environ['LINCE_PORT'], timeout=4)"]
ENTRYPOINT ["lince-entrypoint"]
