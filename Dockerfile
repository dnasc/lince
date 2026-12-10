# syntax=docker/dockerfile:1
# `make docker` builds it, `make docker-smoke` checks it against the local server on the toy KG.
# The project directory (KB, index, models: several GB) is mounted at /project, never copied in.
# Base images are pinned by digest (multi-arch index); the tag is in the comment.

# python:3.12-slim-bookworm
FROM python@sha256:44cf1793efa7c7a476bb0f2cff81443f4a072c90c1cb127e2924933daa3e8c64 AS builder
ARG TARGETARCH
ARG RUST_VERSION=1.100.1
ARG RUSTUP_VERSION=1.29.3
# sha256 of rustup-init as published at static.rust-lang.org/rustup/archive/<version>/<target>/
ARG RUSTUP_SHA256_ARM64=9f608c142e0e38a78957d0661ba1dfaf0b6fb37184cfaa4b9a0aa57af6184282
ARG RUSTUP_SHA256_AMD64=b1c8cb14e30889e7e2999e6b69e62d9e9b9ffc0f4df8180564d306d9680e6c55
# lto + codegen-units=1: fewer parallel jobs keep the build VM's memory modest
ARG CARGO_BUILD_JOBS=4
ENV CARGO_BUILD_JOBS=${CARGO_BUILD_JOBS} \
    PATH=/root/.cargo/bin:${PATH} \
    MATURIN_PEP517_ARGS=--locked
RUN apt-get update \
 && apt-get install -y --no-install-recommends build-essential ca-certificates curl \
 && rm -rf /var/lib/apt/lists/*
RUN set -eu; \
    case "${TARGETARCH}" in \
      arm64) target=aarch64-unknown-linux-gnu; sum=${RUSTUP_SHA256_ARM64} ;; \
      amd64) target=x86_64-unknown-linux-gnu; sum=${RUSTUP_SHA256_AMD64} ;; \
      *) echo "unsupported TARGETARCH=${TARGETARCH}" >&2; exit 1 ;; \
    esac; \
    curl --proto '=https' --tlsv1.2 -sSfo /tmp/rustup-init \
      "https://static.rust-lang.org/rustup/archive/${RUSTUP_VERSION}/${target}/rustup-init"; \
    echo "${sum}  /tmp/rustup-init" | sha256sum -c -; \
    chmod +x /tmp/rustup-init; \
    /tmp/rustup-init -y --no-modify-path --profile minimal --default-toolchain "${RUST_VERSION}"; \
    rm /tmp/rustup-init
# ghcr.io/astral-sh/uv:0.13.5
COPY --from=ghcr.io/astral-sh/uv@sha256:32a7bb39b496babbd997b0a39a4d66c126bdaf5661b302bf6f06abda8deca6ff /uv /usr/local/bin/uv
WORKDIR /src
# maturin and hatchling at exact versions with hashes
COPY docker/build-constraints.txt /build-constraints.txt
COPY rust/lince_core rust/lince_core
# text.rs embeds the Python package's affix list (include_str!)
COPY src/lince/core/corporationAffixes.txt src/lince/core/
RUN --mount=type=cache,target=/root/.cargo/registry \
    uv build --wheel --build-constraints /build-constraints.txt --require-hashes \
      --out-dir /wheels rust/lince_core
COPY pyproject.toml uv.lock README.md ./
COPY src src
RUN uv build --wheel --build-constraints /build-constraints.txt --require-hashes --out-dir /wheels \
 && uv export --frozen --no-dev --extra api --no-emit-project -o /wheels/requirements.txt

# python:3.12-slim-bookworm
FROM python@sha256:44cf1793efa7c7a476bb0f2cff81443f4a072c90c1cb127e2924933daa3e8c64
# tini as PID 1: forwards SIGTERM while the app is still loading, before uvicorn's handlers exist
RUN apt-get update \
 && apt-get install -y --no-install-recommends tini \
 && rm -rf /var/lib/apt/lists/*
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
EXPOSE 8080
HEALTHCHECK --interval=30s --timeout=5s --start-period=120s --retries=3 \
    CMD ["python", "-c", "import os, urllib.request as u; u.build_opener(u.ProxyHandler({})).open('http://127.0.0.1:%s/kb/stats' % os.environ['LINCE_PORT'], timeout=4)"]
ENTRYPOINT ["tini", "--", "lince-entrypoint"]
