# Serving

How to run lince as an HTTP service: locally, in Docker, and as a GERBIL annotator. The request
and response formats, limits and deltas over HTTP are in [own-kg.md](own-kg.md) ("HTTP: one
document or a batch" and section 7). Serving a trained Wikidata5M model card:
[wikidata5m.md](wikidata5m.md#serve-the-model-card). Status: current, 2026-12-24.

**The HTTP API has no authentication.** Bind it to localhost, as every example here does, or put
it behind a proxy that authenticates. In Docker, `-p 8080:8080` would publish the port on every
interface of the host; use `-p 127.0.0.1:8080:8080`.

## `lince serve`

Needs the `api` extra (`uv sync --extra api`).

```bash
uv run lince serve --project build/kg --profile fast    # POST /disambiguate, /disambiguate/batch, /disambiguate/nif
```

The routes are `POST /disambiguate` (one document), `POST /disambiguate/batch` (a list),
`POST /disambiguate/nif` (NIF Turtle, below) and `GET /health`. `--workers N` starts N processes;
with more than one, `--mmap` (on by default then) maps the index so they share one copy in
memory. `--writable` enables `POST /kb/delta`. `uv run lince serve --help` lists every option.

## Docker

`make docker` builds `lince:dev`: Rust and maturin in a builder stage, then a python:3.12-slim
runtime with the two wheels and the `api` extra, no compiler, running as uid 10001. Mount the
project directory; it is never copied into the image:

```bash
docker run -p 127.0.0.1:8080:8080 -v "$PWD/build/kg:/project:ro" -e LINCE_WORKERS=4 lince:dev
```

| variable | default | what |
|---|---|---|
| `LINCE_PROJECT` | `/project` | project directory, readable by uid 10001 |
| `LINCE_PROFILE` | `fast` | `classic`, `fast` or `quality` |
| `LINCE_HOST`, `LINCE_PORT` | `0.0.0.0`, `8080` | bind address inside the container |
| `LINCE_WORKERS` | `1` | server processes |
| `LINCE_BATCH_MAX_DOCS`, `LINCE_BATCH_MAX_CHARS` | see [own-kg.md](own-kg.md) | documents per batch, characters per request |
| `LINCE_NIF_MAX_BYTES` | 2 MiB | body bytes of a `/disambiguate/nif` request, checked before parsing |

Arguments after the image name are appended to `lince serve`; `--writable` needs a read-write
mount. The image leaves out the `dense` extra (torch): the `quality` profile's cross-encoder and
sentence-transformers encoders need it, while `hash:` and `minishlab/` (model2vec) encoders do
not. A model2vec encoder is fetched from the Hugging Face hub on first use unless a cache is
mounted (`HF_HOME`). `make docker-smoke` checks the image against a local server on the toy graph.

## GERBIL

`POST /disambiguate/nif` takes and returns NIF Turtle, the contract of GERBIL's NIF web-service
annotators (D2KB): register `http://127.0.0.1:8080/disambiguate/nif` as a NIF-based annotator.
Bodies over `LINCE_NIF_MAX_BYTES` (2 MiB) get `413` before parsing. Offsets are UTF-16 code
units, as GERBIL sends them, and a mention lince leaves unlinked gets a `notInWiki` URI. The
details: [own-kg.md](own-kg.md) and
[decisions.md, 2026-12-14](decisions.md#2026-12-14-post-disambiguatenif-follows-gerbil-utf-16-offsets-a-uri-for-every-phrase).
