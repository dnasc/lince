"""Snapshots of observable behaviour, pinned before the code splits of #21 (issue #34).

A changed snapshot is a behaviour change: review it in the diff. To accept one on purpose run
`uv run pytest tests/test_snapshots.py --inline-snapshot=review` (or `=fix` to rewrite them all).
"""

import dataclasses
import json
import re

import pytest
from fastapi.testclient import TestClient
from inline_snapshot import snapshot

from lince.cli.main import main
from lince.features import registry
from lince.kb.store import KnowledgeBase
from lince.ranking.disambiguate import Settings, check_model_card
from lince.serving.api import create_app
from tests.test_kb import BASE, nt

TEXT = (
    "<entity>Angela Merkel</entity> lives in <entity>Berlin</entity>, "
    "<entity>Obama</entity> visited <entity>Japan</entity>."
)


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("snap")
    f = tmp / "base.nt"
    f.write_text(nt(BASE), encoding="utf-8")
    kb = KnowledgeBase(tmp / "kb.duckdb")
    kb.ingest([f])
    yield TestClient(create_app(kb, writable=False))
    kb.close()


def _rounded(entities: list[dict]) -> list[dict]:
    # Scores are floats from the ranker; 4 decimals keep the ranking visible and the bytes stable.
    return [{**e, "score": round(e["score"], 4)} for e in entities]


def test_disambiguate_response(client):
    r = client.post("/disambiguate", json={"text": TEXT})
    assert r.status_code == 200
    body = r.json()
    assert body["kb_version"] == snapshot(0)
    assert _rounded(body["entities"]) == snapshot(
        [
            {
                "namedEntity": "Angela Merkel",
                "start": 0,
                "offset": 13,
                "disambiguatedURL": "http://dbpedia.org/resource/Angela_Merkel",
                "score": 0.0,
            },
            {
                "namedEntity": "Berlin",
                "start": 23,
                "offset": 6,
                "disambiguatedURL": "http://dbpedia.org/resource/Berlin",
                "score": 0.382,
            },
            {
                "namedEntity": "Obama",
                "start": 31,
                "offset": 5,
                "disambiguatedURL": "http://dbpedia.org/resource/Barack_Obama",
                "score": 0.0,
            },
            {
                "namedEntity": "Japan",
                "start": 45,
                "offset": 5,
                "disambiguatedURL": "http://dbpedia.org/resource/Japan",
                "score": 0.0,
            },
        ]
    )


def test_agdistis_response(client):
    r = client.post("/AGDISTIS", data={"text": TEXT, "type": "agdistis"})
    assert r.status_code == 200
    assert _rounded(r.json()) == snapshot(
        [
            {
                "namedEntity": "Angela Merkel",
                "start": 0,
                "offset": 13,
                "disambiguatedURL": "http://dbpedia.org/resource/Angela_Merkel",
                "score": 0.0,
            },
            {
                "namedEntity": "Berlin",
                "start": 23,
                "offset": 6,
                "disambiguatedURL": "http://dbpedia.org/resource/Berlin",
                "score": 0.382,
            },
            {
                "namedEntity": "Obama",
                "start": 31,
                "offset": 5,
                "disambiguatedURL": "http://dbpedia.org/resource/Barack_Obama",
                "score": 0.0,
            },
            {
                "namedEntity": "Japan",
                "start": 45,
                "offset": 5,
                "disambiguatedURL": "http://dbpedia.org/resource/Japan",
                "score": 0.0,
            },
        ]
    )


def test_link_errors(client):
    bad = client.post("/disambiguate", json={"text": "<entity>open"})
    wrong_type = client.post("/AGDISTIS", data={"text": TEXT, "type": "spotlight"})
    assert (bad.status_code, bad.json()) == snapshot((400, {"detail": "unclosed <entity> tag"}))
    assert (wrong_type.status_code, wrong_type.json()) == snapshot(
        (400, {"detail": "only type=agdistis is supported"})
    )


DISAMBIGUATE_SCHEMAS = (
    "DisambiguateIn",
    "MentionOffsets",
    "HTTPValidationError",
    "ValidationError",
)
BATCH_SCHEMAS = (
    "BatchIn",
    "BatchDocIn",
    "BatchOut",
    "DocOut",
    "DocError",
    "DocErrorDetail",
    "EntityOut",
)


def test_openapi_of_the_link_routes(client):
    """The /disambiguate contract (pinned before #70 added the batch route) and the batch route's."""
    spec = client.get("/openapi.json").json()
    schemas = spec["components"]["schemas"]
    assert spec["paths"]["/disambiguate"] == snapshot(
        {
            "post": {
                "summary": "Disambiguate",
                "operationId": "disambiguate_disambiguate_post",
                "requestBody": {
                    "content": {
                        "application/json": {
                            "schema": {"$ref": "#/components/schemas/DisambiguateIn"}
                        }
                    },
                    "required": True,
                },
                "responses": {
                    "200": {
                        "description": "Successful Response",
                        "content": {
                            "application/json": {
                                "schema": {
                                    "additionalProperties": True,
                                    "type": "object",
                                    "title": "Response Disambiguate Disambiguate Post",
                                }
                            }
                        },
                    },
                    "422": {
                        "description": "Validation Error",
                        "content": {
                            "application/json": {
                                "schema": {"$ref": "#/components/schemas/HTTPValidationError"}
                            }
                        },
                    },
                },
            }
        }
    )
    assert {k: schemas[k] for k in DISAMBIGUATE_SCHEMAS} == snapshot(
        {
            "DisambiguateIn": {
                "properties": {
                    "text": {"type": "string", "title": "Text"},
                    "mentions": {
                        "anyOf": [
                            {
                                "items": {"$ref": "#/components/schemas/MentionOffsets"},
                                "type": "array",
                            },
                            {"type": "null"},
                        ],
                        "title": "Mentions",
                    },
                },
                "type": "object",
                "required": ["text"],
                "title": "DisambiguateIn",
            },
            "MentionOffsets": {
                "properties": {
                    "start": {"type": "integer", "title": "Start"},
                    "end": {"type": "integer", "title": "End"},
                },
                "type": "object",
                "required": ["start", "end"],
                "title": "MentionOffsets",
            },
            "HTTPValidationError": {
                "properties": {
                    "detail": {
                        "items": {"$ref": "#/components/schemas/ValidationError"},
                        "type": "array",
                        "title": "Detail",
                    }
                },
                "type": "object",
                "title": "HTTPValidationError",
            },
            "ValidationError": {
                "properties": {
                    "loc": {
                        "items": {"anyOf": [{"type": "string"}, {"type": "integer"}]},
                        "type": "array",
                        "title": "Location",
                    },
                    "msg": {"type": "string", "title": "Message"},
                    "type": {"type": "string", "title": "Error Type"},
                    "input": {"title": "Input"},
                    "ctx": {"type": "object", "title": "Context"},
                },
                "type": "object",
                "required": ["loc", "msg", "type"],
                "title": "ValidationError",
            },
        }
    )
    assert spec["paths"]["/disambiguate/batch"] == snapshot(
        {
            "post": {
                "summary": "Disambiguate Batch",
                "description": """\
Link documents against one KB version. Document parsing and inference errors appear
as result items. Schema errors return 422 for the request, and batch limits return 413.\
""",
                "operationId": "disambiguate_batch_disambiguate_batch_post",
                "requestBody": {
                    "content": {
                        "application/json": {"schema": {"$ref": "#/components/schemas/BatchIn"}}
                    },
                    "required": True,
                },
                "responses": {
                    "200": {
                        "description": "Successful Response",
                        "content": {
                            "application/json": {
                                "schema": {"$ref": "#/components/schemas/BatchOut"}
                            }
                        },
                    },
                    "413": {
                        "description": "over LINCE_BATCH_MAX_DOCS, LINCE_BATCH_MAX_CHARS or LINCE_MAX_REQUEST_BYTES"
                    },
                    "422": {
                        "description": "Validation Error",
                        "content": {
                            "application/json": {
                                "schema": {"$ref": "#/components/schemas/HTTPValidationError"}
                            }
                        },
                    },
                },
            }
        }
    )
    assert {k: schemas[k] for k in BATCH_SCHEMAS} == snapshot(
        {
            "BatchIn": {
                "properties": {
                    "documents": {
                        "items": {"$ref": "#/components/schemas/BatchDocIn"},
                        "type": "array",
                        "title": "Documents",
                    }
                },
                "type": "object",
                "required": ["documents"],
                "title": "BatchIn",
            },
            "BatchDocIn": {
                "properties": {
                    "id": {"anyOf": [{"type": "string"}, {"type": "null"}], "title": "Id"},
                    "text": {"type": "string", "title": "Text"},
                    "mentions": {
                        "anyOf": [
                            {
                                "items": {"$ref": "#/components/schemas/MentionOffsets"},
                                "type": "array",
                            },
                            {"type": "null"},
                        ],
                        "title": "Mentions",
                    },
                },
                "type": "object",
                "required": ["text"],
                "title": "BatchDocIn",
            },
            "BatchOut": {
                "properties": {
                    "kb_version": {"type": "integer", "title": "Kb Version"},
                    "results": {
                        "items": {
                            "anyOf": [
                                {"$ref": "#/components/schemas/DocOut"},
                                {"$ref": "#/components/schemas/DocError"},
                            ]
                        },
                        "type": "array",
                        "title": "Results",
                    },
                },
                "type": "object",
                "required": ["kb_version", "results"],
                "title": "BatchOut",
            },
            "DocOut": {
                "properties": {
                    "id": {"type": "string", "title": "Id"},
                    "kb_version": {"type": "integer", "title": "Kb Version"},
                    "entities": {
                        "items": {"$ref": "#/components/schemas/EntityOut"},
                        "type": "array",
                        "title": "Entities",
                    },
                    "warnings": {
                        "anyOf": [{"items": {"type": "string"}, "type": "array"}, {"type": "null"}],
                        "title": "Warnings",
                    },
                },
                "type": "object",
                "required": ["id", "kb_version", "entities"],
                "title": "DocOut",
            },
            "DocError": {
                "properties": {
                    "id": {"type": "string", "title": "Id"},
                    "error": {"$ref": "#/components/schemas/DocErrorDetail"},
                },
                "type": "object",
                "required": ["id", "error"],
                "title": "DocError",
            },
            "DocErrorDetail": {
                "properties": {
                    "status": {"type": "integer", "title": "Status"},
                    "detail": {"type": "string", "title": "Detail"},
                },
                "type": "object",
                "required": ["status", "detail"],
                "title": "DocErrorDetail",
            },
            "EntityOut": {
                "properties": {
                    "namedEntity": {"type": "string", "title": "Namedentity"},
                    "start": {"type": "integer", "title": "Start"},
                    "offset": {"type": "integer", "title": "Offset"},
                    "disambiguatedURL": {
                        "anyOf": [{"type": "string"}, {"type": "null"}],
                        "title": "Disambiguatedurl",
                    },
                    "score": {"type": "number", "title": "Score"},
                },
                "type": "object",
                "required": ["namedEntity", "start", "offset", "disambiguatedURL", "score"],
                "title": "EntityOut",
            },
        }
    )


def test_openapi_of_the_health_route(client):
    spec = client.get("/openapi.json").json()
    assert spec["paths"]["/health"] == snapshot(
        {
            "get": {
                "summary": "Health",
                "description": """\
Liveness and the engine this worker answers on, without a KB query. ``kb_version`` is
the version the worker holds: no refresh, which could replay a backlog of delta records
within the probe's timeout.\
""",
                "operationId": "health_health_get",
                "responses": {
                    "200": {
                        "description": "Successful Response",
                        "content": {
                            "application/json": {
                                "schema": {"$ref": "#/components/schemas/HealthOut"}
                            }
                        },
                    }
                },
            }
        }
    )
    assert spec["components"]["schemas"]["HealthOut"] == snapshot(
        {
            "properties": {
                "kb_version": {"type": "integer", "title": "Kb Version"},
                "profile": {"anyOf": [{"type": "string"}, {"type": "null"}], "title": "Profile"},
                "engine": {"type": "string", "enum": ["rust", "python"], "title": "Engine"},
                "engine_fallback": {
                    "anyOf": [{"type": "string"}, {"type": "null"}],
                    "title": "Engine Fallback",
                },
            },
            "type": "object",
            "required": ["kb_version", "profile", "engine", "engine_fallback"],
            "title": "HealthOut",
        }
    )


def _help(argv: list[str], capsys, monkeypatch) -> str:
    monkeypatch.setenv("COLUMNS", "100")  # argparse wraps at the terminal width
    with pytest.raises(SystemExit) as exc:
        main([*argv, "--help"])
    assert exc.value.code == 0
    return capsys.readouterr().out


SUBCOMMANDS = (
    "build",
    "prior",
    "train",
    "evaluate",
    "annotate",
    "refresh",
    "info",
    "convert",
    "ingest",
    "disambiguate",
    "delta",
    "pem",
    "experiment",
    "features",
    "compact",
    "stats",
    "serve",
)


def test_top_level_help(capsys, monkeypatch):
    out = _help([], capsys, monkeypatch)
    listed = re.search(r"\{(build,[a-z,]+)\}", out)
    assert listed and tuple(listed.group(1).split(",")) == SUBCOMMANDS
    assert out == snapshot("""\
usage: lince [-h] [--kb KB] [--wikidata] [--project PROJECT] [--profile {classic,fast,quality}]
             {build,prior,train,evaluate,annotate,refresh,info,convert,ingest,disambiguate,delta,pem,experiment,features,compact,stats,serve}
             ...

positional arguments:
  {build,prior,train,evaluate,annotate,refresh,info,convert,ingest,disambiguate,delta,pem,experiment,features,compact,stats,serve}
    build               build a project (KB + artefacts + manifest) from a config.yaml
    prior               p(e|m) from aliases + annotated corpora (JSONL or Parquet; editorial
                        links, tags)
    train               train the prune model and the ranker on an annotated corpus (JSONL or
                        Parquet)
    evaluate            accuracy of profiles on an annotated corpus (JSONL or Parquet)
    annotate            batch-link pre-marked mentions (JSONL or Parquet) into partitioned Parquet
    refresh             after a delta: refresh the derived artefacts of the touched entities
                        (incremental)
    info                manifest summary and readiness of each profile
    convert             convert a benchmark corpus (or any corpus file) to JSONL or Parquet
    ingest              build a KB from N-Triples (or Wikidata5M with --wd5m, DBpedia with
                        --dbpedia)
    disambiguate        text with <entity>…</entity> marks (or - for stdin)
    delta               apply N-Triples of added/removed triples as a new version
    pem                 load a mention prior p(e|m) from parquet (mention, qid, count|p)
    experiment          run a declarative ablation (experiments/<name>.yaml) -> one results table
    features            write the feature-group registry as JSON (for other engines)
    compact             rebuild the CSR from the edges table
    serve               HTTP API (needs the 'api' extra)

options:
  -h, --help            show this help message and exit
  --kb KB               DuckDB file (or use --project)
  --wikidata            Wikidata ids (Wikidata5M KBs)
  --project PROJECT     project directory made by `lince build`
  --profile {classic,fast,quality}
                        with --project: classic | fast | quality (default fast)
""")


@pytest.mark.parametrize("cmd", SUBCOMMANDS)
def test_subcommand_help(cmd, capsys, monkeypatch):
    assert (
        _help([cmd], capsys, monkeypatch)
        == snapshot(
            {
                "build": """\
usage: lince build [-h] [--out OUT] [--force] [--only ONLY] [--json] config

positional arguments:
  config

options:
  -h, --help   show this help message and exit
  --out OUT    project directory (default: config `output`)
  --force      rebuild even when inputs are unchanged
  --only ONLY  comma-separated artefacts: descriptions, dense, coarse_types, fine_types, fastrp,
               graph_aux, team
  --json       print the full build report as JSON
""",
                "prior": """\
usage: lince prior [-h] [--alias-weight ALIAS_WEIGHT] [--memory-limit MEMORY_LIMIT] [--json]
                   project_dir [corpora ...]

positional arguments:
  project_dir
  corpora               JSONL / Parquet corpora (none: aliases only)

options:
  -h, --help            show this help message and exit
  --alias-weight ALIAS_WEIGHT
  --memory-limit MEMORY_LIMIT
                        DuckDB memory_limit for the merge
  --json                print the full prior report as JSON
""",
                "train": """\
usage: lince train [-h] [--dev DEV] [--iterations ITERATIONS]
                   [--loss {YetiRank,Logloss,PairLogit,QuerySoftMax}] [--prior-folds PRIOR_FOLDS]
                   [--threads THREADS] [--json]
                   project_dir train

positional arguments:
  project_dir
  train

options:
  -h, --help            show this help message and exit
  --dev DEV             JSONL for early stopping (default: every 5th training doc)
  --iterations ITERATIONS
  --loss {YetiRank,Logloss,PairLogit,QuerySoftMax}
  --prior-folds PRIOR_FOLDS
                        cross-fit the prior when built from the training data
  --threads THREADS
  --json                print the full training report as JSON
""",
                "evaluate": """\
usage: lince evaluate [-h] [--profiles PROFILES] project_dir corpus

positional arguments:
  project_dir
  corpus

options:
  -h, --help           show this help message and exit
  --profiles PROFILES  comma-separated profiles to compare
""",
                "annotate": """\
usage: lince annotate [-h] [--batch-size BATCH_SIZE] [--threads THREADS]
                      [--partition-rows PARTITION_ROWS] [--resume] [--engine {auto,rust,python}]
                      [--model-dir MODEL_DIR] [--no-text] [--mmap]
                      input output_dir

positional arguments:
  input                 annotated corpus: .jsonl, .jsonl.gz, .parquet or a directory of Parquet
                        files
  output_dir            directory for part-00000.parquet, ...

options:
  -h, --help            show this help message and exit
  --batch-size BATCH_SIZE
                        documents per engine call (default 256)
  --threads THREADS     worker threads (default: all cores)
  --partition-rows PARTITION_ROWS
                        documents per output part (default 100000)
  --resume              keep the parts already written (same input and settings)
  --engine {auto,rust,python}
                        auto: Rust when the profile and KB allow it, else Python
  --model-dir MODEL_DIR
                        local model2vec directory (Rust engine with a dense stage)
  --no-text             leave the document text out of the output
  --mmap                memory-map index, graph and dense files instead of loading them (same
                        predictions, a fraction of the memory; use it next to a served KB)
""",
                "refresh": """\
usage: lince refresh [-h] [--compact] [--full] [--full-threshold FULL_THRESHOLD] project_dir

positional arguments:
  project_dir

options:
  -h, --help            show this help message and exit
  --compact             also fold the delta into the CSR first
  --full                rebuild dense, FastRP, graph aux and types from the whole KB (retrain the
                        ranker after)
  --full-threshold FULL_THRESHOLD
                        rebuild fully once this share of entities was touched since the last full
                        build (0.05)
""",
                "info": """\
usage: lince info [-h] project_dir

positional arguments:
  project_dir

options:
  -h, --help   show this help message and exit
""",
                "convert": """\
usage: lince convert [-h] [--root ROOT] {aida,nif,corpus} input output

positional arguments:
  {aida,nif,corpus}
  input              aida: split (train|testa|testb); nif: Turtle file; corpus: JSONL / Parquet
  output             format by extension: .parquet, otherwise JSONL (.jsonl, .jsonl.gz)

options:
  -h, --help         show this help message and exit
  --root ROOT        aida: folder with the parquet files
""",
                "ingest": """\
usage: lince ingest [-h] [--wd5m WD5M] [--dbpedia DBPEDIA] [--memory-limit MEMORY_LIMIT]
                    [--threads THREADS] [--nt-parser {duckdb,rust}]
                    [files ...]

positional arguments:
  files

options:
  -h, --help            show this help message and exit
  --wd5m WD5M           Wikidata5M folder with alias/ and triples/
  --dbpedia DBPEDIA     folder with the DBpedia dump files (labels_en.nt.gz, ...): adds the
                        altLabels of redirect and disambiguation pages
  --memory-limit MEMORY_LIMIT
                        DuckDB memory_limit, e.g. 5GB
  --threads THREADS     DuckDB threads (default: all cores)
  --nt-parser {duckdb,rust}
                        N-Triples parser; rust stages the triples to Parquet first (same KB)
""",
                "disambiguate": """\
usage: lince disambiguate [-h] [--algorithm {hits,pagerank,coherence,prior,hybrid,ranker}]
                          [--max-depth MAX_DEPTH] [--max-out-degree MAX_OUT_DEGREE]
                          [--partial-names-k PARTIAL_NAMES_K] [--prior-k PRIOR_K] [--model MODEL]
                          [--project PROJECT] [--profile {classic,fast,quality}]
                          text

positional arguments:
  text

options:
  -h, --help            show this help message and exit
  --algorithm {hits,pagerank,coherence,prior,hybrid,ranker}
  --max-depth MAX_DEPTH
  --max-out-degree MAX_OUT_DEGREE
                        hub cap in BFS (ranker: 200)
  --partial-names-k PARTIAL_NAMES_K
  --prior-k PRIOR_K     add top-k candidates by p(e|m) (ranker: 30)
  --model MODEL         CatBoost model for --algorithm ranker
  --project PROJECT     project directory made by `lince build`
  --profile {classic,fast,quality}
                        classic (AGDISTIS, no training) | fast (trained ranker) | quality (fast +
                        cross-encoder)
""",
                "delta": """\
usage: lince delta [-h] [--add [ADD ...]] [--remove [REMOVE ...]] [--note NOTE]
                   [--batch-id BATCH_ID] [--refresh]

options:
  -h, --help            show this help message and exit
  --add [ADD ...]
  --remove [REMOVE ...]
  --note NOTE
  --batch-id BATCH_ID   apply once: a batch id already in the version log applies nothing and
                        reports its original version with duplicate true
  --refresh             with --project: refresh the derived artefacts of the touched entities too
""",
                "pem": """\
usage: lince pem [-h] parquet

positional arguments:
  parquet

options:
  -h, --help  show this help message and exit
""",
                "experiment": """\
usage: lince experiment [-h] [--select-only] [--no-cache] [--seeds SEEDS] [--out OUT] [--dry-run]
                        file

positional arguments:
  file

options:
  -h, --help     show this help message and exit
  --select-only  skip the report splits while iterating
  --no-cache     ignore the feature cache and finished runs
  --seeds SEEDS  comma-separated, overrides the YAML
  --out OUT      results directory (default experiments/<name>/)
  --dry-run      print the resolved variants and columns; no KB, no training
""",
                "features": """\
usage: lince features [-h] [--out OUT] [--card CARD]

options:
  -h, --help   show this help message and exit
  --out OUT
  --card CARD  model path: also list that model's active groups and columns
""",
                "compact": """\
usage: lince compact [-h]

options:
  -h, --help  show this help message and exit
""",
                "stats": """\
usage: lince stats [-h]

options:
  -h, --help  show this help message and exit
""",
                "serve": """\
usage: lince serve [-h] [--host HOST] [--port PORT]
                   [--algorithm {hits,pagerank,coherence,prior,hybrid,ranker}]
                   [--max-depth MAX_DEPTH] [--max-out-degree MAX_OUT_DEGREE]
                   [--partial-names-k PARTIAL_NAMES_K] [--prior-k PRIOR_K] [--model MODEL]
                   [--project PROJECT] [--profile {classic,fast,quality}] [--no-index]
                   [--workers WORKERS] [--mmap | --no-mmap] [--serialize]
                   [--threads-per-worker THREADS_PER_WORKER] [--dense DENSE] [--dense-k DENSE_K]
                   [--kge KGE] [--model-card MODEL_CARD] [--model-dir MODEL_DIR]
                   [--card-root CARD_ROOT] [--allow-kb-mismatch] [--writable]

options:
  -h, --help            show this help message and exit
  --host HOST
  --port PORT
  --algorithm {hits,pagerank,coherence,prior,hybrid,ranker}
  --max-depth MAX_DEPTH
  --max-out-degree MAX_OUT_DEGREE
                        hub cap in BFS (ranker: 200)
  --partial-names-k PARTIAL_NAMES_K
  --prior-k PRIOR_K     add top-k candidates by p(e|m) (ranker: 30)
  --model MODEL         CatBoost model for --algorithm ranker
  --project PROJECT     project directory made by `lince build`
  --profile {classic,fast,quality}
                        classic (AGDISTIS, no training) | fast (trained ranker) | quality (fast +
                        cross-encoder)
  --no-index            serve lookups from DuckDB SQL
  --workers WORKERS     worker processes (read-only, each loads the index)
  --mmap, --no-mmap     memory-map index/dense/graph files and prewarm the page cache so workers
                        share one copy (default: on when --workers > 1, else off)
  --serialize           one request at a time (load-test baseline)
  --threads-per-worker THREADS_PER_WORKER
                        cap library thread pools (BLAS, OpenMP, rayon, CatBoost) per process
                        (default: 1 when --workers > 1)
  --dense DENSE         dense index dir
  --dense-k DENSE_K
  --kge KGE             graph embedding dir
  --model-card MODEL_CARD
                        ranker sidecar .json with settings and artefact paths (read-only --kb
                        serving)
  --model-dir MODEL_DIR
                        local model2vec directory: the Rust engine of /disambiguate/batch with a
                        dense stage (with --project or --model-card)
  --card-root CARD_ROOT
                        directory the --model-card's relative artefact paths start from (default:
                        the nearest of the card's directory and its parents that holds them)
  --allow-kb-mismatch   serve --model-card on a KB older than the card's or re-ingested since
  --writable            enable /kb/delta (and /kb/compact with one worker). One worker holds the
                        DuckDB file read-write; with --workers > 1 each delta opens it briefly and
                        every worker follows the new version
""",
            }
        )[cmd]
    )


def test_features_export(tmp_path, capsys):
    out = tmp_path / "features.json"
    main(["features", "--out", str(out)])
    assert capsys.readouterr().out.strip() == str(out)
    exported = json.loads(out.read_text())
    assert exported == registry.export()
    assert exported["columns"] == snapshot(
        [
            "prior",
            "log_prior",
            "prior_rank",
            "prior_rel",
            "src_exact",
            "src_fuzzy",
            "src_prior",
            "src_partial",
            "string_sim",
            "coherence",
            "hits_auth",
            "local_pagerank",
            "log_indegree",
            "n_candidates",
            "mention_chars",
            "mention_tokens",
            "n_mentions",
            "indegree_rank",
            "coherence_gap",
            "entity_coarse",
            "mention_tag",
            "type_match",
            "dense_sim",
            "dense_rank",
            "dense_gap",
            "has_description",
            "src_dense",
            "kge_coh",
            "kge_coh_w",
            "kge_gap",
            "coref_has",
            "coref_cand",
            "coref_prior",
            "coref_rank",
            "coref_added",
            "coref_tokens",
            "cand_is_team",
            "mention_team_share",
            "doc_sportiness",
            "doc_digits",
            "type_n",
            "type_sum",
            "type_mean",
            "type_cos",
            "type_ll",
            "type_max",
            "type_ll_gap",
            "type_cos_gap",
            "doc_sim",
            "doc_sim_gap",
            "gnn_sim",
            "gnn_rank",
            "gnn_gap",
            "gnn_coh",
            "gnn_coh_w",
            "gnn_coh_gap",
            "log_pagerank",
            "pagerank_rank",
            "mw_coh",
            "mw_coh_w",
            "mw_gap",
            "ppr",
            "ppr_gap",
            "type_coh",
            "type_coh_gap",
            "type_coh_top",
            "stage1_score",
            "stage1_gap",
            "cbd_bm25",
            "cbd_rank",
            "cbd_gap",
            "coref_p",
            "s1",
            "s1_gap",
            "p1",
            "coh2",
            "coh2_gap",
            "kge2",
            "kge2_gap",
            "type_agree",
            "team_agree",
        ]
    )
    assert exported["cheap_columns"] == snapshot(
        [
            "prior",
            "log_prior",
            "prior_rank",
            "prior_rel",
            "src_exact",
            "src_fuzzy",
            "src_prior",
            "src_partial",
            "string_sim",
            "log_indegree",
            "n_candidates",
            "mention_chars",
            "mention_tokens",
            "n_mentions",
            "indegree_rank",
            "entity_coarse",
            "mention_tag",
            "type_match",
            "dense_sim",
            "dense_rank",
            "dense_gap",
            "has_description",
            "src_dense",
        ]
    )
    assert exported["order"] == snapshot(
        [
            "BASE",
            "coref",
            "team",
            "types",
            "doc_context",
            "gnn_sim",
            "gnn_coh",
            "pagerank",
            "mw",
            "ppr",
            "tc",
            "stage1",
            "cbd",
            "coref_model",
            "second_pass",
        ]
    )
    assert exported["composites"] == snapshot(
        {
            "base": ["prior", "string", "popularity", "mention"],
            "graph": ["csr_coherence", "hits", "kge", "gnn_coh", "pagerank", "mw", "ppr", "tc"],
            "gnn": ["gnn_sim", "gnn_coh"],
            "local": [
                "prior",
                "string",
                "popularity",
                "mention",
                "dense",
                "coref",
                "coref_model",
                "team",
                "types",
                "doc_context",
                "gnn_sim",
                "cbd",
            ],
        }
    )
    assert exported["groups"] == snapshot(
        {
            "prior": {
                "columns": ["prior", "log_prior", "prior_rank", "prior_rel", "src_prior"],
                "stage": "cheap",
                "setting": None,
                "graph_extra_key": None,
                "artefact": None,
                "needs": [],
                "doc": "mention prior p(e|m) and its rank",
            },
            "string": {
                "columns": ["src_exact", "src_fuzzy", "src_partial", "string_sim"],
                "stage": "cheap",
                "setting": None,
                "graph_extra_key": None,
                "artefact": None,
                "needs": [],
                "doc": "how the candidate was found, string similarity",
            },
            "popularity": {
                "columns": ["log_indegree", "indegree_rank"],
                "stage": "cheap",
                "setting": None,
                "graph_extra_key": None,
                "artefact": None,
                "needs": [],
                "doc": "in-degree of the candidate",
            },
            "mention": {
                "columns": [
                    "n_candidates",
                    "mention_chars",
                    "mention_tokens",
                    "n_mentions",
                    "mention_tag",
                    "entity_coarse",
                    "type_match",
                ],
                "stage": "cheap",
                "setting": None,
                "graph_extra_key": None,
                "artefact": None,
                "needs": [],
                "doc": "mention shape, tag, coarse type match",
            },
            "dense": {
                "columns": ["dense_sim", "dense_rank", "dense_gap", "has_description", "src_dense"],
                "stage": "cheap",
                "setting": None,
                "graph_extra_key": None,
                "artefact": "dense_path",
                "needs": [],
                "doc": "dense context similarity of the description (dense_path)",
            },
            "csr_coherence": {
                "columns": ["coherence", "coherence_gap"],
                "stage": "full",
                "setting": None,
                "graph_extra_key": None,
                "artefact": None,
                "needs": [],
                "doc": "coherence of the candidate with the other mentions' candidates (CSR)",
            },
            "hits": {
                "columns": ["hits_auth", "local_pagerank"],
                "stage": "full",
                "setting": None,
                "graph_extra_key": None,
                "artefact": None,
                "needs": [],
                "doc": "HITS authority and local PageRank on the BFS subgraph",
            },
            "kge": {
                "columns": ["kge_coh", "kge_coh_w", "kge_gap"],
                "stage": "full",
                "setting": None,
                "graph_extra_key": None,
                "artefact": "kge_path",
                "needs": [],
                "doc": "FastRP embedding coherence (kge_path)",
            },
            "coref": {
                "columns": [
                    "coref_has",
                    "coref_cand",
                    "coref_prior",
                    "coref_rank",
                    "coref_added",
                    "coref_tokens",
                ],
                "stage": "full",
                "setting": "coref",
                "graph_extra_key": None,
                "artefact": None,
                "needs": [],
                "doc": "in-document coreference candidates",
            },
            "team": {
                "columns": ["cand_is_team", "mention_team_share", "doc_sportiness", "doc_digits"],
                "stage": "full",
                "setting": "team_path",
                "graph_extra_key": None,
                "artefact": "team_path",
                "needs": [],
                "doc": "sports-team flag and document sportiness",
            },
            "types": {
                "columns": [
                    "type_n",
                    "type_sum",
                    "type_mean",
                    "type_cos",
                    "type_ll",
                    "type_max",
                    "type_ll_gap",
                    "type_cos_gap",
                ],
                "stage": "full",
                "setting": "type_path",
                "graph_extra_key": None,
                "artefact": "type_path",
                "needs": [],
                "doc": "fine-grained entity typing",
            },
            "doc_context": {
                "columns": ["doc_sim", "doc_sim_gap"],
                "stage": "full",
                "setting": "doc_context",
                "graph_extra_key": None,
                "artefact": None,
                "needs": ["dense"],
                "doc": "description similarity to the whole document",
            },
            "gnn_sim": {
                "columns": ["gnn_sim", "gnn_rank", "gnn_gap"],
                "stage": "full",
                "setting": "gnn_path",
                "graph_extra_key": None,
                "artefact": "gnn_path",
                "needs": [],
                "doc": "context-tower similarity to the GNN embedding",
            },
            "gnn_coh": {
                "columns": ["gnn_coh", "gnn_coh_w", "gnn_coh_gap"],
                "stage": "full",
                "setting": "gnn_path",
                "graph_extra_key": None,
                "artefact": "gnn_path",
                "needs": [],
                "doc": "GNN embedding coherence with other mentions",
            },
            "pagerank": {
                "columns": ["log_pagerank", "pagerank_rank"],
                "stage": "full",
                "setting": "graph_extra",
                "graph_extra_key": "pr",
                "artefact": "graph_dir",
                "needs": [],
                "doc": "global PageRank of the candidate",
            },
            "mw": {
                "columns": ["mw_coh", "mw_coh_w", "mw_gap"],
                "stage": "full",
                "setting": "graph_extra",
                "graph_extra_key": "mw",
                "artefact": "graph_dir",
                "needs": [],
                "doc": "Milne-Witten relatedness",
            },
            "ppr": {
                "columns": ["ppr", "ppr_gap"],
                "stage": "full",
                "setting": "graph_extra",
                "graph_extra_key": "ppr",
                "artefact": "graph_dir",
                "needs": [],
                "doc": "personalised PageRank",
            },
            "tc": {
                "columns": ["type_coh", "type_coh_gap", "type_coh_top"],
                "stage": "full",
                "setting": "graph_extra",
                "graph_extra_key": "tc",
                "artefact": "tcoh_path",
                "needs": [],
                "doc": "type coherence through class nodes",
            },
            "second_pass": {
                "columns": [
                    "s1",
                    "s1_gap",
                    "p1",
                    "coh2",
                    "coh2_gap",
                    "kge2",
                    "kge2_gap",
                    "type_agree",
                    "team_agree",
                ],
                "stage": "second",
                "setting": None,
                "graph_extra_key": None,
                "artefact": None,
                "needs": [],
                "doc": "second-pass features (stage 'second')",
            },
            "coref_model": {
                "columns": ["coref_p"],
                "stage": "full",
                "setting": "coref_model_path",
                "graph_extra_key": None,
                "artefact": None,
                "needs": ["coref"],
                "doc": "pairwise coreference link probability (coref_model_path)",
            },
            "stage1": {
                "columns": ["stage1_score", "stage1_gap"],
                "stage": "full",
                "setting": "stage1_score",
                "graph_extra_key": None,
                "artefact": None,
                "needs": [],
                "doc": "stage-1 (prune model) score and gap to the mention's best (needs prune_model_path)",
            },
            "cbd": {
                "columns": ["cbd_bm25", "cbd_rank", "cbd_gap"],
                "stage": "full",
                "setting": "cbd_path",
                "graph_extra_key": None,
                "artefact": "cbd_path",
                "needs": [],
                "doc": "BM25 of the other mentions against description + out-neighbour labels (cbd_path)",
            },
        }
    )


def test_features_for_default_settings():
    s = registry.export(Settings())
    assert s["active"] == snapshot(
        ["prior", "string", "popularity", "mention", "dense", "csr_coherence", "hits", "kge"]
    )
    assert s["features"] == snapshot(
        [
            "prior",
            "log_prior",
            "prior_rank",
            "prior_rel",
            "src_exact",
            "src_fuzzy",
            "src_prior",
            "src_partial",
            "string_sim",
            "coherence",
            "hits_auth",
            "local_pagerank",
            "log_indegree",
            "n_candidates",
            "mention_chars",
            "mention_tokens",
            "n_mentions",
            "indegree_rank",
            "coherence_gap",
            "entity_coarse",
            "mention_tag",
            "type_match",
            "dense_sim",
            "dense_rank",
            "dense_gap",
            "has_description",
            "src_dense",
            "kge_coh",
            "kge_coh_w",
            "kge_gap",
        ]
    )


FEATS = ("prior", "sim", "degree")


def _card(tmp_path, **overrides) -> str:
    card = {"features": list(FEATS), "settings": dataclasses.asdict(Settings()), "kge": None}
    card.update(overrides)
    model = tmp_path / "m.cbm"
    model.write_bytes(b"")
    (tmp_path / "m.cbm.json").write_text(json.dumps(card))
    return str(model)


def _refusal(model: str, s: Settings, tmp_path) -> str:
    with pytest.raises(ValueError) as exc:
        check_model_card(model, FEATS, s)
    return str(exc.value).replace(str(tmp_path), "<tmp>")


def test_model_card_accepts_a_matching_card(tmp_path):
    card = check_model_card(_card(tmp_path), FEATS, Settings())
    assert card["features"] == snapshot(["prior", "sim", "degree"])
    assert sorted(card["settings"]) == snapshot(
        [
            "acronym",
            "affix_clean",
            "algorithm",
            "beta",
            "cbd_path",
            "common_entities",
            "context_chars",
            "coref",
            "coref_k",
            "coref_links",
            "coref_model_path",
            "coref_threshold",
            "dense_gate",
            "dense_k",
            "dense_path",
            "dense_pool",
            "dense_pop",
            "doc_context",
            "drop_features",
            "fuzzy_kind",
            "gnn_path",
            "graph_dir",
            "graph_extra",
            "graph_mode",
            "heuristic_expansion",
            "hits_iterations",
            "kge_path",
            "label_preprocess",
            "max_depth",
            "max_out_degree",
            "model2_path",
            "model_path",
            "mw_hub_cap",
            "mw_k",
            "partial_names_k",
            "ppr_alpha",
            "ppr_iters",
            "prior_k",
            "prune_k",
            "prune_max",
            "prune_min",
            "prune_model_path",
            "search_limit",
            "second_pass",
            "stage1_score",
            "stem_fallback",
            "tcoh_path",
            "team_path",
            "threshold_trigram",
            "type_path",
        ]
    )


def test_model_card_refusals(tmp_path):
    missing = str(tmp_path / "none.cbm")
    assert _refusal(missing, Settings(), tmp_path) == snapshot(
        "<tmp>/none.cbm.json missing: retrain with bench/train_ranker.py (it writes the card)"
    )
    reordered = _card(tmp_path, features=["sim", "prior", "degree"])
    assert _refusal(reordered, Settings(), tmp_path) == snapshot(
        "model <tmp>/m.cbm was trained on features ['sim', 'prior', 'degree'], this code computes ['prior', 'sim', 'degree']"
    )
    model = _card(tmp_path)
    assert _refusal(model, Settings(coref=True), tmp_path) == snapshot(
        "settings differ from training (card, now): {'coref': (False, True)}"
    )
    assert _refusal(model, Settings(kge_path="kge.npy"), tmp_path) == snapshot(
        "model trained without graph embeddings (kge_path)"
    )
