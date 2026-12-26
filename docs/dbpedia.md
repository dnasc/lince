# DBpedia with the `classic` profile

How to build a KB from the DBpedia dump and link with the `classic` profile, which needs no
training. On the full 2016-10 English dump it scores 0.264 in-KB accuracy on KORE50
([results.md](results.md#dbpedia-classic-profile)). Status: current, 2026-12-24.

## Input files

`lince ingest --dbpedia DIR` reads six files of a DBpedia release (2016-10, `core-i18n/en`):
`labels`, `redirects`, `disambiguations`, `instance_types`, `instance_types_transitive` and
`mappingbased_objects`, each as `<name>_en.nt.gz` (or `.nt`, `.ttl`, `.ttl.gz`; recompress
`.bz2` files to gzip).

Two things are derived at ingest:

- an alias (`skos:altLabel`) for each redirect and disambiguation target, from the label of the
  page that points to it. Later deltas keep deriving them.
- the whitelisted superclasses (`dbo:Organisation`, `dbo:Person`, `dbo:Place`), from the
  transitive types.

Without them KORE50 accuracy falls from 0.264 to 0.090 (no transitive types) and 0.014 (neither):
[decisions.md, 2026-12-14](decisions.md#2026-12-14-the-dbpedia-profile-needs-derived-altlabels-and-transitive-types).

## Ingest on a 16 GB machine

Cap DuckDB's memory and use the Rust N-Triples reader:

```bash
uv run lince --kb data/kb/dbpedia.duckdb ingest --dbpedia data/raw/dbpedia_2016-10/gz \
  --nt-parser rust --memory-limit 5GB --threads 10
```

| parser | threads | under a 5 GB cap | source |
|---|---|---|---|
| `rust` | 10 | fits: 200 s, 4,056 MB peak memory | [decisions.md, 2026-12-15](decisions.md#2026-12-15-dbpedias-derived-altlabels-are-a-kb-config-flag-applied-at-ingest-and-in-deltas) |
| `duckdb` (default) | 10 | runs out of memory | [decisions.md, 2026-12-14](decisions.md#2026-12-14-n-triples-ingest-can-stage-through-the-rust-reader-duckdbs-parse_nt-stays-the-default) |
| `duckdb` | 4 | fits, at about the same peak as `rust` | same entry |

Both parsers build the same KB. Keep anything else on the machine under 4 GB while it runs.

## Link

```bash
uv run lince --kb data/kb/dbpedia.duckdb serve --algorithm hits --port 8080
uv run lince --kb data/kb/dbpedia.duckdb disambiguate \
  '{"text": "Jobs and Wozniak founded Apple.", "mentions": [{"start": 0, "end": 4}, {"start": 9, "end": 16}, {"start": 25, "end": 30}]}'
```

Without `--wikidata`, the KB is read with DBpedia's conventions (fuzzy search over the
`altLabel`s). What `classic` does, and where it departs from the Java AGDISTIS code:
[architecture.md](architecture.md#5-behaviour-of-the-classic-profile).
