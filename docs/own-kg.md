# Using your own knowledge graph

This guide takes a knowledge graph that is not Wikidata or DBpedia (for example a media
company's KG in Portuguese) to a running disambiguation service, without reading the experiment
scripts. Everything below runs on the synthetic example in `examples/toy_kg/`:

```bash
make -C examples/toy_kg all   # build, prior, train, evaluate, serve smoke test
```

On the held-out toy test split this takes about 10 s and reports roughly 0.76 in-KB accuracy
for `classic` (AGDISTIS, no training) and 0.96 for `fast` (trained ranker)
([results.md](results.md#toy-graph)). Running the service in Docker or for GERBIL:
[serving.md](serving.md). The Wikidata5M and DBpedia benchmark graphs have their own guides:
[wikidata5m.md](wikidata5m.md), [dbpedia.md](dbpedia.md).

## 1. What you need

| input | what | needed for |
|---|---|---|
| a graph of entities | N-Triples / Turtle (or any RDF syntax rdflib reads), or a SQL query returning `(s, p, o, is_lit[, lang])` | everything |
| names | a label predicate (exact match) and optionally an alias predicate (fuzzy match) | everything |
| descriptions (optional) | a text predicate | dense context vectors |
| types (optional) | `rdf:type` or a P31-like predicate, optionally a subclass-of predicate | coarse / fine types |
| an annotated corpus (optional) | JSONL or Parquet: texts with mentions linked to your entity URIs | `prior`, `train` |

Without a corpus you get the `classic` profile. With one you get the trained `fast` profile.
Articles that already carry editorial tags or links to your entities are a corpus (section 6).

## 2. The workflow

```bash
lince build config.yaml                          # KB + artefacts + manifest.json
lince prior  build/kg train.jsonl                # p(e|m) from aliases + your corpus
lince train  build/kg train.jsonl --dev dev.jsonl
lince evaluate build/kg test.jsonl --profiles classic,fast
lince --project build/kg annotate docs.parquet out/   # batch: link pre-marked mentions, partitioned Parquet out
lince serve --project build/kg --profile fast    # POST /disambiguate, /disambiguate/batch, /disambiguate/nif
lince disambiguate --project build/kg --profile classic request.json   # same JSON as POST /disambiguate
lince info build/kg                              # manifest summary + which profiles are ready

# later: new triples without a rebuild (section 7; the toy runs it as make -C examples/toy_kg delta)
lince --project build/kg delta --add new.nt --note "..."   # a new KB version, applied once
lince refresh build/kg                           # extend dense, FastRP, types... to the new ids
lince serve --project build/kg --profile fast    # (re)start: serve refuses until refresh ran
```

`build` is incremental: each artefact records its parameters and the KB fingerprint in the
manifest and is skipped on the next run when neither changed (`--force` rebuilds,
`--only dense,fastrp` selects artefacts). Changing the KB sources or the predicate mapping
rebuilds the KB and invalidates everything derived from entity ids (the old `models/` directory is
moved aside as `models.stale-<time>`).

`build`, `prior` and `train` print one summary line on stdout and their progress on stderr;
`--json` prints the full report (built steps, prior sources and stats, training metrics) instead.

The disambiguator links mentions you supply as offsets (JSON over HTTP and `lince disambiguate`),
NIF spans or JSONL spans. Supply them from a NER model, a dictionary spotter or your editors.

### HTTP: one document or a batch

| Request | Body | Answer |
|---|---|---|
| `POST /disambiguate` | `{"text": "O Santos venceu.", "mentions": [{"start": 2, "end": 8}]}` | `{"kb_version", "entities": [{"start", "end", "surface", "entity", "score"}]}`, one entity per mention in the request's order; `400` for invalid spans, `422` for a body that fails the schema |
| `POST /disambiguate/batch` | `{"documents": [{"id": "a1", "text": "...", "mentions": [...]}, ...]}` (`id` optional, echoed as given, duplicates allowed; default the position) | `200 {"kb_version", "results": [...]}`, positional (the k-th result is the k-th document): per document `{"id", "kb_version", "entities"}`, or `{"id", "error": {"status", "detail"}}` with the status `/disambiguate` would have answered |
| `POST /disambiguate/nif` | NIF 2.0 Turtle (`Content-Type: application/x-turtle` or `text/turtle`): `nif:Context` with `nif:isString`, `nif:Phrase` mentions with `nif:referenceContext`, `nif:beginIndex`, `nif:endIndex` | the request graph with one `itsrdf:taIdentRef` per phrase, in the request's content type; `X-Lince-KB-Version` header; `400` malformed Turtle or spans, `415` another content type |
| `GET /health` | | `200 {"kb_version", "profile", "engine", "engine_fallback"}` for the worker that answers, without a KB query |

Every document carries `text` and `mentions`, a list of `{"start", "end"}`: zero-based Unicode
code point offsets with exclusive ends. The text is not repeated per mention and is taken
literally, so markup in it is text. `mentions` is required; `[]` is a document without mentions
and answers `"entities": []`. Spans must be nonempty, within the text and disjoint; otherwise the
document gets `400` (or that status inside its batch result). A body that fails the schema, such
as a missing `mentions`, non-integer offsets or an unknown key in a mention, gets `422` for the
request. Each answer entity repeats its span and `surface` (`text[start:end]`), so answers can be
matched by position or read alone. `lince disambiguate` takes the same request as an argument, a
file or `-` (stdin) and prints the same answer.

`"entity": null` means NIL: the mention was linked to no entity in the KB (no
candidate was found for it). The JSON routes keep the mention in the answer;
NIF gives it a `notInWiki` URI instead (below).

`/disambiguate/nif` is the annotator contract of [GERBIL](https://github.com/dice-group/gerbil/wiki/How-to-create-a-NIF-based-web-service):
point a GERBIL NIF web-service annotator (D2KB) at it. Its offsets are UTF-16 code units, as in
Java and GERBIL, not code points; they differ only after a character outside the Basic
Multilingual Plane, and an offset inside a surrogate pair gets `400`. The answer keeps every
triple of the request; a mention lince leaves unlinked gets `http://aksw.org/notInWiki/<anchor>`,
because GERBIL counts a phrase without a URI as an error. Answers carry `; charset=utf-8`.
Several contexts in one request are linked like a batch, but any failing context fails the
request: one phrase that overlaps another, has an empty span or lacks `nif:beginIndex` or
`nif:endIndex` answers `400` for the whole request, and so does any relative IRI (send absolute
IRIs or an `@base`). `nif:anchorOf` is not checked against the text. The body is capped at
`LINCE_NIF_MAX_BYTES` before the Turtle is parsed. Decision: `docs/decisions.md`, 2026-12-14.

Errors found while parsing spans or running inference are reported per document.
The documents run in parallel: with `--project` and a
profile the Rust engine can run (see `lince annotate`; a dense stage needs `--model-dir`, the local
model2vec directory), in one `annotate_batch` call on the engine's threads, against one consistent
KB snapshot. The engine is built on the first batch. Otherwise they run on a thread pool over the
Python disambiguator (one at a time with `--serialize` or `--no-index`) with one graph version per
batch; the index and artefact rows follow live state, as for single requests. Answers are those of
one `/disambiguate` request per document. All three annotation routes enforce the same body and
mention limits. The body cap counts bytes before decoding JSON or Turtle. A document over
the mention cap gets `413`, as an individual error item in a batch; a `mentions` array over the
cap is counted before its items are validated, so malformed items in it do not turn the `413`
into a `422`. The document and character limits apply after JSON decoding:

| Variable | Default | |
|---|---|---|
| `LINCE_MAX_REQUEST_BYTES` | 16777216 (16 MiB) | body bytes on each annotation request; more answers `413` |
| `LINCE_NIF_MAX_BYTES` | 2097152 (2 MiB) | body bytes on `/disambiguate/nif`, checked before parsing (the lower of this and `LINCE_MAX_REQUEST_BYTES` applies); more answers `413` |
| `LINCE_MAX_MENTIONS` | 160 | entries of `mentions` (or NIF phrases) per document; more answers `413` before engine dispatch |
| `LINCE_BATCH_MAX_DOCS` | 256 | documents per request; more answers `413` |
| `LINCE_BATCH_MAX_CHARS` | 1000000 | characters per request: the one text of `/disambiguate`, all texts of a batch together; more answers `413` |
| `LINCE_BATCH_THREADS` | 0: all cores; with `--workers N`, `--threads-per-worker` (default 1) unless set | documents linked in parallel, shared by concurrent batches |
| `LINCE_BATCH_ENGINE` | `auto` | the engine of every annotation route (`/disambiguate`, NIF, batch); `python` keeps them on the Python disambiguator; `rust` makes a profile or setting the engine refuses (or a missing `--model-dir`) a startup error |

`GET /health` is the probe of the Docker `HEALTHCHECK` and `docker/smoke.sh`. It reads only what
the worker holds in memory: `kb_version` is the version that worker serves now (it adopts newer
ones on its next annotation request; the health route does not refresh), `profile` is the project
profile (`null` with `--kb`), and `engine` is `rust` or `python`. Under `LINCE_BATCH_ENGINE=auto`
any engine build failure, such as a ranker file or a card's types artefact gone after startup, moves
that worker to Python until it restarts, and `engine_fallback` gives the reason. With
`--workers N` each worker falls back on its own, so successive probes may disagree. An engine
refused at startup reports `python` with no reason; the startup log names it.

### Generate a synthetic project

From the repository checkout, generate to a new directory and use the ordinary project commands:

```bash
uv run python bench/synth.py .lince-cache/synth --seed 17 --entities 1000 --topics 10 \
  --alias-sizes 2 5 1 --coherence 0.7 --relation related 2.1
uv run lince build .lince-cache/synth/config.yaml
uv run lince prior .lince-cache/synth/project .lince-cache/synth/train.jsonl
uv run lince train .lince-cache/synth/project .lince-cache/synth/train.jsonl --dev .lince-cache/synth/dev.jsonl
uv run lince evaluate .lince-cache/synth/project .lince-cache/synth/test.jsonl --profiles classic,fast
uv run lince serve --project .lince-cache/synth/project --profile fast
```

The generator writes N-Triples and three independently seeded JSONL corpus splits. The entity
count covers linkable resources. The small type hierarchy adds eight class resources to the
built KB. Repeat `--relation NAME EXPONENT` for multiple predicates. Each predicate samples
out-degrees from a truncated power law, bounded by the topic size and `--max-degree`. Edges
stay within a topic. `--degree-correlation` controls how often degree rank follows popularity rank.

`--alias-sizes` is a repeating pattern of entities per first name. `--alias-overlap` controls
which of those groups also share a surname. `--bare-rate` switches between bare names and full
labels. `--popularity` sets the power-law exponent for anchor selection, with zero for uniform
sampling. `--rare-rate` substitutes the least popular member of the sampled alias group as the
anchor. At `--coherence p`, each subsequent linked mention has probability `p` of picking an
out-neighbour of the anchor in the first relation. The alternative samples from the same topic
outside those out-neighbours. NIL mentions are sampled independently at `--nil-rate`.

[PyGraft](https://pygraft.readthedocs.io/en/latest/references/parameters.html) offers richer
schema controls, and [gMark](https://github.com/gbagan/gmark) supports schema-driven degree
distributions and graph workloads. This generator shares one sampler between the emitted graph
and the documents so it can control alias ambiguity and mention-to-mention edges jointly. The
N-Triples writer streams edges, and the document sampler regenerates just the relevant
neighbourhoods from the seed.

## 3. Config reference (`config.yaml`)

Every key is optional except `kb`. Paths are relative to the config file. The file is validated at load
by the models in `src/lince/project/config.py`: an unknown key at any level, a value of the wrong type,
or a closed choice outside its values (`kb.source`, `train.prune`, `train.use`, the `coarse_types`
tags) fails with the file and the dotted key (`config.yaml: train.iteratons: unknown key`).
Integer keys take only integers (`dim: 64.0` fails). Opening a built project is lenient: keys this
version does not know are dropped with a warning.
CURIEs (`rdfs:label`) expand with the built-in prefixes (rdf, rdfs, skos, owl, dct, dc, schema, foaf,
xsd) and your `prefixes:` map; full IRIs always work.

```yaml
name: my-kg
output: build/kg                 # project directory (default: project/)
language: pt                     # keep labels/descriptions tagged @pt or untagged; null = all
prefixes: {ex: http://example.org/kg/resource/}

kb:
  source: ntriples               # ntriples (also .ttl/.rdf/.jsonld via rdflib) | sql
  files: [kg/*.nt.gz, kg/extra.ttl]
  # source: sql
  # setup: ["INSTALL postgres", "LOAD postgres", "ATTACH 'dbname=kg' AS pg (TYPE postgres)"]
  # sql: "SELECT id AS s, pred AS p, val AS o, is_uri = false AS is_lit, lang FROM pg.triples"
  entity_namespace: http://example.org/kg/resource/   # IRIs starting with this are graph nodes
  relation_namespace: http://example.org/kg/prop/     # predicates starting with this become edges
  alt_labels_from_redirects: false  # true: each redirect / disambiguation page's label is also an alias of its target

predicates:                      # lists of IRIs / CURIEs
  label: [rdfs:label]            # exact-match names (required)
  alias: [skos:altLabel]         # fuzzy-match names: nicknames, short names, surnames
  description: [dct:description] # free text for dense vectors; never a graph edge
  type: [rdf:type]               # instance-of (rdf:type, wdt:P31, ...)
  subclass: [rdfs:subClassOf]    # subclass-of (wdt:P279, ...): stored as type facts, not edges
  redirect: []                   # entity -> canonical entity (followed when there is exactly one)
  disambiguation: []             # disambiguation-page entities: never returned
  exclude: []                    # dropped entirely (sameAs links, internal ids, ...)

encoder:
  model: minishlab/potion-base-8M          # English; see below for Portuguese
  max_seq: 128

artefacts: {descriptions: true, dense: true, coarse_types: true, fine_types: true, fastrp: true, graph_aux: true, team: false}

coarse_types:                    # class IRIs -> PER / ORG / LOC / MISC (first match wins)
  PER: [ex:Pessoa]
  ORG: [ex:Organizacao]
  LOC: [ex:Local]
  MISC: [ex:Evento]
fine_types: {size: 1500, min_count: 2, max_frac: 0.6, hops: 4}
fastrp: {dim: 128, weights: [1, 1, 0.5], seed: 0}
prior: {alias_weight: 0.1}
train: {iterations: 500, prior_k: 30, max_out_degree: 200, prune_k: 10, prune: auto,
        loss: YetiRank, depth: 6, learning_rate: 0.05, tag_dropout: 0.3, dense_k: 0,
        dense_gate: 1.01,
        use: [dense, kge], prior_folds: 3, coref: false, threads: 4, seed: 0}
profiles:
  quality: {cross_encoder: null, threshold: 0.0, weight: 1.0, k: 5, window: 300}
```

Notes:

* A literal is used only if its predicate is `label`, `alias` or `description`; other literals
  (dates, numbers) are ignored. A relation is a graph edge only when predicate, subject and object all
  start with the configured namespaces, so classes, SKOS schemes and external IRIs stay out of the graph.
* `type` and `subclass` triples go to the KB's `types` table (as rdf:type facts), which feeds coarse
  and fine types. Keep your class IRIs outside `relation_namespace`.
* Language filtering applies to labels, aliases and descriptions; a literal without a tag is kept.
* **Encoder for Portuguese.** `minishlab/potion-base-8M` is an English static model. For Portuguese or
  mixed text use `minishlab/potion-multilingual-128M` (model2vec, no GPU). Any sentence-transformers
  model name also works (`pip install sentence-transformers`). `hash:256` is an offline hashing
  encoder with no download, used by the toy example and the tests: lexical overlap only.
* `train.dense_gate: 1.01` means no gate: since p(e|m) <= 1, dense retrieval runs for every mention.
  The alias prior of `lince prior` gives p = 1 to a name only one entity carries, and with 0.9 the
  gate skipped retrieval on exactly those names (decisions.md, 2026-12-15, #175). With the default
  `dense_k: 0` there is no dense retrieval and the gate does nothing. Projects trained before that
  decision used 0.9. Retraining one moves it to 1.01 unless its config sets `dense_gate: 0.9`.
* `train.use` lists the optional artefacts the ranker trains with. Whatever the model card records at
  training time is what serving uses (section 5).

## 4. What each artefact does

| artefact | built from | used for | notes |
|---|---|---|---|
| `kb/kb.duckdb` | triples | labels, types, redirects, edges; the source of truth | `.csr/` (graph) and `.index/` (in-memory lookup index) caches beside it |
| `descriptions.parquet` | description predicate | text for dense vectors, cross-encoder candidates | truncated at ~400 characters |
| `dense/` | descriptions + labels | `dense_sim`, `dense_rank`, `has_description` features: mention context vs "label: description" | static: one row per entity id |
| `coarse` table (in the KB) | type facts + `coarse_types` mapping | `entity_coarse`, `type_match` against the mention's tag | optional; without it the features are "unknown" |
| `types/` | type facts + subclass closure | multi-hot class index: `graph_extra: ["tc"]` type coherence, `artefacts.types.TypeIndex` | not used by the default profiles |
| `kge/` (FastRP) | the graph | `kge_coh*` features: similarity to other mentions' candidates when no short path links them | deterministic, no training; new entities get the mean of their neighbours (see section 7) |
| `graph/` | the graph | global PageRank + reverse CSR for `graph_extra` (`pr`, `mw`, `ppr`) | optional, off in the default profiles |
| `prior/` + `pem` table | aliases + corpus | p(e\|m): candidate generation (`prior_k`) and the strongest ranker feature | see section 6 |
| `models/<bundle>/prune.cbm` | corpus | stage 1: keeps the best `prune_k` candidates per mention before the graph step | trained only when some mention has more than `prune_k` candidates |
| `models/<bundle>/ranker.cbm` | corpus | stage 2: YetiRank over prior, string, dense, kge, coherence and type features | each model has a `.cbm.json` card (features, settings, KB fingerprint, corpus hash, dev accuracy, importances) |

The manifest (`manifest.json`) holds the version of the code, the config hash, the resolved config,
the KB fingerprint and one entry per artefact and model. `lince info DIR` summarises it.

## 5. Profiles

A profile resolves to `Settings` plus the artefacts it requires; missing ones produce an error that
names the command to run. Explicit flags still override a profile
(`serve --project D --profile fast --algorithm hybrid`).

| profile | what it is | requires |
|---|---|---|
| `classic` | AGDISTIS: exact labels, fuzzy aliases, BFS + HITS. No training, no Rust-portable features. | `build` |
| `fast` | trained two-stage ranker; candidates from labels + `prior_k` by prior; graph features straight from the CSR (`graph_mode="fast"`); the feature set the Rust engine can reproduce | `build`, a prior, `train` |
| `quality` | `fast` + an optional cross-encoder on uncertain mentions | as `fast`; `profiles.quality.cross_encoder: <HF name or path>` and `sentence-transformers` |

`fast` copies every model-bound setting from the ranker's card (candidate sets, depth, pruning, ...), so
the model can never be served with settings it was not trained on. The `quality` cross-encoder scores
(mention in context) × ("label: description") for the top `k` candidates of mentions whose ranker score
is below `threshold` and picks `argmax(ranker + weight * ce)`. With no cross-encoder configured it
warns and behaves like `fast`.

From Python:

```python
from lince.project.project import Project
from lince.core.document import Document

proj = Project.open("build/kg")
kb = proj.kb()  # read-only, in-memory index loaded
dis = proj.disambiguator(kb, "fast")  # or "classic" / "quality"
results, trace = dis.run(Document.from_offsets("O Santos venceu.", [(2, 8)]))
# HTTP: create_app(kb, writable=False, disambiguator=dis)
```

## 6. Supervision: corpus, prior, training

### Corpus format (JSONL or Parquet)

One logical schema, two encodings. JSONL, one document per line:

```json
{"id": "d1", "text": "O Santos venceu o Palmeiras.",
 "mentions": [{"start": 2, "end": 8, "surface": "Santos", "tag": "ORG",
               "entity": "http://example.org/kg/resource/clube_santos_futebol_clube"},
              {"start": 20, "end": 29, "surface": "Palmeiras", "entity": null}]}
```

`start`/`end` are code-point offsets (end exclusive); `surface` is optional but checked against the text;
`tag` (PER / ORG / LOC / MISC) is optional; `entity` (alias `gold`) is the gold URI in your namespace, or
`null` for "not in the KG" (the mention is kept for evaluation, skipped by the prior and counted as
negatives in training).

Parquet has one row per document and the mentions as a nested list:

```
id: string, text: string,
mentions: list<struct<start: int32, end: int32, surface: string, tag: string, entity: string>>
```

`tag`, `entity` and `surface` may be null, and for inputs the whole struct may carry only `start` and
`end`. JSONL to Parquet to JSONL is lossless.

Everything that takes a corpus (`prior`, `train`, `evaluate`, `annotate`, `lince experiment`, the
feature cache) goes through `lince.corpus.format.read_corpus` / `iter_corpus`, which pick the format from the
path: `x.jsonl`, `x.jsonl.gz`, `x.parquet`, or a directory (any Parquet files below it, in path order, e.g. a
partitioned dataset or the output of `annotate`). The feature cache keys on the file contents (for a
directory, on the names and contents of its files). Convert with
`lince convert corpus in.jsonl out.parquet` (and back); the converters for AIDA-CoNLL
(`lince convert aida train out.parquet`) and NIF (`convert nif file.ttl out.jsonl`) choose the format by the
output extension. From Python: `read_corpus`, `iter_corpus`, `write_corpus`, `write_jsonl`, `write_parquet`.

Which one: JSONL for small, hand-reviewed corpora (it diffs and edits by hand, and fits in git); Parquet
for large inputs and for all bulk output (compressed, columnar, streamable, partitionable). Keep train /
dev / test as separate files and split by document, ideally by date.

### Batch annotation

```bash
lince --project build/kg annotate articles.parquet out/ [--profile fast] [--batch-size 256] \
      [--threads N] [--partition-rows 100000] [--resume] [--engine auto|rust|python] [--no-text] \
      [--mmap]
```

The input is a corpus in either format with the mentions already marked (`start`/`end`; `entity`, `tag`
and `surface` optional). The output directory gets `part-00000.parquet`, `part-00001.parquet`, ... with
`--partition-rows` documents each, same rows as the input plus the predictions:

```
id: string, text: string,            # text omitted with --no-text
mentions: list<struct<start, end, surface, tag, entity,    # the input's, entity = gold or null
                      uri: string,          # predicted entity, null = NIL
                      score: float64,       # ranker score (profile-dependent scale)
                      n_candidates: int32>> # candidates ranked for the mention (Python engine; null with Rust)
```

It streams: the input is read in batches and each part is written with its own Parquet writer, so memory
does not grow with the corpus. The Rust engine (`annotate_batch`, all cores) runs when the profile is `fast`
and the KB has no delta overlay; with a dense stage it needs the local model2vec directory (`--model-dir`). Otherwise (`classic`, `quality`, a delta overlay, a hash encoder, ...)
the Python disambiguator runs on `--threads` threads, and the reason is logged. `--resume` keeps the parts
already written (same input contents, profile and `--partition-rows`) and continues after them; parts are
written under a temporary name and renamed, so a killed run never leaves a half part. The command prints
the throughput (documents per second) at the end.

`--mmap` memory-maps the index, the graph CSR and the dense vectors instead of loading them. The
predictions are the same. On Wikidata5M the process then holds about 1 GiB instead of 6 GiB.
Use it when the heap load would not fit beside other work, such as a served KB. At equal free
memory a mapped run was 10 to 16% slower, because the OS drops and rereads mapped pages
under pressure. With the memory it saves left free, it was as fast as the heap load
(`docs/decisions.md`, 2026-12-16).

### Plugging in an editorial-tag corpus

If your articles carry links or tags to entities (`<a href="/entidade/42">Santos</a>`, a tagging tool's
output, a CMS table of `(article, span, entity id)`), the job is one conversion script:

```python
from lince.corpus.format import write_jsonl
from lince.core.document import Document, Mention


def to_doc(article) -> Document:  # plain text + spans from your CMS
    return Document(
        article.id,
        article.text,
        [
            Mention(
                s.start,
                s.end,
                article.text[s.start : s.end],
                f"http://example.org/kg/resource/{s.entity_slug}" if s.entity_slug else None,
                s.kind,
            )  # "PER"/"ORG"/"LOC"/"MISC" or None
            for s in article.spans
        ],
    )


write_jsonl(map(to_doc, articles), "editorial.jsonl")
```

Two points matter. The gold URI must be exactly the entity IRI in the KB (a mismatch shows up as "no
training row has the gold among its candidates"). And links on *every* occurrence beat links on the first one: the
ranker learns from the mentions it sees. Editorial links are biased towards what editors link; use a
separate, fully annotated sample as `dev`/`test`.

### Prior

`lince prior DIR a.jsonl b.jsonl` computes

    p(e|m) = (count(m, e) + alias_weight * (1 + log(1 + in_degree(e))) * [m is a label/alias of e]) / Σ_e'

per normalised mention key (case, accents and punctuation folded) and loads it into the KB. The alias
term gives unseen surface forms a small prior (more connected entities first), so with no corpus the prior
is still defined; one observation in the corpus outweighs it. `build` already installs the aliases-only
prior. Run `prior` again whenever the corpus grows.

### Training

`lince train DIR train.jsonl --dev dev.jsonl` trains the stage-1 prune model (cheap features, no
graph step) when some mention has more than `prune_k` candidates, then the YetiRank ranker on the
pruned candidates, early-stopped on `dev`. Without `--dev` every fifth training document is held out.

For adaptive pruning, set `train.prune_min: 5`, `train.prune_k: 10` and `train.prune_max: 30`
in the project configuration. The first value reserves slots, the middle defines the same
per-document budget as fixed-width pruning, and the last caps any one mention. Training
records the policy in the model card that serving reads. This policy uses Python inference.

`train.coref: true` (or `lince train --coref`) first fits a pairwise mention coreference model:
every pair of mentions in a training document, positive when both carry the same gold entity,
with its top-prior feature held out like the ranker's rows. A short mention linked to a longer one
borrows its candidates, and the ranker gets the `coref` and `coref_p` columns, in place of the
AGDISTIS name rewrite. The link threshold is the dev F1 maximum. The model goes into the bundle as
`pair.cbm`, and the prune and ranker cards record its hash: serving refuses another pair model. On
AIDA it finds coreferent pairs at F1 0.90 against 0.83 for the rewrite (`docs/decisions.md`).

Model cards are written next to the models and referenced in the manifest. Each `lince train` run
writes its prune model, ranker and cards to a new `models/<bundle>/` directory, and saving the
manifest is what switches serving to it: a run that fails or is killed leaves the previous models
in use. The bundle the manifest named before stays one more run, since a server started on it may
still read its files; older bundles and leftovers of failed runs are removed after a successful run.
`<bundle>` is the UTC start time and a random suffix (`20261221T183000Z-a1b2c3`). Projects trained
before bundles keep `models/prune.cbm` and `models/ranker.cbm` at the top level; they load as
before, and those files go after the second retraining. Other files in `models/` are never
touched.

Leakage control: if training documents are among the prior's sources, each one's features use a
prior computed without that document (`prior_folds` cross-fitting, default 3); otherwise a ranker
would learn to trust a table that memorised its answers. Dev documents found among the sources
(always the case for the automatic every-5th-document split) are taken out of every prior the
training run measures with, so dev accuracy is not inflated by their own labels. Overlap is matched
by document content (text plus each mention's span and gold, in any order), not by file, so a
subset or copy of a source counts. A document that differs in anything else (whitespace, one more
or one fewer mention, another URI form of the same gold) is not matched, and its labels stay in
the prior without a warning. The model card records the counts under `train.prior_overlap`. The
served prior keeps every source: `lince evaluate` on a corpus that is part of the prior is still
optimistic (#262).

Training reads every prior source again. A source whose fingerprint equals the training or dev
file's is taken from that file; any other source must be at its recorded absolute path,
unchanged. Otherwise `lince train` stops, even when that source has nothing to do with the
training corpus, and after moving the project to another directory or machine. Rebuild the prior
from the corpora as they are now, then train again:

```sh
lince prior DIR train.jsonl other-source.jsonl ...
```

Fold priors, and the prior without the dev documents, replace the KB's prior table while training
runs; the full prior is loaded back when training ends, also when it fails. If the process is killed
in between, `prior/fold.active` stays: the next writable open of the project (`lince train`,
`lince prior`) restores the full prior from `prior/prior.parquet`, and a read-only open (`lince
serve`, `lince annotate`, `lince evaluate`) refuses until then. If `prior.parquet` is gone, the
writable open says so; `lince prior DIR CORPUS...` rebuilds the prior and clears the marker.

Set `artefacts.team: true` to build sports-team flags from project descriptions with the English
team-description rule. Trained project rankers use the flags when this artefact exists. Incremental
refresh rechecks only the touched entities and publishes the new flags with the delta version.

## 7. Deltas, new entities and refreshing

### Walkthrough: delta, refresh, serve

On the toy project (`make -C examples/toy_kg all`, then `make -C examples/toy_kg delta`, which runs
the first, fourth and a `disambiguate` of the two new entities):

```bash
lince --project build/toy delta --add kg/delta.nt --note "novo clube"
#   {"version": 1, "batch_id": null, "duplicate": false, "added_triples": 6, "added_edges": 1, ...}
lince serve --project build/toy --profile fast
#   error: the KB has 288 entities but the dense vectors cover 287: run `lince refresh /.../build/toy` after a delta
lince info build/toy
#   "derived": {"kb_version": 1, "artefacts_version": 0, "current": false, ...}
lince refresh build/toy          # incremental: only the touched entities
lince serve --project build/toy --profile fast   # serves version 1, new entities included
```

A server that was already running keeps answering from its own artefacts: restart it after the
refresh, or apply the delta through `POST /kb/delta` with `refresh=true` (below) instead.

**Apply a delta once.** Give the delta a batch id and a retry is safe: the id is stored in the
version log, and a batch already there is not applied again.

```bash
lince --project build/toy delta --add kg/delta.nt --note "novo clube" --batch-id club-1
#   {"version": 2, "batch_id": "club-1", "duplicate": false, "added_triples": 6, ...}
lince --project build/toy delta --add kg/delta.nt --note "novo clube" --batch-id club-1
#   {"version": 2, "batch_id": "club-1", "duplicate": true}     no new version, nothing applied
```

Without `--batch-id`, running it again with the same file applies it again as a new version (on
the toy, version 2 with `"duplicate": false`). A delta is one transaction, either committed or
not, so without an id, before retrying one whose outcome you did not see, compare `version` in
`lince --project DIR stats` with the version before the first attempt: if it moved, the delta is
in. Over HTTP the same id goes in `POST /kb/delta?batch_id=B`, and the retry's job
(`GET /kb/jobs/{id}`) finishes with `"duplicate": true` and the original version.

### Reference

* `lince --project DIR delta --add new.nt --remove old.nt [--batch-id B]` creates a new KB version in one
  transaction. New labels, types and edges are immediately visible to the `classic` profile and to the lookup
  index (overlay on the snapshot); `compact` folds them into the CSR.
* The `fast` profile also reads **static, per-entity-id artefacts** (dense vectors, FastRP, graph aux, the
  prior, coarse and fine types). After a delta they do not cover the new ids until they are refreshed:
  serving refuses to start with an error that says so.
* **Incremental refresh** (`lince refresh DIR`, the default) recomputes only what the deltas since the last
  refresh touched (the KB logs the touched entities per version in `delta_touched`):

  | artefact | what a refresh does | exact vs a full rebuild? |
  |---|---|---|
  | `dense/` | re-encodes "label: description" of the touched entities; descriptions arriving in a delta are kept in the KB (`descriptions` table) and removed ones drop the vector | yes, same text and encoder give the same row |
  | `coarse` table | recomputes from the type facts (set-based, so a changed class hierarchy is followed); publishes only the rows that changed | yes |
  | `types/` | rows of the touched entities over the vocabulary fixed at build time (a trained typer depends on it) | yes for the same vocabulary; a rebuild may pick another |
  | `kge/` (FastRP) | a new or previously isolated entity gets the normalised mean of its neighbours' vectors; an entity left without edges gets a zero row | no: FastRP is random, a rebuild draws new projections. Existing rows keep their old neighbourhood |
  | `gnn/` (if present) | same neighbour mean of the z vectors (the SIGN inputs are not kept, so z is not re-run) | no |
  | `graph/` (PageRank) | new and touched nodes get one power-iteration step from their in-neighbours; other scores are untouched; the reverse CSR is only padded (no in-links for new nodes, so `mw`/`ppr` see the base graph) | no |
  | prior | rebuilt from aliases and the recorded corpora (offline `lince refresh` only) | yes |

  Models are not retrained. The refresh is **approximate** for entities whose neighbourhood changed, so the
  manifest tracks `stale_fraction`, the share of entities touched since the last full build. A full build
  is `lince build` rebuilding every KB-derived artefact (the KB version then is recorded as
  `refresh.full_version`; older manifests count from the build version) or `lince refresh DIR --full`.
  `lince refresh DIR` turns itself into a full rebuild when that share passes 5% (`--full-threshold`), when
  a delta predates the touched log, when the artefacts describe a newer version than the KB, or with
  `--full` (dense, FastRP, PageRank and types rebuilt from the whole KB, after folding delta descriptions
  into `descriptions.parquet`; FastRP vectors change, so retrain the ranker after a full rebuild).
  `lince info DIR` shows `derived`: the KB version, the version the artefacts describe, `current`,
  `stale_fraction`, `full_recommended` and `full_required` (why the last online refresh was refused,
  empty otherwise); the version log keeps a
  `refreshed` entry per refreshed version (`kb.refresh_log()`, `kb.stats()["refreshed_version"]`).
* **Refresh inside the delta**: `lince --project DIR delta --add new.nt --refresh`, or `refresh=true` on
  `POST /kb/delta` (or `"refresh": true` in the JSON body) on a server started with `--project`. The writer
  refreshes the touched rows after the commit and publishes them in the same `v<N>.json` record as the delta,
  so every worker adopts the new version and its refreshed rows at once (see `docs/decisions.md`,
  2026-12-09, derived features). It also refreshes the rows touched by earlier pending deltas if their
  touched logs are available. It refuses where `lince refresh DIR` would pick a full rebuild: entities
  touched since the last full build past the threshold (5%), a pending delta that predates the touched
  log, or artefacts newer than the KB (a KB restored from an older copy). A rebuild or a large catch-up
  would run for minutes under the write lock, so the online path does not attempt it. The share only grows
  between full builds, so once it passes the threshold **every** later online refresh is refused, however
  small, until `lince refresh DIR --full` (or `lince refresh DIR`, which picks the full rebuild itself) runs;
  `lince info DIR` shows `full_recommended: true` and the reason in `full_required` meanwhile. A failed or
  refused refresh leaves the delta committed, and the HTTP job still ends `done`. The job result carries
  `refresh: {"error": "..."}`; a refusal adds `"needs_full": true` and its error ends in `run lince refresh
  --full`. `lince delta --refresh` prints the same result and exits with status 3 when the refresh failed
  or was refused (the delta is committed; 1 means the delta itself failed). `lince refresh DIR` repairs it
  later. `lince delta` exits with status 4 when the delta committed but its record could not be
  published (stderr names the error); see "Jobs" below for how that is repaired. If an older release marked a project
  current after skipping a pending delta, run `lince refresh DIR --full` once to rebuild the artefacts.
  Without an online refresh, run `lince refresh DIR` and restart the workers to serve the updated artefacts.
  Writing the files costs O(artefact size) when the entity count grows, so for big KBs batch deltas.
* Descriptions in a delta are read from the project's description predicates (`predicates.description`)
  with the same truncation as the build; language tags are ignored in deltas (as for labels).
* A new entity without a description starts with labels, graph neighbours and type; it gets p(e|m) only
  from its alias prior until a corpus mentions it (the prior is rebuilt by the offline `lince refresh`, not
  by `refresh=true`). Retrain when many new entities have appeared or when the corpus has grown.
* The Rust engine loads the artefacts once and does not see published rows; it falls back to Python for a
  KB with a delta overlay (see section 5).

### Delta API

Start the server with `--writable` (any number of `--workers`). Removals apply before additions.

| Request | Body | Answer |
|---|---|---|
| `POST /kb/delta?batch_id=B&note=N` | N-Triples text (`text/plain` or `application/n-triples`); `&mode=remove` deletes them | `202 {"job_id", "status": "queued"}` |
| `POST /kb/delta` | JSON `{"ops": [...], "batch_id": "B", "note": "N"}` | `202`, same |
| `POST /kb/delta` | `{"added": [paths], "removed": [paths]}` (server-side files, the original form) | `200` with the result; add `"async": true` for a `202` job |
| `GET /kb/jobs/{id}` | | `{"status": "queued\|running\|done\|failed", "result" or "error", "batch_id", ...}` |

Ops: `{"op": "add"\|"remove", "s": uri, "p": uri, "o": uri}` (or `"literal": text, "lang": "en"` instead
of `o`) and `{"op": "delete_entity", "entity": uri}`, which removes every triple with that entity as
subject or object (labels, types, redirects, disambiguation links, edges). The entity's id stays in the
dictionary (ids are append-only). A malformed body is a `400` before any job exists.

`batch_id` makes a retry safe: it is stored in the `versions` table, and a batch that is already there
is not applied again; the job finishes `done` with the original `version` and `"duplicate": true`.
Jobs run one at a time. A job that fails before the commit leaves the KB unchanged. A job whose
delta committed but whose record could not be written (a full disk) finishes `done` with
`"published": false` and a `publish_error`: the delta is in, and workers pick it up after the next
delta, its retry with the same `batch_id`, or a writer restart. A writer killed between the commit and
the record is repaired the same way. One case still ends `failed` with the delta committed: an
exception in the in-memory steps between the commit and the record. Check `version` in
`/kb/stats` against the version before the job; the same repair (next delta, retry, writer restart)
publishes it, and `lince refresh DIR` rebuilds derived artefacts a crash may have left stale. Job records are files under `<kb>.duckdb.deltas/jobs/`, so any worker answers for any job
(the 500 newest are kept; a record left `running` by a killed process stays `running`).

With `--workers N` every worker serves the new version on its next request: the writer publishes the
delta under `<kb>.duckdb.deltas/` and the workers replay it (design: `docs/decisions.md`, 2026-12-09
delta propagation). Because workers hold no DuckDB connection, a stage that queries SQL at serving time
(the `quality` profile's reranker texts) reopens one read-only and then blocks writers; a delta waits up to
30 s for it. `/kb/compact` needs a single-process `--writable` server (`409` otherwise). `lince delta`
on the command line also publishes, so running workers pick its versions up.

## 8. Without Wikipedia anchors

The Wikidata/English path gets its prior from Wikipedia anchor statistics (ReFinED's `pem`), its text from
Wikipedia leads and its types from the Wikidata class graph. For your KG:

* **Prior.** Your own corpus replaces anchors, so its size and coverage set the quality ceiling. With
  few or no linked articles the aliases-only prior ranks by name and connectivity; expect
  `classic`-like behaviour on ambiguous names. Even a few hundred annotated documents help a lot (the toy
  example has 140 training documents).
* **Popularity.** In-degree stands in for page popularity; it is only as good as your relations.
* **Descriptions.** The dense features need a description predicate (or a text you add as one). Without it
  `dense` is skipped and the ranker leans on prior, string, graph and type features.
* **Types.** Wikidata's 1.5k-class P31/P279 vocabulary and its trained mention typer do not transfer. Map your
  top classes to PER / ORG / LOC / MISC in `coarse_types` and tag your corpus the same way (tags can also
  come from a NER model). `types/` gives you a class index of your own hierarchy for type coherence.
* **Language.** String matching folds case, accents and punctuation (language independent). Set `language`
  and pick a multilingual encoder. The hashing encoder is for tests.
* **Hubs.** If one entity links to most others, cap it with `train.max_out_degree` (default 200).

## 9. What still assumes Wikidata or English

* `scripts/build_pem.py` (ReFinED LMDB), `build_coarse_types.py` (Wikidata seed classes), `build_types.py`
  (LMDB subclass dump), `build_team_flags.py`, `train_typer.py`, `train_gnn.py` and the `--wikidata`
  flag are Wikidata5M-specific ([wikidata5m.md](wikidata5m.md)). Project builds use the generic
  equivalents in `lince.artefacts.build` and `lince.project.prior`.
* The mention typer (`type_path`), team flags (`team_path`) and the GNN (`gnn_path`) are not part of the
  project workflow.
* `bench/train_ranker.py` and `bench/evaluate.py` still read AIDA and Wikidata ids; use `train` / `evaluate`
  on JSONL or Parquet (AIDA converts with `lince convert aida`).
* The default model name is English; the label-cleaning rules (corporation affixes, "'s" retries) are
  English heuristics from AGDISTIS and are harmless but irrelevant for Portuguese. The classic
  type whitelist (DBpedia ontology) is off in projects (`common_entities=True`).
* The `quality` cross-encoder default checkpoints in `bench/` are English MS MARCO models; fine-tune or
  choose a multilingual cross-encoder for Portuguese.
* Settings tied to model cards (`MODEL_BOUND_SETTINGS`) include absolute paths only for optional features
  (`tcoh_path`); moving a project directory that was trained with them requires retraining.
