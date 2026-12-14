# Spike: the DBpedia profile on the full English dump

Question: what accuracy and what ingest cost does the `classic` (AGDISTIS-equivalent) pipeline
have on the full DBpedia dump, instead of the SPARQL subset of 2026-12-08? Answer: KORE50 0.264
(HITS, all 144 mentions; the subset gave 0.167), Reuters-128 0.581 in-KB (0.406 over all 880);
the KB takes 5.5 min to ingest, 4.4 GB of DuckDB plus a 2.0 GB index, and peaks at 4.2 GB RSS
under a 5 GB DuckDB cap. Status: done (issue #25). Date 2026-12-14.

## Setup

- Commit `1ef1eca` (branch `test/dbpedia-full`), `bench/evaluate.py` unchanged, Python engine,
  `--memindex`, no prior, no ranker. The algorithms are deterministic and nothing is trained or
  chosen here, so there are no seeds and no testa/testb split; every configuration run is
  reported.
- Data: DBpedia 2016-10 `core-i18n/en`, the release whose `mappingbased_objects` file the old
  subset script took as reference. `downloads.dbpedia.org` (139.18.16.66) refused TCP on 80 and
  443 on 2026-12-14 (`nc -vz -w 5 downloads.dbpedia.org 443`: "Connection refused"; the Databus
  redirects there too), so the files come from Wayback Machine captures of that host. Each local
  file's SHA-1 equals the digest Wayback records for at least one capture (`bzip2 -t` passes on
  all six):

  | file | bytes | SHA-1 (base32, as in the CDX) | capture used |
  |---|---|---|---|
  | `labels_en.ttl.bz2` | 190,221,571 | `C5JWC4PE4YNFDD6PPUKDIE7WVOY2RQA5` | same digest in 2022-01, 2022-10, 2022-12 |
  | `redirects_en.ttl.bz2` | 109,858,986 | `NQDGBD3M6EJAMY2NX4C632YAVCLO7OHI` | 2023-10, 2025-01 |
  | `disambiguations_en.ttl.bz2` | 13,344,953 | `ITFH5FCK6O75EIUOAWVDA72QP6AUCANN` | 2020-10, 2025-01 |
  | `instance_types_en.ttl.bz2` | 42,351,931 | `L7PNNLOAUVYNXVCHH4OJQJFZVA7JAFL7` | 2022-05, 2022-12, 2023-10 |
  | `instance_types_transitive_en.ttl.bz2` | 131,023,326 | `V42YTXRAJUH2YCVN4KKL4G3B6FDOFTLM` | `20231113111527` |
  | `mappingbased_objects_en.ttl.bz2` | 172,372,141 | `72D73F4EPF6BCIFMSU7BDTS7JFWKRTAC` | `20231113111608` |

  The 2022-05-07 capture of `mappingbased_objects_en` is truncated (85,737,545 bytes,
  `bzip2 -t`: "file ends unexpectedly"); pick a capture by timestamp, not by `2019id_`.
- Uncompressed: 46.0 M lines, 6.33 GB for the five files without the transitive types; 31.3 M
  lines, 4.54 GB for `instance_types_transitive_en` (`gzip -dc <f> | wc -lc`).
- Corpora: KORE50 (144 mentions, all gold URIs in this KB) and Reuters-128 (880 mentions with
  gold, 614 of them in this KB).
- Host: 16 GB RAM. Every ingest and evaluation ran under a blocking `fcntl.flock` on
  `.tmp/kb.lock` with a watchdog that stops the job below 15% free memory or 15 GB free disk; it
  never fired. Other projects' processes (up to 5 GB RSS) ran on the host meanwhile.

### What the DBpedia profile needs

The dump files alone are not the profile. Two things the SPARQL subset got for free must be
added, and the ablation rows below measure each:

1. **Surface forms.** The subset wrote the `rdfs:label` of every redirect and disambiguation
   page as a `skos:altLabel` of the page it points to, as AGDISTIS's index does. The fuzzy
   candidate search reads only those `altLabel`s (`fuzzy_kind=1` when not `--wikidata`), and the
   dump has none. The driver below derives them in SQL: 9,111,952 `altLabel` rows.
2. **Transitive types.** `instance_types_en` holds only the most specific class
   (`dbo:Company`), while the type whitelist (`src/lince/core/whiteList.txt`) lists
   `dbo:Organisation`, `dbo:Person`, `dbo:Place`. Without `instance_types_transitive_en` such
   candidates are `TYPE_OTHER` and dropped ("Microsoft" had no candidate). The SPARQL endpoint
   returned the superclasses directly.

`yago:YagoGeoEntity` (on the whitelist) is not in these files; places still pass through
`dbo:Place`.

### Commands

From the worktree; `R=<main checkout>/data`, `G=$R/raw/dbpedia_2016-10/gz`, `S` a directory
outside the data tree holding the two scripts.

```sh
# download (one file shown) and convert bz2 to gzip, which DuckDB's read_csv reads
curl -sSL --fail -A lince-research -o bz2/mappingbased_objects_en.ttl.bz2 \
  'https://web.archive.org/web/20231113111608id_/https://downloads.dbpedia.org/2016-10/core-i18n/en/mappingbased_objects_en.ttl.bz2'
bzcat bz2/<f>.ttl.bz2 | gzip -1 > gz/<f>.nt.gz

# ingest + index build under the KB lock (locked_run.py: flock + memory/disk watchdog)
python3 -I $S/locked_run.py ingest_guard.json -- uv run python $S/ingest_dbpedia.py \
  $R/kb/dbp_full_2016-10.duckdb $R/kb/dbp_full_2016-10.tmp ingest_stats.json \
  $G/labels_en.nt.gz $G/redirects_en.nt.gz $G/disambiguations_en.nt.gz \
  $G/instance_types_en.nt.gz $G/instance_types_transitive_en.nt.gz $G/mappingbased_objects_en.nt.gz

# evaluation, for corpus in kore50 reuters128, alg in hits pagerank coherence
uv run python bench/evaluate.py $R/kb/dbp_full_2016-10.duckdb $R/corpus/$corpus.ttl \
  --algorithm $alg --max-depth 2 --memindex --json bench/results/${corpus}_dbpedia_full_${alg}_k0.json
```

`ingest_dbpedia.py`, the whole driver:

```python
import json, sys, time
from pathlib import Path
from lince.core.text import sql_list
from lince.kb.schema import DISAMB, PARSE_NT, RDFS_LABEL, REDIRECT, SKOS_ALT
from lince.kb.store import KnowledgeBase

db, tmp, out, files = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:]
SQL = f"""
WITH t AS ({PARSE_NT.format(src=sql_list(files))})
SELECT * FROM t
UNION ALL
SELECT r.o AS s, '{SKOS_ALT}' AS p, l.o AS o, true AS is_lit
FROM t r JOIN t l ON l.s = r.s AND l.p = '{RDFS_LABEL}'
WHERE r.p IN ('{REDIRECT}', '{DISAMB}')
"""
kb = KnowledgeBase(db)
kb.con.execute("SET memory_limit = '5GB'")
kb.con.execute(f"SET temp_directory = '{tmp}'")
kb.con.execute("SET threads = 4")
t0 = time.time()
stats = kb.ingest_query(SQL, note="DBpedia 2016-10 en dump + redirect/disambiguation altLabels")
stats["ingest_s"] = round(time.time() - t0, 1)
stats["alt_labels"] = kb.con.execute("SELECT count(*) FROM labels WHERE kind = 1").fetchone()[0]
t1 = time.time()
idx = kb.load_index()
stats["index_build_s"] = round(time.time() - t1, 1)
stats["index_mb"] = idx.nbytes() // 2**20
kb.close()
Path(out).write_text(json.dumps(stats, indent=1, default=str))
```

The two ablation KBs used the same driver with fewer inputs: without
`instance_types_transitive_en` (`notrans`), and in addition `kb.ingest(files)` instead of the
`altLabel` SQL (`noalt_notrans`). Those two ran with DuckDB's default thread count (10); with
the transitive file added, 10 threads hit the 5 GB cap (`OutOfMemoryException` after 12 s), so
the final build uses 4.

## Results

Accuracy from the result files in `bench/results/`; "in-KB" divides by mentions whose gold is
in the KB, "all" by every mention with a gold, GERBIL micro-F1 is `gerbil_d2kb.micro.f1`.

| KB | corpus | algorithm | in-KB | all | GERBIL micro-F1 | candidate recall | no candidate | result file |
|---|---|---|---|---|---|---|---|---|
| full dump | KORE50 | HITS | 0.264 | 0.264 | 0.264 | 0.396 | 20 | `kore50_dbpedia_full_hits_k0.json` |
| full dump | KORE50 | PageRank | 0.236 | 0.236 | 0.236 | 0.396 | 20 | `kore50_dbpedia_full_pagerank_k0.json` |
| full dump | KORE50 | coherence | 0.264 | 0.264 | 0.264 | 0.396 | 20 | `kore50_dbpedia_full_coherence_k0.json` |
| full dump | Reuters-128 | HITS | 0.581 | 0.406 | 0.640 | 0.611 | 151 | `reuters128_dbpedia_full_hits_k0.json` |
| full dump | Reuters-128 | PageRank | 0.573 | 0.400 | 0.634 | 0.611 | 151 | `reuters128_dbpedia_full_pagerank_k0.json` |
| full dump | Reuters-128 | coherence | 0.577 | 0.402 | 0.636 | 0.611 | 151 | `reuters128_dbpedia_full_coherence_k0.json` |
| SPARQL subset (2026-12-08) | KORE50 | HITS | 0.250 (96) | 0.167 | | 0.552 (of 96) | 6 | `kore50_dbpedia_hits_k0.json` |
| SPARQL subset (2026-12-08) | KORE50 | PageRank | 0.302 (96) | 0.201 | | 0.552 (of 96) | 6 | `kore50_dbpedia_pagerank_k0.json` |
| ablation: no transitive types | KORE50 | HITS / PageRank / coherence | 0.090 / 0.076 / 0.118 | same | same | 0.139 | 60 | `kore50_dbpedia_full_notrans_*_k0.json` |
| ablation: no transitive types | Reuters-128 | HITS / PageRank / coherence | 0.108 each | 0.075 | 0.343 | 0.108 | 462 | `reuters128_dbpedia_full_notrans_*_k0.json` |
| ablation: no altLabels, no transitive types | KORE50 | HITS | 0.014 | 0.014 | 0.014 | 0.014 | 122 | `kore50_dbpedia_full_noalt_notrans_hits_k0.json` |
| ablation: no altLabels, no transitive types | Reuters-128 | HITS | 0.098 | 0.068 | 0.357 | 0.098 | 526 | `reuters128_dbpedia_full_noalt_notrans_hits_k0.json` |

Ingest (`bench/results/dbpedia_full_ingest.json`, key `final`):

| measure | value |
|---|---|
| triples read (after the `altLabel` union, before `DISTINCT`) | 86,344,703 |
| entities / labels (of which `altLabel`) / label tokens | 15,645,174 / 21,957,199 (9,111,952) / 61,305,728 |
| redirects / disambiguation links / types / typed edges | 7,699,476 / 1,537,180 / 36,404,675 / 27,330,468 |
| CSR edges (distinct src, dst) | 26,558,813 |
| ingest (parse, load, cluster, CSR) / index build | 328.0 s / 33.2 s |
| wall time under the lock | 365.3 s |
| peak RSS of the job (process tree) | 4,174 MB |
| `<db>.duckdb` / `.index` / `.csr` | 4.4 GB / 2.0 GB / 161 MB (`du -sh`) |
| raw files kept (`bz2/` + `gz/`) | 632 MB + 998 MB |
| lowest free memory / free disk seen during the job | 29% / 17.0 GB |

Evaluation load: CSR 0.13 to 0.16 s and index 0.3 to 0.6 s from the caches, peak RSS 3,050 MB
for the six runs (`evaluate.py` per run, sequential), p50 latency 1.3 to 2.4 ms per document.
Row counts come from the KB itself (`SELECT count(*)` per table, read-only).

## Measured

- On the full dump KORE50 accuracy over all 144 mentions is 0.264 with HITS against 0.167 on the
  subset, and 0.236 against 0.201 with PageRank. Candidate recall over all mentions is close
  (0.396 here, 53 of 144 = 0.368 on the subset); the subset lost the other 48 mentions because
  their gold was not fetched.
- Reuters-128 on DBpedia: 0.581 in-KB with HITS, below the 0.674 on Wikidata5M in the 2026-12-08
  spike; 151 of 880 mentions find no candidate.
- Both derived inputs are required: without `altLabel`s and transitive types KORE50 falls to
  0.014; with `altLabel`s but no transitive types, to 0.090.
- The full KB is smaller than Wikidata5M's on disk (4.4 GB against 5.2 GB) with three times the
  entities (15.6 M against 4.8 M), because redirect pages are entities.
- The ingest with the transitive types does not fit DuckDB's 5 GB cap at 10 threads; at 4 it
  does, in 5.5 min.

## Guessed

- The remaining KORE50 gap (60% of mentions with the gold outside the candidates) is the
  first-name mentions ("Steve", "Larry"): their gold is reachable only through a disambiguation
  page that does not list it, which the AGDISTIS candidate rules cannot fix. Not checked
  mention by mention.
- PageRank beat HITS on the subset and loses on the full dump; with 96 vs 144 mentions and
  different neighbourhoods this is noise-sized (4 mentions), not an algorithm effect.

## Decisions asked

None. The profile's ingest recipe (derived `altLabel`s, transitive types) lives in this spike;
whether to ship it as an adapter in `src/lince/kb/adapters.py` is a separate change.

## Follow-up issues

None opened.

## Claim check

| claim | reported | found | status | source |
|---|---|---|---|---|
| subset KORE50 HITS / PageRank, all mentions | 0.167 / 0.201 | 0.1667 / 0.2014 | confirmed | `kore50_dbpedia_{hits,pagerank}_k0.json` |
| subset candidate recall 53 of 144 | 0.368 | 0.5521 × 96 = 53.0 | confirmed | `kore50_dbpedia_hits_k0.json` |
| Reuters-128 HITS on Wikidata5M | 0.674 | 0.674 | confirmed | `2026-12-08-java-equivalent-accuracy.md` |
| Wikidata5M KB size and entities | 5.2 GB, 4.8 M | 5.2 GiB, 4,818,311 | confirmed | `pragma_database_size()`, `count(*)` on `wd5m.duckdb` |
| dump host refused | port 80 and 443 | "Connection refused" | confirmed | `nc -vz`, `curl -I` on 2026-12-14 |
| full-dump numbers above | | | confirmed | result files listed in the tables |
