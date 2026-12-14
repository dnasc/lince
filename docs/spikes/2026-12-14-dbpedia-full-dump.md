# Spike: the DBpedia profile on the full English dump

Question: what accuracy and what ingest cost does the `classic` (AGDISTIS-equivalent) pipeline
have on the full DBpedia dump, instead of the SPARQL subset of 2026-12-08? Answer: KORE50 0.264
with HITS over all 144 mentions, every gold entity in the KB; Reuters-128 0.581 in-KB (0.406
over all 880). The subset's 0.167 is not a baseline to beat: that KB held only the 96 gold
entities its queries reached, so the two numbers have different denominators (see Results).
The KB takes 5.5 min to ingest, 4.4 GB of DuckDB plus a 2.0 GB index, and peaks at 4.2 GB RSS
under a 5 GB DuckDB cap. Status: done (issue #25). Date 2026-12-14.

## Setup

- Base commit `1ef1eca` (`origin/main` when the runs were made), branch `test/dbpedia-full`.
  `bench/evaluate.py` as last changed in `9eaa02d`, Python engine, `--memindex`, no prior, no
  ranker. The algorithms are deterministic and nothing is trained or chosen here, so there are
  no seeds and no testa/testb split; every configuration run is reported.
- Data: DBpedia 2016-10 `core-i18n/en`, the release whose `mappingbased_objects` file the
  removed subset script took as reference. `downloads.dbpedia.org` (139.18.16.66) refused TCP
  on 80 and 443 on 2026-12-14 (`nc -vz -w 5 downloads.dbpedia.org 443`: "Connection refused";
  the Databus redirects there too), so the files come from Wayback Machine captures of that
  host:

  | file | bytes | SHA-1, base32 | capture (14-digit timestamp) |
  |---|---|---|---|
  | `labels_en.ttl.bz2` | 190,221,571 | `C5JWC4PE4YNFDD6PPUKDIE7WVOY2RQA5` | `20220125125113`, `http://` |
  | `redirects_en.ttl.bz2` | 109,858,986 | `NQDGBD3M6EJAMY2NX4C632YAVCLO7OHI` | `20231024044446`, `https://` |
  | `disambiguations_en.ttl.bz2` | 13,344,953 | `ITFH5FCK6O75EIUOAWVDA72QP6AUCANN` | `20201019192013`, `http://` |
  | `instance_types_en.ttl.bz2` | 42,351,931 | `L7PNNLOAUVYNXVCHH4OJQJFZVA7JAFL7` | `20220507185713`, `http://` |
  | `instance_types_transitive_en.ttl.bz2` | 131,023,326 | `V42YTXRAJUH2YCVN4KKL4G3B6FDOFTLM` | `20231113111527`, `https://` |
  | `mappingbased_objects_en.ttl.bz2` | 172,372,141 | `72D73F4EPF6BCIFMSU7BDTS7JFWKRTAC` | `20231113111608`, `https://` |

  The URL is `https://web.archive.org/web/<timestamp>id_/<scheme>downloads.dbpedia.org/2016-10/core-i18n/en/<file>`.
  The digest column is the SHA-1 that Wayback's CDX records for that capture
  (`https://web.archive.org/cdx/search/cdx?url=downloads.dbpedia.org/2016-10/core-i18n/en/<file>&fl=timestamp,original,digest,statuscode`)
  and equals `openssl sha1 -binary <file> | base32` of the local copy; `bzip2 -t` passes on all
  six. Not every capture of a file is complete: the 2022-05-07 capture of
  `mappingbased_objects_en` is 85,737,545 bytes and fails `bzip2 -t` ("file ends
  unexpectedly"). Fetch the timestamps above, not whichever capture is nearest a date.
- The `.ttl` files of this release are line-based N-Triples (one triple per line, full IRIs, a
  `# started ...` comment line first), so `lince.kb.schema.PARSE_NT` reads them unchanged; they
  are recompressed to gzip under an `.nt.gz` name because DuckDB's `read_csv` does not read bz2.
- Uncompressed: 46.0 M lines, 6.33 GB for the five files without the transitive types; 31.3 M
  lines, 4.54 GB for `instance_types_transitive_en` (`gzip -dc <f> | wc -lc`).
- Corpora: KORE50 (144 mentions, all gold URIs in this KB) and Reuters-128 (880 mentions with a
  gold, 614 of them in this KB).
- Host: 16 GB RAM. Every ingest, evaluation and `make check` ran under the wrapper below: a
  blocking `fcntl.flock` on `.tmp/kb.lock` plus a watchdog that stops the job below 15% free
  memory or 15 GB free disk. It never fired. Other projects' processes (up to 5 GB RSS) ran on
  the host meanwhile, so the free-disk and free-memory minima are of the whole machine.

### What the DBpedia profile needs

The dump files alone are not the profile. Two things the SPARQL subset got for free must be
added; the ablation rows below measure each:

1. **Surface forms.** The subset wrote the `rdfs:label` of every redirect and disambiguation
   page as a `skos:altLabel` of the page it points to, as AGDISTIS's index does. The fuzzy
   candidate search reads only those `altLabel`s (`fuzzy_kind=1` when not `--wikidata`), and the
   dump has none. The driver below derives them in SQL: 9,111,952 `altLabel` rows.
2. **Transitive types.** `instance_types_en` holds only the most specific class
   (`dbo:Company`), while the type whitelist (`src/lince/core/whiteList.txt`) lists
   `dbo:Organisation`, `dbo:Person`, `dbo:Place`. Without `instance_types_transitive_en` such
   candidates are `TYPE_OTHER` and dropped ("Microsoft" had no candidate in
   `kore50_dbpedia_full_notrans_hits_k0.json`). The SPARQL endpoint returned the superclasses
   directly.

`yago:YagoGeoEntity` (on the whitelist) is not in these files; places still pass through
`dbo:Place`.

### Commands

`<checkout>` is the main checkout; `R=<checkout>/data`, `G=$R/raw/dbpedia_2016-10/gz`; `S` is a
directory outside the data tree holding `locked_run.py` and `ingest_dbpedia.py`. Python that
touches the downloads runs from the worktree (`uv run`) or with `python3 -I`.

```sh
# download, verify, recompress (one file shown; timestamps and schemes in the table above)
mkdir -p $R/raw/dbpedia_2016-10/bz2 $G
curl -sSL --fail -A lince-research -o $R/raw/dbpedia_2016-10/bz2/mappingbased_objects_en.ttl.bz2 \
  'https://web.archive.org/web/20231113111608id_/https://downloads.dbpedia.org/2016-10/core-i18n/en/mappingbased_objects_en.ttl.bz2'
openssl sha1 -binary $R/raw/dbpedia_2016-10/bz2/mappingbased_objects_en.ttl.bz2 | base32
#   expect 72D73F4EPF6BCIFMSU7BDTS7JFWKRTAC
bzip2 -t $R/raw/dbpedia_2016-10/bz2/mappingbased_objects_en.ttl.bz2
bzcat $R/raw/dbpedia_2016-10/bz2/mappingbased_objects_en.ttl.bz2 | gzip -1 > $G/mappingbased_objects_en.nt.gz

# final KB: ingest + index build under the lock
python3 -I $S/locked_run.py ingest_guard.json -- uv run python $S/ingest_dbpedia.py \
  $R/kb/dbp_full_2016-10.duckdb $R/kb/dbp_full_2016-10.tmp ingest_stats.json \
  $G/labels_en.nt.gz $G/redirects_en.nt.gz $G/disambiguations_en.nt.gz \
  $G/instance_types_en.nt.gz $G/instance_types_transitive_en.nt.gz $G/mappingbased_objects_en.nt.gz

# evaluation: one locked_run.py call around all six runs
for corpus in kore50 reuters128; do for alg in hits pagerank coherence; do
  uv run python bench/evaluate.py $R/kb/dbp_full_2016-10.duckdb $R/corpus/$corpus.ttl \
    --algorithm $alg --max-depth 2 --memindex --json bench/results/${corpus}_dbpedia_full_${alg}_k0.json
done; done
```

The two ablation KBs were built at the same path before the final one, each deleted
(`rm -r $R/kb/dbp_full_2016-10.duckdb*`) before the next build, and evaluated with the same loop
(`--json` names `*_notrans_*` and `*_noalt_notrans_hits_k0.json`, the latter HITS only):

```sh
# notrans: ingest_dbpedia.py without the line `SET threads = 4`, five files
python3 -I $S/locked_run.py ingest_guard.json -- uv run python $S/ingest_dbpedia.py \
  $R/kb/dbp_full_2016-10.duckdb $R/kb/dbp_full_2016-10.tmp ingest_stats.json \
  $G/labels_en.nt.gz $G/redirects_en.nt.gz $G/disambiguations_en.nt.gz \
  $G/instance_types_en.nt.gz $G/mappingbased_objects_en.nt.gz

# noalt_notrans: same five files; in the driver, also no SQL/union and no alt_labels line, and
#   stats = kb.ingest(files, note="DBpedia 2016-10 en dump")
# in place of the ingest_query call
```

With DuckDB's default thread count (10 on this host) the final, six-file build ran out of
memory under the 5 GB cap (`OutOfMemoryException` after 12 s); with 4 threads it fits.

`ingest_dbpedia.py`, as run for the final KB:

```python
import json, sys, time
from pathlib import Path
from lince.core.text import sql_list
from lince.kb.schema import DISAMB, PARSE_NT, RDFS_LABEL, REDIRECT, SKOS_ALT
from lince.kb.store import KnowledgeBase

db, tmp, out, files = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:]
assert not Path(db).exists(), db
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
print(json.dumps(stats, indent=1, default=str))
```

`locked_run.py`, as run (the two absolute paths shortened to `<checkout>`). Peak RSS is sampled
every 3 s over the whole process tree, so it is a lower bound:

```python
import fcntl, json, re, shutil, subprocess, sys, time

LOCK = "<checkout>/.tmp/kb.lock"
DATA = "<checkout>/data"
MIN_FREE_PCT = 15
MIN_DISK_GB = 15


def mem_free_pct() -> int:
    out = subprocess.run(["memory_pressure", "-Q"], capture_output=True, text=True).stdout
    return int(re.search(r"free percentage: (\d+)%", out).group(1))


def tree_rss_mb(pid: int) -> float:
    out = subprocess.run(["ps", "-axo", "pid=,ppid=,rss="], capture_output=True, text=True).stdout
    rows = [tuple(map(int, line.split())) for line in out.splitlines() if line.strip()]
    kids, todo, total = {pid}, [pid], 0
    while todo:
        p = todo.pop()
        for c, pp, _ in rows:
            if pp == p and c not in kids:
                kids.add(c)
                todo.append(c)
    total = sum(r for c, _, r in rows if c in kids)
    return total / 1024


def main() -> int:
    log, cmd = sys.argv[1], sys.argv[sys.argv.index("--") + 1 :]
    with open(LOCK, "w") as fh:
        t_wait = time.time()
        fcntl.flock(fh, fcntl.LOCK_EX)
        waited = time.time() - t_wait
        if mem_free_pct() < MIN_FREE_PCT or shutil.disk_usage(DATA).free / 2**30 < MIN_DISK_GB:
            print("refusing to start: low memory or disk", file=sys.stderr)
            return 3
        t0 = time.time()
        proc = subprocess.Popen(cmd)
        peak_rss = 0.0
        min_mem, min_disk = 100, 1e9
        reason = None
        while proc.poll() is None:
            time.sleep(3)
            peak_rss = max(peak_rss, tree_rss_mb(proc.pid))
            m, d = mem_free_pct(), shutil.disk_usage(DATA).free / 2**30
            min_mem, min_disk = min(min_mem, m), min(min_disk, d)
            if m < MIN_FREE_PCT or d < MIN_DISK_GB:
                reason = f"guard: mem free {m}% disk free {d:.1f} GB"
                proc.terminate()
                try:
                    proc.wait(30)
                except subprocess.TimeoutExpired:
                    proc.kill()
                break
        rc = proc.wait()
    info = {
        "cmd": cmd,
        "rc": rc,
        "lock_wait_s": round(waited, 1),
        "wall_s": round(time.time() - t0, 1),
        "peak_rss_mb": round(peak_rss),
        "min_mem_free_pct": min_mem,
        "min_disk_free_gb": round(min_disk, 1),
        "stopped": reason,
    }
    with open(log, "w") as fh:
        json.dump(info, fh, indent=1)
    print(json.dumps(info), file=sys.stderr)
    return rc


if __name__ == "__main__":
    sys.exit(main())
```

## Results

Accuracy from the result files in `bench/results/`; "in-KB" divides by mentions whose gold is
in the KB, "all" by every mention with a gold, GERBIL micro-F1 is `gerbil_d2kb.micro.f1`.

| KB | corpus | algorithm | in-KB | all | GERBIL micro-F1 | candidate recall | no candidate | result file |
|---|---|---|---|---|---|---|---|---|
| full dump | KORE50 | HITS | 0.264 (144) | 0.264 | 0.264 | 0.396 | 20 | `kore50_dbpedia_full_hits_k0.json` |
| full dump | KORE50 | PageRank | 0.236 (144) | 0.236 | 0.236 | 0.396 | 20 | `kore50_dbpedia_full_pagerank_k0.json` |
| full dump | KORE50 | coherence | 0.264 (144) | 0.264 | 0.264 | 0.396 | 20 | `kore50_dbpedia_full_coherence_k0.json` |
| full dump | Reuters-128 | HITS | 0.581 (614) | 0.406 | 0.640 | 0.611 | 151 | `reuters128_dbpedia_full_hits_k0.json` |
| full dump | Reuters-128 | PageRank | 0.573 (614) | 0.400 | 0.634 | 0.611 | 151 | `reuters128_dbpedia_full_pagerank_k0.json` |
| full dump | Reuters-128 | coherence | 0.577 (614) | 0.402 | 0.636 | 0.611 | 151 | `reuters128_dbpedia_full_coherence_k0.json` |
| SPARQL subset (2026-12-08) | KORE50 | HITS | 0.250 (96) | 0.167 | | 0.552 (of 96) | 6 | `kore50_dbpedia_hits_k0.json` |
| SPARQL subset (2026-12-08) | KORE50 | PageRank | 0.302 (96) | 0.201 | | 0.552 (of 96) | 6 | `kore50_dbpedia_pagerank_k0.json` |
| ablation: no transitive types | KORE50 | HITS / PageRank / coherence | 0.090 / 0.076 / 0.118 | same | same | 0.139 | 60 | `kore50_dbpedia_full_notrans_*_k0.json` |
| ablation: no transitive types | Reuters-128 | HITS / PageRank / coherence | 0.108 each | 0.075 | 0.343 | 0.108 | 462 | `reuters128_dbpedia_full_notrans_*_k0.json` |
| ablation: no altLabels, no transitive types | KORE50 | HITS | 0.014 | 0.014 | 0.014 | 0.014 | 122 | `kore50_dbpedia_full_noalt_notrans_hits_k0.json` |
| ablation: no altLabels, no transitive types | Reuters-128 | HITS | 0.098 | 0.068 | 0.357 | 0.098 | 526 | `reuters128_dbpedia_full_noalt_notrans_hits_k0.json` |

The in-KB denominator is in parentheses. The subset KB held the gold entity of 96 of the 144
KORE50 mentions; the full dump holds all 144. The subset's in-KB 0.250 and the full dump's 0.264
are over different mention sets, and the subset's "all" 0.167 counts the 48 mentions it could
not resolve as errors; neither pair measures a gain from the full dump.

Ingest of the final KB (`bench/results/dbpedia_full_ingest.json`; keys `final.stats`,
`final.guard`, `final.tables` and `final.du_kib`, the last two read from the KB and the files
after the runs, under the lock):

| measure | value |
|---|---|
| triples read (after the `altLabel` union, before `DISTINCT`) | 86,344,703 |
| entities / labels (of which `altLabel`) / label tokens | 15,645,174 / 21,957,199 (9,111,952) / 61,305,728 |
| redirects / disambiguation links / types / typed edges | 7,699,476 / 1,537,180 / 36,404,675 / 27,330,468 |
| CSR edges (distinct src, dst) | 26,558,813 |
| ingest (parse, load, cluster, CSR) / index build | 328.0 s / 33.2 s |
| wall time under the lock | 365.3 s |
| peak RSS of the job (process tree) | 4,174 MB |
| `<db>.duckdb` / `.index` / `.csr` (`du -sk`) | 4,587,532 / 2,118,044 / 164,868 KiB |
| raw files kept, `bz2/` / `gz/` (`du -sk`) | 647,364 / 1,020,512 KiB |
| lowest free memory / free disk seen during the job | 29% / 17.0 GB |

Evaluation (`evaluation_guard` in the same file, the six runs in one locked call): peak RSS
3,050 MB, 15.2 s wall. Per run, from the result files: CSR load 0.12 to 0.16 s and index load
0.3 to 0.6 s from the caches, p50 latency 1.3 to 2.4 ms per document.

## Measured

- KORE50 on the full dump: 0.264 (HITS), 0.236 (PageRank) and 0.264 (coherence) over all 144
  mentions, with every gold entity in the KB; candidate recall 0.396 (57 of 144). On the subset
  recall was 53 of 144 over all mentions.
- PageRank against HITS: 4 mentions apart on the full dump (HITS ahead), 5 on the subset
  (PageRank ahead: 0.302 against 0.250 of 96).
- Reuters-128 on DBpedia: 0.581 in-KB with HITS over 614 mentions; 151 of 880 mentions find no
  candidate. The 2026-12-08 spike gave 0.674 on Wikidata5M over 619 in-KB mentions; the gold
  sets differ (DBpedia URIs here, URIs mapped to Wikidata there), so the two are not strictly
  comparable.
- Both derived inputs are required: KORE50 HITS 0.264 with both, 0.090 with `altLabel`s but no
  transitive types, 0.014 with neither.
- The full KB is smaller on disk than Wikidata5M's (4.4 GB against 5.2 GB) with three times the
  entities (15.6 M against 4.8 M), because redirect pages are entities.
- The six-file ingest does not fit DuckDB's 5 GB cap at 10 threads; at 4 it does, in 5.5 min.

## Guessed

- The subset missed 48 KORE50 gold entities because its SPARQL queries started from the
  mentions' label forms and never reached those pages. The removed script's queries make this
  likely; not checked entity by entity.
- The remaining KORE50 gap (60% of mentions with the gold outside the candidates) is mostly
  first-name mentions ("Steve", "Larry") whose gold is reachable only through a disambiguation
  page that does not list it. Not checked mention by mention.
- A gap of 4 or 5 mentions between PageRank and HITS is noise-sized at this corpus size, not an
  algorithm effect.

## Decisions asked

None here. The finding that the profile needs both derived inputs is recorded in
`docs/decisions.md` (2026-12-14, "The DBpedia profile needs derived altLabels and transitive
types").

## Follow-up issues

#150: a DBpedia adapter that derives the `altLabel`s and loads the transitive types.

## Claim check

| claim | reported | found | status | source |
|---|---|---|---|---|
| subset KORE50 HITS / PageRank, all mentions | 0.167 / 0.201 | 0.1667 / 0.2014 | confirmed | `kore50_dbpedia_{hits,pagerank}_k0.json` |
| subset in-KB mentions and recall | 96, 53 of 144 | `mentions_in_kb` 96, 0.5521 × 96 = 53.0 | confirmed | `kore50_dbpedia_hits_k0.json` |
| subset PageRank − HITS | 5 mentions | (0.3021 − 0.2500) × 96 = 5.0 | confirmed | same two files |
| full PageRank − HITS | 4 mentions | (0.2639 − 0.2361) × 144 = 4.0 | confirmed | `kore50_dbpedia_full_{hits,pagerank}_k0.json` |
| full KORE50 recall | 57 of 144 | 0.3958 × 144 = 57.0 | confirmed | `kore50_dbpedia_full_hits_k0.json` |
| Reuters-128 HITS on Wikidata5M | 0.674 of 619 | 0.674, 619 | confirmed | `2026-12-08-java-equivalent-accuracy.md` |
| Wikidata5M KB size and entities | 5.2 GB, 4.8 M | 5.2 GiB, 4,818,311 | confirmed | `pragma_database_size()`, `count(*)` on `wd5m.duckdb` |
| table row counts and sizes | | | confirmed | `dbpedia_full_ingest.json`, `final.tables`, `final.du_kib` |
| evaluation peak RSS | 3,050 MB | 3,050 | confirmed | `dbpedia_full_ingest.json`, `evaluation_guard` |
| CSR load per run | 0.12 to 0.16 s | 0.12 to 0.16 | confirmed | `csr_load_s` in the six result files |
| dump host refused | ports 80 and 443 | "Connection refused" | confirmed | `nc -vz`, `curl -I` on 2026-12-14 |
| capture digests | six | CDX digest = local SHA-1 | confirmed | CDX query above, `openssl sha1 -binary \| base32` |
