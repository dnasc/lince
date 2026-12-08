"""Ingest Wikidata5M into a KB and report time and peak memory."""
import json
import resource
import sys
import time
from pathlib import Path

from agdistis_ng.adapters import WIKIDATA, wikidata5m
from agdistis_ng.kb import KnowledgeBase

raw = Path("data/raw/wd5m")
out = Path(sys.argv[1] if len(sys.argv) > 1 else "data/kb/wd5m.duckdb")
out.parent.mkdir(parents=True, exist_ok=True)
out.unlink(missing_ok=True)
t0 = time.time()
kb = KnowledgeBase(out, WIKIDATA)
kb.con.execute("SET memory_limit='6GB'")
sql = wikidata5m(raw / "alias/wikidata5m_entity.txt",
                 sorted((raw / "triples").glob("wikidata5m_transductive_*.txt")))
stats = kb.ingest_query(sql, note="wikidata5m transductive")
kb.close()
stats["peak_rss_mb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // (1024 * 1024)
stats["db_mb"] = out.stat().st_size // (1024 * 1024)
stats["wall_s"] = round(time.time() - t0, 1)
print(json.dumps(stats, indent=1))
