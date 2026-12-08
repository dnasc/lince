"""Compare bfs_subgraph + coherence against candidate_coherence on AIDA testb."""
import sys
import time

import numpy as np

from agdistis_ng.adapters import WIKIDATA
from agdistis_ng.aida import read_aida
from agdistis_ng.disambiguate import Disambiguator, Settings
from agdistis_ng.fastcoh import candidate_coherence
from agdistis_ng.graph import bfs_subgraph, coherence
from agdistis_ng.kb import LABEL, KnowledgeBase

N_DOCS = int(sys.argv[1]) if len(sys.argv) > 1 else 40
REPS = 3


def best(f):
    ts = []
    for _ in range(REPS):
        t = time.perf_counter()
        r = f()
        ts.append(time.perf_counter() - t)
    return min(ts), r


kb = KnowledgeBase("data/kb/wd5m.duckdb", WIKIDATA, read_only=True)
kb.load_index()
cap = 200
d = Disambiguator(kb, Settings(algorithm="hits", prior_k=30, max_out_degree=cap,
                               fuzzy_kind=LABEL, common_entities=True))
g = kb.graph
tot_a = tot_b = 0.0
worst = 0.0
rows = []
for doc in read_aida("testb")[:N_DOCS]:
    per, seeds, _ = d._candidates(doc)
    pairs = [(mi, e) for mi, es in enumerate(per) for e in es]
    if not pairs:
        continue
    ids = np.array([e for _, e in pairs], dtype=np.int64)
    men = np.array([mi for mi, _ in pairs])
    sd = np.array(seeds, dtype=np.int64)

    def old():
        sub = bfs_subgraph(g, sd, 2, cap)
        loc = {int(u): k for k, u in enumerate(sub.nodes.tolist())}
        return coherence(sub.adj, np.array([loc[int(e)] for e in ids]), men, len(per))

    ta, a = best(old)
    tb, b = best(lambda: candidate_coherence(g, ids, men, len(per), cap))
    diff = float(np.abs(a - b).max())
    worst = max(worst, diff)
    tot_a += ta
    tot_b += tb
    rows.append((ta, tb))
    print(f"{doc.uri if hasattr(doc, 'uri') else ''} cands={len(ids)} old={ta*1e3:.1f}ms new={tb*1e3:.1f}ms "
          f"x{ta/tb:.1f} maxdiff={diff}")
print(f"docs={len(rows)} total old={tot_a:.2f}s new={tot_b:.2f}s speedup={tot_a/tot_b:.1f}x "
      f"median per-doc speedup={np.median([a/b for a, b in rows]):.1f}x max|diff|={worst}")
