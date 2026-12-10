"""One Disambiguator serves concurrent requests: same answers as sequential, deltas don't break reads."""

import random
from concurrent.futures import ThreadPoolExecutor

from lince.core.document import Document
from lince.ranking.disambiguate import Disambiguator, Settings
from tests.test_kb import LABEL as LABEL_P
from tests.test_kb import R, nt
from tests.test_memindex import WORDS, make_kb


def docs(n=200, seed=1):
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        names = [
            " ".join(rng.choice(WORDS) for _ in range(rng.randint(1, 2)))
            for _ in range(rng.randint(1, 5))
        ]
        out.append(" and ".join(f"<entity>{x}</entity>" for x in names) + ".")
    return out


def answers(dis, text):
    results, _ = dis.run(Document.from_annotated(text))
    return [(r.mention.surface, r.uri, round(r.score, 9)) for r in results]


def test_parallel_equals_sequential(tmp_path):
    kb, _, _ = make_kb(tmp_path)
    kb.load_index(cache=None)
    for algo in ("hits", "coherence"):
        dis = Disambiguator(kb, Settings(algorithm=algo, partial_names_k=3))
        dis.warm()
        texts = docs()
        seq = [answers(dis, t) for t in texts]
        with ThreadPoolExecutor(8) as ex:
            par = list(ex.map(answers, [dis] * len(texts), texts))
        assert par == seq


def test_reads_survive_concurrent_deltas(tmp_path):
    kb, _, _ = make_kb(tmp_path)
    kb.load_index(cache=None)
    dis = Disambiguator(kb, Settings())
    dis.warm()
    texts = docs(300)
    files = []
    for k in range(3):
        f = tmp_path / f"add{k}.nt"
        f.write_text(
            nt([(R + f"New{k}", LABEL_P, "@Paris"), (R + f"New{k}", R + "rel", R + "E1")]),
            encoding="utf-8",
        )
        files.append(f)
    with ThreadPoolExecutor(8) as ex:
        futs = [ex.submit(answers, dis, t) for t in texts]
        for f in files:
            kb.apply_delta([f], [], "concurrent")
        assert all(len(fu.result()) > 0 for fu in futs)  # no exception, every doc answered
    assert kb.graph.version == 3
