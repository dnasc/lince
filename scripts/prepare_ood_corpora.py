"""Convert MSNBC, AQUAINT, ACE2004 and RSS-500 to annotated JSONL corpora with Wikidata golds.

    scripts/fetch_corpora.sh --ood
    uv run python scripts/prepare_ood_corpora.py \\
        --wikification data/corpus/ood/raw/wikification/WikificationACL2011Data \\
        --rss500 data/corpus/ood/raw/rss500/RSS-500.ttl --out data/corpus/ood

The first three come from the Ratinov et al. (ACL 2011) Wikification release, the files GERBIL
reads for them; RSS-500 from the AKSW N3 collection in NIF. Gold Wikipedia titles and DBpedia
URIs map to QIDs through the enwiki API (``map_gold_wikidata.titles_to_qids``), whose redirects
change over time, so the mapping is written to ``title_qids.tsv`` and reused on a rerun. A gold
with no QID (``*null*``, ``notInWiki``, a deleted page) becomes NIL (``entity: null``).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import urllib.parse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from map_gold_wikidata import titles_to_qids  # noqa: E402

from lince.corpus.nif import read_nif  # noqa: E402

WIKI = "http://en.wikipedia.org/wiki/"
DBR = "http://dbpedia.org/resource/"
WIKIDATA = "http://www.wikidata.org/entity/"
WIKIFICATION = {
    "msnbc": ("MSNBC/Problems", "MSNBC/RawTexts"),
    "aquaint": ("AQUAINT/Problems", "AQUAINT/RawTexts"),
    "ace2004": (
        "ACE2004_Coref_Turking/Dev/ProblemsNoTranscripts",
        "ACE2004_Coref_Turking/Dev/RawTextsNoTranscripts",
    ),
}
INSTANCE = re.compile(r"<ReferenceInstance>(.*?)</ReferenceInstance>", re.S)


def decode(raw: bytes) -> str:
    # Some MSNBC files are Windows-1252; offsets count characters of the decoded text, CRLF kept.
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return raw.decode("cp1252")


def field(block: str, tag: str) -> str:
    m = re.search(rf"<{tag}>(.*?)</{tag}>", block, re.S)
    if m is None:
        raise ValueError(f"<{tag}> missing in a ReferenceInstance")
    return m.group(1).strip()


def title(uri: str) -> str | None:
    """Wikipedia title of a Wikipedia URL or DBpedia resource URI; None for anything else."""
    for prefix in (WIKI, DBR):
        if uri.startswith(prefix):
            return urllib.parse.unquote(uri[len(prefix) :]).replace("_", " ")
    return None


def read_wikification(problems: Path, texts: Path) -> tuple[list[dict], int]:
    """Documents of one Wikification dataset (gold = Wikipedia URL or None) and the number of
    mentions dropped because the offsets do not land on the surface form."""
    docs, dropped = [], 0
    for path in sorted(p for p in problems.iterdir() if not p.name.startswith(".")):
        # The problem files are not well-formed XML (bare '&'), so they are read with a regex.
        src = decode(path.read_bytes())
        text = decode((texts / path.name).read_bytes())
        mentions = []
        for block in INSTANCE.findall(src):
            surface = field(block, "SurfaceForm")
            start = int(field(block, "Offset"))
            end = start + int(field(block, "Length"))
            if text[start:end] != surface:
                dropped += 1
                continue
            chosen = field(block, "ChosenAnnotation")
            gold = chosen if chosen.startswith(WIKI) else None
            mentions.append({"start": start, "end": end, "surface": surface, "gold": gold})
        docs.append({"id": path.name, "text": text, "mentions": mentions})
    return docs, dropped


def read_rss(path: Path) -> list[dict]:
    return [
        {
            "id": d.id,
            "text": d.text,
            "mentions": [
                {"start": m.start, "end": m.end, "surface": m.surface, "gold": m.gold}
                for m in d.mentions
            ],
        }
        for d in read_nif(path)
    ]


def to_wikidata(docs: list[dict], qids: dict[str, str]) -> list[dict]:
    """Replace each gold by its Wikidata URI (``entity``), or null when it has no QID."""
    out = []
    for d in docs:
        mentions = []
        for m in d["mentions"]:
            t = title(m["gold"]) if m["gold"] else None
            q = qids.get(t) if t else None
            entity = WIKIDATA + q if q else None
            mentions.append({k: v for k, v in m.items() if k != "gold"} | {"entity": entity})
        out.append({**d, "mentions": mentions})
    return out


def read_qids(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}
    rows = (line.split("\t") for line in path.read_text(encoding="utf-8").splitlines())
    return dict(rows)


def write_jsonl(path: Path, docs: list[dict]) -> None:
    path.write_text(
        "".join(json.dumps(d, ensure_ascii=False) + "\n" for d in docs), encoding="utf-8"
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--wikification", type=Path, required=True)
    ap.add_argument("--rss500", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("data/corpus/ood"))
    args = ap.parse_args()

    corpora, dropped = {}, {}
    for name, (problems, texts) in WIKIFICATION.items():
        corpora[name], dropped[name] = read_wikification(
            args.wikification / problems, args.wikification / texts
        )
    corpora["rss500"], dropped["rss500"] = read_rss(args.rss500), 0

    args.out.mkdir(parents=True, exist_ok=True)
    cache = args.out / "title_qids.tsv"
    qids = read_qids(cache)
    titles = {
        t
        for docs in corpora.values()
        for d in docs
        for m in d["mentions"]
        if m["gold"] and (t := title(m["gold"]))
    }
    missing = sorted(titles - qids.keys())
    if missing:
        found = titles_to_qids(missing)
        qids |= {t: found.get(t, "") for t in missing}
        cache.write_text("".join(f"{t}\t{q}\n" for t, q in sorted(qids.items())), encoding="utf-8")

    for name, docs in corpora.items():
        mapped = to_wikidata(docs, qids)
        write_jsonl(args.out / f"{name}.jsonl", mapped)
        golds = [m["gold"] for d in docs for m in d["mentions"]]
        entities = [m["entity"] for d in mapped for m in d["mentions"]]
        print(
            json.dumps(
                {
                    "corpus": name,
                    "docs": len(docs),
                    "mentions": len(golds),
                    "dropped_misaligned": dropped[name],
                    "nil_in_source": sum(1 for g in golds if not g or title(g) is None),
                    "unmapped": sum(
                        1 for g, e in zip(golds, entities) if g and title(g) and e is None
                    ),
                    "with_qid": sum(1 for e in entities if e),
                }
            )
        )


if __name__ == "__main__":
    main()
