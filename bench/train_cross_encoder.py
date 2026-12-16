"""Dump ranker candidates for the cross-encoder reranker, and fine-tune the cross-encoder.

    uv run python bench/train_cross_encoder.py dump --splits aida:train aida:testa aida:testb \
        data/corpus/kore50.ttl data/corpus/reuters128.ttl
    uv run python bench/train_cross_encoder.py train --name minilm6 \
        --base cross-encoder/ms-marco-MiniLM-L-6-v2

The dump uses the recommended first-pass config (data/kb/ranker_team_yeti.cbm, see
bench/results/lev/team_yeti_*.json) and stores per mention the post-prune candidates with the
raw ranker score, plus label/description text for every candidate.
"""

from __future__ import annotations

import argparse
import os
import pickle
import random
import resource
import sys
import time
from pathlib import Path

os.environ.setdefault("PYTORCH_MPS_HIGH_WATERMARK_RATIO", "0.5")
os.environ.setdefault("PYTORCH_MPS_LOW_WATERMARK_RATIO", "0.3")
from kb_lock import hold, lock_path

CACHE = Path(".tmp/rerank")
MAX_RSS_GB = 5.0


def check_rss() -> None:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**30  # bytes on macOS
    if rss > MAX_RSS_GB:
        sys.exit(f"abort: peak RSS {rss:.1f} GB > {MAX_RSS_GB} GB budget")


TOPK_DUMP = 10


def cache_path(corpus: str) -> Path:
    name = corpus.replace("aida:", "aida_") if corpus.startswith("aida:") else Path(corpus).stem
    return CACHE / f"{name}.pkl"


def build_disambiguator(kb_path: str, ranker: str | None = None):
    from lince.kb.adapters import WIKIDATA
    from lince.kb.store import LABEL, KnowledgeBase
    from lince.ranking.disambiguate import Disambiguator, Settings

    kb = KnowledgeBase(kb_path, WIKIDATA, read_only=True)
    _ = kb.graph
    kb.load_index()
    s = Settings(
        algorithm="ranker",
        max_depth=2,
        max_out_degree=200,
        fuzzy_kind=LABEL,
        common_entities=True,
        prior_k=30,
        beta=2.0,
        model_path="data/kb/ranker_team_yeti.cbm",
        dense_path="data/kb/dense/potion-base-8M",
        dense_k=10,
        dense_pool=5000,
        kge_path="data/kb/kge/fastrp64",
        prune_model_path="data/kb/prune_potion.cbm",
        prune_k=10,
        graph_mode="fast",
        team_path="data/kb/team",
    )
    if ranker:  # settings (features, optional indexes) come from the model card
        from combo_eval import settings_of

        s = settings_of(ranker)
    return kb, Disambiguator(kb, s)


def load_docs(corpus: str):
    from lince.corpus.aida import read_aida
    from lince.corpus.nif import read_nif

    if corpus.startswith("aida:"):
        return read_aida(corpus.split(":", 1)[1]), {}
    gold_map = {}
    for line in Path("data/corpus/gold_wikidata.tsv").read_text(encoding="utf-8").splitlines():
        g, q = line.split("\t")
        if q:
            gold_map[g] = "http://www.wikidata.org/entity/" + q
    return read_nif(corpus), gold_map


def entity_texts(kb, uris: set[str]) -> dict[str, tuple[str, str]]:
    """uri -> (label, description) from descriptions.parquet + the labels table (read-only)."""
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    from lince.ranking.rerank import pick_label

    qids = {u.rsplit("/", 1)[-1] for u in uris}
    t = pq.read_table("data/kb/descriptions.parquet")
    t = t.filter(pc.is_in(t["qid"], value_set=pa.array(sorted(qids))))
    desc = dict(zip(t["qid"].to_pylist(), t["text"].to_pylist(), strict=True))
    rows = kb.con.execute(
        "SELECT e.uri, l.label FROM entities e JOIN labels l ON l.entity = e.id "
        "WHERE e.uri IN (SELECT unnest(?::VARCHAR[]))",
        [sorted(uris)],
    ).fetchall()
    labels: dict[str, list[str]] = {}
    for u, lb in rows:
        labels.setdefault(u, []).append(lb)
    out = {}
    for u in uris:
        d = desc.get(u.rsplit("/", 1)[-1], "")
        out[u] = (pick_label(labels.get(u, []), d), d)
    return out


def dump(args) -> None:
    global CACHE
    if args.cache_dir:
        CACHE = Path(args.cache_dir)
    kb, dis = build_disambiguator(args.kb, args.ranker)
    CACHE.mkdir(parents=True, exist_ok=True)
    for corpus in args.splits:
        docs, gold_map = load_docs(corpus)
        gold_uris = {gold_map.get(m.gold, m.gold) for d in docs for m in d.mentions if m.gold}
        in_kb = set(kb.ids(gold_uris))
        if docs:
            dis.run(docs[0])
        t0 = time.time()
        mentions, texts, need = [], {}, set()
        for d in docs:
            texts[d.id] = d.text
            results, _ = dis.run(d)
            for r in results:
                g = gold_map.get(r.mention.gold, r.mention.gold)
                cands = [(u, float(s)) for u, s in r.candidates[:TOPK_DUMP]]
                need.update(u for u, _ in cands)
                if g:
                    need.add(g)
                mentions.append(
                    {
                        "doc": d.id,
                        "start": r.mention.start,
                        "end": r.mention.end,
                        "surface": r.mention.surface,
                        "tag": r.mention.tag,
                        "gold": g,
                        "in_kb": g in in_kb,
                        "n_cands": len(r.candidates),
                        "cands": cands,
                    }
                )
        ents = entity_texts(kb, need)
        path = cache_path(corpus)
        with open(path, "wb") as f:
            pickle.dump(
                {"corpus": corpus, "texts": texts, "mentions": mentions, "entities": ents}, f
            )
        n = sum(m["in_kb"] for m in mentions)
        acc = sum(
            bool(m["in_kb"] and m["cands"] and m["cands"][0][0] == m["gold"]) for m in mentions
        ) / max(n, 1)
        print(
            f"{corpus}: {len(docs)} docs, {n} in-KB mentions, ranker acc {acc:.4f}, "
            f"{time.time() - t0:.0f}s -> {path}",
            flush=True,
        )


# ----- training -----------------------------------------------------------------------------


def load_cache(corpus: str) -> dict:
    with open(cache_path(corpus), "rb") as f:
        return pickle.load(f)


def make_groups(data: dict, k: int, train: bool, window: int = 300, cand_chars: int = 300):
    """Per mention: (mention text, [candidate texts], label index or -1). For training the gold
    is kept only when it is inside the top-k (listwise loss needs a positive)."""
    from lince.ranking.rerank import candidate_text, mention_text

    out = []
    for m in data["mentions"]:
        if not m["in_kb"] or not m["cands"]:
            continue
        top = m["cands"][:k]
        uris = [u for u, _ in top]
        pos = uris.index(m["gold"]) if m["gold"] in uris else -1
        if train and (pos < 0 or len(uris) < 2):
            continue
        mt = mention_text(data["texts"][m["doc"]], m["start"], m["end"], window)
        cts = [
            candidate_text(*data["entities"].get(u, ("", "")), max_chars=cand_chars) for u in uris
        ]
        out.append((mt, cts, pos, [s for _, s in top]))
    return out


def evaluate_groups(model, groups, device, batch=64, max_len=256):
    """CE-alone top-1 accuracy over groups that contain the gold (and over all)."""
    import torch

    flat = [(g[0], c) for g in groups for c in g[1]]
    scores = model.predict(
        flat, batch_size=batch, activation_fn=torch.nn.Identity(), show_progress_bar=False
    )
    i = hit = 0
    for g in groups:
        s = scores[i : i + len(g[1])]
        i += len(g[1])
        hit += int(max(range(len(s)), key=s.__getitem__) == g[2])
    return hit / max(len(groups), 1)


def train(args) -> None:
    import torch
    from sentence_transformers import CrossEncoder

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = args.device or ("mps" if torch.backends.mps.is_available() else "cpu")
    tr = make_groups(load_cache("aida:train"), args.k, True, args.window, args.cand_chars)
    va_data = load_cache("aida:testa")
    va = make_groups(va_data, args.k, False, args.window, args.cand_chars)
    random.shuffle(tr)
    if args.max_train:
        tr = tr[: args.max_train]
    teacher = None
    if args.teacher:  # distillation: teacher logits for every train pair, computed once
        tm = CrossEncoder(args.teacher, num_labels=1, max_length=160, device=device)
        flat = [(g[0], c) for g in tr for c in g[1]]
        tl = tm.predict(
            flat, batch_size=64, activation_fn=torch.nn.Identity(), show_progress_bar=False
        )
        teacher, j = [], 0
        for g in tr:
            teacher.append(torch.tensor(tl[j : j + len(g[1])], dtype=torch.float32))
            j += len(g[1])
        del tm, tl
        if device == "mps":
            torch.mps.empty_cache()
        print(f"teacher logits for {len(flat)} pairs", flush=True)
    tr = [(*g, teacher[i] if teacher else None) for i, g in enumerate(tr)]
    print(f"train groups {len(tr)}, testa groups {len(va)}, device {device}", flush=True)

    model = CrossEncoder(args.base, num_labels=1, max_length=args.max_length, device=device)
    # sentence-transformers wraps a HF model; the loss is our own softmax over each group
    hf, tok = model.model, model.tokenizer
    hf.train()
    opt = torch.optim.AdamW(hf.parameters(), lr=args.lr, weight_decay=0.01)
    steps_total = args.epochs * (len(tr) // (args.batch_mentions * args.accum))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: (
            min(1.0, (s + 1) / max(1, int(0.06 * steps_total)))
            * max(0.0, 1 - s / max(1, steps_total))
        ),
    )
    out_dir = Path("data/kb/rerank") / args.name
    best, bad, step, micro, t0 = -1.0, 0, 0, 0, time.time()
    for ep in range(args.epochs):
        random.shuffle(tr)
        hf.train()
        for b in range(0, len(tr) - args.batch_mentions + 1, args.batch_mentions):
            batch = tr[b : b + args.batch_mentions]
            a = [g[0] for g in batch for _ in g[1]]
            c = [x for g in batch for x in g[1]]
            enc = tok(
                a, c, padding=True, truncation=True, max_length=args.max_length, return_tensors="pt"
            ).to(device)
            logits = hf(**enc).logits.squeeze(-1)
            loss, i = 0.0, 0
            for g in batch:
                n = len(g[1])
                lg = logits[i : i + n].unsqueeze(0)
                ce = torch.nn.functional.cross_entropy(lg, torch.tensor([g[2]], device=device))
                if g[4] is not None:
                    tp = torch.softmax(g[4].to(device).unsqueeze(0), -1)
                    kd = torch.nn.functional.kl_div(
                        torch.log_softmax(lg, -1), tp, reduction="batchmean"
                    )
                    ce = (1 - args.distill_alpha) * ce + args.distill_alpha * kd
                loss = loss + ce
                i += n
            loss = loss / len(batch)
            lval = float(loss.detach().cpu())
            (loss / args.accum).backward()
            micro += 1
            del enc, logits
            if micro % args.accum:
                continue
            torch.nn.utils.clip_grad_norm_(hf.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            if step % 20 == 0:
                check_rss()
                if device == "mps":
                    torch.mps.empty_cache()
            if step % 50 == 0:
                print(
                    f"ep {ep} step {step}/{steps_total} loss {lval:.4f} {time.time() - t0:.0f}s",
                    flush=True,
                )
            if time.time() - t0 > args.max_minutes * 60:
                break
        hf.eval()
        opt.zero_grad(set_to_none=True)
        model.save(str(out_dir.with_name(args.name + "_last")))  # survives an MPS OOM in eval
        if device == "mps":
            torch.mps.empty_cache()
        with torch.no_grad():
            acc = evaluate_groups(model, va, device, batch=16)
        print(
            f"== epoch {ep} testa CE-alone top-1 over top-{args.k}: {acc:.4f} "
            f"({time.time() - t0:.0f}s)",
            flush=True,
        )
        if acc > best:
            best, bad = acc, 0
            out_dir.mkdir(parents=True, exist_ok=True)
            model.save(str(out_dir))
        else:
            bad += 1
            if bad >= args.patience:
                break
        if time.time() - t0 > args.max_minutes * 60:
            break
    print(f"best testa acc {best:.4f}; saved to {out_dir}")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lock", type=Path, default=lock_path(), help="KB lock, held for the run")
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("dump")
    d.add_argument("--kb", default="data/kb/wd5m.duckdb")
    d.add_argument(
        "--ranker",
        default=None,
        help="first-pass model; its card supplies the Settings "
        "(default: the hard-coded team_yeti config)",
    )
    d.add_argument(
        "--cache-dir", default=None, help="where to write the dumps (default .tmp/rerank)"
    )
    d.add_argument(
        "--splits",
        nargs="+",
        default=[
            "aida:train",
            "aida:testa",
            "aida:testb",
            "data/corpus/kore50.ttl",
            "data/corpus/reuters128.ttl",
        ],
    )
    t = sub.add_parser("train")
    t.add_argument("--name", default="minilm6")
    t.add_argument("--base", default="cross-encoder/ms-marco-MiniLM-L-6-v2")
    t.add_argument("--k", type=int, default=5)
    t.add_argument("--epochs", type=int, default=3)
    t.add_argument("--batch-mentions", type=int, default=4)
    t.add_argument("--accum", type=int, default=2)
    t.add_argument("--lr", type=float, default=3e-5)
    t.add_argument("--max-length", type=int, default=160)
    t.add_argument("--max-train", type=int, default=0)
    t.add_argument("--window", type=int, default=300)
    t.add_argument("--cand-chars", type=int, default=300)
    t.add_argument(
        "--teacher", default=None, help="CE path to distil from (KL on the group softmax)"
    )
    t.add_argument("--distill-alpha", type=float, default=0.7)
    t.add_argument("--max-minutes", type=float, default=50)
    t.add_argument("--patience", type=int, default=1)
    t.add_argument("--device", default=None)
    t.add_argument("--seed", type=int, default=0)
    return ap


def main() -> None:
    args = build_parser().parse_args()
    with hold(args.lock):
        dump(args) if args.cmd == "dump" else train(args)


if __name__ == "__main__":
    main()
