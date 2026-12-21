"""Training and dev corpora of a ``lince train`` run and their overlap with the prior's sources.

Overlap is matched by document content (``doc_key``), not by file, so a subset or a copy of a
prior source counts. ``project.training`` cross-fits the prior over the overlapping training
documents and measures dev without the overlapping dev documents.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import random
from dataclasses import dataclass, field
from pathlib import Path

from lince.core.document import Document
from lince.corpus.format import corpus_fingerprint, read_corpus
from lince.project.config import TrainConfig
from lince.project.project import Project, ProjectError


def doc_key(d: Document) -> str:
    """Content identity of an annotated document, whatever file it was read from."""
    payload = json.dumps([d.text, [[m.start, m.end, m.gold] for m in d.mentions]])
    return hashlib.sha256(payload.encode()).hexdigest()


def drop_tags(docs: list[Document], rate: float, seed: int = 0) -> list[Document]:
    """Hide NER tags on a fraction of documents so the model also works without a tagger."""
    rng = random.Random(seed)  # noqa: S311 (sampling, not secrets)
    out = []
    for d in docs:
        if rng.random() < rate:
            d = Document(d.id, d.text, [dataclasses.replace(m, tag=None) for m in d.mentions])
        out.append(d)
    return out


@dataclass
class Corpora:
    train: list[Document]
    dev: list[Document]
    train_sha: str
    crossfit: bool
    train_aug: list[Document]  # ``train`` with NER tags dropped (``TrainConfig.tag_dropout``)
    prior_docs: list[Document] = field(default_factory=list)  # annotated documents of the prior
    prior_keys: list[str] = field(default_factory=list)  # ``doc_key`` of each of ``prior_docs``
    dev_keys: set[str] = field(default_factory=set)
    train_overlap: int = 0  # training documents that are also prior documents
    dev_overlap: int = 0

    @property
    def overlap(self) -> dict:
        return {"train_docs": self.train_overlap, "dev_docs": self.dev_overlap}


def _prior_docs(project: Project) -> list[Document]:
    docs: list[Document] = []
    for s in project.manifest.prior_sources():
        path = Path(s["path"])
        if not path.exists() or corpus_fingerprint(path) != s["sha256"]:
            raise ProjectError(
                f"prior source {path} is missing or changed since `lince prior`: training needs "
                "the exact documents behind the prior to keep held-out labels out of it; rebuild "
                "the prior"
            )
        docs += read_corpus(path)
    return docs


def read_corpora(
    project: Project, cfg: TrainConfig, train_path: str | Path, dev_path: str | Path | None
) -> Corpora:
    train_docs = read_corpus(train_path)
    train_sha = corpus_fingerprint(train_path)
    if dev_path:
        dev_docs = read_corpus(dev_path)
    else:  # no dev corpus: hold out every 5th training document for early stopping
        dev_docs = train_docs[::5]
        train_docs = [d for i, d in enumerate(train_docs) if i % 5]
    if not any(m.gold for d in train_docs for m in d.mentions):
        raise ProjectError(f"{train_path} has no linked mentions (entity: null everywhere)")
    prior_docs = _prior_docs(project)
    prior_keys = [doc_key(d) for d in prior_docs]
    known = set(prior_keys)
    dev_keys = {doc_key(d) for d in dev_docs}
    train_overlap = sum(doc_key(d) in known for d in train_docs)
    crossfit = cfg.prior_folds >= 2 and train_overlap > 0
    train_aug = drop_tags(train_docs, cfg.tag_dropout, cfg.seed)
    return Corpora(
        train_docs,
        dev_docs,
        train_sha,
        crossfit,
        train_aug,
        prior_docs,
        prior_keys,
        dev_keys,
        train_overlap,
        sum(doc_key(d) in known for d in dev_docs),
    )
