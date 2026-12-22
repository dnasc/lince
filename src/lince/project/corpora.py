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
    """Content identity of an annotated document, whatever file it was read from or the order of
    its mentions. Any other difference (whitespace, one more mention, another URI form of the
    same gold) makes another key, and that document's labels are not held out."""
    spans = sorted((m.start, m.end, m.gold or "") for m in d.mentions)
    return hashlib.sha256(json.dumps([d.text, spans]).encode()).hexdigest()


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


def _prior_docs(project: Project, given: dict[str, list[Document]]) -> list[Document]:
    """The documents behind the prior. A source with the fingerprint of a corpus in ``given``
    (this run's train or dev file) is taken from it, so a moved project still trains when its
    prior came from the training file; any other source must be on disk unchanged."""
    docs: list[Document] = []
    for s in project.manifest.prior_sources():
        path = Path(s["path"])
        if s["sha256"] in given:
            docs += given[s["sha256"]]
        elif path.exists() and corpus_fingerprint(path) == s["sha256"]:
            docs += read_corpus(path)
        else:
            raise ProjectError(
                f"prior source {path} is missing or changed since `lince prior`: training needs "
                "the documents behind the prior to keep held-out labels out of it. Rebuild the "
                f"prior from the corpora as they are now: lince prior {project.root} CORPUS..."
            )
    return docs


def read_corpora(
    project: Project, cfg: TrainConfig, train_path: str | Path, dev_path: str | Path | None
) -> Corpora:
    train_docs = read_corpus(train_path)
    train_sha = corpus_fingerprint(train_path)
    given = {train_sha: train_docs}
    if dev_path:
        dev_docs = read_corpus(dev_path)
        given[corpus_fingerprint(dev_path)] = dev_docs
    else:  # no dev corpus: hold out every 5th training document for early stopping
        dev_docs = train_docs[::5]
        train_docs = [d for i, d in enumerate(train_docs) if i % 5]
    if not any(m.gold for d in train_docs for m in d.mentions):
        raise ProjectError(f"{train_path} has no linked mentions (entity: null everywhere)")
    prior_docs = _prior_docs(project, given)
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
