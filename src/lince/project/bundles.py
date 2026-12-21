"""Model bundles: each ``lince train`` run writes its prune model, ranker and cards to a new
``models/<bundle>/`` directory, and saving the manifest is what publishes them.

A run that fails or is killed never touches the bundle the manifest names, so serving keeps a
matching ranker, prune model and cards. The bundle the manifest named before a successful run stays
one more run: a server started on it may still read its files (the Rust engine loads the ranker
lazily). Older bundles and leftovers of failed runs go after the next successful run.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import secrets
import shutil
import time
from collections.abc import Iterator
from pathlib import Path

from lince.project.manifest import now
from lince.project.project import Project
from lince.ranking.disambiguate import model_card_path


def write_model(model, path: Path, card: dict) -> dict:
    path.parent.mkdir(parents=True, exist_ok=True)
    model.save_model(str(path))
    card = {**card, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "created": now()}
    Path(model_card_path(str(path))).write_text(json.dumps(card, indent=1))
    return card


@contextlib.contextmanager
def staged_bundle(project: Project) -> Iterator[str]:
    """The name of a new bundle; the manifest is saved when the block succeeds, and the bundle
    and the manifest's model entries are rolled back when it raises."""
    models = project.path("models")
    before = dict(project.manifest.models)
    keep = {m.path.split("/")[1] for m in before.values()}
    name = f"{time.strftime('%Y%m%dT%H%M%S')}-{secrets.token_hex(3)}"
    try:
        yield name
        project.save()
    except BaseException:
        shutil.rmtree(models / name, ignore_errors=True)
        project.manifest.models.clear()
        project.manifest.models.update(before)
        raise
    keep.add(name)
    for child in models.iterdir():
        if child.name in keep or child.name.removesuffix(".json") in keep:
            continue
        if child.is_dir():
            shutil.rmtree(child, ignore_errors=True)
        else:
            child.unlink(missing_ok=True)
