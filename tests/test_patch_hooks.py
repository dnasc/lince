"""Every process that serves per-entity artefacts overlays the patches its delta log carries."""

import argparse
import json

import pytest
from fastapi import FastAPI

from lince.artefacts import patches
from lince.cli import commands
from lince.core.settings import Settings
from lince.kb import versions
from lince.kb.store import KnowledgeBase
from lince.ranking.modelcard import check_model_card
from lince.serving import api
from lince.serving.api import create_app
from tests.test_kb import BASE, nt


@pytest.fixture
def kb_path(tmp_path) -> str:
    f = tmp_path / "base.nt"
    f.write_text(nt(BASE), encoding="utf-8")
    path = str(tmp_path / "kb.duckdb")
    kb = KnowledgeBase(path)
    kb.ingest([f])
    kb.close()
    return path


class _Dis:
    def __init__(self, **settings):
        self.s = Settings(**settings)

    def warm(self) -> None:
        pass


def test_attach_sets_both_hooks(kb_path):
    kb = KnowledgeBase(kb_path, read_only=True)
    assert (kb.on_patch, kb.on_reset) == (versions.ignore_patch, versions.ignore_reset)
    assert patches.attach(kb) is kb
    assert (kb.on_patch, kb.on_reset) == (patches.apply_patch, patches.reset)
    kb.close()


def test_cli_kb_flag_attaches_the_hooks(kb_path):
    kb = commands._kb(argparse.Namespace(kb=kb_path, wikidata=False, project=None), True)
    assert (kb.on_patch, kb.on_reset) == (patches.apply_patch, patches.reset)
    kb.close()


def test_worker_app_on_a_kb_file_attaches_the_hooks(kb_path, monkeypatch):
    seen = []
    monkeypatch.setenv("LINCE_KB", kb_path)
    monkeypatch.delenv("LINCE_PROJECT", raising=False)
    monkeypatch.setattr(api, "create_app", lambda kb, *a, **kw: seen.append(kb) or FastAPI())
    api.app_from_env()
    [kb] = seen
    assert (kb.on_patch, kb.on_reset) == (patches.apply_patch, patches.reset)
    kb.close()


def test_server_refuses_artefacts_on_a_kb_that_ignores_patches(kb_path, tmp_path):
    kb = KnowledgeBase(kb_path, read_only=True)
    with pytest.raises(ValueError, match="a refresher"):
        create_app(kb, disambiguator=_Dis(), refresher=lambda *a: ({}, {}))
    with pytest.raises(ValueError, match="dense_path"):
        create_app(kb, disambiguator=_Dis(dense_path=str(tmp_path)))
    create_app(kb, disambiguator=_Dis())  # nothing to patch: a bare KB is fine
    patches.attach(kb)
    create_app(kb, disambiguator=_Dis(dense_path=str(tmp_path)), refresher=lambda *a: ({}, {}))
    kb.close()


def test_dense_card_without_model_is_refused(tmp_path):
    model = tmp_path / "m.cbm"
    model.with_name("m.cbm.json").write_text(json.dumps({"features": ["a"], "settings": {}}))
    (tmp_path / "dense").mkdir()
    (tmp_path / "dense" / "card.json").write_text("{}")
    with pytest.raises(KeyError, match="model"):
        check_model_card(str(model), ("a",), Settings(dense_path=str(tmp_path / "dense")))
