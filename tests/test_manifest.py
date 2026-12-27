"""The typed project manifest: old manifests still open, writers own their keys, order is stable."""

import json
import shutil
from pathlib import Path

import pytest

from lince.project.manifest import Manifest
from lince.project.project import Project, ProjectError

OLD = Path(__file__).parent / "fixtures" / "manifest_2026-12-09.json"
ORDER = [
    "schema",
    "lince",
    "created",
    "updated",
    "config",
    "config_hash",
    "kb",
    "artefacts",
    "prior",
    "refresh",
    "models",
]


@pytest.fixture
def old(tmp_path) -> Path:
    shutil.copy(OLD, tmp_path / "manifest.json")
    return tmp_path


def test_a_manifest_written_before_refresh_existed_opens(old):
    proj = Project(old)
    m = proj.manifest
    assert m.refresh is None and m.models["ranker"].trained is None
    assert m.prior is not None and m.prior.built is None
    assert proj.has_prior() and proj.built_version() == 3
    assert proj.refresh_version() == proj.full_version() == 3
    info = proj.describe()
    assert info["created"] == "2026-12-09T10:00:00+0000"
    assert info["kb"] == {"entities": 300, "labels": 310, "source_triples": 1200}
    assert info["artefacts"]["descriptions"] == "250 descriptions"
    assert info["prior"] == "aliases only: 400 pairs"
    assert info["models"] == {"ranker": {"path": "models/ranker.cbm", "sha256": "abcdef012345"}}
    assert info["derived"] | {"kb_version": None} == {
        "kb_version": None,
        "artefacts_version": 3,
        "current": None,
        "mode": "build",
        "stale_fraction": 0.0,
        "full_recommended": False,
        "full_required": "",
    }


def test_saving_an_old_manifest_keeps_every_value_in_a_fixed_order(old):
    before = json.loads(OLD.read_text())
    proj = Project(old)
    proj.save()
    after = json.loads((old / "manifest.json").read_text())
    assert after.pop("updated") != before.pop("updated")
    assert after == before
    assert list(after) == [k for k in ORDER if k in after] + ["retired_key"]
    assert list(after["artefacts"]["dense"]) == list(before["artefacts"]["dense"])


def test_a_manifest_with_a_wrong_type_names_the_key(old):
    data = json.loads(OLD.read_text())
    data["models"]["ranker"]["dev_accuracy"] = "high"
    (old / "manifest.json").write_text(json.dumps(data))
    with pytest.raises(ProjectError, match=r"manifest does not validate.*dev_accuracy"):
        Project(old)


def _steps(m: Manifest, order: list[str]) -> Manifest:
    fp = {"version": 0}
    steps = {
        "model": lambda: m.record_model("ranker", "models/ranker.cbm", "ff", 0.9, features=3),
        "artefact": lambda: m.record_artefact("dense", "dense", {}, fp, "v", dim=8),
        "kb": lambda: m.record_kb({}, {"entities": 1}, fp, 0.1),
        "prior": lambda: m.record_prior([], 1.0, {"pairs": 1}, fp, "p"),
        "config": lambda: m.stamp_config({"name": "x"}, "h", 1),
        "build": lambda: m.start_build("1.0"),
    }
    for name in order:
        steps[name]()
    return m


def test_written_key_order_does_not_depend_on_step_order(tmp_path):
    names = ["model", "artefact", "kb", "prior", "config", "build"]
    a = _steps(Manifest(), names).as_json()
    b = _steps(Manifest(), names[::-1]).as_json()
    assert list(a) == list(b) == [k for k in ORDER if k in a]
    assert list(a["models"]["ranker"]) == list(b["models"]["ranker"])


def test_refresh_writers():
    m = _steps(Manifest(), ["artefact"])
    m.record_full_build()
    assert m.as_json()["refresh"] == {"version": 0, "mode": "build", "full_version": 0}
    m.record_refused("too stale")
    assert m.refresh is not None and m.refresh.full_required == "too stale"
    m.refresh = None
    m.record_refused("again")
    assert m.as_json()["refresh"] == {"full_recommended": True, "full_required": "again"}
    meta = m.record_refresh({"version": 2}, 2, "incremental", 0, 0.1, False)
    assert m.artefacts["dense"].kb == {"version": 2} and meta.full_required == ""
    m.drop_model("prune")
    m.invalidate()
    assert m.as_json() == {"config": {}, "artefacts": {}, "models": {}}
