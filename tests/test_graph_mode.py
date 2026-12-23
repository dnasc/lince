import dataclasses
import json

import pytest

from lince.core.settings import Settings
from lince.features.registry import CHEAP_COLUMNS
from lince.ranking.disambiguate import Disambiguator
from lince.ranking.modelcard import check_model_card, serving_settings
from lince.ranking.prune import PRUNE_UNBOUND_SETTINGS

REMOVED = r"graph_mode 'bfs' was removed \(#281\).*retrain"


def _card(tmp_path, features, graph_mode):
    stored = dataclasses.asdict(Settings())
    if graph_mode is None:
        del stored["graph_mode"]
    else:
        stored["graph_mode"] = graph_mode
    f = tmp_path / "m.cbm"
    f.write_bytes(b"")
    (tmp_path / "m.cbm.json").write_text(
        json.dumps({"features": list(features), "settings": stored, "kge": None})
    )
    return str(f)


def test_default_graph_mode_is_fast():
    assert Settings().graph_mode == "fast"


def test_bfs_settings_are_refused():
    with pytest.raises(ValueError, match=REMOVED):
        Settings(graph_mode="bfs")
    with pytest.raises(ValueError, match="unknown"):
        Settings(graph_mode="slow")


# a card without graph_mode was written when "bfs" was the default
@pytest.mark.parametrize("stored", ["bfs", None], ids=["bfs", "absent"])
def test_bfs_ranker_card_is_refused(tmp_path, stored):
    f = _card(tmp_path, Disambiguator.FEATURES, stored)
    with pytest.raises(ValueError, match=REMOVED):
        check_model_card(f, Disambiguator.FEATURES, Settings())
    with pytest.raises(ValueError, match=REMOVED):
        serving_settings(f + ".json")


def test_bfs_prune_card_without_graph_columns_loads(tmp_path):
    assert "graph_mode" not in PRUNE_UNBOUND_SETTINGS
    f = _card(tmp_path, CHEAP_COLUMNS, "bfs")
    check_model_card(f, CHEAP_COLUMNS, Settings(), ignore=PRUNE_UNBOUND_SETTINGS)


@pytest.mark.parametrize("stored", ["bfs", None], ids=["bfs", "absent"])
def test_bfs_card_without_graph_columns_serves(tmp_path, stored):
    f = _card(tmp_path, CHEAP_COLUMNS, stored)
    check_model_card(f, CHEAP_COLUMNS, Settings(), ignore=PRUNE_UNBOUND_SETTINGS)
    assert serving_settings(f + ".json").graph_mode == "fast"
