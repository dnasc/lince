import dataclasses
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

from bench.synth import ALIAS, ENTITY, RELATION, Generator, Parameters, generate
from rdflib import Graph, URIRef

from lince.corpus.format import read_jsonl
from lince.project.builder import build_project


def test_generated_files_are_seeded_and_build_as_a_project(tmp_path: Path) -> None:
    params = Parameters(entities=100, topics=5, docs_per_split=10, seed=17)
    first, second = tmp_path / "first", tmp_path / "second"
    generate(first, params)
    generate(second, params)
    for file in first.iterdir():
        assert file.read_bytes() == (second / file.name).read_bytes()
    project, steps = build_project(first / "config.yaml")
    assert {s.name for s in steps if s.status == "built"} == {
        "kb",
        "descriptions",
        "dense",
        "coarse_types",
        "fine_types",
        "fastrp",
        "graph_aux",
    }
    assert (
        sum((project.manifest.artefacts["coarse_types"].counts or {}).values()) == params.entities
    )
    seen = set()
    for split in ("train", "dev", "test"):
        docs = list(read_jsonl(first / f"{split}.jsonl"))
        assert len(docs) == params.docs_per_split
        for doc in docs:
            assert doc.id not in seen
            seen.add(doc.id)
            assert all(m.surface == doc.text[m.start : m.end] for m in doc.mentions)


def test_alias_multiplicity_overlap_and_relation_controls(tmp_path: Path) -> None:
    params = Parameters(
        entities=500,
        topics=2,
        alias_sizes=(2, 3),
        alias_overlap=1,
        degree_correlation=0,
        relations=(("wide", 1.2), ("narrow", 4.0)),
        max_degree=24,
    )
    root = tmp_path / "out"
    generate(root, params)
    graph = Graph().parse(root / "graph.nt", format="nt")
    aliases = defaultdict(set)
    for subject, name in graph.subject_objects(URIRef(ALIAS)):
        aliases[str(name)].add(subject)
    assert Counter(map(len, aliases.values())) == {2: 200, 3: 200}
    assert all(
        aliases[name] == aliases[name.replace("First", "Surname", 1)]
        for name in aliases
        if name.startswith("First")
    )
    degrees = {
        name: Counter(graph.subjects(URIRef(RELATION + name))) for name in ("wide", "narrow")
    }
    assert max(degrees["wide"].values()) <= params.max_degree
    assert mean(degrees["wide"].values()) > 2 * mean(degrees["narrow"].values())


def test_coherence_and_nil_rates_are_observable() -> None:
    params = Parameters(
        entities=500,
        topics=5,
        docs_per_split=1_000,
        alias_sizes=(2,),
        bare_rate=0.65,
        coherence=0.75,
        nil_rate=0.1,
    )
    generator = Generator(params)
    docs = list(generator.documents("test"))
    mentions = [m for doc in docs for m in doc.mentions]
    linked = [m for m in mentions if m.gold is not None]
    assert abs(len(linked) / len(mentions) - 0.90) < 0.025
    assert abs(mean(" " not in m.surface for m in linked) - params.bare_rate) < 0.025
    observations = []
    for doc in docs:
        first = doc.mentions[0].gold
        if first is None:
            continue
        neighbours = {
            f"{ENTITY}{n}" for n in generator.neighbours(int(first.removeprefix(ENTITY)), 0)
        }
        observations.extend(m.gold in neighbours for m in doc.mentions[1:] if m.gold is not None)
    assert abs(mean(observations) - params.coherence) < 0.035


def test_popularity_and_rare_gold_controls() -> None:
    params = Parameters(
        entities=500,
        topics=5,
        docs_per_split=1_000,
        mentions=1,
        alias_sizes=(5,),
        bare_rate=1,
        nil_rate=0,
        rare_rate=0,
        popularity=1.8,
        degree_correlation=1,
    )
    popular = Generator(params)
    rare = Generator(dataclasses.replace(params, rare_rate=1))
    mentions = [doc.mentions[0] for doc in popular.documents("train")]
    assert mean(m.gold in {f"{ENTITY}{n}" for n in range(5)} for m in mentions) > 0.55
    assert all(
        doc.mentions[0].gold is not None and doc.mentions[0].gold.endswith(("4", "9"))
        for doc in rare.documents("train")
    )
    assert mean(len(popular.neighbours(n, 0)) for n in range(50)) > mean(
        len(popular.neighbours(n, 0)) for n in range(450, 500)
    )
