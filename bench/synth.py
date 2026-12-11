"""Generate a synthetic knowledge graph and seeded annotated document splits."""

from __future__ import annotations

import argparse
import json
import math
import random
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

from lince.core.document import Document, Mention
from lince.corpus.format import write_jsonl

BASE = "https://example.org/synthetic/"
ENTITY = BASE + "entity/"
RELATION = BASE + "relation/"
TYPE = BASE + "type/"
LABEL = "http://www.w3.org/2000/01/rdf-schema#label"
ALIAS = "http://www.w3.org/2004/02/skos/core#altLabel"
RDF_TYPE = "http://www.w3.org/1999/02/22-rdf-syntax-ns#type"
SUBCLASS = "http://www.w3.org/2000/01/rdf-schema#subClassOf"
DESCRIPTION = "http://purl.org/dc/terms/description"
TYPES = ("PER", "ORG", "LOC", "MISC")


@dataclass(frozen=True)
class Parameters:
    seed: int = 1
    entities: int = 1_000
    topics: int = 10
    alias_sizes: tuple[int, ...] = (2, 5, 1)
    alias_overlap: float = 0.5
    bare_rate: float = 0.7
    popularity: float = 1.0
    degree_correlation: float = 0.5
    relations: tuple[tuple[str, float], ...] = (("related", 2.1),)
    max_degree: int = 64
    coherence: float = 0.7
    nil_rate: float = 0.05
    rare_rate: float = 0.2
    docs_per_split: int = 100
    mentions: int = 4

    def __post_init__(self) -> None:
        if min(self.topics, self.max_degree, self.docs_per_split, self.mentions) < 1:
            raise ValueError("topics, max_degree, docs_per_split and mentions must be positive")
        if self.entities < 2 * self.topics:
            raise ValueError("each topic needs at least two entities")
        if not self.alias_sizes or min(self.alias_sizes) < 1:
            raise ValueError("alias_sizes must contain positive group sizes")
        rates = (
            self.alias_overlap,
            self.bare_rate,
            self.degree_correlation,
            self.coherence,
            self.nil_rate,
            self.rare_rate,
        )
        if any(not 0 <= rate <= 1 for rate in rates):
            raise ValueError("rates must be in [0, 1]")
        if not math.isfinite(self.popularity) or self.popularity < 0:
            raise ValueError("popularity must be finite and non-negative")
        names = {name for name, _ in self.relations}
        if len(names) != len(self.relations) or not names:
            raise ValueError("provide distinct, non-empty relation names")
        for name, exponent in self.relations:
            if not name.isascii() or not name.replace("_", "").isalnum():
                raise ValueError(f"invalid relation name: {name!r}")
            if not math.isfinite(exponent) or exponent <= 1:
                raise ValueError("relation exponents must be finite and greater than one")


def rank(size: int, exponent: float, u: float) -> int:
    # Invert the integral of x**-exponent on [1, size+1); zero gives a uniform rank.
    log_bound = math.log1p(size)
    power = 1 - exponent
    log_rank = (
        u * log_bound
        if abs(power) < 1e-9
        else math.log1p(u * math.expm1(power * log_bound)) / power
    )
    return min(int(math.exp(log_rank)) - 1, size - 1)


class Generator:
    def __init__(self, params: Parameters) -> None:
        self.p = params
        self.alias_period = sum(params.alias_sizes)

    def alias(self, entity: int) -> tuple[int, int, int]:
        cycle, offset = divmod(entity, self.alias_period)
        start = cycle * self.alias_period
        for index, size in enumerate(self.p.alias_sizes):
            if offset < size:
                return (
                    cycle * len(self.p.alias_sizes) + index,
                    start,
                    min(start + size, self.p.entities),
                )
            offset -= size
            start += size
        raise AssertionError("alias pattern did not cover its period")

    def surname(self, group: int) -> bool:
        return random.Random(f"{self.p.seed}:surname:{group}").random() < self.p.alias_overlap

    def node_type(self, entity: int) -> str:
        return TYPES[entity // self.p.topics % len(TYPES)]

    def topic_size(self, topic: int) -> int:
        return 1 + (self.p.entities - 1 - topic) // self.p.topics

    def neighbours(self, entity: int, relation: int) -> list[int]:
        topic = entity % self.p.topics
        local = entity // self.p.topics
        size = self.topic_size(topic)
        rng = random.Random(f"{self.p.seed}:edges:{entity}:{relation}")
        quantile = rng.random()
        if rng.random() < self.p.degree_correlation:
            quantile = 1 - (entity + 0.5) / self.p.entities
        exponent = self.p.relations[relation][1]
        degree = 1 + rank(min(self.p.max_degree, size - 1), exponent, quantile)
        sample = rng.sample(range(size - 1), degree)
        return [(n + (n >= local)) * self.p.topics + topic for n in sample]

    def surface(self, entity: int, rng: random.Random) -> str:
        group, _, _ = self.alias(entity)
        if rng.random() >= self.p.bare_rate:
            return full_name(entity, group)
        if self.surname(group) and rng.random() < 0.5:
            return "Surname" + letters(group)
        return "First" + letters(group)

    def triples(self) -> Iterator[str]:
        for tag in TYPES:
            yield triple(TYPE + tag + "Member", SUBCLASS, f"<{TYPE}{tag}>")
        for entity in range(self.p.entities):
            uri = f"{ENTITY}{entity}"
            group, _, _ = self.alias(entity)
            tag = self.node_type(entity)
            yield triple(uri, LABEL, json.dumps(full_name(entity, group)))
            yield triple(uri, ALIAS, json.dumps("First" + letters(group)))
            if self.surname(group):
                yield triple(uri, ALIAS, json.dumps("Surname" + letters(group)))
            desc = f"Synthetic {tag} from topic {entity % self.p.topics}."
            yield triple(uri, DESCRIPTION, json.dumps(desc))
            yield triple(uri, RDF_TYPE, f"<{TYPE}{tag}Member>")
            for relation, (name, _) in enumerate(self.p.relations):
                yield from (
                    triple(uri, RELATION + name, f"<{ENTITY}{other}>")
                    for other in self.neighbours(entity, relation)
                )

    def anchor(self, rng: random.Random) -> int:
        entity = rank(self.p.entities, self.p.popularity, rng.random())
        if rng.random() < self.p.rare_rate:
            _, _, end = self.alias(entity)
            return end - 1
        return entity

    def related(self, anchor: int, linked: list[int], rng: random.Random) -> int:
        if rng.random() < self.p.coherence:
            return rng.choice(linked)
        topic = anchor % self.p.topics
        for _ in range(8):
            local = rank(self.topic_size(topic), self.p.popularity, rng.random())
            candidate = local * self.p.topics + topic
            if candidate not in linked:
                return candidate
        return anchor

    def documents(self, split: str) -> Iterator[Document]:
        rng = random.Random(f"{self.p.seed}:docs:{split}")
        for n in range(self.p.docs_per_split):
            anchor = self.anchor(rng)
            linked = self.neighbours(anchor, 0)
            parts = [f"Report from topic {anchor % self.p.topics}: "]
            start = len(parts[0])
            mentions = []
            for slot in range(self.p.mentions):
                if rng.random() < self.p.nil_rate:
                    surface, gold, tag = f"Unknown-{split}-{n}-{slot}", None, None
                else:
                    entity = anchor if slot == 0 else self.related(anchor, linked, rng)
                    surface, gold, tag = (
                        self.surface(entity, rng),
                        f"{ENTITY}{entity}",
                        self.node_type(entity),
                    )
                end = start + len(surface)
                mentions.append(Mention(start, end, surface, gold, tag))
                suffix = "." if slot == self.p.mentions - 1 else " met "
                parts.extend((surface, suffix))
                start = end + len(suffix)
            yield Document(f"{split}-{n}", "".join(parts), mentions)


def letters(n: int) -> str:
    chars = []
    while True:
        n, digit = divmod(n, 26)
        chars.append(chr(ord("a") + digit))
        if not n:
            return "".join(reversed(chars))


def full_name(entity: int, group: int) -> str:
    group_name = letters(group)
    return f"First{group_name} Entity{letters(entity)} Surname{group_name}"


def triple(subject: str, predicate: str, obj: str) -> str:
    return f"<{subject}> <{predicate}> {obj} .\n"


def generate(root: Path, params: Parameters) -> None:
    generator = Generator(params)
    root.mkdir(parents=True)
    with (root / "graph.nt").open("x", encoding="utf-8") as graph:
        graph.writelines(generator.triples())
    for split in ("train", "dev", "test"):
        write_jsonl(generator.documents(split), root / f"{split}.jsonl")
    config = {
        "name": "synthetic",
        "output": "project",
        "kb": {
            "source": "ntriples",
            "files": ["graph.nt"],
            "entity_namespace": ENTITY,
            "relation_namespace": RELATION,
        },
        "predicates": {"subclass": [SUBCLASS], "description": [DESCRIPTION]},
        "coarse_types": {tag: [TYPE + tag] for tag in TYPES},
        "encoder": {"model": "hash:256"},
    }
    (root / "config.yaml").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    defaults = Parameters()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    for field in ("seed", "entities", "topics", "max_degree", "docs_per_split", "mentions"):
        parser.add_argument(
            "--" + field.replace("_", "-"), type=int, default=getattr(defaults, field)
        )
    for field in (
        "alias_overlap",
        "bare_rate",
        "popularity",
        "degree_correlation",
        "coherence",
        "nil_rate",
        "rare_rate",
    ):
        parser.add_argument(
            "--" + field.replace("_", "-"), type=float, default=getattr(defaults, field)
        )
    parser.add_argument("--alias-sizes", nargs="+", type=int, default=defaults.alias_sizes)
    parser.add_argument("--relation", nargs=2, action="append", metavar=("NAME", "EXPONENT"))
    args = vars(parser.parse_args())
    out, relations = args.pop("output"), args.pop("relation")
    try:
        if relations:
            args["relations"] = tuple((name, float(exponent)) for name, exponent in relations)
        args["alias_sizes"] = tuple(args["alias_sizes"])
        generate(out, Parameters(**args))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
